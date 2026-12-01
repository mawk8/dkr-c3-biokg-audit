"""Run the single pre-registered BioKG test evaluation with frozen scoring exports."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from biokg_audit.baselines import (CountPrior, GlobalDegreePrior, RandomScorer, ReverseLookup,
                                   classify_frequency, prepare_statistics, reverse_available)
from biokg_audit.data import (_as_array, _hash_stream, _integer, _no_links, _sha256, contains_keys,
                              _test_zip_member, _type_ids, load_data, triple_keys)
from biokg_audit.evaluate import metric_gates, midrank_metrics
from biokg_audit.matched import CANDIDATE_SEEDS, RANK_POOL_PROTOCOL, RankPoolSampler
from biokg_audit.stats import bootstrap_mean
from biokg_audit.training import _scoring_identity, _sha, restore_scoring_checkpoint
from biokg_audit.workflow import environment_report, save_json
from run_h3 import BALANCE_FIELDS, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, selection_provenance
from score_validation_series import MODELS, TRAINING_SEEDS, check_grid, read_filter

ARCHIVE_SHA256 = "f20b9c4459b8ed95a0340e79bcc814dd401af46b60134ff0ca3edb93a14c488e"
TEST_ROWS = 162870
SOURCE_PATHS = (
    "scripts/locked_evaluate.py", "scripts/run_h3.py", "scripts/score_validation_series.py",
    *(f"src/biokg_audit/{name}.py" for name in (
        "__init__", "baselines", "data", "evaluate", "matched", "stats", "training", "workflow")),
)
POLICY = {
    "split": "test", "models": list(MODELS), "training_seeds": list(TRAINING_SEEDS),
    "random_score_seeds": list(TRAINING_SEEDS), "train_steps": 50000, "train_batch_size": 512,
    "train_negative_count": 64, "real_dimensions": 400, "learning_rate": 0.001,
    "checkpoint_selection": "earliest maximum official validation micro-MRR at 10k intervals",
    "baselines": ["random", "count_prior", "global_degree", "reverse", "reverse_only"],
    "candidate_seeds": list(CANDIDATE_SEEDS), "pool_seed": 911, "pool_size": 1000, "negatives": 500,
    "matched_policy": RANK_POOL_PROTOCOL, "primary_cohort": "all full_pool query directions",
    "metrics": ["mrr", "hits1", "hits3", "hits10"], "rank": "1 + greater + equal/2",
    "primary": "micro mean paired RR(ComplEx) - RR(HeadBlind), seed/draw means within query",
    "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    "bootstrap_rule": "resample edge clusters; query-weighted percentile 95% interval",
    "confirmatory_family": ["H3"], "sign_flip_p_value": False,
}


def source_hashes():
    return {p: hashlib.sha256((ROOT / p).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for p in SOURCE_PATHS}


def read_lock(path, digest):
    path = _no_links(path)
    if _sha256(path) != digest:
        raise ValueError("The approved protocol lock SHA-256 differs")
    lock = json.loads(path.read_bytes())
    for field in ("protocol_version", "code_commit", "frozen_at_utc"):
        if not lock.get(field):
            raise ValueError(f"Missing freeze decision: {field}")
    if lock.get("approved_by_team") is not True:
        raise ValueError("The team has not approved this protocol")
    if (lock.get("policy") != POLICY or lock.get("source_files_sha256") != source_hashes()
            or lock.get("archive_sha256") != ARCHIVE_SHA256
            or lock.get("config_sha256") != hashlib.sha256(
                (ROOT / "configs/validation_decision.json").read_text(encoding="utf-8").encode()
            ).hexdigest()):
        raise ValueError("Frozen code, recipe or trusted OGB release differs")
    return lock


def normalize_test(raw, data, stats, n_rows):
    """Check official type-local positives/negatives and convert once to global IDs."""
    result = {}
    offsets, sizes = data["type_offsets"], data["type_sizes"]
    rel = _as_array(raw["relation"])
    _integer("test.relation", rel, (n_rows,), 0, data["n_relations"])
    result["relation"] = rel
    for side in ("head", "tail"):
        types = _type_ids(side, raw[side + "_type"], n_rows)
        if not np.array_equal(types, stats["schema_" + side][rel]):
            raise ValueError("Test type disagrees with train relation schema")
        result[side + "_type"] = types
        pos = _as_array(raw[side])
        _integer(side, pos, (n_rows,), 0, sizes[types])
        result[side] = (pos + offsets[types]).astype(np.uint32)
        neg = _as_array(raw[side + "_neg"])
        if neg.shape != (n_rows, 500):
            raise ValueError("Expected 500 official negatives per test query")
        global_ids = np.empty(neg.shape, dtype=np.uint32)
        for start in range(0, n_rows, 1024):
            rows = slice(start, start + 1024)
            block = neg[rows]
            _integer(side + "_neg", block, (len(types[rows]), 500), 0, sizes[types[rows], None])
            global_ids[rows] = block + offsets[types[rows], None]
        result[side + "_neg"] = global_ids
    return result


def checked_scorers(lock, inputs, data, device):
    exports = {(model, seed): _no_links(inputs / f"job_{i}" / "scoring_checkpoint.pt")
               for i, (seed, model) in enumerate((s, m) for s in TRAINING_SEEDS for m in MODELS)}
    hashes = {f"{name}/{seed}": _sha256(path) for (name, seed), path in exports.items()}
    if hashes != lock["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint grid has changed")
    info = check_grid(exports, data)
    if any(row["config"]["steps"] != POLICY["train_steps"] for row in info.values()):
        raise ValueError("Training horizon differs from the lock")
    return {f"{name}/{seed}": restore_scoring_checkpoint(path, data, device=device)[0]
            for (name, seed), path in exports.items()}


def checked_ranks(scorer, query, targets, negatives):
    positive = np.asarray(scorer.score_candidates(query, targets[:, None]))
    if positive.shape != (len(targets), 1):
        raise ValueError("Invalid positive score shape")
    chunks = []
    for start in range(0, negatives.shape[1], 128):
        ids = negatives[:, start:start + 128]
        scores = np.asarray(scorer.score_candidates(query, ids))
        if scores.shape != ids.shape:
            raise ValueError("Invalid candidate score shape")
        chunks.append(scores)
    return midrank_metrics(positive[:, 0], np.concatenate(chunks, axis=1))["rank"]


def audit_official_split(split, data, stats, filter_keys):
    """Check source integrity before scoring any held-out query."""
    sizes = (data["n_entities"], data["n_relations"])
    def positives(part):
        return triple_keys(part["head"], part["relation"], part["tail"], *sizes)

    train = stats["train_keys"]
    valid = np.unique(positives(data["valid"]))
    test = np.unique(positives(split))
    if not np.array_equal(test, filter_keys):
        raise ValueError("Held-out positives differ from the frozen positive filter")
    for left, right in ((train, valid), (train, test), (valid, test)):
        if np.intersect1d(left, right, assume_unique=True).size:
            raise ValueError("Found a positive shared between splits")
    known = np.union1d(train, np.union1d(valid, test))
    audit = {"duplicates": {label: len(part["head"]) - len(unique)
                            for label, part, unique in (("train", data["train"], train),
                                ("valid", data["valid"], valid), ("test", split, test))}}
    for role in ("head", "tail"):
        repeats = 0
        for start in range(0, len(split["head"]), 1024):
            rows = slice(start, start + 1024)
            neg = split[role + "_neg"][rows]
            h = neg if role == "head" else split["head"][rows, None]
            t = neg if role == "tail" else split["tail"][rows, None]
            keys = triple_keys(h, split["relation"][rows, None], t, *sizes)
            if contains_keys(known, keys).any():
                raise ValueError(f"Official {role} candidates include a known positive")
            repeats += int(np.sum(np.diff(np.sort(neg, axis=1), axis=1) == 0))
        audit[role + "_repeated_official_negatives"] = repeats
    return audit


def score_test(run, split, data, stats, keys, scorers, *, stage="locked_final_test"):
    """Stream identical typed candidates to every scorer. Persist exact doubled mid-ranks."""
    sampler = RankPoolSampler(data, stats, keys)
    h, t, r = (split[k] for k in ("head", "tail", "relation"))
    n = len(r)
    applicable, inverse = reverse_available(stats, r, h, t)
    cluster = triple_keys(np.where(applicable, np.minimum(h, t), h), r,
                          np.where(applicable, np.maximum(h, t), t),
                          data["n_entities"], data["n_relations"])
    names = list(scorers)
    protocols = ["official", *(f"matched_{s}" for s in CANDIDATE_SEEDS)]
    ranks = np.lib.format.open_memmap(run / "test_rank_times_two.npy", mode="w+", dtype="<u2",
                                      shape=(len(protocols), len(names), 2, n))
    candidates = np.lib.format.open_memmap(run / "test_matched_candidates.npy", mode="w+",
                                           dtype="<u4", shape=(3, 2, n, 500))
    # A doubled mid-rank of zero identifies a query excluded from that protocol.
    mask = np.zeros((2, n), dtype=bool)
    cohort_parts = []
    with (run / "balance.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row_id", "direction", "candidate_seed", *BALANCE_FIELDS])
        writer.writeheader()
        for d, (side, fixed, target) in enumerate((("head", t, h), ("tail", h, t))):
            pool_info = []
            for start in range(0, n, 64):
                batch = np.arange(start, min(start + 64, n))
                for i in batch:
                    info, draws = sampler.sample_one(int(i), d, int(r[i]), int(fixed[i]), int(target[i]))
                    pool_info.append(info)
                    mask[d, i] = bool(draws)
                    for j, seed in enumerate(CANDIDATE_SEEDS):
                        if draws:
                            ids, balance = draws[seed]
                            candidates[j, d, i] = ids
                            writer.writerow(dict(row_id=i, direction=side, candidate_seed=seed, **balance))
                for j in range(len(protocols)):
                    ids = batch if j == 0 else batch[mask[d, batch]]
                    if len(ids) == 0:
                        continue
                    query = {"split": "test", "row_id": ids, "direction": d, "relation": r[ids],
                             "fixed": fixed[ids], "target_type": split[side + "_type"][ids]}
                    negatives = split[side + "_neg"][ids] if j == 0 else candidates[j - 1, d, ids]
                    for k, scorer in enumerate(scorers.values()):
                        ranks[j, k, d, ids] = 2 * checked_ranks(scorer, query, target[ids], negatives)
            cohort_parts.append(pd.DataFrame(pool_info).assign(
                split="test", row_id=np.arange(n), direction=side, relation=r, target_id=target,
                fixed_id=fixed, cluster_id=cluster,
                frequency_bin=classify_frequency(stats, r, d, target), target_count=stats["counts"][r, d, target],
                reverse_stratum=np.where(~applicable, "not_applicable", np.where(h == t, "self_loop",
                                         np.where(inverse, "available", "absent")))))
    ranks.flush()
    candidates.flush()
    cohort = pd.concat(cohort_parts, ignore_index=True)
    cohort.to_csv(run / "test_queries.csv", index=False)
    coverage = []
    for key in ("relation", "direction", "frequency_bin", "reverse_stratum"):
        counts = cohort.groupby([key, "status"]).size().unstack(fill_value=0)
        counts = counts.reindex(columns=["full_pool", "reduced_pool", "insufficient_eligible"], fill_value=0)
        counts["total"] = counts.sum(axis=1)
        counts["excluded_percent"] = 100 * (1 - counts["full_pool"] / counts["total"])
        coverage.append(counts.reset_index(names="value").assign(stratum=key))
    pd.concat(coverage).to_csv(run / "test_coverage.csv", index=False)
    measures = []
    cohort_mask = mask.ravel()
    for j, protocol in enumerate(protocols):
        cohorts = [("full", np.ones(2*n, bool)), ("matched", cohort_mask)] if j == 0 else [("matched", cohort_mask)]
        for label, eligible in cohorts:
            if not eligible.any():
                continue
            for k, name in enumerate(names):
                two_rank = ranks[j, k].ravel()[eligible]
                if np.any((two_rank < 2) | (two_rank > 1002)):
                    raise ValueError("Missing or invalid paired rank")
                rr = 2.0 / two_rank
                cells = cohort.loc[eligible, ["relation", "direction"]].assign(rr=rr)
                measures.append(dict(split="test", model=name, cohort=label, protocol=protocol,
                                     queries=len(rr), mrr=float(rr.mean()),
                                     macro_relation_role_mrr=float(cells.groupby(["relation", "direction"]).rr.mean().mean()),
                                     **{f"hits{k}": float((two_rank <= 2*k).mean()) for k in (1, 3, 10)}))
    pd.DataFrame(measures).to_csv(run / "test_metrics.csv", index=False)
    outcome = {}
    if mask.any():
        deltas = np.zeros((len(TRAINING_SEEDS), len(CANDIDATE_SEEDS), int(mask.sum())))
        for i, seed in enumerate(TRAINING_SEEDS):
            for j in range(len(CANDIDATE_SEEDS)):
                def rr(model):
                    return 2.0 / ranks[j + 1, names.index(f"{model}/{seed}")][mask]
                deltas[i, j] = rr("complex") - rr("head_blind")
        diffs = deltas.mean(axis=(0, 1))
        groups = np.tile(cluster, 2)[cohort_mask]
        outcome = {"matched": bootstrap_mean(diffs, groups, n_boot=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED),
                   "training_seed_delta_rr": dict(zip(map(str, TRAINING_SEEDS), deltas.mean(axis=(1, 2)).tolist())),
                   "candidate_seed_delta_rr": dict(zip(map(str, CANDIDATE_SEEDS), deltas.mean(axis=(0, 2)).tolist()))}
        official = np.mean([2.0 / ranks[0, names.index(f"complex/{s}")][mask] -
                            2.0 / ranks[0, names.index(f"head_blind/{s}")][mask]
                            for s in TRAINING_SEEDS], axis=0)
        outcome["official_common_cohort"] = bootstrap_mean(official, groups, n_boot=BOOTSTRAP_REPLICATES,
                                                          seed=BOOTSTRAP_SEED)
    for filename in ("test_rank_times_two.npy", "test_matched_candidates.npy", "test_queries.csv"):
        outcome[filename + "_sha256"] = _sha256(run / filename)
    outcome.update(stage=stage, split="test", scorer_axis=names, protocol_axis=protocols,
                   direction_axis=["head", "tail"], rank_array_axes=["protocol", "scorer", "direction", "row_id"],
                   candidate_array_axes=["candidate_seed", "direction", "row_id", "negative_index"],
                   candidate_seeds=list(CANDIDATE_SEEDS), full_queries=2*n, matched_queries=int(mask.sum()))
    save_json(run / "summary.json", outcome)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "inputs", "official-archive", "workspace"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    lock = read_lock(args.lock, args.lock_sha256)
    inputs, workspace, archive = map(_no_links, (args.inputs, args.workspace, args.official_archive))
    if (workspace / "locked_test").exists():
        raise FileExistsError("This workspace already contains a locked test attempt")
    environment = environment_report()
    device = torch.device(args.device)
    runtime = {"python": environment["python"], "packages": environment["packages"],
               "cuda_runtime": environment["torch_cuda"],
               "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    if _sha(runtime) != lock["environment_sha256"]:
        raise ValueError("Runtime differs from the frozen environment")
    data = load_data(workspace, inputs / "biokg")
    identity = _scoring_identity(data)
    stats = prepare_statistics(data)
    if (identity["split_arrays_sha256"] != lock["dataset_manifest_sha256"]
            or identity["mapping_sha256"] != lock["entity_mapping_sha256"]
            or hashlib.sha256(np.asarray(stats["thresholds"], dtype="<f8").tobytes()).hexdigest() != lock["frequency_bins_sha256"]
            or selection_provenance(data)["validation_rows_sha256"] != lock["validation_selection_ids_sha256"]):
        raise ValueError("Train/validation fingerprint or frozen train frequency bins differ")
    gates = metric_gates()
    keys, provenance = read_filter(data, inputs / "keys.npy")
    models = checked_scorers(lock, inputs, data, args.device)
    models.update({f"random/{seed}": RandomScorer(seed) for seed in TRAINING_SEEDS})
    models.update(count_prior=CountPrior(stats), global_degree=GlobalDegreePrior(stats),
                  reverse=ReverseLookup(stats), reverse_only=ReverseLookup(stats, reverse_only=True))
    with archive.open("rb") as stream:
        if _hash_stream(stream) != ARCHIVE_SHA256:
            raise ValueError("Expected the audited original OGB ZIP")
        stream.seek(0)
        with zipfile.ZipFile(stream) as source:
            member = _test_zip_member(source, "biokg/split/random/test.pt")
            run = workspace / "locked_test"
            run.mkdir(exist_ok=False)
            save_json(run / "attempt.json", {"lock_sha256": args.lock_sha256, "runtime": runtime,
                                             "metric_gates": gates, "positive_filter": provenance})
            # Retain the original member for provenance; torch requires seekable trusted input.
            path = run / "test.pt"
            with source.open(member) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    raw = torch.load(path, weights_only=False, map_location="cpu")
    split = normalize_test(raw, data, stats, TEST_ROWS)
    del raw
    save_json(run / "data_gates.json", audit_official_split(split, data, stats, keys))
    score_test(run, split, data, stats, keys, models)
    print(f"Completed locked test evaluation: {run}", flush=True)


if __name__ == "__main__":
    main()

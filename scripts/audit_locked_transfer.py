"""Verify and summarize the saved held-out ranks without opening the OGB split."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from audit_full_validation import paired_interval, read_table, require

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("complex", "head_blind", "transe")
TRAIN_SEEDS = (101, 202, 303)
CANDIDATE_SEEDS = (311, 312, 313)
PROTOCOLS = ("official", *(f"matched_{seed}" for seed in CANDIDATE_SEEDS))
SCORERS = (*(f"{model}/{seed}" for seed in TRAIN_SEEDS for model in MODELS),
           *(f"random/{seed}" for seed in TRAIN_SEEDS),
           "count_prior", "global_degree", "reverse", "reverse_only")
DIRECTIONS = ("head", "tail")
COVERAGE_COLUMNS = ["full_pool", "reduced_pool", "insufficient_eligible"]
METRICS = ["mrr", "macro_relation_role_mrr", "hits1", "hits3", "hits10"]
STRATA = ("relation", "direction", "frequency_bin", "reverse_stratum")


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_freeze(bundle, freeze):
    raw = bundle.read("protocol.lock.json")
    require(raw == freeze.read_bytes(), "The attached lock differs from the independent approved lock")
    lock = json.loads(raw)
    pending = json.loads((ROOT / "configs/protocol.pending.json").read_bytes())
    release_fields = {"approved_by_team", "approval_identity", "status", "prepared_at_utc", "frozen_at_utc"}
    require({k: v for k, v in lock.items() if k not in release_fields} ==
            {k: v for k, v in pending.items() if k not in release_fields},
            "The approved lock changes the pending recipe or frozen checkpoint fingerprints")
    require(lock["approved_by_team"] is True and lock["status"] == "approved"
            and bool(lock["approval_identity"]) and bool(lock["frozen_at_utc"]), "Missing approval")
    for name, expected in (lock["source_files_sha256"] |
                           {"configs/validation_decision.json": lock["config_sha256"]}).items():
        content = (ROOT / name).read_text(encoding="utf-8").encode()
        require(hashlib.sha256(content).hexdigest() == expected, f"Frozen source: {name}")
    attempt = json.loads(bundle.read("attempt.json"))
    lock_sha = hashlib.sha256(raw).hexdigest()
    require(attempt["lock_sha256"] == lock_sha, "Attempt does not identify the approved lock")
    canonical = json.dumps(attempt["runtime"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    require(hashlib.sha256(canonical.encode()).hexdigest() == lock["environment_sha256"], "Runtime identity")
    require(attempt["metric_gates"]["status"] == "passed", "Official evaluator parity gates")
    require(attempt["positive_filter"]["keys_sha256"] ==
            "49dd1b6abd48b438c9949f64a62b42593ceb17a4f719688c3b401d1449b611a8",
            "Frozen positive filter")
    data_gates = json.loads(bundle.read("data_gates.json"))
    require(data_gates == {"duplicates": {"train": 1, "valid": 0, "test": 0},
                           "head_repeated_official_negatives": 0, "tail_repeated_official_negatives": 0},
            "Saved data gates differ from the audited split inventory")
    return lock, lock_sha, attempt, data_gates


def load_outputs(bundle, candidate_file, summary):
    expected_axes = {
        "stage": "locked_final_test", "split": "test",
        "scorer_axis": list(SCORERS), "protocol_axis": list(PROTOCOLS),
        "direction_axis": list(DIRECTIONS), "candidate_seeds": list(CANDIDATE_SEEDS),
        "rank_array_axes": ["protocol", "scorer", "direction", "row_id"],
        "candidate_array_axes": ["candidate_seed", "direction", "row_id", "negative_index"],
    }
    require(all(summary[k] == v for k, v in expected_axes.items()), "Saved axes and stage")
    saved = {}
    for name in ("test_rank_times_two.npy", "test_queries.csv"):
        raw = bundle.read(name)
        require(hashlib.sha256(raw).hexdigest() == summary[name + "_sha256"], f"Output digest: {name}")
        saved[name] = io.BytesIO(raw)
    require(file_digest(candidate_file) == summary["test_matched_candidates.npy_sha256"], "Candidate digest")
    return (np.load(saved["test_rank_times_two.npy"], allow_pickle=False),
            pd.read_csv(saved["test_queries.csv"]), np.load(candidate_file, mmap_mode="r", allow_pickle=False))


def verify_queries(queries, ranks, candidates):
    mapping = json.loads((ROOT / "evidence/baseline_run/entity_mapping.json").read_bytes())
    n_rows = 162870
    require(ranks.shape == (4, len(SCORERS), 2, n_rows) and ranks.dtype == np.dtype("<u2"), "Rank dimensions")
    require(candidates.shape == (3, 2, n_rows, 500) and candidates.dtype == np.dtype("<u4"),
            "Candidate dimensions")
    require(len(queries) == 2 * n_rows and (queries["split"] == "test").all()
            and np.array_equal(queries["row_id"], np.tile(np.arange(n_rows), 2))
            and np.array_equal(queries["direction"], np.repeat(DIRECTIONS, n_rows)), "Query identity and order")
    require(queries["status"].isin(COVERAGE_COLUMNS).all(), "Known cohort status")
    mask = (queries["status"] == "full_pool").to_numpy()
    require(np.array_equal(mask, (queries["pool_count"] == 1000).to_numpy())
            and (queries["pool_count"] <= queries["eligible_count"]).all(), "Full 1,000-candidate pool")
    h, t = queries["target_id"].to_numpy().reshape(2, n_rows)
    t_fixed, h_fixed = queries["fixed_id"].to_numpy().reshape(2, n_rows)
    r_head, r_tail = queries["relation"].to_numpy().reshape(2, n_rows)
    n_entities, n_relations = mapping["n_entities"], mapping["n_relations"]
    require(np.array_equal(h, h_fixed) and np.array_equal(t, t_fixed) and np.array_equal(r_head, r_tail),
            "Opposite directions must refer to the same triple")
    offsets = np.array([*mapping["type_offsets"], n_entities])
    require(((0 <= h) & (h < n_entities) & (0 <= t) & (t < n_entities)).all()
            and ((0 <= r_head) & (r_head < n_relations)).all(), "Query typed ID ranges")
    head_type = np.searchsorted(offsets, h, side="right") - 1
    tail_type = np.searchsorted(offsets, t, side="right") - 1
    same_type = head_type == tail_type
    a = np.where(same_type, np.minimum(h, t), h)
    b = np.where(same_type, np.maximum(h, t), t)
    cluster = (a * n_relations + r_head) * n_entities + b
    require(np.array_equal(queries["cluster_id"], np.tile(cluster, 2)), "Relation/entity pair cluster keys")
    require(np.unique((h * n_relations + r_head) * n_entities + t).size == n_rows, "Duplicate test triples")
    for j, protocol in enumerate(PROTOCOLS):
        flat = ranks[j].reshape(len(SCORERS), -1)
        include = mask if protocol != "official" else np.ones_like(mask)
        require(((flat[:, include] >= 2) & (flat[:, include] <= 1002)).all()
                and (flat[:, ~include] == 0).all(), f"Doubled mid-rank range and shared mask: {protocol}")
    for d, (target, types) in enumerate(((h, head_type), (t, tail_type))):
        eligible = np.flatnonzero(mask.reshape(2, n_rows)[d])
        for start in range(0, len(eligible), 1024):
            ids = eligible[start:start + 1024]
            block = candidates[:, d, ids]
            kind = types[ids]
            require((block >= offsets[kind, None]).all() and (block < offsets[kind + 1, None]).all()
                    and (block != target[ids, None]).all(), "Matched candidates must be typed and differ from target")
            require((np.diff(np.sort(block, axis=-1), axis=-1) != 0).all(), "Duplicate within a matched candidate list")
    require(all(not np.array_equal(candidates[i], candidates[j]) for i, j in ((0, 1), (0, 2), (1, 2))),
            "The three candidate draws must not be exact copies")
    return mask


def verify_metrics(bundle, queries, ranks, mask):
    rows = []
    for j, protocol in enumerate(PROTOCOLS):
        cohorts = [("matched", mask)]
        if protocol == "official":
            cohorts.insert(0, ("full", np.ones_like(mask)))
        for cohort, include in cohorts:
            groups = queries.loc[include, ["relation", "direction"]]
            for model, scores in zip(SCORERS, ranks[j].reshape(len(SCORERS), -1), strict=True):
                two_rank = scores[include]
                rr = 2.0 / two_rank
                macro = groups.assign(rr=rr).groupby(["relation", "direction"])["rr"].mean().mean()
                rows.append(dict(split="test", model=model, cohort=cohort, protocol=protocol,
                                 queries=len(rr), mrr=rr.mean(), macro_relation_role_mrr=macro,
                                 **{f"hits{k}": (two_rank <= 2*k).mean() for k in (1, 3, 10)}))
    metrics = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(metrics, read_table(bundle, "test_metrics.csv"), atol=1e-12, rtol=0)
    coverage = []
    for key in STRATA:
        counts = pd.crosstab(queries[key], queries["status"]).reindex(columns=COVERAGE_COLUMNS, fill_value=0)
        counts = counts.rename_axis("value").rename_axis(None, axis=1).reset_index()
        counts["value"] = counts["value"].astype(str)
        counts["total"] = counts[COVERAGE_COLUMNS].sum(axis=1)
        counts["excluded_percent"] = 100 * (1 - counts["full_pool"] / counts["total"])
        coverage.append(counts.assign(stratum=key))
    coverage = pd.concat(coverage, ignore_index=True)
    pd.testing.assert_frame_equal(coverage, read_table(bundle, "test_coverage.csv", dtype={"value": str}),
                                  atol=1e-12, rtol=0, check_dtype=False)
    return metrics, coverage


def verify_paired(lock, summary, queries, ranks, mask):
    policy = lock["policy"]
    require(policy["training_seeds"] == list(TRAIN_SEEDS) and policy["candidate_seeds"] == list(CANDIDATE_SEEDS)
            and policy["bootstrap_seed"] == 20261110 and policy["bootstrap_replicates"] == 1000
            and summary["full_queries"] == len(mask) and summary["matched_queries"] == mask.sum(),
            "Frozen seed grid, bootstrap recipe or query counts")
    rr = 2.0 / ranks.reshape(4, len(SCORERS), -1)[:, :, mask]
    paired = (rr[:, [0, 3, 6]] - rr[:, [1, 4, 7]]).transpose(1, 0, 2)
    matched = paired[:, 1:]
    seed_rows = [{"training_seed": seed, "candidate_seed": candidate,
                  "delta_mrr": float(matched[i, j].mean())}
                 for i, seed in enumerate(TRAIN_SEEDS) for j, candidate in enumerate(CANDIDATE_SEEDS)]
    for key, seeds, values in (
        ("training_seed_delta_rr", TRAIN_SEEDS, matched.mean(axis=(1, 2))),
        ("candidate_seed_delta_rr", CANDIDATE_SEEDS, matched.mean(axis=(0, 2))),
    ):
        np.testing.assert_allclose(values, [summary[key][str(s)] for s in seeds], rtol=0, atol=1e-12)
    clusters = queries.loc[mask, "cluster_id"].reset_index(drop=True)
    outcomes = {}
    for name, delta in (("matched", matched.mean(axis=(0, 1))),
                        ("official_common_cohort", paired[:, 0].mean(axis=0))):
        lo, hi = paired_interval(pd.Series(delta), clusters, policy["bootstrap_seed"], policy["bootstrap_replicates"])
        measured = dict(mean=float(delta.mean()), ci_low=float(lo), ci_high=float(hi),
                        n_queries=len(delta), n_clusters=clusters.nunique(), n_boot=policy["bootstrap_replicates"])
        np.testing.assert_allclose(list(measured.values()), list(summary[name][k] for k in measured),
                                   rtol=0, atol=1e-12)
        outcomes[name] = measured
    return outcomes, pd.DataFrame(seed_rows), paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--lock", type=Path, default=ROOT / "configs/protocol.lock.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory for compact audited tables")
    args = parser.parse_args()
    with ZipFile(args.transfer) as bundle:
        lock, lock_sha, attempt, data_gates = verify_freeze(bundle, args.lock)
        summary = json.loads(bundle.read("summary.json"))
        ranks, queries, candidates = load_outputs(bundle, args.candidates, summary)
        mask = verify_queries(queries, ranks, candidates)
        metrics, coverage = verify_metrics(bundle, queries, ranks, mask)
        outcomes, seeds, paired = verify_paired(lock, summary, queries, ranks, mask)
    learned = metrics[metrics["model"].str.split("/").str[0].isin(MODELS)].copy()
    learned["model"] = learned["model"].str.split("/").str[0]
    learned["protocol"] = learned["protocol"].str.replace(r"matched_\d+$", "frequency_matched", regex=True)
    model_means = learned.groupby(["model", "protocol", "cohort"], as_index=False)[METRICS].mean()
    strata = []
    for key in STRATA:
        values = queries.loc[mask, key].to_numpy()
        for value in np.unique(values):
            in_cell = values == value
            strata.append(dict(stratum=key, value=value, queries=int(in_cell.sum()),
                               matched_delta_mrr=paired[:, 1:, in_cell].mean(),
                               official_delta_mrr=paired[:, 0, in_cell].mean()))
    audited = dict(stage=summary["stage"], split="test", lock_sha256=lock_sha,
                   code_commit=lock["code_commit"], frozen_at_utc=lock["frozen_at_utc"],
                   runtime=attempt["runtime"], metric_gates=attempt["metric_gates"], data_gates=data_gates,
                   checkpoint_sha256=lock["checkpoint_sha256"], selected_step_by_model_seed=lock["selected_step_by_model_seed"],
                   transfer_sha256=file_digest(args.transfer),
                   **{k: v for k, v in summary.items() if k.endswith("_sha256")},
                   full_queries=len(mask), matched_queries=int(mask.sum()),
                   training_seed_delta_rr=summary["training_seed_delta_rr"],
                   candidate_seed_delta_rr=summary["candidate_seed_delta_rr"], **outcomes)
    args.output.mkdir(parents=True, exist_ok=False)
    delta = paired[:, 1:].mean(axis=(0, 1))
    cluster_ids = queries.loc[mask, "cluster_id"].to_numpy()
    _, cluster_codes = np.unique(cluster_ids, return_inverse=True)
    np.savez_compressed(args.output / "matched_cluster_totals.npz",
                        query_count=np.bincount(cluster_codes),
                        paired_rr_sum=np.bincount(cluster_codes, weights=delta))
    (args.output / "verified_summary.json").write_text(json.dumps(audited, indent=2) + "\n", encoding="utf-8")
    for name, frame in (("metrics_by_draw", metrics), ("model_means", model_means),
                        ("coverage", coverage), ("delta_by_draw", seeds),
                        ("delta_by_stratum", pd.DataFrame(strata))):
        frame.to_csv(args.output / f"{name}.csv", index=False)
    print(json.dumps(outcomes, indent=2))


if __name__ == "__main__":
    main()

"""Recompute the completed nine-run BioKG validation comparison from a score transfer ZIP."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("complex", "head_blind", "transe")
SEEDS = (101, 202, 303)
DRAWS = (311, 312, 313)
MATCHED = "matched_rank_pool1000_k500_v1"
METRICS = ("mrr", "hits1", "hits3", "hits10")
KEYS = ["row_id", "direction"]
IDENTITY = KEYS + ["relation", "head_global", "tail_global", "target_global", "cluster_id"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(archive, name, **options):
    with archive.open(name) as source:
        return pd.read_csv(source, **options)


def paired_interval(deltas, clusters, boot_seed, repetitions):
    """Use the same sorted clusters and multinomial draws as the registered analysis."""
    by_cluster = deltas.groupby(clusters, sort=True)
    totals = by_cluster.sum().to_numpy()
    counts = by_cluster.size().to_numpy()
    probabilities = np.full(len(counts), 1 / len(counts))
    rng = np.random.default_rng(boot_seed)
    estimates = []
    for _ in range(repetitions):
        weights = rng.multinomial(len(counts), probabilities)
        estimates.append((weights @ totals) / (weights @ counts))
    return np.quantile(estimates, [0.025, 0.975], axis=0)


def check_official_candidates(archive, cache):
    """Hash the complete official query/candidate stream from the verified typed validation cache."""
    metadata = json.loads(archive.read("dataset_manifest.json"))["splits"]["valid"]
    columns = {}
    for name in ("head", "relation", "tail", "head_neg", "tail_neg"):
        path = cache / "valid" / f"{name}.npy"
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        require(digest == metadata["arrays"][name]["sha256"], f"Official typed array: {name}")
        columns[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    fingerprint = hashlib.sha256()
    rows = np.load(io.BytesIO(archive.read("validation_rows.npy")), allow_pickle=False)
    for direction, (target, fixed) in enumerate((("head", "tail"), ("tail", "head"))):
        for start in range(0, len(rows), 2048):
            part = rows[start:start + 2048]
            buffer = np.empty((len(part), 505), dtype="<i8")
            buffer[:, 0] = part
            buffer[:, 1] = direction
            buffer[:, 2] = columns["relation"][part]
            buffer[:, 3] = columns[fixed][part]
            buffer[:, 4] = columns[target][part]
            buffer[:, 5:] = columns[target + "_neg"][part]
            fingerprint.update(buffer)
    value = fingerprint.hexdigest()
    require(value == json.loads(archive.read("summary.json"))["fingerprints"]["official"][1],
            "Official full validation candidate fingerprint")
    return {"query_count": 2 * len(rows), "negatives_per_query": 500, "candidate_sha256": value,
            "source": "Local official validation arrays verified against five archive manifest SHA-256 values."}


def audit(archive):
    def record(name):
        return json.loads(archive.read(name))

    summary = record("summary.json")
    provenance = record("provenance.json")
    rows_file = archive.read("validation_rows.npy")
    mask_file = archive.read("matched_query_mask.npy")
    for content, label in ((rows_file, "validation_rows_sha256"), (mask_file, "matched_query_mask_sha256")):
        require(hashlib.sha256(content).hexdigest() == provenance[label], label)
    rows = np.load(io.BytesIO(rows_file), allow_pickle=False)
    mask = np.load(io.BytesIO(mask_file), allow_pickle=False)
    np.testing.assert_array_equal(rows, np.arange(162886))
    require(mask.shape == (2, len(rows)) and mask.all(), "Expected complete reported full-pool coverage")
    cohort = read_table(archive, "query_cohort.csv")
    expected = pd.DataFrame({"row_id": np.tile(rows, 2), "direction": np.repeat(["head", "tail"], len(rows))})
    require(cohort[KEYS].equals(expected) and cohort.status.eq("full_pool").all(), "Validation cohort")
    require(cohort.pool_count.eq(1000).all() and cohort.eligible_count.ge(1000).all(), "Pool eligibility")
    coverage = read_table(archive, "coverage.csv", dtype={"value": str})
    for column in coverage.stratum.unique():
        saved = coverage[coverage.stratum.eq(column)].set_index("value").sort_index()
        totals = cohort[column].astype(str).value_counts().sort_index()
        require(saved.index.equals(totals.index), f"Coverage strata: {column}")
        for field in ("total", "full_pool"):
            np.testing.assert_array_equal(saved[field], totals)
        require(saved.excluded.eq(0).all(), "Coverage exclusions")

    pinned = json.loads((ROOT / "results/compute_budget/batch_streams.json").read_bytes())
    batches = record("verified_batch_hashes.json")
    model_records, seed_records = [], []
    deltas = {"official": np.zeros(len(cohort)), "matched": np.zeros(len(cohort))}
    identities = None
    for train_seed in SEEDS:
        for name in MODELS:
            key = f"{name}/{train_seed}"
            require([b["sha256"] for b in batches[key]] == pinned["training_seed_batch_hashes"][str(train_seed)],
                    f"First training batches: {key}")
            ckpt = provenance["checkpoints"][key]
            history = ckpt["completed_run"]["validation_history"]
            winner = max(history, key=lambda observation: observation["mrr"])
            require(ckpt["kind"] == "best" and ckpt["step"] == winner["step"]
                    and ckpt["completed_run"]["completed_steps"] == 50000, f"Checkpoint: {key}")
        for draw in (None, *DRAWS):
            label = "official" if draw is None else f"matched_{draw}"
            protocol = "official" if draw is None else MATCHED
            scores = {}
            for model in MODELS:
                base = f"seed_{train_seed}/{model}/{label}"
                info = record(base + "/summary.json")
                fingerprint = [info["validation_rows_sha256"], info["candidate_sha256"]]
                require(fingerprint == summary["fingerprints"][label], f"Scorer input digest: {base}")
                frame = read_table(archive, base + "/per_query.csv", usecols=IDENTITY + [
                    "split", "training_seed", "model", "protocol", "n_negative", "n_greater", "n_equal",
                    "rank", "rr", "hits1", "hits3", "hits10",
                ])
                require(len(frame) == len(expected) and frame[KEYS].equals(expected), f"Rows: {base}")
                if identities is None:
                    identities = frame[IDENTITY].copy()
                require(frame[IDENTITY].equals(identities), f"Query, target or cluster: {base}")
                for col, value in (("split", "valid"), ("model", model), ("training_seed", train_seed),
                                   ("protocol", protocol), ("n_negative", 500)):
                    require(frame[col].eq(value).all(), f"{col}: {base}")
                require((frame.n_greater.ge(0) & frame.n_equal.ge(0)
                         & (frame.n_equal + frame.n_greater).le(500)).all(), f"Rank counts: {base}")
                rank = 1 + frame.n_greater.to_numpy() + 0.5 * frame.n_equal.to_numpy()
                rr = 1 / rank
                np.testing.assert_array_equal(frame["rank"], rank)
                np.testing.assert_allclose(frame.rr, rr, rtol=1e-12, atol=1e-14)
                values = {"mrr": rr.mean()}
                for k in (1, 3, 10):
                    np.testing.assert_array_equal(frame[f"hits{k}"], rank <= k)
                    values[f"hits{k}"] = (rank <= k).mean()
                for field in METRICS:
                    np.testing.assert_allclose(values[field], info[field], atol=1e-10, rtol=0)
                model_records.append(dict(model=model, training_seed=train_seed, protocol=protocol,
                                          candidate_seed=draw, **values))
                scores[model] = rr
            difference = scores["complex"] - scores["head_blind"]
            group = "official" if draw is None else "matched"
            deltas[group] += difference / (len(SEEDS) * (1 if draw is None else len(DRAWS)))
            seed_records.append(dict(training_seed=train_seed, candidate_seed=draw, protocol=protocol,
                                     delta_rr=difference.mean()))
    averaged = read_table(archive, "averaged_per_query.csv")
    require(averaged[KEYS + ["cluster_id"]].equals(identities[KEYS + ["cluster_id"]]), "Paired export keys")
    deltas = pd.DataFrame(deltas)
    for label in deltas:
        np.testing.assert_allclose(deltas[label], averaged[f"{label}_delta_rr"], atol=1e-12)
    require(summary["bootstrap_seed"] == 20261110 and summary["matched"]["n_boot"] == 1000, "Bootstrap recipe")
    intervals = paired_interval(deltas, identities.cluster_id, 20261110, 1000)
    for index, label in enumerate(deltas):
        reference = summary["official_common_cohort" if label == "official" else "matched"]
        np.testing.assert_allclose([deltas[label].mean(), *intervals[:, index]],
                                   [reference[k] for k in ("mean", "ci_low", "ci_high")], atol=1e-12, rtol=0)
    seed_table = pd.DataFrame(seed_records)
    matched_seeds = seed_table.loc[seed_table.protocol.eq(MATCHED)]
    for col in ("training_seed", "candidate_seed"):
        for seed, value in matched_seeds.groupby(col).delta_rr.mean().items():
            np.testing.assert_allclose(value, summary[f"{col}_delta_rr"][str(int(seed))], atol=1e-12)
    balance_cols = ["mean_abs_rank_distance", "mean_signed_log_count_difference", "mean_abs_log_count_difference",
                    "fraction_equal_count", "fraction_lower_count", "fraction_higher_count"]
    balance = read_table(archive, "balance.csv")
    balance_records = []
    for draw in DRAWS:
        selection = balance[balance.candidate_seed.eq(draw)].reset_index(drop=True)
        require(selection[KEYS].equals(cohort[KEYS]) and selection.pool_count.eq(1000).all(), "Balance coverage")
        np.testing.assert_allclose(selection[balance_cols[-3:]].sum(axis=1), 1.0, atol=1e-12)
        joined = selection[balance_cols].join(cohort[["direction", "relation", "frequency_bin", "reverse_stratum"]])
        for col in ("overall", "direction", "relation", "frequency_bin", "reverse_stratum"):
            groups = [("all", joined)] if col == "overall" else joined.groupby(col)
            for value, group in groups:
                balance_records.append(dict(stratum=col, value=value, candidate_seed=draw, n_queries=len(group),
                                            **group[balance_cols].mean().to_dict()))
    files = {"metrics_by_draw": pd.DataFrame(model_records), "delta_by_draw": seed_table,
             "balance_by_stratum": pd.DataFrame(balance_records), "coverage": coverage}
    files["model_means"] = files["metrics_by_draw"].groupby(["model", "protocol"])[list(METRICS)].mean().reset_index()
    report = {
        "stage": "preliminary_full_validation", "split": "valid",
        "n_queries": len(expected), "n_clusters": identities.cluster_id.nunique(),
        "scorer_passes": len(model_records), "midranks_verified": len(expected) * len(model_records),
        "full_pool_coverage": float(mask.mean()), "official": summary["official_common_cohort"], "matched": summary["matched"],
        "training_seed_delta_rr": summary["training_seed_delta_rr"], "candidate_seed_delta_rr": summary["candidate_seed_delta_rr"],
        "candidate_stream_fingerprints": summary["fingerprints"], "candidate_file_digests_recorded": provenance["candidate_files"],
        "candidate_verification": "Per-pass input fingerprints agree for all nine checkpoints; raw candidate arrays are outside this transfer.",
        "bootstrap": "1000 paired multinomial cluster resamples, seed 20261110. Conditional on these weights and draws.",
        "scoring_time": record("session_timing.json"),
    }
    return files, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="new directory for compact aggregates")
    parser.add_argument("--official-cache", type=Path, help="verified cache containing valid/*.npy")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        tables, report = audit(archive)
        official = check_official_candidates(archive, args.official_cache) if args.official_cache else None
    with args.archive.open("rb") as source:
        report["source_archive_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    report["source_archive"] = args.archive.name
    args.output.mkdir(exist_ok=False, parents=True)
    with (args.output / "verified_summary.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    for name, frame in tables.items():
        frame.to_csv(args.output / f"{name}.csv", index=False)
    if official:
        with (args.output / "official_candidates_audit.json").open("x", encoding="utf-8") as handle:
            json.dump(official, handle, indent=2)
            handle.write("\n")
    print(json.dumps(report["matched"]))


if __name__ == "__main__":
    main()

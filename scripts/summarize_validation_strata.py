"""Describe frequency matching, H1 and reverse-edge support on the uploaded full validation."""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from biokg_audit.baselines import CountPrior, GlobalDegreePrior, RandomScorer, ReverseLookup
from biokg_audit.baselines import classify_frequency, prepare_statistics, reverse_available
from biokg_audit.data import TYPE_NAMES, load_data
from biokg_audit.evaluate import midrank_metrics

KEY = ["row_id", "direction"]
DISTANCES = ["mean_abs_rank_distance", "mean_signed_log_count_difference",
             "mean_abs_log_count_difference", "fraction_equal_count",
             "fraction_lower_count", "fraction_higher_count"]
SEED = 20261110


def official_frame(data, stats):
    valid = data["valid"]
    n = len(valid["head"])
    applicable, inverse = reverse_available(stats, valid["relation"], valid["head"], valid["tail"])
    reverse = np.where(~applicable, "not_applicable", np.where(valid["head"] == valid["tail"],
                       "self_loop", np.where(inverse, "available", "absent")))
    scorers = {"count_prior": CountPrior(stats), "reverse_lookup": ReverseLookup(stats),
               "degree_prior": GlobalDegreePrior(stats), "random_seed101": RandomScorer(101)}
    parts = []
    for side, role in enumerate(("head", "tail")):
        fixed = "tail" if side == 0 else "head"
        for start in range(0, n, 512):
            ids = np.arange(start, min(n, start + 512))
            rel = valid["relation"][ids]
            target = valid[role][ids]
            query = dict(row_id=ids, direction=side, fixed=valid[fixed][ids], relation=rel,
                         target_type=valid[role + "_type"][ids], split="valid")
            cand = np.column_stack((target, valid[role + "_neg"][ids]))
            part = pd.DataFrame(dict(row_id=ids, direction=role, relation=rel,
                                     target_global=target, target_count=stats["counts"][rel, side, target],
                                     reverse_stratum=reverse[ids],
                                     frequency_bin=classify_frequency(stats, rel, side, target)))
            for name, scorer in scorers.items():
                scores = scorer.score_candidates(query, cand)
                part[name] = midrank_metrics(scores[:, 0], scores[:, 1:])["rr"]
            parts.append(part)
    return pd.concat(parts, ignore_index=True).set_index(KEY)


def h1_report(q, stats):
    cols = ["relation", "direction"]
    agg = q.reset_index().groupby(cols).agg(n_queries=("cluster_id", "size"),
          n_clusters=("cluster_id", "nunique"), n_unique_targets=("target_global", "nunique"),
          official_count_prior_mrr=("count_prior", "mean"), mean_target_count=("target_count", "mean"))
    cells = pd.DataFrame(stats["frequency_cells"])
    cells["direction"] = cells.direction.map({0: "head", 1: "tail"})
    cells["target_type_name"] = cells.target_type.map(dict(enumerate(TYPE_NAMES)))
    cells = cells.join(agg, on=cols, validate="one_to_one")
    cells["eligible"] = cells.n_clusters.ge(50) & cells.gini.notna()
    eligible = cells.loc[cells.eligible]
    pairs = eligible[["gini", "official_count_prior_mrr"]].to_numpy()
    blocks = [np.flatnonzero(eligible.relation.to_numpy() == r) for r in eligible.relation.unique()]
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(1000):
        indices = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        estimates.append(spearmanr(*pairs[indices].T).statistic)
    return cells, dict(rho=float(spearmanr(*pairs.T).statistic), relation_block_ci95=
            np.nanquantile(estimates, [.025, .975]).tolist(), n_eligible_cells=len(eligible),
            n_eligible_relations=len(blocks), n_excluded_cells=int((~cells.eligible).sum()),
            n_boot=1000, bootstrap_seed=SEED, undefined_fraction=float(np.mean(~np.isfinite(estimates))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workspace", type=Path, default=ROOT / "work")
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    data = load_data(args.workspace)
    stats = prepare_statistics(data)
    q = official_frame(data, stats)
    with zipfile.ZipFile(args.archive) as z:
        if json.loads(z.read("dataset_manifest.json"))["source_files"] != data["manifest"]["source_files"]:
            raise ValueError("Dataset provenance mismatch")
        def table(name):
            with z.open(name) as stream:
                return pd.read_csv(stream)
        cohort = table("query_cohort.csv").set_index(KEY)
        if not cohort.index.equals(q.index) or not cohort.index.is_unique:
            raise ValueError("Validation query set mismatch")
        for col in ("relation", "frequency_bin", "reverse_stratum"):
            np.testing.assert_array_equal(q[col], cohort[col])
        deltas = table("averaged_per_query.csv").set_index(KEY)
        if not deltas.index.equals(q.index) or not (cohort.status == "full_pool").all():
            raise ValueError("This report expects complete matched coverage")
        q = q.join(deltas, validate="one_to_one")
        q["gap_complex_transe_official"] = 0.
        for seed in (101, 202, 303):
            for model, sign in [("complex", 1), ("transe", -1)]:
                with z.open(f"seed_{seed}/{model}/official/per_query.csv") as f:
                    scores = pd.read_csv(f, usecols=KEY + ["rr", "cluster_id", "target_global"]).set_index(KEY)
                if not scores.index.equals(q.index):
                    raise ValueError("Learned scores on different rows")
                for col in ("cluster_id", "target_global"):
                    np.testing.assert_array_equal(q[col], scores[col])
                q["gap_complex_transe_official"] += sign * scores.rr / 3
        b = table("balance.csv")
    if not (b.status == "full_pool").all() or set(b.candidate_seed) != {311, 312, 313}:
        raise ValueError("Missing candidate draws")
    counts = b[["fraction_higher_count", "fraction_equal_count", "fraction_lower_count"]].to_numpy() * 500
    np.testing.assert_allclose(counts, np.rint(counts), rtol=0, atol=1e-9)
    np.testing.assert_array_equal(np.rint(counts).sum(axis=1), np.full(len(b), 500))
    b["matched_count_prior_mrr"] = 1 / (1 + np.rint(counts[:,0]) + 0.5 * np.rint(counts[:,1]))
    for _, draw in b.groupby("candidate_seed"):
        if not draw.set_index(KEY).index.equals(q.index):
            raise ValueError("Balance diagnostics cover different queries")
    balanced = b.groupby(KEY, sort=False)[DISTANCES + ["matched_count_prior_mrr"]].mean()
    q = q.join(balanced, validate="one_to_one")
    cells, h1 = h1_report(q, stats)
    reverse = q.groupby(["relation", "reverse_stratum"]).agg(
        n_queries=("cluster_id", "size"), n_clusters=("cluster_id", "nunique"),
        reverse_lookup_mrr=("reverse_lookup", "mean"),
        complex_minus_transe_official_mrr=("gap_complex_transe_official", "mean")).reset_index()
    supported = reverse.loc[reverse.n_clusters >= 50].groupby("relation").reverse_stratum.agg(set)
    eligible = [int(r) for r, strata in supported.items() if {"available", "absent"} <= strata]
    if eligible:
        raise ValueError("H2 has supported strata; calculate its prespecified paired interaction")
    metrics = DISTANCES + ["matched_count_prior_mrr","count_prior","reverse_lookup","degree_prior",
                           "random_seed101","matched_delta_rr","official_delta_rr"]
    by_bin = q.groupby("frequency_bin")[metrics].mean()
    by_bin["n_queries"] = q.groupby("frequency_bin").size()
    by_bin["n_clusters"] = q.groupby("frequency_bin").cluster_id.nunique()
    overall = {name:float(q[name].mean()) for name in metrics}
    summary = dict(stage="preliminary_full_validation", n_queries=len(q),
        archive_sha256=None, overall=overall, h1=h1, h2={
        "eligible_relations": eligible, "interaction": None,
        "reverse_stratum_queries": q.reverse_stratum.value_counts().to_dict(),
        "reverse_stratum_clusters": q.groupby("reverse_stratum").cluster_id.nunique().to_dict()},
        scope="Descriptive H1/H2. Official scorer scores recomputed on train/valid only. "
              "Matched CountPrior from higher/equal counts in each of the three exported candidate draws.")
    with args.archive.open("rb") as f:
        summary["archive_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    cells.to_csv(args.out / "h1_relation_role.csv", index=False)
    reverse.to_csv(args.out / "h2_reverse_support.csv", index=False)
    by_bin.to_csv(args.out / "frequency_balance.csv")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

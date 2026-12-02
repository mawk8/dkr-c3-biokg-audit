"""Recompute the predeclared matched MRR difference and its paired cluster interval."""
import json
import os
from pathlib import Path

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results/locked_test"


def main():
    # One row per relation/entity-pair cluster in the frozen bootstrap order.
    with np.load(RESULTS / "matched_cluster_totals.npz", allow_pickle=False) as data:
        counts, sums = data["query_count"], data["paired_rr_sum"]
    expected = json.loads((RESULTS / "verified_summary.json").read_bytes())["matched"]
    if sums.shape != (expected["n_clusters"],) or counts.shape != sums.shape or (counts <= 0).any():
        raise ValueError("Invalid cluster totals")
    queries = int(counts.sum())
    if queries != expected["n_queries"]:
        raise ValueError("Coverage differs from the archived audit")
    mean = sums.sum() / queries
    rng = np.random.default_rng(20261110)
    probabilities = np.full(len(counts), 1 / len(counts))
    draws = np.empty(1000)
    for i in range(len(draws)):
        weights = rng.multinomial(len(counts), probabilities)
        draws[i] = np.dot(weights, sums) / np.dot(weights, counts)
    low, high = np.quantile(draws, [0.025, 0.975])
    np.testing.assert_allclose([mean, low, high], [expected[k] for k in ("mean", "ci_low", "ci_high")],
                               atol=1e-12, rtol=0)
    print(f"{queries:,} queries | ComplEx - HeadBlind: {mean:+.4f} matched MRR "
          f"(95% cluster interval [{low:+.4f}, {high:+.4f}])")


if __name__ == "__main__":
    main()

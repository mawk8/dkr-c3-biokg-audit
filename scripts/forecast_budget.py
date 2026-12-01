"""Forecast total open GPU session time for the validation matrix from recorded benchmarks."""

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (10_000, 25_000, 50_000)
SEEDS = (101, 202, 303)
RESERVE = 1.2
TRAIN_DISK_BYTES = 12_000_000_000
SCORE_DISK_BYTES = 22_000_000_000


def load_result(path):
    return json.loads((ROOT / "results" / path).read_text(encoding="utf-8"))


def forecast(quota_hours):
    probe = load_result("compute_budget/transe_t4_550.json")
    selection = load_result("h3_pilot_5000/official_selection.json")["models"]
    matching = load_result("h3_pilot/candidate_preparation_timing.json")
    match_timing = matching["timing_seconds"]
    query_count = 2 * probe["full_validation_rows_in_dataset_manifest"]
    matching_fixed = match_timing["sampler_positive_index_construction"]
    matching_per_query = (match_timing["prepare_cohort_wall"] - matching_fixed) / matching["n_query_directions"]
    step_seconds = {model: record["step_p90_s"] for model, record in selection.items()}
    step_seconds["transe"] = probe["step_p90_seconds_after_warmup"]
    scoring_per_query = probe["scoring_seconds_with_per_query_csv"] / probe["scoring_queries"]
    run_count = len(step_seconds) * len(SEEDS)
    score_passes = 1 + len(matching["candidate_seeds"])
    train_fixed = {
        "startup_and_data_preparation": 265,
        "open_session_start_and_finish_allowance": 120,
        "scheduled_selection": 5 * probe["selection_queries"] * scoring_per_query * 2,
        "full_checkpoint_writes": 6 * 1.5,
        "portable_best_write": 2,
        "compact_export": 0.17 * 45,
    }
    score_session = {
        "startup_and_data_preparation": 265,
        "open_session_start_and_finish_allowance": 120,
        "shared_matched_candidate_preparation": 2 * (matching_fixed + query_count * matching_per_query),
        "full_validation_with_per_query_output": run_count * score_passes * query_count * scoring_per_query * 2,
        "portable_checkpoint_load_and_paired_analysis": 180,
        "score_export": 5 * 45,
    }
    scenarios = []
    for steps in HORIZONS:
        per_model = {
            model: {
                **train_fixed,
                "timed_update_window": steps * p90,
                "host_sampling_and_step_bookkeeping": steps * 0.003,
            }
            for model, p90 in step_seconds.items()
        }
        train_seconds = len(SEEDS) * sum(sum(parts.values()) for parts in per_model.values())
        score_seconds = sum(score_session.values())
        total_hours = (train_seconds + score_seconds) / 3600
        scenarios.append({
            "steps": steps,
            "step_only_gpu_hours": len(SEEDS) * steps * sum(step_seconds.values()) / 3600,
            "selection_steps": list(range(steps // 5, steps + 1, steps // 5)),
            "per_train_session_seconds_by_component": per_model,
            "all_train_session_seconds": train_seconds,
            "shared_score_session_seconds": score_seconds,
            "total_open_gpu_hours": total_hours,
            "min_quota_hours": RESERVE * total_hours,
            "min_quota_hours_rounded_up": math.ceil(100 * RESERVE * total_hours) / 100,
        })
    eligible = [row["steps"] for row in scenarios
                if quota_hours is not None and row["min_quota_hours"] <= quota_hours]
    return {
        "scope": "Full validation only, 9 separate training sessions and 1 shared scoring session on T4",
        "quota_hours": quota_hours,
        "reserve_multiplier": RESERVE,
        "selected_steps": max(eligible, default=None),
        "training_seeds": list(SEEDS),
        "training_dimension_real": probe["dimension_real"],
        "training_batch_size": probe["batch_size"],
        "negatives_per_update_positive": probe["negatives"],
        "training_learning_rate": probe["learning_rate"],
        "step_p90_seconds_by_model": step_seconds,
        "shared_score_session_seconds_by_component": score_session,
        "full_validation_queries": query_count,
        "candidate_seeds": matching["candidate_seeds"],
        "min_disk_free_bytes": {"training_session": TRAIN_DISK_BYTES, "scoring_session": SCORE_DISK_BYTES},
        "scenarios": scenarios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quota-hours", type=float, help="actual free GPU quota remaining after the probe")
    args = parser.parse_args()
    if args.quota_hours is not None and (not math.isfinite(args.quota_hours) or args.quota_hours < 0):
        parser.error("--quota-hours must be finite and nonnegative")
    print(json.dumps(forecast(args.quota_hours), indent=2))


if __name__ == "__main__":
    main()

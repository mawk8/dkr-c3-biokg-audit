"""Build a standalone, initially disabled Kaggle notebook for the C3 validation series."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from forecast_budget import forecast


ROOT = Path(__file__).resolve().parents[1]
MODULES = ("__init__", "baselines", "data", "evaluate", "matched", "stats", "training", "workflow")
SCRIPTS = ("run_h3", "run_validation_series", "score_validation_series")

SETTINGS = """from pathlib import Path
from time import perf_counter

SESSION_STARTED = perf_counter()
MODE = None  # None disables the notebook; use 'train' or 'score' to execute.
GPU_QUOTA_HOURS_BEFORE_SERIES = __RECORDED_QUOTA__  # Pre-training decision, shared by all ten jobs.
TRAIN_JOB_INDEX = 0  # 0–8, see the matrix printed below.
WORKSPACE = Path("/kaggle/working/c3_validation_series")
DATA_INPUT = None  # Optional trusted OGB dataset input directory.
ALLOW_DATA_DOWNLOAD = False  # Explicitly enable if DATA_INPUT is not attached.
ALLOW_OGB_INSTALL = False  # Official parity requires ogb==1.3.6.
SCORE_INPUTS = []  # Full paths to the nine train ZIPs or extracted folders.
MATCHED_MASK_PATH = None  # Full path to the pinned positive-only keys.npy Kaggle Input.
"""

PREFLIGHT = """import json
import math
from pathlib import Path

TRAIN_JOBS = [(model, seed) for seed in (101, 202, 303)
              for model in ("complex", "head_blind", "transe")]
print("Train job index → (model, training seed)")
for job_index, job in enumerate(TRAIN_JOBS):
    print(job_index, job)

quota = GPU_QUOTA_HOURS_BEFORE_SERIES
quota_ok = type(quota) in (int, float) and math.isfinite(quota) and quota >= 0
eligible = [row for row in BUDGET["scenarios"]
            if quota_ok and row["min_quota_hours"] <= quota]
for row in BUDGET["scenarios"]:
    print(f"{row['steps']:,} steps: {row['total_open_gpu_hours']:.4f} GPU-h; "
          f"quota with reserve ≥ {row['min_quota_hours_rounded_up']:.2f} GPU-h")
print("Chosen horizon:", max((row["steps"] for row in eligible), default=None))
if MODE is not None:
    if MODE not in ("train", "score") or not eligible:
        raise ValueError("Set a funded quota and select train or score before running.")
    if quota != BUDGET["quota_hours"]:
        raise ValueError("Quota differs from the recorded decision; record the new decision and rebuild first.")
    if DATA_INPUT is None and not ALLOW_DATA_DOWNLOAD:
        raise ValueError("Attach the official OGB train/validation input or enable its download.")
    if MODE == "train" and (type(TRAIN_JOB_INDEX) is not int
                            or not 0 <= TRAIN_JOB_INDEX < len(TRAIN_JOBS)):
        raise ValueError("Set a train job index between 0 and 8.")
    if MODE == "score" and (len(SCORE_INPUTS) != len(TRAIN_JOBS) or MATCHED_MASK_PATH is None):
        raise ValueError("Attach all nine train transfers and the pinned positive-only filter.")
"""

EXECUTION = """if MODE is not None:
    import hashlib
    import importlib.metadata
    import subprocess
    import sys
    import time

    payload = json.dumps(SOURCE_BUNDLE, sort_keys=True, ensure_ascii=False).encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError("The source bundle is inconsistent; rebuild from the project.")
    source_root = WORKSPACE / "source" / str(time.time_ns())
    for name, content in SOURCE_BUNDLE.items():
        path = source_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as handle:
            handle.write(content)
    sys.path.insert(0, str(source_root / "scripts"))

    try:
        ogb_version = importlib.metadata.version("ogb")
    except importlib.metadata.PackageNotFoundError:
        ogb_version = None
    if ogb_version != "1.3.6":
        if not ALLOW_OGB_INSTALL:
            raise RuntimeError("Enable ALLOW_OGB_INSTALL or provide ogb==1.3.6 in the runtime.")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "ogb==1.3.6"],
                       check=True)

    from run_validation_series import budget_decision, run_job

    DECISION = budget_decision(GPU_QUOTA_HOURS_BEFORE_SERIES, BUDGET)
    print("Decision:", json.dumps(DECISION))
    disk_key = "training_session" if MODE == "train" else "scoring_session"
    RUN_DIR, TRANSFER_ZIP = run_job(
        MODE, TRAIN_JOB_INDEX, WORKSPACE, Path(DATA_INPUT) if DATA_INPUT else None,
        ALLOW_DATA_DOWNLOAD, SCORE_INPUTS, MATCHED_MASK_PATH, DECISION,
        BUDGET["min_disk_free_bytes"][disk_key] / 1e9, SOURCE_SHA256, SESSION_STARTED)
"""

INTRODUCTION = """# C3 BioKG · December full validation

The notebook starts disabled. Use a T4 accelerator. Record the initial free GPU quota once, then use that same value for all ten jobs. The largest funded horizon applies to all models. The quotas printed below cover nine trainings and one shared scoring session, including a 20% reserve.

Run nine training sessions using job indices 0–8. Save each transfer ZIP and its raw training directory from the outputs. The portable best checkpoint and its metadata are in the transfer. Full last and best-so-far training checkpoints stay in the raw output.

Run one scoring session after all training jobs finish. Attach the nine transfers and the previously verified `keys.npy` positive-only filter as private inputs. The pinned SHA256 is `49dd1b6abd48b438c9949f64a62b42593ceb17a4f719688c3b401d1449b611a8`. The notebook uses train and validation files. The filter is used only to exclude known positives when creating matched negatives.

The scoring transfer ZIP contains candidate hashes, per-query scores, per-seed scores, matched coverage and paired query-cluster intervals. Save the three retained candidate arrays separately from the notebook version's output.
"""


def cell(kind, identifier, source):
    result = {"cell_type": kind, "id": identifier, "metadata": {}, "source": source}
    if kind == "code":
        compile(source, f"{identifier}.py", "exec")
        result.update(execution_count=None, outputs=[])
    return result


def build(output):
    module_paths = [f"src/biokg_audit/{name}.py" for name in MODULES]
    script_paths = [f"scripts/{name}.py" for name in SCRIPTS]
    source = {}
    for name in module_paths + script_paths:
        content = (ROOT / name).read_text(encoding="utf-8")
        compile(content, name, "exec")
        source[name] = content
    streams = "results/compute_budget/batch_streams.json"
    source[streams] = (ROOT / streams).read_text(encoding="utf-8")
    decision = json.loads((ROOT / "configs/validation_decision.json").read_bytes())
    quota = decision["quota_hours_before_series"]
    prediction = forecast(quota)
    if prediction["selected_steps"] != decision["chosen_steps"]:
        raise ValueError("Forecast disagrees with the recorded pre-training decision")
    digest = hashlib.sha256(json.dumps(source, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    bundle = f"SOURCE_SHA256 = {digest!r}\nSOURCE_BUNDLE = {source!r}"
    budget = f"BUDGET = {prediction!r}"
    notebook = {
        "cells": [cell("markdown", "intro", INTRODUCTION),
                  cell("code", "settings", SETTINGS.replace("__RECORDED_QUOTA__", repr(quota))),
                  cell("code", "quota", budget + "\n\n" + PREFLIGHT),
                  cell("code", "source", bundle), cell("code", "run", EXECUTION)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(notebook, handle, ensure_ascii=False, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .ipynb path")
    build(parser.parse_args().output)

"""Execute one job of the pre-specified December C3 Kaggle validation series."""
from __future__ import annotations

from dataclasses import asdict
import json
import math
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biokg_audit.baselines import prepare_statistics
from biokg_audit.data import _no_links, _sha256, load_data
from biokg_audit.evaluate import baseline_gates, evaluate_validation, metric_gates, select_validation_rows
from biokg_audit.training import TrainConfig, export_scoring_checkpoint, make_model, model_gates, train_model
from biokg_audit.workflow import new_run, save_json
from run_h3 import check_selected_export, selection_provenance

MODELS = ("complex", "head_blind", "transe")
SEEDS = (101, 202, 303)
JOBS = tuple((model, seed) for seed in SEEDS for model in MODELS)
HORIZONS = (10000, 25000, 50000)
DATA_FILES = {
    "train": {"sha256": "958ad61478efffda0db28cf05e49c14cba6880e0f2d50d6023aca99b354d0385",
              "bytes": 138690334},
    "valid": {"sha256": "e26e85eab6d822a8efbaefbf1dd279393751c8744d8be3eb612b29e524ff8ba4",
              "bytes": 1405498044},
}


def config_for(seed, horizon):
    return TrainConfig(seed=seed, steps=horizon, batch_size=512, negatives=64,
                       learning_rate=0.001, log_every=100, checkpoint_every=None,
                       max_minutes=360, validation_every=max(1000, horizon // 5),
                       selection_max_per_relation=200, selection_seed=71)


def validate_batch_hashes(records):
    reference = {}
    for (model, seed), records_for_job in records.items():
        if (len(records_for_job) != 10
                or [x["step"] for x in records_for_job] != list(range(1, 11))
                or [x["direction"] for x in records_for_job] != [1, 0] * 5
                or any(len(bytes.fromhex(x["sha256"])) != 32 for x in records_for_job)):
            raise ValueError(f"Invalid first-batch fingerprints for {model}/{seed}")
        if records_for_job != reference.setdefault(seed, records_for_job):
            raise ValueError(f"Training batches differ within seed {seed}")
    if len({tuple(x["sha256"] for x in batch) for batch in reference.values()}) != len(reference):
        raise ValueError("Different training seeds unexpectedly produced identical streams")


def budget_decision(quota_hours, budget):
    if (type(quota_hours) not in (int, float) or not math.isfinite(quota_hours)
            or quota_hours < 0):
        raise ValueError("Enter the actual free GPU quota before starting any job")
    eligible = [row for row in budget["scenarios"] if row["min_quota_hours"] <= quota_hours]
    if not eligible:
        raise ValueError("The available quota does not cover the smallest full series")
    chosen = max(eligible, key=lambda row: row["steps"])
    return {"chosen_steps": chosen["steps"], "quota_hours_before_series": quota_hours,
            "reserve_multiplier": budget["reserve_multiplier"],
            "forecast_total_open_gpu_hours": chosen["total_open_gpu_hours"],
            "required_quota_hours": chosen["min_quota_hours"]}


def train_job(run, data, stats, decision, source_sha256, name, seed):
    config = config_for(seed, decision["chosen_steps"])
    rows = select_validation_rows(data, max_per_relation=200, seed=71)
    provenance = selection_provenance(data)
    if len(rows) * 2 != 15536 or provenance["n_queries"] != 15536:
        raise ValueError("Checkpoint selection must use 15,536 official validation queries")
    import numpy as np
    np.save(run / "selection_rows.npy", rows, allow_pickle=False)

    def validation(model, step):
        result = evaluate_validation(model, data, stats, rows, model_name=name, training_seed=seed,
                                     save_queries=False, verbose=False)
        print(f"{name}/{seed} step {step}: official selection MRR {result['mrr']:.8f}", flush=True)
        return result

    model = make_model(name, data, dim=400, seed=seed, device="cuda:0")
    result = train_model(model, data, config, run / "training", evaluate_fn=validation)
    if not result["completed"]:
        raise RuntimeError("Training stopped before the selected horizon; no completed export written")
    validate_batch_hashes({(name, seed): result["first_batch_hashes"]})
    pinned = json.loads((ROOT / "results/compute_budget/batch_streams.json").read_bytes())
    if [item["sha256"] for item in result["first_batch_hashes"]] != pinned["training_seed_batch_hashes"][str(seed)]:
        raise ValueError("The first ten train batches differ from the pre-training reference")
    selected = run / "scoring_checkpoint.pt"
    metadata = export_scoring_checkpoint(result["best_checkpoint"], selected, data=data,
                                         completed_checkpoint_path=result["last_checkpoint"])
    check_selected_export(metadata, provenance)
    save_json(run / "training_contract.json", {
        "split": "valid", "model": name, "seed": seed, "decision": decision,
        "source_bundle_sha256": source_sha256,
        "config": result["config"], "model_config": result["model_config"],
        "first_batch_hashes": result["first_batch_hashes"],
        "scoring_checkpoint_sha256": _sha256(selected),
        "scoring_checkpoint_step": metadata["step"], "selection": provenance,
    })


def training_exports(folders, decision, data, source_sha256):
    """Verify every trained job and its batch hashes before handing weights to the scorer."""
    if len(folders) != len(JOBS):
        raise ValueError("Provide exactly nine extracted train ZIP directories")
    exports, fingerprints = {}, {}
    from biokg_audit.training import _sample_batch, _streams
    for folder in folders:
        folder = _no_links(Path(folder))
        metadata = json.loads(_no_links(folder / "training_contract.json").read_text(encoding="utf-8"))
        pair = (metadata["model"], metadata["seed"])
        if pair not in JOBS or pair in exports:
            raise ValueError(f"Unexpected or duplicate train job {pair}")
        config = config_for(pair[1], decision["chosen_steps"])
        if (metadata["split"] != "valid" or metadata["decision"] != decision
                or metadata["source_bundle_sha256"] != source_sha256
                or metadata["config"] != asdict(config) or metadata["model_config"]["dim"] != 400):
            raise ValueError(f"Series contract mismatch for {pair}")
        selected = _no_links(folder / "scoring_checkpoint.pt")
        if _sha256(selected) != metadata["scoring_checkpoint_sha256"]:
            raise ValueError(f"Scoring checkpoint changed for {pair}")
        positive, negative = _streams(pair[1])
        expected = []
        for step in range(1, 11):
            query, _, digest = _sample_batch(data, config, step, positive, negative)
            expected.append({"step": step, "direction": query["direction"], "sha256": digest})
        if expected != metadata["first_batch_hashes"]:
            raise ValueError(f"First training batches disagree with the pinned recipe for {pair}")
        exports[pair] = selected
        fingerprints[pair] = metadata["first_batch_hashes"]
    validate_batch_hashes(fingerprints)
    return exports, {f"{model}/{seed}": fingerprints[model, seed] for model, seed in JOBS}


def prepare_score_inputs(run, inputs):
    folders = []
    for index, value in enumerate(inputs):
        path = _no_links(Path(value))
        if path.is_dir():
            folders.append(path)
            continue
        if path.suffix.lower() != ".zip":
            raise ValueError(f"Expected train transfer ZIP or directory: {path}")
        target = run / "staged_train_inputs" / str(index)
        target.mkdir(parents=True)
        with zipfile.ZipFile(path) as archive:
            for name, limit in (("training_contract.json", 100_000),
                                ("scoring_checkpoint.pt", 180_000_000)):
                entries = [entry for entry in archive.infolist() if entry.filename == name]
                if len(entries) != 1 or entries[0].is_dir() or entries[0].file_size > limit:
                    raise ValueError(f"Invalid transfer member {name} in {path}")
                with archive.open(entries[0]) as source, (target / name).open("xb") as destination:
                    shutil.copyfileobj(source, destination, length=1 << 20)
        folders.append(target)
    return folders


def archive_job(run, mode):
    """Package transfer artifacts without copying the large local evidence."""
    output = run.parent / f"{run.name}_transfer.zip"
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        def add_folder(folder, descend=False):
            for path in sorted(folder.iterdir()):
                path = _no_links(path)
                if path.is_file() and not path.name.startswith("candidates_"):
                    archive.write(path, path.relative_to(run))
                elif descend and path.is_dir():
                    add_folder(path, descend=True)

        add_folder(run)
        if mode == "train":
            add_folder(run / "training")
        else:
            for seed in SEEDS:
                add_folder(run / f"seed_{seed}", descend=True)
    return output


def require_disk(workspace, need_gb):
    workspace = _no_links(Path(workspace))
    workspace.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(workspace).free
    if free < need_gb * 1e9:
        raise RuntimeError(f"Need at least {need_gb:g} GB free for this job; have {free / 1e9:.2f} GB")


def run_job(mode, job_index, workspace, data_dir, download, score_folders, mask_path,
            decision, disk_gb, source_sha256, session_started):
    if mode not in ("train", "score") or decision["chosen_steps"] not in HORIZONS:
        raise ValueError("Choose a funded horizon and train or score mode")
    if mode == "train" and (type(job_index) is not int or not 0 <= job_index < len(JOBS)):
        raise ValueError("Train job index must be an integer 0–8")
    if mode == "score" and (len(score_folders) != len(JOBS) or mask_path is None):
        raise ValueError("Score mode needs nine extracted train ZIP directories and the pinned mask file")
    require_disk(workspace, disk_gb)
    import torch
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("The quota forecast is for GPU T4; select T4 before running")
    torch.ones(4, device="cuda:0").sum().item()
    torch.cuda.synchronize(0)
    gates = metric_gates()
    if gates["status"] != "passed":
        raise RuntimeError("Metric parity gate failed")
    job = JOBS[job_index] if mode == "train" else None
    run = new_run(workspace, {"stage": "preliminary_validation_december_series", "split": "valid",
                              "job": job, "mode": mode, "decision": decision,
                              "source_bundle_sha256": source_sha256}, f"series_{mode}")
    print(f"Artifacts: {run}", flush=True)
    save_json(run / "metric_gates.json", gates)
    save_json(run / "model_gates.json", model_gates())
    data = load_data(workspace, data_dir, download)
    if data["manifest"]["source_files"] != DATA_FILES:
        raise ValueError("Train and validation files must match pinned OGB snapshot")
    stats = prepare_statistics(data)
    save_json(run / "dataset_manifest.json", data["manifest"])
    baseline = baseline_gates(data, stats)
    if baseline["status"] != "passed":
        raise RuntimeError("Baseline gates failed")
    save_json(run / "baseline_gates.json", baseline)
    if mode == "train":
        train_job(run, data, stats, decision, source_sha256, *job)
    else:
        from score_validation_series import score_series
        folders = prepare_score_inputs(run, score_folders)
        exports, batch_hashes = training_exports(folders, decision, data, source_sha256)
        save_json(run / "verified_batch_hashes.json", batch_hashes)
        score_series(run, data, stats, exports, Path(mask_path), "cuda:0")
    export_started = time.perf_counter()
    output = archive_job(run, mode)
    timing = {"export_seconds": time.perf_counter() - export_started,
              "session_seconds_through_export": time.perf_counter() - session_started,
              "archive_bytes_before_timing_record": output.stat().st_size}
    save_json(run / "session_timing.json", timing)
    with zipfile.ZipFile(output, "a") as archive:
        archive.writestr("session_timing.json", json.dumps(timing, indent=2))
    print(f"Transfer ZIP: {output}", flush=True)
    return run, output

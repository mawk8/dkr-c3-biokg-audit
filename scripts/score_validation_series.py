"""Full validation for nine selected checkpoints and one precomputed positive filter."""
from pathlib import Path
import time

import numpy as np

from run_h3 import (
    TRAINING_SEEDS, check_selected_export, metric_gates, restore_scoring_checkpoint,
    score_grid, select_validation_rows, selection_provenance,
)
from biokg_audit.data import _no_links, _sha256, _validate_mask_keys

MODELS = ("complex", "head_blind", "transe")
SOURCE_HASHES = {
    "train": "958ad61478efffda0db28cf05e49c14cba6880e0f2d50d6023aca99b354d0385",
    "valid": "e26e85eab6d822a8efbaefbf1dd279393751c8744d8be3eb612b29e524ff8ba4",
}
FILTER_SHA256 = "49dd1b6abd48b438c9949f64a62b42593ceb17a4f719688c3b401d1449b611a8"
FILTER_COUNT = 162870


def read_filter(data, mask_path):
    """Verify the existing evaluation-only sidecar against the audited BioKG release."""
    sources = data["manifest"]["source_files"]
    if any(sources[split]["sha256"] != digest for split, digest in SOURCE_HASHES.items()):
        raise ValueError("Positive filter and train/validation sources disagree")
    path = _no_links(Path(mask_path))
    if path.name != "keys.npy" or _sha256(path) != FILTER_SHA256:
        raise ValueError("Expected the verified keys.npy sidecar")
    keys = np.load(path, allow_pickle=False)
    _validate_mask_keys(keys, FILTER_COUNT)
    return keys, {"keys_sha256": FILTER_SHA256, "n_keys": FILTER_COUNT,
                  "source_files": SOURCE_HASHES, "source": "precomputed evaluator-only sidecar"}


def check_grid(exports, data):
    expected = {(model, seed) for model in MODELS for seed in TRAINING_SEEDS}
    if set(exports) != expected:
        raise ValueError("Expected all nine model and training seed pairs")
    selection = selection_provenance(data)
    common = None
    metadata = {}
    for (name, seed), path in exports.items():
        model, info = restore_scoring_checkpoint(path, data)
        del model
        config = info["config"]
        model_config = info["model_config"]
        if (model_config["name"] != name or model_config["seed"] != seed or config["seed"] != seed
                or model_config["dim"] != 400 or model_config["precision"] != "float32"
                or config["batch_size"] != 512 or config["negatives"] != 64
                or config["learning_rate"] != 0.001 or config["steps"] not in (10000, 25000, 50000)):
            raise ValueError(f"Checkpoint disagrees with the series recipe: {name}/{seed}")
        signature = (config["steps"], info["source_sha256"])
        if common is not None and signature != common:
            raise ValueError("Checkpoints differ in training horizon or trainer source")
        common = signature
        check_selected_export(info, selection)
        metadata[f"{name}/{seed}"] = info | {"file": Path(path).name, "file_sha256": _sha256(path)}
    return metadata


def score_series(run, data, stats, exports, mask_path, device):
    """Write coverage, per-query scores, per-seed differences and paired cluster intervals."""
    start = time.perf_counter()
    keys, provenance = read_filter(data, mask_path)
    metadata = check_grid(exports, data)
    rows = select_validation_rows(data, max_per_relation=None)
    score_grid(run, data, stats, rows, keys, provenance, exports, metadata, TRAINING_SEEDS,
               MODELS, metric_gates(), "preliminary_full_validation_series", device, start)

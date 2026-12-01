"""Bind the held-out protocol to reviewed validation exports without opening held-out data."""
import argparse
import hashlib
import json
import struct
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from locked_evaluate import POLICY, SOURCE_PATHS, source_hashes

ROOT = Path(__file__).resolve().parents[1]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def prepare(archive, approved_by=False):
    with zipfile.ZipFile(archive) as saved:
        provenance = json.loads(saved.read("provenance.json"))
        env = json.loads(saved.read("environment.json"))
        result = json.loads(saved.read("summary.json"))
        if result["stage"] != "preliminary_full_validation_series" or result["split"] != "valid":
            raise ValueError("Expected the completed full validation archive")
    config = ROOT / "configs/validation_decision.json"
    recipe = json.loads(config.read_bytes())
    checkpoints = provenance["checkpoints"]
    expected = {f"{model}/{seed}" for model in recipe["models"] for seed in recipe["training_seeds"]}
    if set(checkpoints) != expected:
        raise ValueError("Incomplete validation checkpoint grid")
    identity = checkpoints["complex/101"]["scoring_identity"]
    selection = {c["completed_run"]["validation_history"][0]["validation_rows_sha256"]
                 for c in checkpoints.values()}
    if len(selection) != 1 or any(c["scoring_identity"] != identity for c in checkpoints.values()):
        raise ValueError("Checkpoint selection or dataset identity differs")
    cells = json.loads((ROOT / "evidence/baseline_run/train_frequency_cells.json").read_bytes())
    ordered = sorted(cells, key=lambda c: (c["relation"], c["direction"]))
    if [(c["relation"], c["direction"]) for c in ordered] != [(r, d) for r in range(51) for d in (0, 1)]:
        raise ValueError("Incomplete training frequency thresholds")
    thresholds = b"".join(struct.pack("<dd", c["q1"], c["q2"]) for c in ordered)
    env_id = dict(python=env["python"], packages=env["packages"], cuda_runtime=env["torch_cuda"],
                  gpu_name=env["devices"][0]["name"])
    canonical = json.dumps(env_id, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for name in (*SOURCE_PATHS, "configs/validation_decision.json"):
        committed = subprocess.check_output(["git", "show", f"{rev}:{name}"], cwd=ROOT)
        if committed.decode().splitlines() != (ROOT / name).read_text(encoding="utf-8").splitlines():
            raise ValueError(f"Commit the reviewed source before freezing: {name}")
    lock = {
        "protocol_version": "c3-locked-test-v1", "code_commit": rev,
        "config_sha256": digest(config.read_text(encoding="utf-8").encode()), "environment_sha256": digest(canonical),
        "dataset_manifest_sha256": identity["split_arrays_sha256"],
        "dataset_identity_definition": "portable typed train/valid split array manifest fingerprint",
        "entity_mapping_sha256": identity["mapping_sha256"],
        "frequency_bins_sha256": digest(thresholds), "validation_selection_ids_sha256": selection.pop(),
        "archive_sha256": "f20b9c4459b8ed95a0340e79bcc814dd401af46b60134ff0ca3edb93a14c488e",
        "source_files_sha256": source_hashes(), "policy": POLICY,
        "checkpoint_sha256": {k: v["file_sha256"] for k, v in checkpoints.items()},
        "selected_step_by_model_seed": {k: v["step"] for k, v in checkpoints.items()},
        "training_seeds": recipe["training_seeds"], "candidate_seeds": [311, 312, 313],
        "random_score_seeds": [101, 202, 303], "train_steps": 50000,
        "train_batch_size": 512, "train_negative_count": 64,
        "model_hyperparameters": {"real_dim": 400, "lr": 0.001, "optimizer": "Adam", "precision": "float32"},
        "checkpoint_selection_rule": recipe["checkpoint_rule"],
        "matched_policy": "matched_rank_pool1000_k500_v1, pool seed 911",
        "primary_cohort_rule": "all full-pool query directions; fail on scorer mismatch",
        "hypotheses": {"H3": "paired matched MRR of ComplEx minus HeadBlind", "H1_H2": "descriptive"},
        "metrics": ["MRR", "Hits@1", "Hits@3", "Hits@10"],
        "aggregation_rules": "average training and candidate draws within query, then micro mean",
        "bootstrap_rule": "1000 relation/entity-pair cluster draws, seed 20261110, percentile 95% CI",
        "confirmatory_family": "H3 effect size and conditional interval only; no sign-flip p-value",
        "approved_by_team": bool(approved_by), "approval_identity": approved_by or "pending",
        "status": "approved" if approved_by else "awaiting_team_approval",
    }
    key = "frozen_at_utc" if approved_by else "prepared_at_utc"
    lock[key] = datetime.now(timezone.utc).isoformat()
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_zip", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--approved-by", help="identity from an explicit team decision to release the held-out run")
    args = parser.parse_args()
    lock = prepare(args.validation_zip, args.approved_by or False)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(lock, ensure_ascii=False, indent=2) + "\n")
    print(lock["status"], args.output, digest(args.output.read_bytes()))

"""CPU fixtures for the December series. No external files or datasets are needed."""
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_h3
import run_validation_series as jobs
import score_validation_series as scoring
from biokg_audit import training
from biokg_audit.baselines import prepare_statistics
from biokg_audit.data import triple_keys


def test_matrix_training_contracts(tmp_path, data):
    # Compute real typed batches for all three streams, without fitting a model.
    data = {k: v for k, v in data.items() if k != "test"}
    decision = {"chosen_steps": 10000}
    folders = []
    for model, seed in jobs.JOBS:
        cfg = jobs.config_for(seed, decision["chosen_steps"])
        pos, neg = training._streams(seed)
        hashes = []
        for step in range(1, 11):
            query, _, digest = training._sample_batch(data, cfg, step, pos, neg)
            hashes.append({"step": step, "direction": query["direction"], "sha256": digest})
        folder = tmp_path / f"{model}_{seed}"
        folder.mkdir()
        folders.append(folder)
        selected = folder / "scoring_checkpoint.pt"
        selected.write_bytes(f"{model}/{seed}".encode())
        contract = {"decision": decision, "model": model, "seed": seed, "split": "valid",
                    "source_bundle_sha256": "series-id", "model_config": {"dim": 400},
                    "config": asdict(cfg), "first_batch_hashes": hashes,
                    "scoring_checkpoint_sha256": hashlib.sha256(selected.read_bytes()).hexdigest()}
        (folder / "training_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    exports, streams = jobs.training_exports(folders, decision, data, "series-id")
    assert set(exports) == set(jobs.JOBS)
    assert len(streams) == 9
    with pytest.raises(ValueError):
        jobs.training_exports(folders[:8] + [folders[0]], decision, data, "series-id")
    path = folders[-1] / "training_contract.json"
    changed = json.loads(path.read_bytes())
    changed["first_batch_hashes"][6]["sha256"] = "a" * 64
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="batches"):
        jobs.training_exports(folders, decision, data, "series-id")


@pytest.mark.parametrize("size", [1002, 800])
def test_score_series_per_query_and_empty_coverage(tmp_path, monkeypatch, size):
    def split(h, t):
        return dict(head=np.array(h), tail=np.array(t), relation=np.zeros(2, dtype=int),
                    head_type=np.zeros(2, dtype=int), tail_type=np.ones(2, dtype=int))

    valid = split([0, 1], [size, size + 1])
    valid.update(head_neg=np.tile(np.arange(2, 502), (2, 1)),
                 tail_neg=np.tile(np.arange(size + 2, size + 502), (2, 1)))
    data = {"train": split([2, 3], [size + 2, size + 3]), "valid": valid,
            "n_entities": 2 * size, "n_relations": 1, "type_offsets": np.array([0, size]),
            "type_sizes": np.array([size, size]), "manifest": {"source_files": {
                "train": {"sha256": "train-fixture"}, "valid": {"sha256": "valid-fixture"}}}}
    keys = triple_keys([4, 5], 0, [size, size], 2 * size, 1)
    path = tmp_path / "keys.npy"
    np.save(path, keys, allow_pickle=False)
    monkeypatch.setattr(scoring, "FILTER_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(scoring, "SOURCE_HASHES", {"train": "train-fixture", "valid": "valid-fixture"})
    monkeypatch.setattr(scoring, "FILTER_COUNT", len(keys))
    exports, metadata = {}, {}
    for name, seed in jobs.JOBS:
        f = tmp_path / f"{name}_{seed}.pt"
        f.write_bytes(b"synthetic stub")
        exports[name, seed] = f
        metadata[f"{name}/{seed}"] = {"file_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    # Weight validation has separate coverage. Use the actual learned scoring
    # equations at a toy dimension and different initializations for each seed.
    def restore(path, data, device):
        name, seed = path.stem.rsplit("_", 1)
        return training.make_model(name, data, dim=8, seed=int(seed), device=device), None

    monkeypatch.setattr(run_h3, "restore_scoring_checkpoint", restore)
    monkeypatch.setattr(scoring, "check_grid", lambda *args: metadata)
    out = tmp_path / "results"
    out.mkdir()
    scoring.score_series(out, data, prepare_statistics(data), exports, path, "cpu")
    summary = json.loads((out / "summary.json").read_bytes())
    assert summary["training_seeds"] == [101, 202, 303]
    assert summary["candidate_seeds"] == [311, 312, 313]
    assert summary["split"] == "valid"
    metrics = pd.read_csv(out / "model_metrics.csv")
    assert set(zip(metrics.model, metrics.training_seed)) == set(jobs.JOBS)
    assert (metrics.loc[metrics.cohort == "full", "n_queries"] == 4).all()
    if size < 1000:
        assert len(metrics) == 9
        assert summary["matched_status"] == "no_full_pool_queries"
        assert summary["matched"] is None
        return
    assert len(metrics) == 45
    assert len(summary["fingerprints"]) == 4
    assert (metrics.loc[metrics.cohort == "matched", "n_queries"] == 3).all()
    paired = pd.read_csv(out / "paired_per_query.csv")
    keys = ["row_id", "direction", "cluster_id"]
    assert paired.groupby(keys).size().tolist() == [9] * 3
    np.testing.assert_allclose(paired.delta_rr, paired.rr_complex - paired.rr_head_blind)
    for seed, delta in paired.groupby("training_seed").delta_rr.mean().items():
        assert summary["training_seed_delta_rr"][str(seed)] == pytest.approx(delta)
    averaged = paired.groupby(keys).delta_rr.mean()
    clusters = averaged.groupby("cluster_id")
    weights = np.random.default_rng(20261110).multinomial(2, [0.5, 0.5], size=1000)
    interval = np.quantile((weights @ clusters.sum()) / (weights @ clusters.size()), [0.025, 0.975])
    assert summary["matched"]["mean"] == pytest.approx(averaged.mean())
    np.testing.assert_allclose(interval, [summary["matched"]["ci_low"], summary["matched"]["ci_high"]])

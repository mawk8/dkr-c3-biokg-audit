"""Exercise the held-out entry point using invented type-local IDs and scoring weights."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import locked_evaluate as locked
from build_locked_notebook import build
from biokg_audit.data import triple_keys


def test_unapproved_protocol_stops_before_data_access(tmp_path):
    path = tmp_path / "protocol.lock.json"
    path.write_text(json.dumps({"protocol_version": "toy", "frozen_at_utc": "fixture",
                                "code_commit": "fixture", "approved_by_team": False}))
    with pytest.raises(ValueError, match="approved"):
        locked.read_lock(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_packaging_uses_exact_lock_and_sources_without_reading_a_split(tmp_path):
    config = (locked.ROOT / "configs/validation_decision.json").read_text(encoding="utf-8").encode()
    path = tmp_path / "synthetic_protocol.json"
    path.write_text(json.dumps(dict(protocol_version="synthetic", frozen_at_utc="synthetic",
                                    code_commit="synthetic", approved_by_team=True,
                                    policy=locked.POLICY, source_files_sha256=locked.source_hashes(),
                                    archive_sha256=locked.ARCHIVE_SHA256,
                                    config_sha256=hashlib.sha256(config).hexdigest())))
    output = tmp_path / "synthetic.ipynb"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    build(path, output, digest)
    notebook = json.loads(output.read_bytes())
    source_cell, = [c for c in notebook["cells"] if c["id"] == "source"]
    bundle = {}
    exec(source_cell["source"], bundle)
    assert bytes.fromhex(bundle["LOCK_HEX"]) == path.read_bytes()
    assert bundle["LOCK_SHA256"] == digest
    assert all(hashlib.sha256(bundle["SOURCE"][p].encode()).hexdigest() == h
               for p, h in locked.source_hashes().items())


@pytest.mark.parametrize("size", [1004, 800])
def test_typed_heldout_scores_and_cluster_pairing(tmp_path, size):
    def split(head, tail):
        return {"head": np.array(head), "tail": np.array(tail), "relation": np.array([0, 0]),
                "head_type": np.array([0, 0]), "tail_type": np.array([1, 1])}

    data = {"train": split([2, 3], [size + 2, size + 3]), "valid": split([4, 5], [size + 4, size + 5]),
            "type_offsets": np.array([0, size]), "type_sizes": np.array([size, size]),
            "n_entities": 2 * size, "n_relations": 1}
    stats = locked.prepare_statistics(data)
    raw = split([0, 1], [0, 1])
    raw.update(head_neg=np.tile(np.arange(2, 502), (2, 1)), tail_neg=np.tile(np.arange(2, 502), (2, 1)))
    heldout = locked.normalize_test(raw, data, stats, 2)
    keys = triple_keys(heldout["head"], heldout["relation"], heldout["tail"], size * 2, 1)
    assert locked.audit_official_split(heldout, data, stats, keys)["duplicates"]["test"] == 0
    collisions = heldout["head_neg"].copy()
    collisions[0, 0] = 0
    with pytest.raises(ValueError, match="known positive"):
        locked.audit_official_split(heldout | {"head_neg": collisions}, data, stats, keys)

    class ToyScorer:
        def __init__(self, use_endpoint):
            self.use_endpoint = use_endpoint

        def score_candidates(self, query, ids):
            assert query["split"] == "test"
            if self.use_endpoint:
                return (ids % size == query["fixed"][:, None] % size).astype(float)
            return np.zeros_like(ids)

    scorers = {f"{m}/{s}": ToyScorer(m == "complex") for s in locked.TRAINING_SEEDS for m in locked.MODELS}
    locked.score_test(tmp_path, heldout, data, stats, keys, scorers, stage="synthetic_smoke")
    summary = json.loads((tmp_path / "summary.json").read_bytes())
    assert summary["stage"] == "synthetic_smoke" and summary["full_queries"] == 4
    metrics = pd.read_csv(tmp_path / "test_metrics.csv")
    official = metrics[(metrics.protocol == "official") & (metrics.cohort == "full")]
    assert official.loc[official.model == "head_blind/101", "mrr"].item() == pytest.approx(1 / 251)
    assert official.loc[official.model == "complex/101", "mrr"].item() == 1
    if size > 1000:
        assert summary["matched_queries"] == 4 and summary["matched"]["n_clusters"] == 2
        assert summary["matched"]["mean"] == pytest.approx(1 - 1 / 251)
        assert summary["matched"]["ci_low"] == pytest.approx(summary["matched"]["ci_high"])
    else:
        assert summary["matched_queries"] == 0 and "matched" not in summary

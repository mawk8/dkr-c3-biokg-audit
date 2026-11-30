"""Check the pilot loss traces and whether ComplEx learns a fixed toy relation.

Usage: python scripts/check_pilot_learning.py head.zip complEx.zip
The ZIP inputs are read as JSON logs. The synthetic CPU check uses no BioKG data.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from biokg_audit.training import make_model, model_gates


def synthetic_fit():
    """Two pairs share relation and candidate frequencies; only the endpoints differ."""
    model = make_model("complex", {"n_entities": 4, "n_relations": 1},
                       dim=128, seed=101, device="cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batches = [
        ({"direction": 0, "relation": np.array([0, 0]), "fixed": np.array([2, 3])},
         np.array([[0, 1], [1, 0]])),
        ({"direction": 1, "relation": np.array([0, 0]), "fixed": np.array([0, 1])},
         np.array([[2, 3], [3, 2]])),
    ]

    def scores():
        return torch.cat([model.score_torch(query, ids) for query, ids in batches])

    def loss(s):
        return -0.5 * (F.logsigmoid(s[:, 0]).mean() + F.logsigmoid(-s[:, 1]).mean())

    initial = loss(scores()).item()
    for _ in range(500):
        optimizer.zero_grad()
        loss(scores()).backward()
        optimizer.step()
    with torch.no_grad():
        final = scores()
        result = {"initial_loss": initial, "final_loss": loss(final).item(),
                  "correctly_ordered": int((final[:, 0] > final[:, 1]).sum()), "queries": 4}
    if result["final_loss"] >= initial or result["correctly_ordered"] != 4:
        raise ValueError("ComplEx failed to fit the two synthetic pairs in both directions")
    return result


def pilot(path):
    with zipfile.ZipFile(path) as archive:
        name, = [n for n in archive.namelist() if n.endswith("/history.jsonl")]
        records = [json.loads(line) for line in archive.read(name).splitlines()]
    updates = [r for r in records if r["event"] == "update"]
    losses = [r["loss"] for r in updates]
    return {"archive": path.name, "logged_batches": len(losses), "loss_min": min(losses),
            "loss_max": max(losses), "logged_batch_mean_loss": mean(losses),
            "loss_first": losses[0], "loss_last": losses[-1],
            "validation_mrr": {r["step"]:r["mrr"] for r in records if r["event"] == "validation"}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps({"formula_checks": model_gates(), "synthetic_fit": synthetic_fit(),
                      "pilot_traces": [pilot(p) for p in args.archives]}, indent=2))

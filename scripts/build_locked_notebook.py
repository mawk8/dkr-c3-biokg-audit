"""Bundle the reviewed final evaluator for Kaggle after an explicit protocol approval."""
import argparse
import json
from pathlib import Path

from build_validation_series import cell
from locked_evaluate import ROOT, SOURCE_PATHS, read_lock


def build(lock_path, destination, expected_digest):
    read_lock(lock_path, expected_digest)
    names = [*SOURCE_PATHS, "configs/validation_decision.json"]
    sources = {name: (ROOT / name).read_text(encoding="utf-8") for name in names}
    lock_hex = lock_path.read_bytes().hex()
    install = '''from pathlib import Path
import hashlib, importlib.metadata, json, shutil, subprocess, sys, tempfile, urllib.request, zipfile
WORK = Path("/kaggle/working/c3_locked_final")
WORK.mkdir(exist_ok=True)
if (WORK / "locked_test").exists():
    raise RuntimeError("A final attempt exists. Preserve its output and review the attempt record.")
try:
    installed = importlib.metadata.version("ogb")
except importlib.metadata.PackageNotFoundError:
    installed = None
if installed != "1.3.6":
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "ogb==1.3.6"], check=True)
src = Path(tempfile.mkdtemp(prefix="source_", dir=WORK))
for name, content in SOURCE.items():
    path = src / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode())
lock = src / "protocol.lock.json"
lock.write_bytes(bytes.fromhex(LOCK_HEX))
assert hashlib.sha256(lock.read_bytes()).hexdigest() == LOCK_SHA256
'''
    inputs = '''mount = Path("/kaggle/input")
roots = [p.parent for p in mount.rglob("keys.npy") if (p.parent / "job_0").is_dir()]
if roots:
    inputs, = roots
else:
    bundle, = mount.rglob("C3_validation_input.zip")
    inputs = Path(tempfile.mkdtemp(prefix="inputs_", dir=WORK))
    members = ["keys.npy", "biokg/split/random/train.pt", "biokg/split/random/valid.pt"]
    members += [f"job_{i}/{f}" for i in range(9) for f in ("training_contract.json", "scoring_checkpoint.pt")]
    with zipfile.ZipFile(bundle) as z:
        if sorted(z.namelist()) != sorted(members):
            raise ValueError("Unexpected dataset layout")
        for name in members:
            path = inputs / name
            path.parent.mkdir(exist_ok=True, parents=True)
            with z.open(name) as source, path.open("xb") as target:
                shutil.copyfileobj(source, target, 1 << 20)
archives = list(mount.rglob("biokg.zip"))
if archives:
    archive, = archives
else:
    archive = WORK / "biokg.zip"
    if not archive.exists():
        with urllib.request.urlopen("https://snap.stanford.edu/ogb/data/linkproppred/biokg.zip", timeout=120) as remote:
            if not remote.geturl().startswith("https://snap.stanford.edu/ogb/"):
                raise ValueError("Unexpected OGB source")
            with archive.open("xb") as target:
                shutil.copyfileobj(remote, target, 1 << 20)
'''
    run = '''subprocess.run([sys.executable, str(src / "scripts/locked_evaluate.py"),
                "--lock", str(lock), "--lock-sha256", LOCK_SHA256,
                "--inputs", str(inputs), "--official-archive", str(archive),
                "--workspace", str(WORK), "--device", "cuda:0"], check=True)
out = WORK / "locked_test"
transfer = WORK / "locked_test_results.zip"
with zipfile.ZipFile(transfer, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    for path in sorted(out.iterdir()):
        if path.name not in ("test.pt", "test_matched_candidates.npy"):
            z.write(path, path.name)
    z.write(lock, "protocol.lock.json")
print("Download", transfer, "and retain the candidate arrays from the saved private version.")
'''
    intro = ("# C3 held-out evaluation\nUse the frozen T4 environment with Internet and the private "
             "C3 validation input dataset. Save one private version and run once. "
             "An existing attempt, including an interrupted one, needs review before any further scoring.")
    bundle = f"SOURCE = {sources!r}\nLOCK_HEX = {lock_hex!r}\nLOCK_SHA256 = {expected_digest!r}\n"
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "cells": [cell("markdown", "intro", intro), cell("code", "source", bundle),
                          cell("code", "runtime", install), cell("code", "inputs", inputs), cell("code", "score", run)]}
    with destination.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(notebook, handle, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    build(args.lock, args.output, args.lock_sha256)

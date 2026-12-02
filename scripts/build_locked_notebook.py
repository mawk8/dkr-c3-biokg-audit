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
    setup = '''from pathlib import Path
import hashlib, importlib.metadata, json, os, platform, shutil, subprocess, sys, tempfile, urllib.request, zipfile

WORK = Path("/kaggle/working/c3_locked_final")
WORK.mkdir(exist_ok=True)
LOCK_BYTES = bytes.fromhex(LOCK_HEX)
if hashlib.sha256(LOCK_BYTES).hexdigest() != LOCK_SHA256:
    raise ValueError("The embedded lock SHA-256 differs")
PROTOCOL = json.loads(LOCK_BYTES)
OUT = WORK / "locked_test"
CLAIM = WORK / "locked_test_claim.json"

def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def download_archive(archive, expected):
    if not archive.exists():
        url = "https://snap.stanford.edu/ogb/data/linkproppred/biokg.zip"
        with urllib.request.urlopen(url, timeout=120) as remote:
            if remote.geturl() != url:
                raise ValueError("Unexpected OGB source")
            with tempfile.NamedTemporaryFile(dir=archive.parent, prefix="biokg_", suffix=".partial",
                                             delete=False) as target:
                partial = Path(target.name)
                shutil.copyfileobj(remote, target, 1 << 20)
        if sha256_file(partial) != expected:
            raise ValueError("Official ZIP SHA-256 differs; the partial file is retained")
        os.replace(partial, archive)
    elif sha256_file(archive) != expected:
        raise ValueError("Existing official ZIP SHA-256 differs; preserve it and review")

def ensure_new_attempt():
    if CLAIM.exists() or OUT.exists():
        raise RuntimeError("A final attempt exists. Preserve its files, review the record, or export completed outputs.")
'''
    runtime = '''ensure_new_attempt()
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
    raise RuntimeError("The frozen release requires a Tesla T4 at cuda:0")
try:
    installed = importlib.metadata.version("ogb")
except importlib.metadata.PackageNotFoundError:
    installed = None
if installed != "1.3.6":
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "ogb==1.3.6"], check=True)
packages = {name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "ogb", "pandas", "scikit-learn")}
environment = dict(python=platform.python_version(), packages=packages,
                   cuda_runtime=torch.version.cuda, gpu_name=torch.cuda.get_device_name(0))
canonical = json.dumps(environment, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
if hashlib.sha256(canonical).hexdigest() != PROTOCOL["environment_sha256"]:
    raise ValueError(f"Runtime differs from the frozen environment: {environment}")
print("Frozen runtime verified:", environment, flush=True)
src = Path(tempfile.mkdtemp(prefix="source_", dir=WORK))
for name, content in SOURCE.items():
    path = src / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode())
lock = src / "protocol.lock.json"
lock.write_bytes(LOCK_BYTES)
'''
    inputs = '''ensure_new_attempt()
mount = Path("/kaggle/input")
roots = [p.parent for p in mount.rglob("keys.npy") if (p.parent / "job_0").is_dir()]
archives = list(mount.rglob("biokg.zip"))
if len(archives) > 1:
    raise ValueError("Attach at most one official biokg.zip")
archive = archives[0] if archives else WORK / "biokg.zip"

# Validation cache (~0.8 GB), extracted test (~1.35 GB), candidate mmap (~1.96 GB),
# ranks/CSVs and their temporary transfer (~0.6 GB), plus 3 GB of headroom.
needed = 8_000_000_000 + (0 if archive.exists() else 1_000_000_000)
members = ["keys.npy", "biokg/split/random/train.pt", "biokg/split/random/valid.pt"]
members += [f"job_{i}/{f}" for i in range(9) for f in ("training_contract.json", "scoring_checkpoint.pt")]

def check_disk(bytes_needed):
    free = shutil.disk_usage(WORK).free
    if free < bytes_needed:
        raise OSError(f"Need {bytes_needed / 1e9:.2f} GB free for held-out scoring/export; found {free / 1e9:.2f} GB")
    print(f"Scratch space verified: {free / 1e9:.2f} GB free, {bytes_needed / 1e9:.2f} GB required", flush=True)

if roots:
    inputs, = roots
    if any(not (inputs / name).is_file() for name in members):
        raise ValueError("Incomplete validation input")
    check_disk(needed)
else:
    bundle, = mount.rglob("C3_validation_input.zip")
    with zipfile.ZipFile(bundle) as z:
        if sorted(z.namelist()) != sorted(members):
            raise ValueError("Unexpected dataset layout")
        check_disk(needed + sum(member.file_size for member in z.infolist()))
        inputs = Path(tempfile.mkdtemp(prefix="inputs_", dir=WORK))
        for name in members:
            path = inputs / name
            path.parent.mkdir(exist_ok=True, parents=True)
            with z.open(name) as source, path.open("xb") as target:
                shutil.copyfileobj(source, target, 1 << 20)
download_archive(archive, PROTOCOL["archive_sha256"])
'''
    run = '''ensure_new_attempt()
command = [sys.executable, "-u", str(src / "scripts/locked_evaluate.py"),
                "--lock", str(lock), "--lock-sha256", LOCK_SHA256,
                "--inputs", str(inputs), "--official-archive", str(archive),
                "--workspace", str(WORK), "--device", "cuda:0"]
with CLAIM.open("x", encoding="utf-8") as handle:
    json.dump({"lock_sha256": LOCK_SHA256}, handle)
subprocess.run(command, check=True)
'''
    export = '''if not (OUT / "summary.json").is_file():
    raise ValueError("No completed held-out scoring outputs are available")
summary = json.loads((OUT / "summary.json").read_bytes())
attempt = json.loads((OUT / "attempt.json").read_bytes())
if (attempt.get("lock_sha256") != LOCK_SHA256 or summary.get("stage") != "locked_final_test"
        or summary.get("split") != "test"):
    raise ValueError("Completed output does not belong to the embedded lock")
for name in ("test_rank_times_two.npy", "test_matched_candidates.npy", "test_queries.csv"):
    if sha256_file(OUT / name) != summary.get(name + "_sha256"):
        raise ValueError(f"Completed output SHA-256 differs: {name}")
transfer = WORK / "locked_test_results.zip"
if transfer.exists():
    raise FileExistsError(f"A completed transfer already exists: {transfer}")
names = ("attempt.json", "balance.csv", "data_gates.json", "summary.json", "test_coverage.csv",
         "test_metrics.csv", "test_queries.csv", "test_rank_times_two.npy")
with tempfile.NamedTemporaryFile(dir=WORK, prefix="locked_test_results_", suffix=".partial",
                                 delete=False) as target:
    partial = Path(target.name)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name in names:
            z.write(OUT / name, name)
        z.writestr("protocol.lock.json", LOCK_BYTES)
os.replace(partial, transfer)
print("Download", transfer, "and retain the candidate arrays from the saved private version.")
'''
    intro = ("# C3 held-out evaluation\nUse the frozen T4 environment with Internet and the private "
             "C3 validation input dataset. Save one private version and run once. "
             "Record the private version and available GPU quota before scoring. "
             "An existing attempt, including an interrupted one, needs review before any further scoring. "
             "To recover a failed export in the same workspace, run only Source, Setup and Export.")
    bundle = f"SOURCE = {sources!r}\nLOCK_HEX = {lock_hex!r}\nLOCK_SHA256 = {expected_digest!r}\n"
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "cells": [cell("markdown", "intro", intro), cell("code", "source", bundle),
                          cell("code", "setup", setup), cell("code", "runtime", runtime),
                          cell("code", "inputs", inputs), cell("code", "score", run), cell("code", "export", export)]}
    with destination.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(notebook, handle, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lock-sha256", required=True)
    args = parser.parse_args()
    build(args.lock, args.output, args.lock_sha256)

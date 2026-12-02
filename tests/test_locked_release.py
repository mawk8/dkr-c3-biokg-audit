import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_locked_notebook as builder


@pytest.fixture
def cells(tmp_path, monkeypatch):
    lock = tmp_path / "lock.json"
    lock.write_text("{}")
    monkeypatch.setattr(builder, "read_lock", lambda *_: None)
    notebook = tmp_path / "locked.ipynb"
    builder.build(lock, notebook, hashlib.sha256(lock.read_bytes()).hexdigest())
    result = {}
    for cell in json.loads(notebook.read_bytes())["cells"]:
        if cell["cell_type"] == "code":
            code = "".join(cell["source"]).replace("/kaggle/working/c3_locked_final", tmp_path.as_posix())
            code = code.replace("/kaggle/input", (tmp_path / "mount").as_posix())
            result[cell["id"]] = compile(code, cell["id"], "exec")
    return result


def test_download_publishes_only_verified_bytes(cells, tmp_path, monkeypatch):
    ns = {}
    for key in ("source", "setup"):
        exec(cells[key], ns)
    remote = "https://snap.stanford.edu/ogb/data/linkproppred/biokg.zip"

    class Response(io.BytesIO):
        def geturl(self):
            return remote

    monkeypatch.setattr(ns["urllib"].request, "urlopen", lambda *args, **kwargs: Response(b"wrong"))
    archive = tmp_path / "biokg.zip"
    expected = hashlib.sha256(b"right").hexdigest()
    with pytest.raises(ValueError, match="SHA-256"):
        ns["download_archive"](archive, expected)
    assert not archive.exists()
    partial, = tmp_path.glob("*.partial")
    assert partial.read_bytes() == b"wrong"
    monkeypatch.setattr(ns["urllib"].request, "urlopen", lambda *args, **kwargs: Response(b"right"))
    ns["download_archive"](archive, expected)
    assert archive.read_bytes() == b"right"
    assert partial.read_bytes() == b"wrong"


def test_export_recovers_without_rescoring(cells, tmp_path, monkeypatch):
    ns = {}
    for key in ("source", "setup"):
        exec(cells[key], ns)
    monkeypatch.setattr(ns["subprocess"], "run", lambda *args, **kwargs: pytest.fail("unexpected scorer"))
    out = tmp_path / "locked_test"
    out.mkdir()
    (out / "attempt.json").write_text(json.dumps({"lock_sha256": ns["LOCK_SHA256"]}))
    with pytest.raises(ValueError, match="completed"):
        exec(cells["export"], ns)
    assert not (tmp_path / "locked_test_results.zip").exists()
    summary = {"stage": "locked_final_test", "split": "test"}
    for name in ("test_rank_times_two.npy", "test_matched_candidates.npy", "test_queries.csv"):
        (out / name).write_bytes(name.encode())
        summary[name + "_sha256"] = hashlib.sha256(name.encode()).hexdigest()
    for name in ("test.pt", "data_gates.json", "test_metrics.csv", "test_coverage.csv", "balance.csv"):
        (out / name).write_bytes(name.encode())
    (out / "summary.json").write_text(json.dumps(summary))
    exec(cells["export"], ns)
    with zipfile.ZipFile(tmp_path / "locked_test_results.zip") as transfer:
        assert transfer.read("protocol.lock.json") == b"{}"
        assert "test_metrics.csv" in transfer.namelist()
        assert "test_matched_candidates.npy" not in transfer.namelist()
        assert "test.pt" not in transfer.namelist()


def test_runtime_and_disk_precede_archive_access(cells, tmp_path, monkeypatch):
    ns = {}
    for key in ("source", "setup"):
        exec(cells[key], ns)
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                                                  get_device_name=lambda _: "Tesla T4"),
                            version=SimpleNamespace(cuda="13.0"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(ns["importlib"].metadata, "version", lambda _: "1.3.6")
    monkeypatch.setattr(ns["platform"], "python_version", lambda: "3.13.16")
    ns["PROTOCOL"]["environment_sha256"] = "wrong"
    with pytest.raises(ValueError, match="frozen environment"):
        exec(cells["runtime"], ns)
    assert not list(tmp_path.glob("source_*"))
    torch.cuda.get_device_name = lambda _: "NVIDIA P100"
    with pytest.raises(RuntimeError, match="Tesla T4"):
        exec(cells["runtime"], ns)
    mount = tmp_path / "mount"
    members = ["keys.npy", "biokg/split/random/train.pt", "biokg/split/random/valid.pt"]
    members += [f"job_{i}/{f}" for i in range(9) for f in ("training_contract.json", "scoring_checkpoint.pt")]
    for name in members:
        path = mount / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    monkeypatch.setattr(ns["shutil"], "disk_usage", lambda _: SimpleNamespace(free=1))
    ns["download_archive"] = lambda *_: pytest.fail("archive access before disk validation")
    with pytest.raises(OSError, match="9.00 GB free"):
        exec(cells["inputs"], ns)


def test_interrupted_attempt_reserves_workspace(cells, tmp_path, monkeypatch):
    ns = {}
    for key in ("source", "setup"):
        exec(cells[key], ns)
    ns.update(src=tmp_path, lock=tmp_path / "lock.json", inputs=tmp_path, archive=tmp_path / "unused.zip")
    calls = []

    def interrupted(command, **kwargs):
        calls.append(command)
        raise InterruptedError

    monkeypatch.setattr(ns["subprocess"], "run", interrupted)
    with pytest.raises(InterruptedError):
        exec(cells["score"], ns)
    with pytest.raises(RuntimeError, match="attempt exists"):
        exec(cells["score"], ns)
    assert len(calls) == 1
    assert json.loads((tmp_path / "locked_test_claim.json").read_bytes())["lock_sha256"] == ns["LOCK_SHA256"]

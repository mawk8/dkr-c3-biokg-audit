"""Generate the standalone Kaggle compute probe from the reviewed pilot notebook."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks/C3_Kaggle_Baselines_and_Pilot_EN.ipynb"
SETTINGS = {
    "MODE": "pilot", "ALLOW_DOWNLOAD": True, "ALLOW_OGB_INSTALL": True,
    "PILOT_MODEL": "transe", "PILOT_DIM": 400, "PILOT_STEPS": 550,
    "PILOT_BATCH": 512, "PILOT_NEGATIVES": 64, "PILOT_SEED": 101,
    "PILOT_LR": 0.001, "PILOT_CHECKPOINT_KIND": "last",
    "MAX_VALID_PER_RELATION": 200, "PILOT_VALIDATION_EVERY": 550,
    "H3_FULL_SELECTION": False, "PILOT_CHECKPOINT_EVERY": None,
    "PILOT_EVALUATE_INITIAL": False,
}


def build(destination):
    notebook = json.loads(SOURCE.read_bytes())
    config, = (cell for cell in notebook["cells"] if "MODE = " in cell["source"]
               and "PILOT_STEPS = " in cell["source"] and cell["cell_type"] == "code")
    lines = config["source"].splitlines(keepends=True)
    for key, value in SETTINGS.items():
        pos, = (i for i, line in enumerate(lines) if line.startswith(key + " = "))
        lines[pos] = f"{key} = {value!r}\n"
    pos, = (i for i, line in enumerate(lines) if line.startswith("WORKSPACE = "))
    lines[pos] = 'WORKSPACE = Path("/kaggle/working/c3_compute_probe")\n'
    config["source"] = "from time import perf_counter\nprobe_started = perf_counter()\n" + "".join(lines)
    cell, = (c for c in notebook["cells"] if c["source"].startswith("EXPORT_PATH = None"))
    cell["source"] = cell["source"].replace("    EXPORT_PATH = export_run(RUN_DIR)", """    import zipfile
    import json
    export_started = perf_counter()
    EXPORT_PATH = export_run(RUN_DIR)
    timing = {
        "completed_steps": TRAIN_RESULT["completed_steps"],
        "export_seconds": perf_counter() - export_started,
        "notebook_wall_seconds_through_export": perf_counter() - probe_started,
        "archive_bytes_before_timing_record": EXPORT_PATH.stat().st_size,
    }
    with zipfile.ZipFile(EXPORT_PATH, "a") as archive:
        archive.writestr(RUN_DIR.name + "/budget_export_timing.json", json.dumps(timing, indent=2))""")
    for c in notebook["cells"]:
        if c["cell_type"] == "code":
            compile(c["source"], SOURCE.name, "exec")
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(notebook, stream, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new .ipynb path")
    build(parser.parse_args().output)

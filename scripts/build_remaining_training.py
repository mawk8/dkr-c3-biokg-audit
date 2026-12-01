"""Generate three ready-to-import Kaggle notebooks after the completed ComplEx/101 run."""
import argparse
import json
from pathlib import Path

from build_validation_series import EXECUTION, ROOT


GROUPS = ((1, 2), (3, 4, 5), (6, 7, 8))

LOOP = '''    import zipfile
    transfers = []
    for position, index in enumerate(JOB_INDICES):
        # First job reserves the dataset/cache and one training. Subsequent
        # jobs reuse that same workspace and need only incremental storage.
        fresh_gb = BUDGET["min_disk_free_bytes"][disk_key] / 1e9
        job_run, transfer = run_job(
            MODE, index, WORKSPACE, Path(DATA_INPUT) if DATA_INPUT else None,
            ALLOW_DATA_DOWNLOAD, [], None, DECISION, fresh_gb if position == 0 else 4.0,
            SOURCE_SHA256, SESSION_STARTED if position == 0 else perf_counter())
        transfers.append((index, transfer))
        print("Completed training job", index, transfer)
    group_output = WORKSPACE.parent / f"C3_jobs_{JOB_INDICES[0]}_{JOB_INDICES[-1]}_{time.time_ns()}.zip"
    with zipfile.ZipFile(group_output, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as grouped:
        for index, transfer in transfers:
            grouped.write(transfer, arcname=f"job_{index}.zip")
    print("Download the group transfer:", group_output)
'''


def build_group(source, jobs):
    notebook = json.loads(source.read_bytes())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    if cells["run"]["source"] != EXECUTION:
        raise ValueError("Standalone notebook and generator differ")
    settings = cells["settings"]["source"].splitlines()
    parameters = {"MODE": "'train'", "TRAIN_JOB_INDEX": str(jobs[0]),
                  "ALLOW_DATA_DOWNLOAD": "True", "ALLOW_OGB_INSTALL": "True"}
    for name, value in parameters.items():
        pos, = (i for i, line in enumerate(settings) if line.startswith(name + " = "))
        settings[pos] = f"{name} = {value}"
    cells["settings"]["source"] = "\n".join(settings) + f"\nJOB_INDICES = {jobs!r}\n"
    cells["intro"]["source"] = (
        f"# C3 training jobs {jobs}\n\n"
        "Use a private T4 notebook with Internet enabled. Run all cells once in a fresh version. "
        "Weights and full histories remain in the saved output. Download the printed group ZIP."
    )
    initial, marker, _ = EXECUTION.partition("    RUN_DIR, TRANSFER_ZIP = run_job(")
    if not marker:
        raise ValueError("Training dispatch changed")
    cells["run"]["source"] = initial + LOOP
    for cell in cells.values():
        if cell["cell_type"] == "code":
            compile(cell["source"], cell["id"], "exec")
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    dest = parser.parse_args().destination
    dest.mkdir(parents=True, exist_ok=True)
    for jobs in GROUPS:
        notebook = build_group(ROOT / "notebooks/C3_Kaggle_Validation_Series.ipynb", jobs)
        with (dest / f"C3_train_jobs_{jobs[0]}_{jobs[-1]}.ipynb").open("x", encoding="utf-8") as f:
            json.dump(notebook, f, ensure_ascii=False, indent=1)

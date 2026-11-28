# Reproducing the validation experiments

Run commands from the repository root. The [README](../README.md#reproduce-the-baseline-results) gives the installation, test and baseline commands.

## Data and outputs

The baseline command downloads ogbl-biokg once. To use a trusted local OGB copy, replace `--download` with `--input-dir PATH`. The selected folder (or its `biokg/` subfolder) must contain `split/random/train.pt`, `valid.pt` and `test.pt`. The original split files use pickle. Evaluation uses test positives solely to filter known positives from generated candidates. A train/valid-only baseline ablation is available through `--no-test-filter`.

The quick audit uses row seed 71, candidate seed 2024 and 1,000 cluster-bootstrap resamples. It writes tables and a figure under the supplied output path, and per-query records under `work/runs/`. Use a fresh output directory for each run. The [archived quick run](../results/quick/run_info.json) took 467 seconds on Windows with Python 3.13.14. The pinned CPU environment was originally verified on Linux with Python 3.14.

## Run the paired pilot

1. Import the [Kaggle notebook](../notebooks/C3_Kaggle_Baselines_and_Pilot_EN.ipynb). Enable GPU and Internet. Set `MODE = "pilot"`, `ALLOW_DOWNLOAD = True`, `ALLOW_OGB_INSTALL = True`, `PILOT_CHECKPOINT_KIND = "last"` and `H3_FULL_SELECTION = False`.
2. Run once with `PILOT_MODEL = "head_blind"` and once with `PILOT_MODEL = "complex"`. Keep seed 101, 500 updates and the same remaining settings. After each run confirm 500 completed steps and download its results ZIP before closing the session.
3. Extract each `scoring_checkpoint.pt` under a distinct name. With the original dataset available, score both exports together:

```bash
python scripts/run_h3.py --pilot --max-per-relation 2 --input-dir /path/to/biokg --checkpoint work/complex_101.pt --checkpoint work/head_blind_101.pt
```

Read `summary.json` for the paired estimate, interval and runtime, `coverage.csv` for exclusions, and `averaged_per_query.csv` for the values entering the interval. Inspect the training loss, time and memory before planning repeated runs.

## Full validation protocol

The historical frequency-matched table uses a window of 500 around the answer's frequency rank. H3 uses a separate protocol. After filtering known positives, it forms a pool of the nearest 1,000 eligible entities for each query, breaking distance ties with a fixed hash. Candidate seeds 311, 312 and 313 each draw 500 distinct alternatives. A query direction enters the primary comparison only when a full pool is available.

Full validation requires two models and three training seeds (101, 202 and 303). In the notebook set `H3_FULL_SELECTION = True` and `PILOT_CHECKPOINT_KIND = "best"`. Each run must finish the common budget S. Selection uses official candidates, up to 200 triples per relation (seed 71), every max(1000, S // 5) updates and at S. The earliest checkpoint reaching the highest MRR wins. Its export records the selection history and the completed final checkpoint's hash.

Use `scripts/run_h3.py --full-validation` with six `--checkpoint PATH` arguments and the same data source. The program averages ComplEx-minus-HeadBlind differences within each query across training and candidate seeds before computing the cluster-bootstrap interval. The archive currently contains single-seed official pilot scores. Full validation and locked final-test results remain pending.

## Other entry points

- To evaluate a single saved scorer alongside the baseline ladder on an already prepared dataset, run `python scripts/run_audit.py --checkpoint work/scoring_checkpoint.pt`.
- To convert an older trusted snapshot, run `python scripts/export_scoring_checkpoint.py work/best.pt work/scoring_checkpoint.pt --original-run work/original-run`. Supply `--completed-checkpoint work/last.pt` for selected-best completion evidence.
- To rebuild the [English report](Validation_Report.pdf) from the committed evidence and tables, install ReportLab in the report-building environment and run `python scripts/build_validation_report.py`.

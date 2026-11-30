# Reproducing the validation experiments

Run repository commands from the root. The [README](../README.md#reproduce-the-baseline-results) gives the installation, tests, and baseline commands.

## Data and outputs

The baseline command downloads ogbl-biokg. To reuse a trusted local OGB copy, replace `--download` with `--input-dir PATH`. The selected folder (or its `biokg/` or `ogbl_biokg/` subfolder) must contain `train.pt` and `valid.pt` under `split/random/`, along with `test.pt` there when using test-positive filtering. The original split files use pickle. The standalone baseline and H3 commands use test positives solely to filter known positives from generated candidates. The baseline command supports a train/valid-only filtering ablation through `--no-test-filter`.

The quick audit uses row seed 71, candidate seed 2024, and 1,000 bootstrap resamples clustered by relation and endpoint pair, with endpoint order ignored for same-type relations. It compares official alternatives with two frequency-based procedures, one using a window of 500 around the answer’s training-frequency rank and the other using training-frequency bins. The command writes aggregate outputs under the supplied output path and per-query records under `work/runs/`. Use a fresh output directory. The [archived quick run](../results/quick/run_info.json) took 467 seconds on Windows with Python 3.13.14. The pinned CPU environment was originally verified on Linux with Python 3.14.

## Run the Kaggle notebook

Import the [English Kaggle notebook](../notebooks/C3_Kaggle_Baselines_and_Pilot_EN.ipynb). Its default `prepare_only` mode leaves the experiment inactive. For the official-candidate baselines set `MODE = "baselines"`. For training set `MODE = "pilot"` and enable GPU. The pilot uses `cuda:0` and checks that a CUDA operation succeeds.

Enable Internet and set `ALLOW_DOWNLOAD = True` for the public OGB download. With an attached dataset, set `INPUT_DIR` to the trusted original OGB folder containing `split/random/train.pt` and `valid.pt`, or to its parent if the OGB folder is named `biokg` or `ogbl_biokg`. The notebook reads train and validation. Its optional installation step, controlled by `ALLOW_OGB_INSTALL`, installs exactly `ogb==1.3.6` without dependencies when the required version is absent. It uses Kaggle’s Torch.

The notebook contains its own source bundle. If an older revision has already written different source to the notebook workspace, choose a fresh `WORKSPACE` and restart the kernel before running. Retrieve the ZIP at the path printed by the final cell through Kaggle’s Output/files panel. Save the notebook version if the session requires it to retain output files. The ZIP records the source hashes, configuration, environment, query IDs, audit, and scores. Pilot exports also contain timing, memory, and a scoring checkpoint.

## Run the paired pilot

1. In Kaggle set `MODE = "pilot"`, `PILOT_CHECKPOINT_KIND = "last"`, and `H3_FULL_SELECTION = False`.
2. Run once with `PILOT_MODEL = "head_blind"` and once with `PILOT_MODEL = "complex"`. Keep seed 101, 500 updates, and the remaining settings fixed. Confirm 500 completed updates in each run and retrieve each ZIP.
3. Extract each `scoring_checkpoint.pt` under a distinct name. With the original dataset available, score both exports together.

```bash
python scripts/run_h3.py --pilot --max-per-relation 2 --input-dir /path/to/biokg --checkpoint work/complex_101.pt --checkpoint work/head_blind_101.pt
```

Read `summary.json` for the paired estimate, interval, and runtime, `coverage.csv` for exclusions, and `averaged_per_query.csv` for the query-level values entering the interval. The [recorded H3 pilot](../results/h3_pilot) used this two-triples-per-relation cap. All 204 selected query directions had a full pool. The paired interval is conditional on the two seed-101 checkpoints and the three candidate draws. The notebook’s default validation sample is larger. The [verified official-candidate results](../results/official_pilot_audit.csv) use that 1,926-query sample.

## Full validation protocol

After filtering known positives, H3 forms a pool of the nearest 1,000 eligible entities for each query in normalized training-frequency rank, breaking distance ties with a fixed hash. Candidate seeds 311, 312, and 313 each draw 500 distinct alternatives. The primary comparison includes query directions with a full pool. Both models use the same queries and candidates. The official comparison on that same cohort helps distinguish candidate-pool effects from changes in which queries qualify.

Full validation requires two models and three training seeds (101, 202, and 303). In the notebook set `H3_FULL_SELECTION = True` and `PILOT_CHECKPOINT_KIND = "best"`. Each run must finish the common budget S. Selection uses official candidates and up to 200 triples per relation (seed 71), evaluated every `max(1000, S // 5)` updates and at S. The earliest checkpoint reaching the highest MRR wins. Its export records the selection history and the completed final checkpoint’s hash.

Use `scripts/run_h3.py --full-validation` with six `--checkpoint PATH` arguments and the same data source. The program averages ComplEx-minus-HeadBlind differences within each query across training and candidate seeds before computing the cluster-bootstrap interval. Full validation and locked final-test results remain pending.

## Other entry points

- To evaluate a saved scorer alongside the baseline ladder on an already prepared dataset, run `python scripts/run_audit.py --checkpoint work/scoring_checkpoint.pt`.
- To convert an older trusted snapshot, run `python scripts/export_scoring_checkpoint.py work/best.pt work/scoring_checkpoint.pt --original-run work/original-run`. Supply `--completed-checkpoint work/last.pt` for selected-best completion evidence.
- To rebuild the [English report](Validation_Report.pdf) from the committed evidence and tables, install ReportLab in the report-building environment and run `python scripts/build_validation_report.py`.
- To rebuild the README figures from the committed aggregate files, install matplotlib in the report-building environment and run `python scripts/plot_readme.py`.

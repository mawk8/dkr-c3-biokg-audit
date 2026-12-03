# Reproducing the validation experiments

Run commands from the repository root. Install the pinned CPU requirements in a fresh environment with `python -m pip install -r requirements.txt`. For Kaggle, use the standalone notebook with the recorded T4 software environment.

## Verify the held-out headline on CPU

Run `python scripts/reproduce_headline.py` with NumPy installed. The committed input contains a query count and a sum of paired reciprocal-rank differences for each relation/entity-pair cluster, in the same order used by the frozen bootstrap. The offline check recomputes the main estimate and interval. The rank-level audit below also checks identities, candidate hashes and individual ranks and regenerates these cluster totals.

Matching draws alternatives close to the answer in training-frequency rank. Residual count differences remain, as the matched test CountPrior MRR of 0.1167 shows. The introductory shorthand in the frozen sampler source overstates the strength of this control.

## Inspect or rebuild the full result

The [audited tables](../results/full_validation) and [frequency and reverse-edge summaries](../results/validation_strata) are small enough to read directly. Regenerate the six-page report and figure with `python scripts/build_full_validation_report.py`.

For independent recomputation from the private full-validation score transfer, run the commands below with the actual ZIP path. Use fresh output directories. The second command requires the verified train/validation cache in `work` used during the project.

```bash
python scripts/audit_full_validation.py SCORE_TRANSFER.zip work/verified-full
python scripts/summarize_validation_strata.py SCORE_TRANSFER.zip --workspace work --out work/verified-strata
python -m pytest -q tests
```

The transfer contains per-query ranks, candidate diagnostics and hashes. Raw frequency-matched candidate arrays are retained separately in the saved Kaggle output. The audit checks the recorded input fingerprints across all nine models. Regeneration from the compact Git tables does not require the transfer.

## December validation series

The completed series used nine T4 jobs of 50,000 updates followed by one shared validation job. The account holder reported 24.4 hours available before training. The notebook starts disabled. The following instructions describe how it was run. [Decision](../configs/validation_decision.json) · [Budget](../results/compute_budget/README.md)

1. Open the [December validation notebook](../notebooks/C3_Kaggle_Validation_Series.ipynb). To rebuild it into a new file, run `python scripts/build_validation_series.py C3_validation_copy.ipynb`. The decision can be reproduced offline with `python scripts/forecast_budget.py --quota-hours 24.4`.
2. Prepare the trusted public train/valid Kaggle input or enable the notebook's explicit dataset download. Use T4 and the same notebook revision throughout. Save each job as a private notebook version so outputs remain available once the session ends. The forecast assumes at least 12 decimal GB of scratch space per training session and 22 GB for scoring.
3. For each training session choose `MODE = "train"` and one `TRAIN_JOB_INDEX` from 0 to 8. For each seed (101, 202, 303), the jobs run in the order ComplEx, HeadBlind, TransE. Preserve the initial quota setting for the whole series. Save the printed transfer ZIP and the raw training directory with best/last states from each output. Use the recorded session times to check the remaining forecast.
4. In one evaluation session set `MODE = "score"`. Set `SCORE_INPUTS` to all nine private training transfers and `MATCHED_MASK_PATH` to the previous audit's verified `keys.npy`. The SHA-256 is `49dd1b6abd48b438c9949f64a62b42593ceb17a4f719688c3b401d1449b611a8`. This precomputed filter is supplied only to the candidate builder. The evaluator verifies the dataset, weights, selection history, batch streams and query/candidate fingerprints.
5. Download the score ZIP and the three raw candidate arrays from the retained output. Keep all ZIPs, candidate files, per-query evidence, logs and weights locally under the project results directory. Publish compact aggregates only. Read `summary.json` for paired differences and uncertainty, `per_seed.csv` and `model_metrics.csv` for the nine models and draws, and `coverage.csv` for omissions by relation, direction, frequency and reverse-edge stratum.

## Held-out release

[Portable scoring checkpoints (Google Drive)](https://drive.google.com/file/d/1OZDj5aFGywLFO8ddyrzj-X65f8w_Wih0/view?usp=sharing) include the nine validation-selected weights, their manifest and the approved protocol. The Kaggle input used by the scoring notebook is [dkr project weights for the models](https://www.kaggle.com/datasets/mawk78/dkr-temprory-dataset/data).

The [approved protocol](../configs/protocol.lock.json) binds the evaluator, nine checkpoints, runtime, data identities, frequency boundaries and H3 analysis. Its scientific fields match the [pending record](../configs/protocol.pending.json). The single held-out run has now returned. Recheck the saved outputs offline using the command below.

```bash
python scripts/audit_locked_transfer.py locked_test_results.zip test_matched_candidates.npy --output work/locked-audit
python scripts/plot_locked_results.py
```

The plot uses the committed audited tables. The reproduction commands below document how the completed release was prepared.

To reproduce the private notebook, run `python scripts/build_locked_notebook.py configs/protocol.lock.json C3_locked.ipynb --lock-sha256 34e7f0e154c4edf68e69537655df69f7a21b109f15c3a3564bdb8de0bd443755`. Use the existing private validation input, T4 and Internet. Record the private version and available quota before starting. Retain the one attempt, its ZIP and the separate matched candidate arrays. If only export fails after scoring, recover from the same workspace using Source, Setup and Export. Review any interrupted scoring attempt before starting another session.

## Historical baseline data and outputs

The November pilot notebooks, sample sizes and tuning decisions are documented in [pilot history](pilot_history.md). The six-page full-validation report uses the December tables.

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

## Earlier two-model H3 entry point

After filtering known positives, H3 forms a pool of the nearest 1,000 eligible entities for each query in normalized training-frequency rank, breaking distance ties with a fixed hash. Candidate seeds 311, 312, and 313 each draw 500 distinct alternatives. The primary comparison includes query directions with a full pool. Both models use the same queries and candidates. The official comparison on that same cohort helps distinguish candidate-pool effects from changes in which queries qualify.

The earlier two-model H3 entry point requires two models and three training seeds (101, 202, and 303). In the notebook set `H3_FULL_SELECTION = True` and `PILOT_CHECKPOINT_KIND = "best"`. Each run must finish the common budget S. Selection uses official candidates and up to 200 triples per relation (seed 71), evaluated every `max(1000, S // 5)` updates and at S. The earliest checkpoint reaching the highest MRR wins. Its export records the selection history and the completed final checkpoint’s hash.

Use `scripts/run_h3.py --full-validation` with six `--checkpoint PATH` arguments and the same data source. The program averages ComplEx-minus-HeadBlind differences within each query across training and candidate seeds before computing the cluster-bootstrap interval. For the completed nine-model validation grid, see the [audited full results](../results/full_validation/verified_summary.json).

## Other entry points

- To evaluate a saved scorer alongside the baseline ladder on an already prepared dataset, run `python scripts/run_audit.py --checkpoint work/scoring_checkpoint.pt`.
- To convert an older trusted snapshot, run `python scripts/export_scoring_checkpoint.py work/best.pt work/scoring_checkpoint.pt --original-run work/original-run`. Supply `--completed-checkpoint work/last.pt` for selected-best completion evidence.
- To rebuild the [English report](Validation_Report.pdf) from the committed evidence and tables, install ReportLab in the report-building environment and run `python scripts/build_validation_report.py`.
- To rebuild the README figures from the committed aggregate files, install matplotlib in the report-building environment and run `python scripts/plot_readme.py`.

## Choosing a training budget

At batch size 256, 500 updates draw 128,000 positive examples with replacement, about 2.7% of the number of training triples. On the same validation queries, HeadBlind MRR rose from 0.2851 at update 250 to 0.3606 at 500. ComplEx rose from 0.0147 to 0.0154. Its 11 logged minibatch losses ranged from 0.69235 to 0.69381, around the zero-logit reference of ln(2). Each loss describes a different minibatch. A fixed two-pair synthetic check put all four positive answers first and reduced ComplEx loss from 0.6950 to 0.0027. This checks scores, gradients and optimizer updates in a tiny controlled case. [Diagnostics](../results/h3_pilot/learning_diagnostics.json)

Both 5,000-update budget pilots completed with dimension 400, batch 512, seed 101 and learning rate 0.001. Official selection histories and matched pilot results are in the [budget comparison](../results/h3_pilot_5000). The subsequent TransE T4 probe is complete. [Current plan](PLAN.md)

The December forecast includes all nine runs, shared candidate preparation, full validation and export. The held-out evaluation has its own later freeze and authorization.

One local CPU measurement prepared all 2,000 stratified validation queries in 5.006 seconds after loading the cache, constructing train statistics and loading the positive filter. This measures candidate generation only. [Timing and environment](../results/h3_pilot/candidate_preparation_timing.json)

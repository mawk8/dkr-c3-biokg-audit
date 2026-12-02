# Popularity, Leakage, or Structure?

**Team 7 · Biomedical link prediction on ogbl-biokg · Full validation, December 1, 2026**

Does knowing one endpoint of a link help predict the other when the alternatives occur about as often as the answer? On **325,772 validation queries**, ComplEx ranked the answer higher on average than HeadBlind. Their paired difference was **+0.3709 MRR** with a 95% cluster-bootstrap interval of **[+0.3690, +0.3729]**. All nine trainings reached 50,000 updates. Held-out test evaluation is pending.

[Course paper in NeurIPS style (validation draft)](docs/neurips/C3_BioKG_NeurIPS_Validation.pdf) · [Detailed validation report](docs/Full_Validation_Report.pdf) · [Inspect the audited numbers](results/full_validation/verified_summary.json) · [Reproduce the analysis](docs/reproduction.md)

<a id="compare-complex-and-headblind-directly-h3"></a>

## Full-validation results

| Scorer | Official MRR | Frequency-matched MRR |
|---|---:|---:|
| ComplEx | 0.7240 | 0.4790 |
| TransE | 0.4928 | 0.2657 |
| HeadBlind | 0.3245 | 0.1081 |
| Training count within relation and role | 0.3381 | 0.1163 |

Each of 162,886 triples contributes one head and one tail query. Each query ranks the answer against 500 alternatives of the appropriate type. For the matched protocol, three draws came from the 1,000 eligible entities closest in training-frequency rank. All queries qualified. Matching was imperfect: 66.5% of alternatives had lower counts than the answer. The learned-model values average training seeds 101, 202 and 303. The paired interval describes variation across query clusters for these fixed weights and draws. [Model metrics](results/full_validation/model_means.csv) · [Frequency and reverse-edge analysis](results/validation_strata/summary.json)

![Official and frequency-matched mean reciprocal rank for three trained models](results/full_validation/validation_mrr.png)

No exact reverse training edge was available for the answer on any of the 201,006 applicable same-type query directions. This prevents estimation of the proposed reverse-availability interaction. The endpoint-aware comparison measures a difference between two model families. Other graph shortcuts and recording biases remain possible.

## Find what you need

| Task | Start here |
|---|---|
| Explain the research question and limitations | [Full validation report](docs/Full_Validation_Report.pdf) · [Eight-minute talk notes in Russian](docs/defense_ru.md) |
| Check training consistency, per-seed effects and coverage | [Batch fingerprints](results/compute_budget/batch_streams.json) · [Paired differences](results/full_validation/delta_by_draw.csv) · [Coverage](results/full_validation/coverage.csv) |
| Recreate the nine-run Kaggle experiment | [Validation notebook](notebooks/C3_Kaggle_Validation_Series.ipynb) · [Instructions](docs/reproduction.md#december-validation-series) |
| Understand the compute decision and next milestone | [Decision and plan](docs/PLAN.md) · [Budget](results/compute_budget/README.md) |
| Review implementation and checks | [Scorers and evaluation](src/biokg_audit) · [Scripts](scripts) · [Tests](tests) |
| Trace earlier results or the original proposal | [Pilot history](docs/pilot_history.md) · [Proposal](docs/archive/proposal.pdf) · [Original evidence](evidence) |

<a id="reproduce-the-baseline-results"></a>

## Rebuild the report

From a clean checkout with the repository dependencies installed, the report uses the compact tables already in Git.

```bash
python scripts/build_full_validation_report.py
python -m pytest -q tests
```

**Contribution and AI use.** The team ran the Kaggle jobs and designed an audit of candidate selection, endpoint dependence and reverse lookup. OGB supplies the dataset and reference evaluator. The model implementations follow the published TransE and ComplEx formulations. Codex assisted with code, verification and writing. The team is responsible for interpreting and presenting the results. [Methods and sources](docs/Full_Validation_Report.pdf)

# 🧬 Popularity, Leakage, or Structure?

**Team 7 · A biomedical link-prediction audit on OGB BioKG**

When ranking possible side effects of a drug, how much can a model learn just from how often each answer occurs? We compared ComplEx with HeadBlind, which ignores the known endpoint, while holding the queries and candidate lists fixed.

**On the locked test, ComplEx led HeadBlind by +0.3711 MRR** with frequency-matched alternatives (paired 95% cluster-bootstrap interval **[+0.3690, +0.3730]**). All **325,740** query directions qualified. The gap was positive for each of three training seeds.

[📄 Final NeurIPS course paper](docs/neurips/C3_BioKG_Final_Report.pdf) · [📊 Verified results](results/locked_test/verified_summary.json) · [🧪 Reproduction guide](docs/reproduction.md)

<a id="compare-complex-and-headblind-directly-h3"></a>

## 📈 What changed when the alternatives were matched?

![Held-out official and matched MRR by scorer, and paired ComplEx gains across four training-frequency groups](results/locked_test/heldout_overview.png)

| Scorer | Official test MRR | Frequency-matched test MRR |
|:--|--:|--:|
| ComplEx | **0.7236** | **0.4795** |
| TransE | 0.4932 | 0.2654 |
| HeadBlind | 0.3244 | 0.1084 |
| CountPrior (training frequency) | 0.3381 | 0.1167 |

Each query ranks one recorded answer against 500 alternatives of the correct type. The matched protocol draws 500 from the 1,000 eligible entities closest to the answer in training-frequency rank. Numbers in parentheses in the chart are query counts. Learned scores average three training seeds; matched scores also average three candidate draws. [All scorers, Hits and macro-MRR](results/locked_test/metrics_by_draw.csv) · [Frequency groups and directions](results/locked_test/delta_by_stratum.csv)

## 🔬 What can we conclude?

- **The gap held up on unseen queries.** Matched ComplEx minus HeadBlind was +0.3709 on validation and +0.3711 on test. Held-out training-seed gaps were +0.3720, +0.3681 and +0.3732. The interval describes query-cluster variation for the selected weights and candidate draws. [Paired test results](results/locked_test/verified_summary.json) · [Validation audit](results/full_validation/verified_summary.json)
- **The advantage varies by relation.** With equal weight per relation and prediction direction, the matched gap is +0.0839. Pooling both directions, the point estimates favor ComplEx for 20 of 51 relations and HeadBlind for 31. [Relation-level differences](results/locked_test/delta_by_stratum.csv)
- **Popularity still matters.** The simple count prior fell from 0.3381 to 0.1167 MRR on test. Matching uses proximity in frequency rank, which can leave sizeable count differences. The two learned scorers also differ in their scoring functions, so the gap does not isolate a causal effect of endpoint access.
- **The reverse-edge comparison had an empty group.** Zero of 201,028 applicable held-out query directions had the exact reversed answer triple in training. Other paths through the graph remain possible. [Coverage by stratum](results/locked_test/coverage.csv)

## Model weights

[Download the nine selected checkpoints from Google Drive](https://drive.google.com/file/d/1OZDj5aFGywLFO8ddyrzj-X65f8w_Wih0/view?usp=sharing) · [Kaggle dataset: dkr project weights for the models](https://www.kaggle.com/datasets/mawk78/dkr-temprory-dataset/data). The weights ZIP includes a manifest with each training seed, selected step and SHA-256. The offline main-result check below uses only the included cluster totals.

## 🗂 Explore the project

| If you want to… | Open |
|:--|:--|
| Read the paper or explain it | [Final PDF](docs/neurips/C3_BioKG_Final_Report.pdf) · [LaTeX source](docs/neurips/main.tex) |
| Check the numbers | [Results index](results/README.md) · [Saved-rank audit](scripts/audit_locked_transfer.py) |
| Inspect the experiment | [Frozen protocol](configs/protocol.lock.json) · [Training budget](results/compute_budget/README.md) · [Implementation](src/biokg_audit) |
| Trace the project history | [Validation pilots](docs/pilot_history.md) · [Original proposal](docs/archive/proposal.pdf) |

<a id="reproduce-the-baseline-results"></a>

## 🧪 Reproduce the main result

After installing NumPy, run this from the repository root on CPU (verified with Python 3.12 and NumPy 1.26.4):

```bash
python scripts/reproduce_headline.py
```

Expected output: **325,740 queries, +0.3711 matched MRR, 95% interval [+0.3690, +0.3730]**. The command computes the mean and 1,000 bootstrap resamples using anonymous cluster totals derived from saved held-out ranks. The submission archive also includes a rank-level reproduction. [Full audit and environment](docs/reproduction.md)

To rebuild the graphics or run the tests in the project environment:

```bash
python scripts/plot_locked_results.py
python -m pytest -q tests
```

**Our contribution.** A controlled candidate comparison, a learned endpoint-blind control, a frequency-matched sampler and an audit of paired query ranks. The team ran the Kaggle experiments. OGB supplied the data and reference evaluator; TransE and ComplEx follow their published formulations. Codex assisted with code, verification and writing. [Methods, limitations and references](docs/neurips/C3_BioKG_Final_Report.pdf)

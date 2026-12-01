# Popularity, Leakage, or Structure?

**Team 7 · A link prediction audit on the ogbl-biokg validation split**

For a missing drug–side-effect link, a frequency baseline gives commonly recorded side effects high scores for every drug. A scorer that ranks candidates solely by their training frequency within the relation and prediction role achieved **0.4782 MRR** with official candidates and **0.1192** with candidates closer to the answer in training frequency. The scorer and the 1,926 validation queries were held fixed.

[Russian project summary (PDF)](docs/Project_Summary_RU.pdf) · [Result tables](results/quick) · [Reproduction guide](docs/reproduction.md) · [Plan to the final evaluation](docs/PLAN.md)

## How candidate choice affects the baseline

**December 1 update.** The pre-training decision fixes 50,000 updates for each of nine T4 runs. The full validation series is forecast to take 6.19 GPU-hours against 24.4 available. [Decision and deadlines](docs/PLAN.md) · [Reproduce the validation series](docs/reproduction.md#december-validation-series)

The audit sampled up to 20 validation triples per relation (963 triples). Each triple supplies two queries, one for the missing head and one for the missing tail. Each query ranks the correct entity alongside 500 type-compatible alternatives. MRR averages the reciprocal rank of the answer. First place contributes 1 and second place contributes ½. Hits@10 is the fraction of answers ranked in the first ten positions.

| Scorer | Official MRR | Official Hits@10 | Nearest-frequency MRR | Nearest-frequency Hits@10 |
|---|---:|---:|---:|---:|
| Random | 0.0166 | 0.0228 | 0.0170 | 0.0208 |
| Overall entity frequency | 0.3816 | 0.7061 | 0.0895 | 0.1771 |
| Frequency within relation and role | 0.4782 | 0.8100 | 0.1192 | 0.2342 |
| Reverse-edge lookup with frequency fallback | 0.4782 | 0.8100 | 0.1192 | 0.2342 |

The paired MRR change for relation/role frequency was **−0.3590** (95% cluster-bootstrap interval **−0.3749 to −0.3432**, resampling relation/entity-pair groups). Matching was partial. On 545 of the 1,926 queries at least a quarter of the alternatives were as frequent as the answer. Across 1,726 queries eligible for the exact reverse-edge check, the training graph contained zero matching reverse edges for the answer. The check swaps the endpoints within the same relation when both endpoints have the same entity type. [Paired differences](results/quick/paired_differences.csv) · [Results by stratum](results/quick/ci_by_stratum.csv)

![Validation MRR with official and nearest-frequency candidates](results/quick/candidate_protocols.png)

<a id="compare-complex-and-headblind-directly-h3"></a>

## Does the known endpoint help? (H3)

HeadBlind learns candidate scores without the known endpoint. ComplEx can condition on it. On the 1,926-query official-candidate cohort, after 500 updates with seed 101, HeadBlind reached **0.3606 MRR and 0.6843 Hits@10** and ComplEx reached **0.0154 MRR and 0.0270 Hits@10**. Both scores were recomputed from per-query Kaggle exports. A 500-update comparison is sensitive to how quickly each model learns. [Verified official-candidate results](results/official_pilot_audit.csv)

The paired H3 pilot rescored these two checkpoints on 204 queries from 102 validation triples. All 204 queries qualified for both protocols. The rank-pool protocol drew 500 alternatives from the 1,000 candidates closest to the answer in training-frequency rank. The table averages the three rank-pool draws.

| Model | Official MRR | Official Hits@10 | Rank-pool MRR | Rank-pool Hits@10 |
|---|---:|---:|---:|---:|
| HeadBlind | 0.3927 | 0.7059 | 0.1247 | 0.2859 |
| ComplEx | 0.0100 | 0.0196 | 0.0118 | 0.0163 |

HeadBlind’s lead narrowed under rank-pool sampling. The paired ComplEx-minus-HeadBlind MRR difference was **−0.1129** (95% cluster-bootstrap interval **−0.1480 to −0.0828**). The interval describes query variability on this cohort for these two checkpoints and three candidate draws. Full validation across training seeds and locked test evaluation remain pending. [H3 results](results/h3_pilot) · [H3 protocol](docs/reproduction.md#run-the-paired-pilot)

![Official and rank-pool validation MRR for HeadBlind and ComplEx on the same 204 queries](results/h3_pilot/model_comparison.png)

### Follow-up after 5,000 updates

Both models trained with seed 101, 400 real dimensions, batch size 512 and 64 negatives. On the 15,536 official queries used to select checkpoints, the best HeadBlind checkpoint (step 4,000) scored 0.4232 MRR and the best ComplEx checkpoint (step 5,000) scored 0.5269. The paired difference was +0.1037 [0.0964, 0.1113] on these selection queries. [Selection metrics](results/h3_pilot_5000/official_selection.json)

![Official selection MRR across training updates for ComplEx and HeadBlind](results/h3_pilot_5000/learning_curve.png)

For a fixed-horizon comparison, we rescored the **last** checkpoint of each model (step 5,000) on the same 204 queries and the same three sets of rank-pool candidates as the earlier H3 pilot. ComplEx scored **0.1828 MRR** and HeadBlind **0.1526**. The paired difference was **+0.0302** (95% cluster-bootstrap interval **−0.0225 to +0.0827**). This interval includes zero. The two pilots also used different dimensions and batch sizes, so the shift in the estimated difference cannot be attributed to training duration alone. Both pilots use one training seed. [Paired results](results/h3_pilot_5000/summary.json) · [Per-draw scores](results/h3_pilot_5000/per_seed.csv)

## Reproduce the baseline results

Run from the repository root in a clean Python environment.

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python scripts/run_audit.py --download --out work/baseline-reproduction
```

## Repository map

| Location | Purpose |
|---|---|
| [src](src/biokg_audit), [scripts](scripts), [tests](tests) | Scoring, candidate sampling, evaluation, and regression tests |
| [notebooks](notebooks), [configs](configs) | Runnable English Kaggle notebook and pilot configuration |
| [results](results) | Metrics, uncertainty, and run metadata |
| [evidence](evidence) | Executed source notebooks and baseline per-query exports |
| [docs](docs) | Project summary, reproduction guide, [historical English report](docs/Validation_Report.pdf), [historical Russian overview](docs/Project_Overview_RU.pdf), and [earlier course submissions](docs/archive) |

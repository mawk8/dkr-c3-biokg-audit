# Popularity, Leakage, or Structure?

**A validation audit of link prediction on ogbl-biokg · Team 7**

Can a model recover a missing link simply by choosing the most frequent answer for that relation? On **1,926 validation queries**, a frequency-only scorer achieved **0.4782 MRR** with the official candidates. When we replaced the alternatives with entities closer to the answer in training frequency, its MRR fell to **0.1192**. The questions and the scorer stayed the same.

[Research report (PDF)](docs/Validation_Report.pdf) · [Result tables](results/quick) · [Reproduction guide](docs/reproduction.md)

## Experiment

We sampled up to 20 validation triples per relation. Each of the 963 triples supplies two queries: predict the head given the tail, or the tail given the head. Each query has 500 alternatives of the correct entity type. MRR averages the reciprocal rank of the correct answer: first place earns 1, second place earns ½.

| Scorer | Official MRR | Frequency-matched MRR |
|---|---:|---:|
| Random | 0.0166 | 0.0170 |
| Overall entity frequency | 0.3816 | 0.0895 |
| Frequency within relation and role | 0.4782 | 0.1192 |
| Reverse-edge lookup with frequency fallback | 0.4782 | 0.1192 |

The paired change for relation/role frequency was **−0.3590** (95% cluster-bootstrap interval **−0.3749 to −0.3432**). This measures sensitivity to the choice of alternatives on the sampled queries. Matching was partial: only 545 queries had at least a quarter of alternatives as frequent as the answer. Among 1,726 queries eligible for reverse-edge lookup, none had the exact reverse training edge. [Paired differences](results/quick/paired_differences.csv) · [Results by stratum](results/quick/ci_by_stratum.csv)

![Validation MRR by training-frequency group under official and nearest-frequency candidate selection](results/quick/mrr_by_frequency.png)

## Reproduce the baseline results

From the repository root in a clean Python environment:

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python scripts/run_audit.py --download --out work/baseline-reproduction
```

## Compare ComplEx and HeadBlind directly (H3)

HeadBlind scores a candidate without using the opposite endpoint. ComplEx can use both endpoints. After 500 updates with one training seed, their official validation MRRs were 0.3606 and 0.0154 respectively. The paired comparison on shared frequency-matched alternatives is still open. The next experiment is a two-model Kaggle pilot with exported weights. [Pilot results](results/pilot_results.csv) · [Pilot instructions](docs/reproduction.md#run-the-paired-pilot)

## Repository map

| Location | Purpose |
|---|---|
| [src](src/biokg_audit), [scripts](scripts), [tests](tests) | Scorers, candidate sampling, evaluation commands and regression tests |
| [notebooks](notebooks), [configs](configs) | Runnable Kaggle notebook and pilot settings |
| [results](results) | Reported metrics, uncertainty estimates and run metadata |
| [evidence](evidence) | Original executed notebooks and baseline per-query exports used to check the numbers |
| [docs](docs) | Current report, reproduction guide and [Russian overview](docs/Project_Overview_RU.pdf). Earlier course submissions are in the [archive](docs/archive). |

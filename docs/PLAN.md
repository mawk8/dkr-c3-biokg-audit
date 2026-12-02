# December 1 decision and path to submission

## December 2 release and submission requirements

The course report uses the official NeurIPS article style. Its main text, including tables and figures, is limited to four pages. Include an abstract, introduction, methodology, results, discussion and conclusion, followed by references. Additional material belongs after the main text. The longer validation PDF remains the technical record of the December 1 analysis.

For the held-out result, report the paired effect, conditional cluster interval, coverage and three seed-specific differences. A positive interval supports a statement about these scorers on these benchmark queries. If the matched cohort is empty, record H3 as unevaluated. Keep the checkpoint selection, candidate protocol and cohort rule fixed. Run one private Kaggle version and retain the attempt record and outputs.

## Current status after the returned Kaggle exports

All nine training jobs completed. The full validation score transfer covers 325,772 queries, all with a full matched pool. An independent rank audit reproduced the paired MRR gap of +0.3709 [0.3690, 0.3729] from 36 per-query score files. The scoring session through export took 38 min 51 s. [Read the current report](Full_Validation_Report.pdf) · [Inspect the audit](../results/full_validation/verified_summary.json)

The [approved held-out protocol](../configs/protocol.lock.json) was reproduced from the reviewed revision on December 2. Its scientific fields match the [pending record](../configs/protocol.pending.json). The private Kaggle test run is complete. The [audit](../results/locked_test/verified_summary.json) reproduced a matched gap of +0.3711 [0.3690, 0.3730] on 325,740 queries. The remaining milestone is the course submission and talk. The [eight-minute outline](defense_ru.md) covers validation and held-out results.

**The common horizon is 50,000 updates.** On December 1 the account holder reported **24 h 24 min free out of 30 h** after the TransE probe. Nine T4 training jobs and one shared full-validation job are forecast to occupy 6.192 GPU-hours. The exact reservation is 7.431 hours with 20% headroom. Training requires separate authorization. [Recorded decision](../configs/validation_decision.json)

| Steps per job | Nine update loops only, GPU-h | Nine training sessions | Shared scoring session | Total open GPU-h | Required quota, rounded up |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.637 | 1.778 | 1.567 | 3.345 | 4.02 |
| 25,000 | 1.592 | 2.846 | 1.567 | 4.413 | 5.30 |
| **50,000** | **3.184** | **4.625** | **1.567** | **6.192** | **7.44** |

The completed TransE T4 probe ran 550 updates. Its steady-state p90 after 50 warm-up updates was 24.87 ms. Evaluation on 15,536 queries took 2.28 s, ZIP creation 36.53 s and notebook start through export 5 min 24 s. The forecast charged CPU work while the GPU session was open, five official validations per job, checkpoint writes, one shared candidate build, up to 36 full scoring passes, paired analysis, file export and a start/finish allowance for each session. [Measurements, assumptions and disk estimates](../results/compute_budget/README.md)

## Frozen validation recipe

Run ComplEx, HeadBlind and TransE at each of 101, 202 and 303 with 400 real dimensions, batch 512, 64 negatives and LR 0.001. Each model sees 25.6 million sampled positive rows per seed. Select the earliest highest official micro-MRR at 10k, 20k, 30k, 40k or 50k on the same seed-71 validation subset. Retain last and selected weights. Ten train batches for each seed were replayed locally before training. Seed 101 exactly reproduced the archived hashes of all three T4 models. [Reference batch hashes](../results/compute_budget/batch_streams.json)

Score both directions of all 162,886 validation triples. Build one type-compatible pool per eligible query and reuse three draws of 500 candidates (seeds 311, 312 and 313). Compare official outcomes on both the full set and the matched cohort. The primary result is ComplEx minus HeadBlind, averaged within query across training seeds and candidate draws, with a paired 1,000-replicate cluster-bootstrap interval. Report per-seed differences, coverage by stratum and TransE scores. A zero-crossing interval is a valid result. [Series instructions](reproduction.md#december-validation-series)

## Deadline and remaining work

- **December 1, after authorization.** Complete the nine training jobs and the separate shared evaluation. Compare actual session times with the forecast and preserve the raw outputs.
- **December 2.** Verify coverage, pairing, per-seed effects, uncertainty and the proposal's frequency and reverse-edge analyses. Validate the separate held-out evaluator on synthetic input, freeze settings and code, then score the held-out split once with authorization. These activities and the final evaluation require their own time allocation.
- **Before noon Moscow time on December 3** (working interpretation of the deadline). Regenerate tables and figures, state limitations and outstanding proposal items, list external code and AI use, and rehearse the eight-minute defense. If results arrive late, report their actual evaluation stage.

The proposal scheduled the three-seed comparison by November 12 and the final week for writing. The project is behind that timetable. Full validation is on the critical path. H1 and H2 are descriptive under the current specification. The extra ComplEx frequency-weighting ablation is deferred. The earlier seed-101 matched pilot gave +0.0302 MRR with a 95% interval of [−0.0225, +0.0827]. [Proposal](archive/proposal.pdf) · [Pilot](../results/h3_pilot_5000/summary.json)

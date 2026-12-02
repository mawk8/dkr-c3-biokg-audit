# Training budget and evaluation protocol

The three models completed all nine training jobs. The common horizon was fixed before the main series using a 20% quota reserve. The tables below record the original forecast. [Decision](../configs/validation_decision.json) · [Test protocol](../configs/protocol.lock.json) · [Held-out results](../results/locked_test/verified_summary.json)

| Steps per job | Nine update loops only, GPU-h | Nine training sessions | Shared scoring session | Total open GPU-h | Required quota, rounded up |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.637 | 1.778 | 1.567 | 3.345 | 4.02 |
| 25,000 | 1.592 | 2.846 | 1.567 | 4.413 | 5.30 |
| **50,000** | **3.184** | **4.625** | **1.567** | **6.192** | **7.44** |

The completed TransE T4 probe ran 550 updates. Its steady-state p90 after 50 warm-up updates was 24.87 ms. Evaluation on 15,536 queries took 2.28 s, ZIP creation 36.53 s and notebook start through export 5 min 24 s. The forecast charged CPU work while the GPU session was open, five official validations per job, checkpoint writes, one shared candidate build, up to 36 full scoring passes, paired analysis, file export and a start/finish allowance for each session. [Measurements, assumptions and disk estimates](../results/compute_budget/README.md)

## Frozen validation recipe

Run ComplEx, HeadBlind and TransE at each of 101, 202 and 303 with 400 real dimensions, batch 512, 64 negatives and LR 0.001. Each model sees 25.6 million sampled positive rows per seed. Select the earliest highest official micro-MRR at 10k, 20k, 30k, 40k or 50k on the same seed-71 validation subset. Retain last and selected weights. Ten train batches for each seed were replayed locally before training. Seed 101 exactly reproduced the archived hashes of all three T4 models. [Reference batch hashes](../results/compute_budget/batch_streams.json)

Score both directions of all 162,886 validation triples. Build one type-compatible pool per eligible query and reuse three draws of 500 candidates (seeds 311, 312 and 313). Compare official outcomes on both the full set and the matched cohort. The primary result is ComplEx minus HeadBlind, averaged within query across training seeds and candidate draws, with a paired 1,000-replicate cluster-bootstrap interval. Report per-seed differences, coverage by stratum and TransE scores. A zero-crossing interval is a valid result. [Series instructions](reproduction.md#december-validation-series)

The primary comparison held training weights and computation settings fixed across the official and frequency-matched evaluations. The proposed extra training-weight ablation would have required a separate ComplEx training series; it was deferred to prioritize the three-seed, common-budget comparison. H1 and H2 are descriptive analyses. [Original proposal](archive/proposal.pdf)

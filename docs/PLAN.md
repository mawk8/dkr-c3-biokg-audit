# Plan to the final evaluation

**November 30 · Planning allowance: approximately 20 remaining Kaggle GPU-hours.** The two 5,000-update pilots are complete. On 204 validation queries with matched candidates, the ComplEx-minus-HeadBlind difference was +0.0302 MRR (95% cluster-bootstrap interval −0.0225 to +0.0827). The estimate covers one training seed. [Pilot results](../results/h3_pilot_5000/summary.json)

| Stage | Action | Evidence needed to advance |
|---|---|---|
| 1. Measure the remaining costs | Run one TransE probe on a free Kaggle T4: 550 updates, dimension 400, batch 512, 64 negatives, seed 101. Score official validation candidates and export the run. | ZIP with 550 completed updates, update timings, peak memory, validation duration, total session and archive-write timings. |
| 2. Fix the main recipe | Forecast training, scheduled validation, candidate generation, checkpoint I/O, export and final scoring. Use the remaining quota **after** the probe. | Choose the largest common horizon among 10k, 25k and 50k for which 1.2 × forecast fits. Record the model set, learning rate, batch size, selection rule, environment and hardware before the main runs. |
| 3. Run the validation matrix | Train ComplEx and HeadBlind at seeds 101, 202 and 303; include TransE at the same seeds for the full project. Use the same budget and verify paired batch hashes. | Six H3 exports, nine learned-model exports for the full matrix. Report per-seed metrics, matched coverage, paired differences and intervals on full validation. |
| 4. Lock and score | Finish the held-out evaluation entry point, verify it on synthetic data and record the locked configuration. Score the test split once. | Frozen code/configuration and test results on identical queries and candidates. |
| 5. Submit | Refresh the report and README, verify the main table from a clean checkout and prepare the eight-minute talk. | Every reported value traces to an export; limitations, external sources and AI use are documented. |

### Run the probe

Generate the standalone notebook with `python scripts/build_compute_probe.py Compute_TransE_T4_550.ipynb`. Import it into Kaggle, enable a free GPU and Internet, run all cells, and download the printed results ZIP. The first 50 updates are warm-up; use the remaining 500 step durations in the final training checkpoint to estimate steady-state p90. The notebook also records evaluation time with per-query output and archive creation time. This run measures cost; it is separate from the three-seed accuracy comparison.

### Current budget evidence

Using measured T4 step p90 for ComplEx and HeadBlind, the six H3 training loops alone cost an estimated **0.43 / 1.07 / 2.15 GPU-hours** at **10k / 25k / 50k** updates. These estimates exclude TransE, evaluation, data loading and file handling. Estimate scoring separately from the number of queries × candidate protocols × checkpoints; include CPU preparation in GPU quota whenever it keeps the GPU session open. Check scratch disk for raw and archived weights. Record actual free quota and disk before starting each batch of runs. [Training measurements](../results/h3_pilot_5000/official_selection.json) · [Candidate preparation benchmark](../results/h3_pilot/candidate_preparation_timing.json)

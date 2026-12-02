# T4 compute forecast

The validation series used three models, three training seeds and one shared scoring session. At 50,000 updates the estimate was 6.192 open GPU-hours, or 7.44 hours after rounding the 20% reserve upward. The available quota at the decision was 24.4 hours. [All scenarios and component costs](forecast.json) · [Recorded decision](../../configs/validation_decision.json)

| Measured component | Observation |
|---|---:|
| ComplEx p90 update time | 30.61 ms |
| HeadBlind p90 update time | 20.94 ms |
| TransE p90, final 500 of 550 updates | 24.87 ms |
| TransE scoring on 15,536 official queries | 2.28 s |
| TransE archive creation | 36.53 s |
| TransE session through export | 323.55 s |
| Local CPU preparation of three draws for 2,000 validation queries | 5.006 s |

The forecast includes ten session starts, host sampling, five official validation checks per training, checkpoint writes, portable exports, shared candidate generation and full scoring. CPU-side work during open GPU sessions counts toward the allowance. Disk estimates were 12 GB per training session and 22 GB for the shared validation job under the original staging layout. The completed probe was excluded from the forecast.

Recalculate all three horizons with `python scripts/forecast_budget.py --quota-hours 24.4`. [TransE probe](transe_t4_550.json) · [Training step measurements](../h3_pilot_5000/official_selection.json) · [Candidate benchmark](../h3_pilot/candidate_preparation_timing.json)

# Result tables

| Scope | Files |
|---|---|
| **Locked test · 325,740 queries** | [Verified paired interval](locked_test/verified_summary.json), [per-model scores](locked_test/model_means.csv), [strata](locked_test/delta_by_stratum.csv), [coverage](locked_test/coverage.csv) |
| **Full validation · 325,772 queries** | [Independent audit](full_validation/verified_summary.json), [MRR and Hits](full_validation/model_means.csv), [paired seed differences](full_validation/delta_by_draw.csv), [coverage](full_validation/coverage.csv) |
| **Full-validation diagnostics** | [Frequency balance by bin](validation_strata/frequency_balance.csv), [relation and role frequencies](validation_strata/h1_relation_role.csv), [reverse-edge support](validation_strata/h2_reverse_support.csv) |
| Compute planning and input checks | [T4 timings and forecast](compute_budget/README.md), [first ten batches per seed](compute_budget/batch_streams.json) |
| Earlier validation pilots · 204 queries | [500 updates](h3_pilot/summary.json), [5,000 updates](h3_pilot_5000/summary.json) |
| Earlier frequency audit · 1,926 queries | [Baseline table](quick/main_table.csv), [pilot official scores](official_pilot_audit.csv) |

The locked test used the nine checkpoints fixed before scoring. The earlier tables are validation results. The full score ZIP and training weights are retained outside Git in the project workspace.

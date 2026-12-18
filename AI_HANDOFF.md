# Handoff

The migration now connects mathematical validation, independent score verification, exact CV nonconvexity, fixed-seed reference/forecasting, published timing replay, paper timing figures/tables, supplementary outputs, and the configured d=1,2,3 benchmark through `reproduce.py`.

The original 6,510 d=3 timing records remain under `results/published_timing/`. Fresh benchmark output is separate. Synthetic observations are generated at runtime. Root packaging installs the vendored TrendEstimation and AwesomeFigures sources, and Windows setup targets the `spectral-pls-reproducibility` Conda environment without deleting an existing environment.

No setup or experiment mode was run during migration. Only lightweight static checks are expected before merge. The full benchmark therefore remains computationally unverified, and all runtime numerical/figure behavior must be confirmed by the user before reporting agreement.

## Checkpoint resumption

`reproduce.py --mode full --resume` (also supported for smoke) accepts the legacy matched timing CSV, validates unique experiment keys and complete five-method groups, and resumes only missing groups without rerunning the earlier stages. The current implementation writes atomic criterion-level checkpoints, records execution sessions, and finishes the historical replay after timing. Legacy timing records may lack machine/session metadata; use the same machine and environment and document that uncertainty. The resume helpers were checked with synthetic CSVs for duplicate detection, group completeness and interrupted-write preservation; no numerical experiment was executed by the agent. Actual outputs and timing validity must still be confirmed locally.

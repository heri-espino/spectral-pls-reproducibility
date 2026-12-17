# Spectral PLS reproducibility

**Draft: the timing workflow runs; the remaining paper experiments and figures have not yet been migrated.**

This repository contains paper-specific computational material and copies of TrendEstimation and AwesomeFigures under src/. Synthetic observations are generated at runtime.

Create an environment using conda env create -f environment.yml, then conda activate spectral-pls. Run:

- python reproduce.py --mode replay reconstructs medians from 6,510 original d=3 timing records.
- python reproduce.py --mode smoke checks all five backends against a direct fit and runs a small benchmark for d=1,2,3.
- python reproduce.py --mode full runs the matched timing protocol for d=1,2,3, n=32–2048, grids of 100 and 400, and 31 seeds. This is computationally expensive.

Fresh results are separate from published measurements and do not overwrite existing results. Delete or change the output directory to rerun a mode using --output PATH. Timing values and performance rankings depend on machine and software. Full mode has not yet been executed or validated. This script does not regenerate the paper's remaining figures, tables, nonconvexity or forecasting results. The environment is preliminary and was not tested through conda.

The original timing implementation is adapted to use the current vendored solver's private banded-matrix helper. The original benchmark does not directly use the vendored TrendEstimation SVD implementation. It should not be described as a benchmark of updated library APIs without additional work.

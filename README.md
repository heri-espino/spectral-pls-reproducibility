# Spectral Methods for Smoothing Parameter Selection in Finite-Difference Penalized Least Squares

This repository accompanies the manuscript prepared for submission to *Computational Statistics & Data Analysis*. It supports the paper's spectral formulas for CV, GCV, and SURE, its examples of CV nonconvexity, the matched comparison of five grid-search implementations, and the use of empirical difference references for forecasting.

## Install

Use a fresh environment from the repository root. On Windows x64 run [setup_windows.bat](setup_windows.bat) or [setup_windows.ps1](setup_windows.ps1), then `conda activate spectral-pls-locked`. Setup uses the Windows lock and leaves existing environments unchanged.

On Linux x86-64 use the following commands.

    conda create -n spectral-pls-locked --file environments/conda-linux-64.lock
    conda activate spectral-pls-locked
    python -m pip install --no-index --no-deps --no-build-isolation -e .
    python -m pip check

See [environment specifications](environments/README.md) for the Python 3.11.18 pip lock, portable Conda recipe, platform details, and verification scope. The artifact includes [TrendEstimation](src/trendestimation/LICENSE) and [AwesomeFigures](src/awesomefigures/LICENSE) with their respective MIT license notices.

## Reproduce the publication outputs

    python reproduce.py --mode replay

Replay is the default. It reads the [publication archive](results/published/) and writes CSV and LaTeX tables, vector figures, archived numerical validation records, and a completion report under [supplementary_material](supplementary_material/README.md) in the generated replay directory. It computes summaries for all three orders from the existing observations. The archived CV figures are copied because the sampled curves were saved only as figures. Repeat the command to refresh the reports, or use `--output PATH` to choose another directory.

The [matched timing benchmark](results/published/matched_timing_benchmark/) contains 19,530 completed searches, 4,882,500 criterion evaluations, and 15,624 paired comparisons with two-sided SVD. All paired searches selected the same grid index as the reference. Criterion and trend discrepancies measure agreement with that implementation. Timing medians and rankings describe the archived measurements and depend on hardware, software, and BLAS configuration. The archive records the available environment and session metadata. The first 6,045 searches lack session-specific metadata.

## Run new experiments

    python reproduce.py --mode smoke
    python reproduce.py --mode full

Smoke runs reduced checks and a 45-search benchmark. Full runs the complete independent workflow with 19,530 searches. They write to ignored directories under `runs/`. Both support timing checkpoint resumption with `--resume`. The [protocols and artifact map](REPRODUCIBILITY.md) describe the inputs, timing intervals, agreement metrics, output files, and resumption steps.

## Repository layout

- [experiments/](experiments/) contains each experiment's protocol and code.
- [results/published/](results/published/) contains the immutable records used for the manuscript.
- [results/published_timing/](results/published_timing/) contains the earlier 6,510-search, third-order benchmark. [results/historical/](results/historical/) contains its earlier reports and previous smoke outputs.
- [results/checksums.sha256](results/checksums.sha256) records SHA-256 hashes for all archived result and metadata files.
- [supplementary_material/](supplementary_material/) holds generated publication outputs. [CITATION.cff](CITATION.cff) provides a software citation.

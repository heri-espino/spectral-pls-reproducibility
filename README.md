# Spectral Methods for Smoothing Parameter Selection in Finite-Difference Penalized Least Squares

**Reproducibility package · Version 1.0.1** · [Zenodo · all versions](https://doi.org/10.5281/zenodo.25614999) · [Release notes](RELEASE_NOTES.md)

This repository accompanies the manuscript by Heriberto Espino-Montelongo and Daniela Cortés-Toto. It supports the paper's spectral formulas for CV, GCV, and SURE, its examples of CV nonconvexity, the matched comparison of five grid-search implementations, and the use of empirical difference references for forecasting.

To reproduce the reported results, download the complete repository at the release tag, install the environment, and run `python reproduce.py --mode replay`. The Python wheel alone contains the bundled libraries. The scripts and the archived results live in the repository.

## Install

Use a fresh environment from the repository root. On Windows x64 run [setup_windows.bat](setup_windows.bat) or [setup_windows.ps1](setup_windows.ps1), then `conda activate spectral-pls-locked`. Setup uses the Windows lock and leaves existing environments unchanged.

On Linux x86-64 use the following commands.

    conda create -n spectral-pls-locked --file environments/conda-linux-64.lock
    conda activate spectral-pls-locked
    python -m pip install --no-index --no-deps --no-build-isolation -e .
    python -m pip check

See [environment specifications](environments/README.md) for the Python 3.11.18 pip lock, portable Conda recipe, platform details, and verification scope. The artifact includes [TrendEstimation](src/trendestimation/LICENSE) and [AwesomeFigures](src/awesomefigures/LICENSE) with their respective MIT license notices.

## Reproduce the publication outputs

Browse the included [figures](supplementary_material/replay/figures/), [tables](supplementary_material/replay/tables/), [numerical validation](supplementary_material/replay/numerical_validation/) and [benchmark summary](supplementary_material/replay/replay_manifest.json). To regenerate them, run

    python reproduce.py --mode replay

Replay is the default. It reads the [publication archive](results/published/) and writes CSV and LaTeX tables, vector figures, archived numerical validation records, and a completion report under [supplementary_material](supplementary_material/README.md) in the tracked replay directory. It computes summaries for all three orders from the existing observations. The archived CV figures are copied because the sampled curves were saved only as figures. Repeat the command to refresh the reports, or use `--output PATH` to choose another directory.

The [matched timing benchmark](results/published/matched_timing_benchmark/) contains 19,530 completed searches, 4,882,500 criterion evaluations, and 15,624 paired comparisons with two-sided SVD. All paired searches selected the same grid index as the reference. Criterion and trend discrepancies measure agreement with that implementation. Timing medians and rankings describe the archived measurements and depend on hardware, software, and BLAS configuration. The archive records the environment and session metadata. All 19,530 searches have session metadata.

## Run new experiments

    python reproduce.py --mode smoke
    python reproduce.py --mode full

Smoke runs reduced checks and a 45-search benchmark. Full runs the complete independent workflow with 19,530 searches. They write to ignored directories under `runs/`. Both support timing checkpoint resumption with `--resume`. The [protocols and artifact map](REPRODUCIBILITY.md) describe the inputs, timing intervals, agreement metrics, output files, and resumption steps.

## Repository layout

- [experiments/](experiments/) contains each experiment's protocol and code.
- [results/published/](results/published/) contains the immutable records used for the manuscript.
- Right-only SVD has the lowest median total time in 90 of 126 configurations. All 6,045 replacement searches in 39 first-order configurations reproduce the original grid selections.
- [results/published_timing/](results/published_timing/) contains the earlier 6,510-search, third-order benchmark. [results/historical/](results/historical/) contains its earlier reports and previous smoke outputs.
- [results/checksums.sha256](results/checksums.sha256) records SHA-256 hashes for all archived result and metadata files.
- [supplementary_material/](supplementary_material/) holds generated publication outputs. [CITATION.cff](CITATION.cff) provides a software citation.

## Citation

Espino-Montelongo, H. (2026). *Spectral Methods for Smoothing Parameter Selection in Finite-Difference Penalized Least Squares: Computational Reproducibility Package* (v1.0.1) [Computer software]. [GitHub release](https://github.com/heri-espino/spectral-pls-reproducibility/releases/tag/v1.0.1).

The [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25614999) covers all versions. The [v1.0.0 deposit](https://doi.org/10.5281/zenodo.25615000) preserves the original measurements and Figure 1.

Use [CITATION.cff](CITATION.cff) for machine-readable software metadata. Cite the manuscript separately when discussing its methods.

## License

The original software is distributed under the [MIT License](LICENSE). The bundled libraries retain their own MIT copyright notices.

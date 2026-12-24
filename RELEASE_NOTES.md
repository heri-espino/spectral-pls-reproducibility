# Spectral PLS — Reproducibility Package v1.0.0

This release accompanies *Spectral Methods for Smoothing Parameter Selection in Finite-Difference Penalized Least Squares*. It includes the source code, mathematical certificates, archived measurements and reporting tools for the manuscript.

## Reproduce the results

Download the full source archive, follow the installation instructions in README.md, and run the following command from the repository root.

    python reproduce.py --mode replay

Replay builds the manuscript tables and timing figures from archived observations and copies the saved cross-validation illustrations and certificates. It requires no new benchmark runs.

## What the archive contains

- Exact four- and five-observation examples of nonconvexity and multiple local minima in ordinary cross-validation.
- Numerical checks of the spectral fits, deletion residuals and effective degrees of freedom.
- A matched benchmark of five implementations across three difference orders, seven sample sizes, two grid sizes and three criteria (CV, GCV and SURE).
- A training-only selection and forecasting illustration using synthetic observations.
- Locked Windows and Linux environments, automated tests and SHA-256 checksums.

All 19,530 archived searches completed, covering 4,882,500 criterion evaluations. All 15,624 comparisons with two-sided SVD selected the same grid index. Timings exclude shared smoothness inversion and depend on the computing environment. Session metadata are unavailable for the first 6,045 searches.

Use `python -m pytest -q` to check the archive and dependency specifications. For a short independent run, use `python reproduce.py --mode smoke`. See REPRODUCIBILITY.md for the full protocols.

## Software credit and license

Heriberto Espino-Montelongo is the sole software author. The software is released under the MIT License. See CITATION.cff for citation metadata.

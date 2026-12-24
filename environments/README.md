# Release environments

These installation snapshots target CPython 3.11.18 on x86-64. The original benchmark records live in [the publication archive](../results/published/matched_timing_benchmark/). The recorded Windows sessions used one Intel MKL BLAS thread and reported MKL 2026.2-Product. No complete original package export is available. The first 6,045 searches lack session metadata. Use replay to recover the reported timings.

## Exact Conda builds

The explicit lists were resolved with micromamba 2.10.0 against conda-forge metadata. Each package URL includes its SHA-256 digest. Choose one command for the current platform from the repository root.

| Platform | Command | BLAS |
| --- | --- | --- |
| Windows x64 | `conda create -n spectral-pls-locked --file environments/conda-win-64.lock` | MKL 2026.2.1 |
| Linux x86-64 | `conda create -n spectral-pls-locked --file environments/conda-linux-64.lock` | OpenBLAS 0.3.34 |

    conda activate spectral-pls-locked
    python -m pip install --no-index --no-build-isolation --no-deps -e .
    python -m pip check

The Windows setup script performs these steps. To keep an existing installation and test a second one, use `.\setup_windows.ps1 -EnvironmentName pls-review` in PowerShell. The portable alternative `conda env create -f environment.yml` pins direct dependencies and lets Conda resolve transitive builds. Activate `spectral-pls-reproducibility` for that recipe and use the same two pip commands.

## Python wheels

Start with a fresh Python 3.11.18 virtual environment. Use the matching Python executable for the first command.

    python -m venv .venv

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run from the repository root.

    python -m pip install --only-binary=:all: -r environments/requirements-lock.txt
    python -m pip install --no-index --no-build-isolation --no-deps -e .
    python -m pip check

This lock pins the runtime, test and build tools, including transitive Python packages. Colorama is Windows-specific. Wheels may use different BLAS libraries from Conda builds. The version ranges in pyproject.toml describe package compatibility. Installing the local project with dependency resolution and build isolation disabled preserves the locked versions.

## Verify

    python -m pytest -q
    python reproduce.py --mode replay
    python reproduce.py --mode smoke

Smoke writes new records to runs/smoke. Use a fresh output path on subsequent checks. Keep archived results unchanged. The [verification record](system-information.json) distinguishes executed tests from platform resolution. Package hosts must still serve the recorded artifacts. Keep a separate local package cache for offline use.

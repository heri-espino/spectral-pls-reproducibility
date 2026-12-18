# Spectral PLS reproducibility

This self-contained artifact reproduces the computational experiments for the spectral penalized least-squares paper. It vendors the required TrendEstimation and AwesomeFigures source under `src/`, with their license notices. Synthetic observations are generated at runtime from fixed parameters and seeds; no generated datasets are committed.

## Windows setup

Double-click `setup_windows.bat`, or run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_windows.ps1
conda activate spectral-pls-reproducibility
```

The script creates the environment when absent and updates it when present. It never removes an existing environment. For manual setup:

```powershell
conda env create -f environment.yml
conda activate spectral-pls-reproducibility
python -m pip install -e .
```

The root packaging configuration installs both vendored libraries. AwesomeFigures' upstream packaging metadata is not used, so its historical duplicate dependency keys do not affect installation.

## Reproduction modes

Run from the repository root:

```powershell
python reproduce.py --mode replay
python reproduce.py --mode smoke
python reproduce.py --mode full
```

- `replay` reads the immutable 6,510 published d=3 searches and reconstructs timing summaries, three criterion tables, and linear/log timing figures. It does not benchmark.
- `smoke` runs reduced mathematical/score checks, the exact CV witness and a smaller fixed-seed illustration, a reduced forecasting check, and 45 matched timing searches across five methods and d=1,2,3.
- `full` runs the mathematical validation, CV nonconvexity illustrations, nine-path reference/forecasting study, published-record replay, and the configured d=1,2,3 timing study for n=32–2048, M=100/400, three criteria, five methods, and 31 seeds.

Modes refuse to overwrite their default output directories unless explicitly resuming a timing checkpoint. Use `--output PATH` for a different primary output location; supplementary outputs still use `supplementary_material/<mode>/`.

### Resume an interrupted timing benchmark

Stop any earlier run and back up the existing `results/<mode>/` and `supplementary_material/<mode>/` directories. From the repository root, in the same Conda environment and on the same machine, run:

```powershell
python reproduce.py --mode full --resume
```

For an interrupted smoke benchmark, use `--mode smoke --resume`. Resumption requires an existing `matched_timing_benchmark/new_timings.csv` and earlier-stage directories. It validates the CSV schema, parameter keys and matched five-method groups, rejects duplicates or incomplete groups, and skips recorded searches (including recorded numerical failures, which are experimental outcomes). Earlier experiment outputs are left untouched. New records are saved atomically after each criterion; any uncheckpointed work may need to be repeated. Run only one process against an output directory. The full mode then completes the historical replay if not already done. If replay was interrupted, back up and move its two partial output directories before resuming again.

`timing_sessions.json` records session start offsets and software/platform metadata. Legacy records without this metadata remain explicitly unidentified; do not mix timings from different machines or software builds. `environment.json` is written after all expected keys have been recorded, and reports successful and failed searches separately. A full run has 19,530 records and a smoke run has 45; counts alone are not evidence that every search succeeded.

## Layout

- `experiments/mathematical_validation/`: spectral identities, fitted-trend parity, and CV/GCV/SURE scores checked against independent dense calculations and deletion refits.
- `experiments/cv_nonconvexity/`: exact four-point rational witness, Sturm certificate, and fixed-seed beta-mixture stationary-point illustration.
- `experiments/matched_timing_benchmark/`: the five-method timing implementation and paper timing renderer.
- `experiments/reference_and_forecasting/`: runtime-generated linear observations, empirical difference references, training-only selection, continuation checks, table, and figure.
- `results/published_timing/`: immutable original d=3 measurements used only for replay.
- `supplementary_material/`: generated validation details and supplementary figures.

Timing results are machine- and software-dependent. The full d=1,2,3 benchmark has not been executed in this repository migration; do not interpret its configuration as a measured result. Forecast errors are descriptive for one fixed realization and are not used for selection.

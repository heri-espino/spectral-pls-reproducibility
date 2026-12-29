# Reproducibility protocols

Version 1.0.1 includes the [complete replay outputs](supplementary_material/replay/). Use `python reproduce.py --mode replay --output runs/check` to reproduce them separately. The [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25614999) covers all versions. The [v1.0.0 deposit](https://doi.org/10.5281/zenodo.25615000) preserves the original measurements and Figure 1.

## Manuscript-to-artifact map

| Manuscript component | Immutable observations in `results/published/` | Default replay output in `supplementary_material/replay/` |
| --- | --- | --- |
| Independent spectral and score checks | [mathematical_validation/](results/published/mathematical_validation/) | `numerical_validation/validation.csv` and `numerical_validation/summary.json` |
| Four-point example and the beta-mixture CV illustration | [cv_nonconvexity/](results/published/cv_nonconvexity/) | `numerical_validation/cv_nonconvex.json`, `numerical_validation/stationary_points.csv`, and the archived figures in `figures/` |
| Five-point CV example | [cv_five_point.json](results/published/cv_nonconvexity/cv_five_point.json) | `numerical_validation/cv_five_point.json` (copied unchanged). Smoke and full runs invoke the [exact verifier](experiments/cv_nonconvexity/five_point.py). |
| Matched timing tables and scaling plots | [new_timings.csv](results/published/matched_timing_benchmark/new_timings.csv) | `tables/timing_d*`, `tables/timing_winners.csv`, `figures/total_elapsed_d*`, and `figures/first_score_d*` |
| Benchmark completion, selected-grid agreement, and numerical discrepancies | [new_timings.csv](results/published/matched_timing_benchmark/new_timings.csv) | `replay_manifest.json`, `tables/benchmark_completion.*`, `tables/benchmark_summary.csv`, `tables/discrepancies_by_order.csv`, `tables/criterion_profile_discrepancies.*`, and `tables/fitted_trend_discrepancies.*` |
| Empirical-reference forecasting | [reference_and_forecasting/](results/published/reference_and_forecasting/) | `tables/forecast_table.tex`, `tables/forecast_summary.csv`, `tables/selected_orders.csv`, and `figures/linear_forecast.*` |

Use the LaTeX fragments with the `booktabs` package. For the main third-order CV comparison, use `timing_d3_cv.tex` or the separate total-time and latency tables. The tables report medians in milliseconds. The corresponding wide CSV includes preparation, scoring, and reconstruction medians. `benchmark_summary.csv` preserves full precision and gives timing counts, completion, paired agreement, and discrepancy maxima and medians for each order, size, grid, criterion, and implementation. The order-level discrepancy CSV also preserves full precision. The LaTeX discrepancy tables show three significant digits. `selection_discrepancies.tex` reports the maximum and median selected smoothness discrepancy and reference-grid regret by implementation and order.

## Benchmark provenance

The first 6,045 searches cover all first-order cells except the 400-point grid at n = 2,048. They replace the corresponding measurements in v1.0.0. The other 13,485 records are unchanged. Each session covers a zero-based interval from start_record up to but excluding end_record_exclusive. The final checkpoint contributed no rows. The logs establish software and processor configuration but do not identify every physical host. See [verification and source hashes](results/published/matched_timing_benchmark/replication_verification.json).

## Figure 1

Run `python -m experiments.cv_nonconvexity.run --beta-only --output runs/figure1` with a new output directory to reconstruct the observed-reference fits, stationary points and plot independently of replay.

## Archive and earlier runs

Commit identifiers below and in the environment snapshots refer to the development history before consolidation. They may no longer resolve on GitHub. The release contains the archived inputs and the checksum manifest, so replay requires no previous commits.

The current benchmark originally lived in `results/full/matched_timing_benchmark/` and was completed in the checkpoints recorded by commits `b2eed10`, `13b4a65`, `696431c`, and `6017ba4`. Its CSV and the adjacent JSON metadata now live in [results/published/matched_timing_benchmark/](results/published/matched_timing_benchmark/). They retain the original names and bytes.

The historical [results/published_timing/](results/published_timing/) dates to `c1e8444` and contains 6,510 searches with `d = 3`. Its original name reflects the former workflow. The current report excludes those searches, their [earlier standalone and full-workflow reports](results/historical/), and the previous smoke outputs. The historical metadata and derived files retain their original contents, including any old path references.

Run the integrity and archive-only regression checks from the repository root.

    shasum -a 256 -c results/checksums.sha256
    python -m pytest -q

The [locked environments](environments/README.md) include pytest. The checksum manifest covers all 96 archived files. Tests check file coverage, benchmark keys and matched groups, and the manuscript's reported timing and discrepancy values.

## Matched timing protocol

The full benchmark covers orders 1–3, sample sizes 32, 64, 128, 256, 512, 1024, and 2048, grid sizes 100 and 400, and seeds 0–30 for each CV, GCV, and SURE search. The grid points are `s_j = j/(M+1)` for `j = 1, ..., M`. Shared penalty parameters are obtained by inverting the spectral smoothness map for each grid. Every method receives the same parameters and the same observations. On equally spaced points of [0, 1], the signal is the mixture of Beta(30, 17) and Beta(3, 11) densities with weights 0.6 and 0.4. Independent Gaussian noise of standard deviation 0.5 is generated by NumPy's default generator initialized with the recorded seed. SURE uses variance 0.25. The empirical reference is the mean observed difference, and CV uses only intact difference stencils for each deletion.

BLAS is limited to one thread in the timing workflow. The method order rotates by the seed plus the zero-based criterion index plus one for the 400-point grid, modulo five. Two-sided SVD uses SciPy's compiled LAPACK DGESVD. Right-only SVD uses the existing ctypes interface to SciPy's LAPACK DGESVD with left vectors disabled. Gram eigendecomposition uses SciPy's compiled eigensolver. Banded Cholesky and banded solves call compiled SciPy routines. Selected inversion and the banded leverage-complement calculations use Python loops. Explicit inversion uses SciPy's dense matrix inverse. The reported comparisons exclude the shared spectrum and smoothness-grid inversion costs.

Each search measures elapsed wall-clock time from the start of method preparation. Preparation ends when the scorer and reconstruction function are ready. First-score latency includes preparation and the first completed criterion evaluation. Scoring covers the full grid loop. Reconstruction includes selection of the first minimum and reconstruction of its fitted trend. Total time ends after the returned fit has passed the finiteness check. Medians use successful searches in each configuration and method, with a count for each available timing measurement. The lowest unrounded median wins each order/size/grid/criterion configuration. A tie would be listed jointly.

`timing_sessions.json` records session start offsets and the software and thread pools reported at session start. `environment.json` describes the final execution, which started at offset 19,530. The documented sessions used Windows, Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1, and a one-thread MKL BLAS pool. All 19,530 searches have session metadata. Timings characterize this archive and depend on the machine and numerical libraries.

## Numerical agreement

Each comparison matches one alternative to the two-sided SVD result for the same order, sample size, grid, criterion, and seed. The profile discrepancy is the maximum over grid points of the absolute criterion difference divided by the larger of one and the absolute reference score at that point. The fitted-trend discrepancy is the Euclidean norm of the difference between the selected fits divided by the larger of one and the norm of the reference fit. These are pairwise agreement measures against two-sided SVD. Absolute forward errors would require an independent ground truth.

Replay compares the archived selected indices and cross-checks the recorded agreement flag. The selected smoothness discrepancy is the absolute difference in one-based grid indices divided by `M+1`. Reference-grid regret is the two-sided SVD score at the alternative's selected grid index minus its score at its own selected index. The archived comparison columns summarize the criterion profiles and selected fits. The complete pointwise profiles and fit vectors are unavailable for this benchmark, so replay aggregates the archived discrepancies.

## Running and resuming

    python reproduce.py --mode replay
    python reproduce.py --mode smoke
    python reproduce.py --mode full

Replay regenerates reports from the publication archive and preserves the stored CV illustrations. The [beta-mixture example](experiments/cv_nonconvexity/README.md) uses the observed mean third difference for Figure 1. The v1.0.0 deposit used a fixed zero reference. Forecasting uses the archived forecast series and summary to redraw its figure and table. All nine figures use STIXGeneral with detached axes. Timing panels use equally spaced sample sizes, 3.2 pt markers at 80% opacity and shared base-10 time scales across orders. First-score latency spans 0.01 to 10,000 ms and total time spans 0.01 to 1,000,000 ms. The forecast plot shows the signal range in panel (a) and the full RMSE ranges in panels (b) and (c). Vector outputs are PDF and SVG.

Fresh output defaults to `runs/smoke/` or `runs/full/`. Each contains directories for the mathematical validation, CV examples, reference and forecasting study, and timing benchmark. Smoke uses order 1 for the validation and forecasting stages and all three orders for 45 searches on a reduced timing grid. Full evaluates all three orders in all multi-order stages. The explicit four- and five-point examples have order 1. `--output PATH` changes the location for an entire mode.

After an interruption in timing, stop the earlier process and back up its output directory. Use the same machine and software environment and resume the same mode and directory.

    python reproduce.py --mode full --resume

A resumable run has the three earlier experiment directories and `matched_timing_benchmark/new_timings.csv`. If resuming a checkpoint from the older layout, copy it and the three earlier outputs into a fresh run directory, placing mathematical validation next to the other stages. The CSV must have unique keys and complete five-method groups. Resume skips recorded groups, including failures, and appends session metadata. Checkpoints are written atomically after each criterion. Uncheckpointed groups may be repeated. Run one process per output directory.

For a clean installation check, run smoke once in a fresh environment. Compare the generated five-point certificate with the archived file as parsed JSON because line endings can differ across platforms. Verify that all 45 searches completed in `runs/smoke/matched_timing_benchmark/environment.json`.

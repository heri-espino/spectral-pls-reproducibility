# Matched timing benchmark

This experiment compares two-sided SVD, right-only SVD, Gram eigendecomposition, banded Cholesky with selected inversion, and explicit dense inversion. Each five-method group searches the same penalty grid with the same data and criterion, and compares selections and fits against two-sided SVD.

The full design uses orders 1–3, sample sizes 32 through 2,048 in powers of two, grids of 100 and 400 points, seeds 0–30, and CV, GCV, and SURE. Smoke uses all three orders, size 32, a five-point grid, and seed 0. The [full protocol](../../REPRODUCIBILITY.md#matched-timing-protocol) describes the beta-mixture input, method order, timing intervals, and numerical discrepancy definitions.

    python reproduce.py --mode replay
    python reproduce.py --mode full

The [current archive](../../results/published/matched_timing_benchmark/) contains the timing CSV and session and environment JSON. The archive has 19,530 successful searches and 15,624 nonreference comparisons, all with equal selected grid indices. Right-only SVD has the lowest median total time in 89 of 126 configurations. Banded Cholesky has the lowest median first-score latency in 66 configurations. These results describe the archived measurements. Session metadata are missing for the first 6,045 searches. Full execution measures new runtimes in `runs/full/`. The [earlier 6,510-search timing study](../../results/published_timing/) is historical.

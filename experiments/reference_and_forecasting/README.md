# Reference and forecasting

This experiment fits penalized trends with a training-only empirical difference reference and continues the selected fit using an endpoint-anchored polynomial constrained by that reference. It checks continuation differences and verifies that changes to the held-out observations leave the fit and continuation unchanged.

The input has 128 equally spaced points on [0, 1], signal 4x, and Gaussian noise of standard deviation 0.5 with NumPy seed 32. The first 89 points are training data and the remaining 39 are held out. Full uses orders 1–3 for CV, GCV, and SURE, with a 6,001-point initial penalty scan and local refinement. Smoke uses order 1 and 1,001 points. The continuation uses the last eight fitted values to estimate any free lower-order coefficients.

    python -m experiments.reference_and_forecasting.run --output runs/forecast-study

The [archive](../../results/published/reference_and_forecasting/) contains all nine selected paths, the table, optimum by criterion, forecast series, figure, and generation manifest. Each criterion selects order 1 among the compared orders in this realization. The forecast errors are descriptive for this one fixed realization. Replay redraws the figure and table from the archived series and scores.

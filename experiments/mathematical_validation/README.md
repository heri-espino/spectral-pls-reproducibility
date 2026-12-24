# Mathematical validation

This experiment compares spectral fits and CV, GCV, and SURE scores with independently formed dense normal equations. It checks CV by deleting each observation, estimating the difference reference from intact stencils, and refitting. GCV and SURE use the trace of the dense empirical-reference smoother.

Full validation uses 18 independent standard normal observations per order, seeds 101–103 for orders 1–3, and penalties 0.02, 1, and 100. Smoke uses order 1 and penalty 1.

    python -m experiments.mathematical_validation.run --output runs/math-validation

The [archived CSV and JSON](../../results/published/mathematical_validation/) contain 27 cases. The largest archived absolute score difference was about 8.33e-13, and the largest componentwise fitted-value difference was about 1.37e-13. These are finite-instance checks of the implementation.

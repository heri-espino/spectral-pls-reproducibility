# CV nonconvexity

The four-point example uses order 1 and a zero fixed reference with observations (0, −3, 0, 2). Its rational certificate uses Sturm's theorem and a Jensen inequality witness in normalized smoothness. The archived certificate identifies one positive stationary point and brackets its penalty near 1.2342. The four-point nonconvexity result illustrates that curvature alone need not imply multiple minima.

The beta-mixture illustration uses 64 equally spaced points on [0, 1], order 3, and a seed of 32. The signal mixes the Beta(30, 17) and Beta(3, 11) densities with weights 0.6 and 0.4, with Gaussian noise of standard deviation 0.5. The full-data reference is the mean third difference. Each deletion fold recomputes this mean using complete stencils that exclude the held-out point. The search scans log penalties between −15 and 35 with 6,001 points (2,001 in smoke), refines derivative sign changes, and retains stationary points with 0.001 < s < 0.99999 and checks each one against 64 direct deletion fits. The recorded illustration has two minima separated by a maximum. Its numerical scan covers a finite interval.

    python -m experiments.cv_nonconvexity.run --output runs/cv-examples

Figure 1(b) shows CV RMSE up to 1.00 to distinguish the minima. The CSV reports both CV and reconstruction RMSE. The earlier zero-reference version is preserved in the [v1.0.0 deposit](https://doi.org/10.5281/zenodo.25615000).

The [archive](../../results/published/cv_nonconvexity/) contains the rational certificate, numerical stationary-point CSV, and both figures. Replay preserves the figures because their sampled curves were never stored separately.

The five-point example uses order 1, zero fixed reference, and observations (2, −5, −2, 1, 5). The new verifier constructs the exact deletion-refit objective over the rationals, differentiates it, isolates positive roots, and checks the derivative sign pattern for the stationary points. The master smoke and full workflows include this verifier. Replay copies the [archived certificate](../../results/published/cv_nonconvexity/cv_five_point.json) unchanged. To verify it independently, run the following command with a fresh output path.

    python -m experiments.cv_nonconvexity.five_point --output runs/cv-examples/cv_five_point.json

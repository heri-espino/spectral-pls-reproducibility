"""Fixed-seed empirical-reference selection and descriptive forecasting study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

import awesomefigures as af
from experiments.common import CRITERIA, Prepared, continuation, write_csv

from experiments.reference_and_forecasting.reporting import make_figure, make_table

N, TRAIN, SEED, SIGMA = 128, 89, 32, 0.5


def generate():
    x = np.linspace(0, 1, N)
    signal = 4 * x
    observations = signal + SIGMA * np.random.default_rng(SEED).normal(size=N)
    return x, signal, observations


def run(output: Path, orders=(1, 2, 3), grid_size=6001):
    output.mkdir(parents=True, exist_ok=False)
    x, signal, observations = generate()
    rows, series, paths = [], [], {}
    for d in orders:
        prepared = Prepared(observations[:TRAIN], d)
        for criterion in CRITERIA:
            selected = prepared.select(criterion, grid_size=grid_size)
            path = np.r_[selected["fit"], continuation(selected["fit"], d, prepared.mu, N - TRAIN)]
            # The held-out observations cannot affect a training-only selection or continuation.
            perturbed = observations.copy(); perturbed[TRAIN:] += 12345
            other = Prepared(perturbed[:TRAIN], d).select(criterion, grid_size=grid_size)
            other_path = np.r_[other["fit"], continuation(other["fit"], d, prepared.mu, N - TRAIN)]
            np.testing.assert_allclose(path, other_path, rtol=1e-8, atol=1e-8)
            np.testing.assert_allclose(np.diff(path[TRAIN - 1:], n=d), prepared.mu, rtol=0, atol=5e-8)
            row = {"d": d, "criterion": criterion, "mu": prepared.mu,
                   "score": selected["score"], "smoothness": selected["smoothness"],
                   "lambda": selected["lambda"],
                   "history_rmse": float(np.sqrt(np.mean((path[:TRAIN] - signal[:TRAIN])**2))),
                   "future_rmse": float(np.sqrt(np.mean((path[TRAIN:] - signal[TRAIN:])**2)))}
            rows.append(row); paths[d, criterion] = path
    for i in range(N):
        series.append({"index": i + 1, "x": x[i], "signal": signal[i],
                       "observation": observations[i], "region": "historical" if i < TRAIN else "future",
                       **{f"d{d}_{criterion}": paths[d, criterion][i]
                          for d in orders for criterion in CRITERIA}})
    write_csv(output / "forecast_summary.csv", rows)
    write_csv(output / "forecast_series.csv", series)
    selected_rows = [min((row for row in rows if row["criterion"] == criterion), key=lambda row: row["score"])
                     for criterion in CRITERIA]
    write_csv(output / "selected_orders.csv", selected_rows)
    make_figure(output, x, signal, observations, paths, rows, orders, TRAIN)
    make_table(output, rows)
    manifest = {"seed": SEED, "n": N, "training_points": TRAIN, "sigma": SIGMA,
                "orders": list(orders), "criteria": list(CRITERIA), "paths": len(paths),
                "selection_uses_training_only": True, "forecast_errors_are_descriptive": True}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    af.set_style("heri", font="STIXGeneral", use_tex=False, rasterize=True)
    run(args.output, orders=(1,) if args.smoke else (1, 2, 3), grid_size=1001 if args.smoke else 6001)


if __name__ == "__main__":
    main()

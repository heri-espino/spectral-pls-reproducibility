"""Fixed-seed empirical-reference selection and descriptive forecasting study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import awesomefigures as af
from experiments.common import CRITERIA, Prepared, continuation, write_csv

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
    make_figure(output, x, signal, observations, paths, rows, orders)
    make_table(output, rows)
    manifest = {"seed": SEED, "n": N, "training_points": TRAIN, "sigma": SIGMA,
                "orders": list(orders), "criteria": list(CRITERIA), "paths": len(paths),
                "selection_uses_training_only": True, "forecast_errors_are_descriptive": True}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def make_figure(output, x, signal, observations, paths, rows, orders):
    fig = plt.figure(figsize=(7.15, 3.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.42, 1])
    left = fig.add_subplot(grid[:, 0]); history = fig.add_subplot(grid[0, 1]); future = fig.add_subplot(grid[1, 1])
    left.plot(x, signal, "k--", label="Signal")
    left.scatter(x[:TRAIN], observations[:TRAIN], s=8, color="#999999", label="Training observations")
    for d in orders:
        left.plot(x, paths[d, "cv"], label=f"CV, d={d}")
    left.axvline(x[TRAIN - 1], color="#777777", lw=0.8)
    left.set(xlabel="$x$", ylabel="Value", title="(a) CV-selected fits and continuations")
    left.legend(frameon=False, fontsize=7, ncol=2)
    for ax, key, title in ((history, "history_rmse", "(b) Historical RMSE"),
                           (future, "future_rmse", "(c) Future RMSE")):
        for index, criterion in enumerate(CRITERIA):
            values = [next(row[key] for row in rows if row["d"] == d and row["criterion"] == criterion) for d in orders]
            ax.bar(np.asarray(orders) + (index - 1) * 0.25, values, 0.25, label=criterion.upper())
        ax.set(xticks=orders, ylabel="Signal RMSE", title=title)
    history.legend(frameon=False, fontsize=7, ncol=3)
    future.set_xlabel("Difference order d")
    for ext in ("pdf", "png", "svg"):
        fig.savefig(output / f"linear_forecast.{ext}", dpi=300)
    plt.close(fig)


def make_table(output: Path, rows):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"$d$ & criterion & $\widehat\mu$ & smoothness & historical RMSE & future RMSE \\", r"\midrule"]
    for row in rows:
        lines.append(f"{row['d']} & {row['criterion'].upper()} & {row['mu']:.6g} & "
                     f"{row['smoothness']:.6g} & {row['history_rmse']:.6g} & {row['future_rmse']:.6g} \\\\")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    (output / "forecast_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    af.set_style("heri", font="STIXGeneral", use_tex=False, rasterize=True)
    run(args.output, orders=(1,) if args.smoke else (1, 2, 3), grid_size=1001 if args.smoke else 6001)


if __name__ == "__main__":
    main()

"""Render the forecasting study from precomputed series and summary rows."""
import csv
from pathlib import Path
from shutil import copyfile

import matplotlib.pyplot as plt
import numpy as np

from experiments.matched_timing_benchmark.records import CRITERIA
from experiments.figure_style import COLORS, paper_style, save_figure, style_axes


@paper_style()
def make_figure(output, x, signal, observations, paths, rows, orders, train):
    fig = plt.figure(figsize=(7.15, 3.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.42, 1])
    left = fig.add_subplot(grid[:, 0])
    history = fig.add_subplot(grid[0, 1])
    future = fig.add_subplot(grid[1, 1])
    left.axvspan(.7, 1, color="#dddddd", alpha=.5)
    left.scatter(x[:train], observations[:train], s=8, marker="o", color="#999999",
                 alpha=.8, clip_on=False)
    left.scatter(x[train:], observations[train:], s=9, marker="s", facecolors="none",
                 edgecolors="#777777", linewidths=.6, clip_on=False)
    left.plot(x, signal, "k--", label="Signal", lw=1.4, zorder=4)
    for d in orders:
        left.plot(x, paths[d, "cv"], color=COLORS[d - 1], label=f"$d={d}$", lw=1, ls="-")
    left.set(xlim=(0, 1), ylim=(-1, 6), xlabel="$x$", ylabel="Value",
             title="(a) CV-selected fits (zoom)")
    left.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    style_axes(left)
    for ax, key, title in ((history, "history_rmse", "(b) Historical RMSE"),
                           (future, "future_rmse", "(c) Future RMSE")):
        maximum = max(row[key] for row in rows)
        for index, criterion in enumerate(CRITERIA):
            values = [next(row[key] for row in rows if row["d"] == d and row["criterion"] == criterion)
                      for d in orders]
            bars = ax.bar(np.asarray(orders) + (index - 1) * .25, values, .25,
                          color=COLORS[index], label=criterion.upper(), rasterized=True)
            if ax is future:
                ax.bar_label(bars, labels=[f"{v:.3g}" for v in values], padding=2, fontsize=6, rotation=90)
        ax.set(xticks=orders, ylabel="Signal RMSE", title=title,
               xlim=(min(orders) - .55, max(orders) + .55), ylim=(0, 1.30 * maximum))
        style_axes(ax)
        ax.spines["bottom"].set_visible(False)
    history.legend(frameon=False, fontsize=7, ncol=3, loc="upper center")
    future.set_xlabel("Difference order $d$")
    save_figure(fig, output, "linear_forecast")


def make_table(output: Path, rows):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"$d$ & criterion & $\widehat\mu$ & smoothness & historical RMSE & future RMSE \\", r"\midrule"]
    for row in rows:
        lines.append(f"{row['d']} & {row['criterion'].upper()} & {row['mu']:.6g} & "
                     f"{row['smoothness']:.6g} & {row['history_rmse']:.6g} & {row['future_rmse']:.6g} \\\\")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    (output / "forecast_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def replay(source: Path, tables: Path, figures: Path):
    with (source / "forecast_summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = [{key: value if key == "criterion" else int(value) if key == "d" else float(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]
    with (source / "forecast_series.csv").open(newline="", encoding="utf-8") as stream:
        series = list(csv.DictReader(stream))
    orders = tuple(sorted({row["d"] for row in rows}))
    x, signal, observations = (
        [float(row[key]) for row in series] for key in ("x", "signal", "observation")
    )
    training = [row["region"] == "historical" for row in series]
    paths = {(d, criterion): [float(row[f"d{d}_{criterion}"]) for row in series]
             for d in orders for criterion in CRITERIA}
    for name in ("forecast_summary.csv", "selected_orders.csv"):
        copyfile(source / name, tables / name)
    make_table(tables, rows)
    make_figure(figures, x, signal, observations, paths, rows, orders, sum(training))

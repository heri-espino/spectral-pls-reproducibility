"""Rebuild paper timing tables and figures from the immutable d=3 records."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import awesomefigures as af

METHODS = ("SVD", "Right", "Gram", "Banded", "Naive")
CRITERIA = ("cv", "gcv", "sure")
SIZES = (32, 64, 128, 256, 512, 1024, 2048)
GRIDS = (100, 400)


def load_records(folder: Path):
    rows = []
    for path in sorted(folder.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            rows.extend(csv.DictReader(stream))
    if len(rows) != 6510:
        raise RuntimeError(f"Expected 6510 published searches, found {len(rows)}")
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = (int(row["n"]), int(row["M"]), row["criterion"], row["method"])
        groups.setdefault(key, []).append(row)
    if len(groups) != 210:
        raise RuntimeError(f"Expected 210 timing cells, found {len(groups)}")
    result = []
    for key, cell in sorted(groups.items()):
        complete = [row for row in cell if row["status"] == "complete"]
        item = {"n": key[0], "M": key[1], "criterion": key[2], "method": key[3],
                "searches": len(cell), "complete_searches": len(complete)}
        for metric in ("first_ms", "total_ms"):
            values = [float(row[metric]) for row in complete if row[metric]]
            item[f"{metric}_count"] = len(values)
            item[f"{metric}_median"] = float(np.median(values)) if values else None
        result.append(item)
    return result


def write_summary(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def timing_figure(summary, metric, output: Path, name: str, logarithmic=False):
    index = {(row["n"], row["M"], row["criterion"], row["method"]): row for row in summary}
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 3.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=.13, right=.98, bottom=.17, top=.84, hspace=.35, wspace=.30)
    for i, grid in enumerate(GRIDS):
        for j, criterion in enumerate(CRITERIA):
            ax = axes[i, j]
            for method in METHODS:
                values = [index[n, grid, criterion, method][f"{metric}_median"] for n in SIZES]
                ax.plot(SIZES, values, marker="o", ms=3, label=method)
            if logarithmic:
                ax.set_xscale("log", base=2); ax.set_yscale("log")
            else:
                ax.set_xscale("log", base=2)
            ax.set_title(criterion.upper(), fontsize=9)
            if j == 0: ax.set_ylabel(f"M={grid}\nTime (ms)")
            if i == 1: ax.set_xlabel("n")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(output / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def tables(summary, output: Path):
    index = {(row["n"], row["M"], row["criterion"], row["method"]): row for row in summary}
    for criterion in CRITERIA:
        lines = [r"\begin{tabular}{rr" + "r" * len(METHODS) + "}", r"\toprule",
                 "$n$ & $M$ & " + " & ".join(METHODS) + r" \\", r"\midrule"]
        for n in SIZES:
            for grid in GRIDS:
                values = []
                for method in METHODS:
                    row = index[n, grid, criterion, method]
                    value = row["total_ms_median"]
                    values.append("--" if value is None else f"{value:.3g}")
                lines.append(f"{n} & {grid} & " + " & ".join(values) + r" \\")
        lines.extend((r"\bottomrule", r"\end{tabular}"))
        (output / f"timing_{criterion}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(records: Path, output: Path, supplementary: Path):
    output.mkdir(parents=True, exist_ok=False)
    supplementary.mkdir(parents=True, exist_ok=False)
    rows = load_records(records); summary = summarize(rows)
    write_summary(output / "published_timing_summary.csv", summary)
    tables(summary, output)
    timing_figure(summary, "first_ms", output, "first_score")
    timing_figure(summary, "total_ms", output, "total_elapsed")
    timing_figure(summary, "first_ms", supplementary, "first_score_log", logarithmic=True)
    timing_figure(summary, "total_ms", supplementary, "total_elapsed_log", logarithmic=True)
    status = {"published_searches": len(rows), "timing_cells": len(summary),
              "source_order": 3, "source_records_modified": False}
    (output / "replay_manifest.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supplementary", type=Path, required=True)
    args = parser.parse_args()
    af.set_style("heri", font="STIXGeneral", use_tex=False, rasterize=True)
    build(args.records, args.output, args.supplementary)


if __name__ == "__main__":
    main()

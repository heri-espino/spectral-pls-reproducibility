"""Rebuild publication artifacts using only files under results/published."""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from experiments.matched_timing_benchmark.publication import build
from experiments.matched_timing_benchmark.records import CRITERIA, GRIDS, METHODS, ORDERS, SIZES

# Same colors, circular markers, and solid lines as the archived log panels.
COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")


def timing_figures(summary, output, plt):
    for metric, stem in (("total_ms", "total_elapsed"), ("first_ms", "first_score")):
        # Share one scale for all six panels and all three orders for this metric.
        medians = [row[f"{metric}_median"] for row in summary.values()]
        limits = min(medians) / 1.2, max(medians) * 1.2
        for d in ORDERS:
            fig, axes = plt.subplots(2, 3, figsize=(7.15, 3.85), sharex=True, sharey=True)
            fig.subplots_adjust(left=.13, right=.98, bottom=.17, top=.84, hspace=.35, wspace=.30)
            for i, grid in enumerate(GRIDS):
                for j, criterion in enumerate(CRITERIA):
                    ax = axes[i, j]
                    for method, color in zip(METHODS, COLORS):
                        values = [summary[d, n, grid, criterion, method][f"{metric}_median"] for n in SIZES]
                        ax.plot(SIZES, values, color=color, marker="o", ms=3, linestyle="-", label=method)
                    ax.set_xscale("log", base=2)
                    ax.set_yscale("log")
                    ax.set_ylim(limits)
                    ax.set_title(criterion.upper(), fontsize=9)
                    if j == 0:
                        ax.set_ylabel(f"M={grid}\nTime (ms)")
                    if i == 1:
                        ax.set_xlabel("n")
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8)
            fig.savefig(output / f"{stem}_d{d}.pdf", metadata={"CreationDate": None})
            fig.savefig(output / f"{stem}_d{d}.svg", metadata={"Date": None})
            plt.close(fig)


def replay(archive: Path, output: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import awesomefigures as af

    from experiments.reference_and_forecasting.reporting import replay as report_forecast

    sections = ("tables", "figures", "numerical_validation")
    for section in sections:
        if (output / section).is_symlink():
            raise ValueError(f"Replay output directory must be local: {output / section}")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        tables, figures, validation = (staging / section for section in sections)
        for directory in (tables, figures, validation):
            directory.mkdir()
        summary, manifest = build(archive / "matched_timing_benchmark", tables)
        cv = archive / "cv_nonconvexity"
        for name in ("cv_nonconvex", "beta_illustration"):
            for ext in ("pdf", "svg", "png"):
                copyfile(cv / f"{name}.{ext}", figures / f"{name}.{ext}")
        math = archive / "mathematical_validation"
        for file in (cv / "cv_nonconvex.json", cv / "cv_five_point.json", cv / "stationary_points.csv",
                     math / "summary.json", math / "validation.csv"):
            copyfile(file, validation / file.name)
        with matplotlib.rc_context({"svg.hashsalt": "spectral-pls"}):
            with af.style_context("heri", font="DejaVu Sans", use_tex=False, rasterize=False):
                timing_style = matplotlib.rcParams.copy()
            # Use the preset's typography and axes with a marker at each archived sample size.
            with matplotlib.rc_context(timing_style):
                timing_figures(summary, figures, plt)
            with af.style_context("heri", font="STIXGeneral", use_tex=False):
                report_forecast(archive / "reference_and_forecasting", tables, figures)
        (staging / "replay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for section in sections:
            (output / section).mkdir(exist_ok=True)
            for file in (staging / section).iterdir():
                file.replace(output / section / file.name)
        (staging / "replay_manifest.json").replace(output / "replay_manifest.json")

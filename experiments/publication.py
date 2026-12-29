"""Rebuild publication artifacts using only files under results/published."""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from experiments.matched_timing_benchmark.publication import build
from experiments.matched_timing_benchmark.records import CRITERIA, GRIDS, METHODS, ORDERS, SIZES
from experiments.figure_style import COLORS, paper_style, save_figure, style_axes

TIMING_STYLES = {
    "SVD": ("SVD", "s"),
    "Right": ("Right-only", "o"),
    "Gram": ("Gram", "^"),
    "Banded": ("Banded", "X"),
    "Naive": ("Explicit dense inversion", "*"),
}


@paper_style()
def timing_figures(summary, output, plt):
    from matplotlib.lines import Line2D

    styles = {}
    for method, color in zip(METHODS, COLORS, strict=True):
        label, marker = TIMING_STYLES[method]
        styles[method] = dict(color=color, label=label, marker=marker, ms=3.2)
    positions = range(len(SIZES))
    for metric, stem, high in (("first_ms", "first_score", 1e4), ("total_ms", "total_elapsed", 1e6)):
        low = 1e-2
        limits = (low, high) if metric == "total_ms" else (low / 1.18, high * 1.04)
        if not all(low <= row[f"{metric}_median"] <= high for row in summary.values()):
            raise ValueError(f"Manuscript scale would clip a {metric} median")
        for d in ORDERS:
            fig, axes = plt.subplots(2, 3, figsize=(7.15, 3.85), sharex=True, sharey=True)
            fig.subplots_adjust(left=.16, right=.98, bottom=.17, top=.83, hspace=.35, wspace=.30)
            for i, grid in enumerate(GRIDS):
                for j, criterion in enumerate(CRITERIA):
                    ax = axes[i, j]
                    for method, style in styles.items():
                        values = [summary[d, n, grid, criterion, method][f"{metric}_median"] for n in SIZES]
                        ax.plot(positions, values, color=style["color"], lw=1.2, marker="None", ls="-")
                        ax.plot(positions, values, **style, ls="none", markeredgewidth=.65,
                                zorder=5, clip_on=False)
                    ax.set_yscale("log")
                    ax.set_xticks(positions, labels=[str(n) for n in SIZES])
                    ax.set_xlim(-.35, len(SIZES) - 1 + .35)
                    ax.set_ylim(*limits)
                    style_axes(ax, (0, len(SIZES) - 1), (low, high))
                    ax.tick_params(axis="x", bottom=True, labelbottom=i == 1, labelsize=7)
                    ax.tick_params(axis="y", left=True, labelleft=j == 0, labelsize=8)
                    if i == 0:
                        ax.set_title(criterion.upper(), fontsize=10, pad=6)
                    if j == 0:
                        ax.set_ylabel(f"$M={grid}$\nTime (ms)", labelpad=6)
                    if i == 1:
                        ax.set_xlabel("$n$", labelpad=2)
            if metric == "total_ms":
                axes[0, 0].set_yticks([1e-2, 1, 1e2, 1e4, 1e6])
            handles = [Line2D([0], [0], **style, lw=1.2) for style in styles.values()]
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .995),
                       ncol=5, frameon=False, fontsize=8, columnspacing=1.3, handlelength=1.7)
            save_figure(fig, output, f"{stem}_d{d}", png=False)


def replay(archive: Path, output: Path):
    import matplotlib.pyplot as plt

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
        timing_figures(summary, figures, plt)
        report_forecast(archive / "reference_and_forecasting", tables, figures)
        (staging / "replay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for section in sections:
            (output / section).mkdir(exist_ok=True)
            for file in (staging / section).iterdir():
                file.replace(output / section / file.name)
        (staging / "replay_manifest.json").replace(output / "replay_manifest.json")

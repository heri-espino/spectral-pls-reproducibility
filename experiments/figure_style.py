"""Shared STIX styling for the manuscript and supplementary figures."""
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")
import awesomefigures as af
import matplotlib.pyplot as plt

# Manuscript palette with 80% opacity, including the neutral dense baseline.
COLORS = ("#fd9000cc", "#009c4ecc", "#0064d9cc", "#ad0087cc", "#555555cc")


@contextmanager
def paper_style():
    with matplotlib.rc_context():
        af.set_style("heri", font="STIXGeneral", use_tex=False, rasterize=True)
        plt.rcParams.update({
            "axes.prop_cycle": matplotlib.cycler(color=plt.rcParams["axes.prop_cycle"].by_key()["color"]),
            "axes.grid": False, "font.size": 9, "savefig.bbox": None,
            "mathtext.fontset": "stix", "font.family": "STIXGeneral",
            "pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "spectral-pls",
        })
        yield


def style_axes(ax, xbounds=None, ybounds=None):
    """End detached spines at the outer visible major ticks."""
    ax.spines[["top", "right"]].set_visible(False)
    for side, bounds, ticks, limits in (
        ("bottom", xbounds, ax.get_xticks(), ax.get_xlim()),
        ("left", ybounds, ax.get_yticks(), ax.get_ylim()),
    ):
        if bounds is None:
            visible = [t for t in ticks if limits[0] <= t <= limits[1]]
            bounds = (visible[0], visible[-1]) if len(visible) > 1 else limits
        spine = ax.spines[side]
        spine.set_position(("outward", 5))
        spine.set_bounds(*bounds)
        spine.set_color("black")
        spine.set_linewidth(.8)
    ax.minorticks_off()
    ax.grid(False)
    ax.tick_params(direction="out", length=3.5, width=.8, pad=3, labelsize=9)
    ax.xaxis.labelpad = ax.yaxis.labelpad = 5


def save_figure(fig, output, stem, *, png=True):
    try:
        for ext, metadata in (("pdf", {"CreationDate": None}), ("svg", {"Date": None})):
            fig.savefig(output / f"{stem}.{ext}", dpi=600, metadata=metadata)
        if png:
            fig.savefig(output / f"{stem}.png", dpi=600)
    finally:
        plt.close(fig)

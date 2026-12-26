"""Opt-in, hook-free Matplotlib styling with scoped rcParams."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..colors import RGBLike, to_rgb
from ..typography import Typography

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@dataclass(frozen=True)
class FigureStyle:
    """Publication defaults that do not install Matplotlib method hooks.

    Use the context for new artists; existing axes can be styled explicitly
    with apply_axes. No numeric scale, locator or data limit is set.
    """

    typography: Typography = field(default_factory=Typography)
    palette: Sequence[RGBLike] = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    grid: bool = True

    def rcparams(self) -> dict[str, object]:
        """Return new rcParams; callers may customize before applying."""
        from cycler import cycler

        colors = [tuple(to_rgb(color)) for color in self.palette]
        if not colors:
            raise ValueError("Style palette must not be empty.")
        n = len(colors)
        markers = ("o", "s", "^", "D", "P", "v", "X", "*")
        lines = ("-", "--", "-.", ":")
        return {
            **self.typography.rcparams(),
            "axes.prop_cycle": cycler(color=colors)
            + cycler(marker=[markers[i % len(markers)] for i in range(n)])
            + cycler(linestyle=[lines[i % len(lines)] for i in range(n)]),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": self.grid,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "lines.linewidth": 1.4,
            "lines.markersize": 3,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }

    @contextmanager
    def context(self) -> Iterator[None]:
        """Apply temporary rendering defaults; restore even on exceptions."""
        import matplotlib as mpl

        with mpl.rc_context(rc=self.rcparams()):
            yield


def apply_axes(ax: "Axes", *, grid: bool = True, spine_offset_pt: float = 0) -> None:
    """Style an existing Axes without adjusting ticks, limits or scales."""
    import math

    if not math.isfinite(spine_offset_pt) or spine_offset_pt < 0:
        raise ValueError("spine_offset_pt must be finite and nonnegative.")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_position(("outward", spine_offset_pt))
    ax.set_axisbelow(True)
    ax.grid(grid)

"""Explicit, portable font selection for Matplotlib figure creation."""

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Typography:
    """Font family and physical point sizes; strict mode rejects fallback."""

    family: str = "DejaVu Sans"
    body_pt: float = 9
    title_pt: float = 10
    ticks_pt: float = 8
    math_fontset: str = "stix"
    strict: bool = False

    def resolve(self) -> Path:
        """Return selected font file or raise when strict resolution fails."""
        from matplotlib.font_manager import FontProperties, findfont

        if not self.family.strip():
            raise ValueError("Font family cannot be empty.")
        return Path(
            findfont(FontProperties(family=[self.family]), fallback_to_default=not self.strict)
        )

    def rcparams(self) -> dict[str, object]:
        """Return typography settings without mutating process configuration."""
        if any(
            not math.isfinite(v) or v <= 0 for v in (self.body_pt, self.title_pt, self.ticks_pt)
        ):
            raise ValueError("Font sizes must be finite positive points.")
        if self.strict:
            self.resolve()
        return {
            "font.family": [self.family],
            "font.size": self.body_pt,
            "axes.labelsize": self.body_pt,
            "axes.titlesize": self.title_pt,
            "xtick.labelsize": self.ticks_pt,
            "ytick.labelsize": self.ticks_pt,
            "legend.fontsize": self.ticks_pt,
            "mathtext.fontset": self.math_fontset,
            "text.usetex": False,
        }

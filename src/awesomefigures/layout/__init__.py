"""Physical figure geometry, distinct from data or axis limits."""

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class FigureSize:
    """Figure width and height measured in inches, millimeters, or PDF points."""

    width: float
    height: float
    unit: Literal["in", "mm", "pt"] = "mm"

    def inches(self) -> tuple[float, float]:
        """Convert geometry to inches (72 PDF points/inch, not TeX points)."""
        if not all(math.isfinite(v) and v > 0 for v in (self.width, self.height)):
            raise ValueError("Figure dimensions must be finite and positive.")
        if self.unit not in {"in", "mm", "pt"}:
            raise ValueError("unit must be in, mm or pt.")
        scale = {"in": 1, "mm": 25.4, "pt": 72}[self.unit]
        return self.width / scale, self.height / scale

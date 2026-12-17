"""Immutable palette results and renderer adapters."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from ..colors import GamutColor, to_hex

if TYPE_CHECKING:
    from matplotlib.colors import ListedColormap


@dataclass(frozen=True)
class GeneratedPalette:
    """Ordered, immutable colors with gamut provenance for each sample."""

    kind: Literal["categorical", "sequential", "diverging"]
    samples: tuple[GamutColor, ...]

    @property
    def rgb(self) -> tuple[tuple[float, float, float], ...]:
        """Unquantized sRGB coordinates suitable for plotting."""
        return tuple(sample.rgb for sample in self.samples)

    @property
    def hex(self) -> tuple[str, ...]:
        """8-bit representations; constraints apply before quantization."""
        return tuple(to_hex(rgb) for rgb in self.rgb)

    def as_cmap(self, name: str = "awesomefigures") -> "ListedColormap":
        """Create a sampled Matplotlib colormap without global registration."""
        from matplotlib.colors import ListedColormap

        return ListedColormap(self.rgb, name=name)

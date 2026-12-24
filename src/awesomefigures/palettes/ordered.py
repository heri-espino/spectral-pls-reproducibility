"""Sequential and diverging sampled palettes in OKLCH."""

import numpy as np

from ..colors import map_oklch
from .model import GeneratedPalette


def _count(n: int, minimum: int) -> None:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < minimum:
        raise ValueError(f"n must be an integer >= {minimum}.")


def sequential(
    n: int,
    *,
    hue: float = 250,
    lightness: tuple[float, float] = (0.25, 0.95),
    chroma: float = 0.13,
) -> GeneratedPalette:
    """Sample a strictly ordered OKLab-lightness ramp at a fixed hue.

    The ramp can ascend or descend. This controls perceptual lightness,
    not exact WCAG luminance, and does not ensure uniform Delta E steps.
    """
    _count(n, 2)
    start, end = lightness
    if start == end:
        raise ValueError("Lightness endpoints must differ.")
    samples = tuple(map_oklch(float(level), chroma, hue) for level in np.linspace(start, end, n))
    return GeneratedPalette("sequential", samples)


def diverging(
    n: int,
    *,
    hues: tuple[float, float] = (250, 30),
    edge_lightness: float = 0.35,
    center_lightness: float = 0.95,
    edge_chroma: float = 0.15,
) -> GeneratedPalette:
    """Sample symmetric OKLCH ramps around a single neutral (odd n) center.

    The two branches share requested lightness and chroma profiles, but
    gamut mapping may reduce their actual chromas by different amounts.
    """
    _count(n, 3)
    if n % 2 == 0:
        raise ValueError("Use odd n for a single, explicit neutral center.")
    if not 0 <= edge_lightness < center_lightness <= 1:
        raise ValueError("Require 0 <= edge_lightness < center_lightness <= 1.")
    left, right = hues
    samples = []
    for t in np.linspace(-1, 1, n):
        level = center_lightness + abs(t) * (edge_lightness - center_lightness)
        samples.append(
            map_oklch(float(level), float(abs(t) * edge_chroma), left if t < 0 else right)
        )
    return GeneratedPalette("diverging", tuple(samples))

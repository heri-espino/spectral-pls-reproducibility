"""Palette-level diagnostics separated from figure rendering and optimization."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..colors import RGBLike, contrast_ratio, relative_luminance, srgb_to_oklab, to_rgb

_CVD_TYPES = {
    "protanopia": "protanomaly",
    "deuteranopia": "deuteranomaly",
    "tritanopia": "tritanomaly",
}


def simulate_cvd(colors: Sequence[RGBLike], mode: str, *, severity: float = 100) -> np.ndarray:
    """Approximate CVD using Colorspacious/Machado et al. (2009).

    Return clipped display sRGB coordinates; not a model of an individual.
    """
    from colorspacious import cspace_convert

    if mode not in _CVD_TYPES or not np.isfinite(severity) or not 0 <= severity <= 100:
        raise ValueError("Unknown CVD mode or invalid severity [0, 100].")
    rgb = np.array([to_rgb(color) for color in colors])
    if not len(rgb):
        raise ValueError("At least one color is required.")
    space = {"name": "sRGB1+CVD", "cvd_type": _CVD_TYPES[mode], "severity": severity}
    return np.clip(cspace_convert(rgb, space, "sRGB1"), 0, 1)


@dataclass(frozen=True)
class PaletteDiagnostics:
    """Numerical evidence, not an accessibility certification."""

    background_contrasts: tuple[float, ...]
    minimum_oklab_distance: float | None
    minimum_luminance_gap: float | None
    cvd_minimum_distances: dict[str, float | None]
    warnings: tuple[str, ...]


def _minimum_distance(colors: Sequence[RGBLike]) -> float | None:
    lab = [srgb_to_oklab(color) for color in colors]
    return min((float(np.linalg.norm(a - b)) for a, b in combinations(lab, 2)), default=None)


def diagnose_palette(
    colors: Sequence[RGBLike],
    *,
    background: RGBLike = "#FFFFFF",
    min_contrast: float = 3.0,
    min_distance: float = 0.05,
    cvd: bool = False,
) -> PaletteDiagnostics:
    """Report all-pairs OKLab/luminance separation and background contrast.

    The configurable distance is a heuristic screening threshold, not a
    standardized accessibility threshold. Use redundant markers/labels.
    """
    if (
        not len(colors)
        or not 1 <= min_contrast <= 21
        or not np.isfinite(min_distance)
        or min_distance < 0
    ):
        raise ValueError("Require nonempty colors and valid thresholds.")
    contrasts = tuple(contrast_ratio(color, background) for color in colors)
    distance = _minimum_distance(colors)
    gaps = [abs(relative_luminance(a) - relative_luminance(b)) for a, b in combinations(colors, 2)]
    cvd_distances = (
        {mode: _minimum_distance(simulate_cvd(colors, mode)) for mode in _CVD_TYPES} if cvd else {}
    )
    messages = []
    if min(contrasts) < min_contrast:
        messages.append("Some colors miss the requested background contrast.")
    if distance is not None and distance < min_distance:
        messages.append("Some colors are close in OKLab.")
    for mode, value in cvd_distances.items():
        if value is not None and value < min_distance:
            messages.append(f"Some simulated {mode} colors are close in OKLab.")
    return PaletteDiagnostics(
        contrasts, distance, min(gaps, default=None), cvd_distances, tuple(messages)
    )

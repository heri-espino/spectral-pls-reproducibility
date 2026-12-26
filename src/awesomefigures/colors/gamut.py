"""Explicit sRGB gamut detection and OKLCH chroma-reduction mapping."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .conversions import linear_to_srgb, oklch_to_linear_srgb


def in_srgb_gamut(linear_rgb: Sequence[float] | np.ndarray, *, tol: float = 1e-10) -> bool:
    """Return whether linear RGB lies inside the sRGB gamut."""
    rgb = np.asarray(linear_rgb, dtype=float)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative.")
    return bool(rgb.shape == (3,) and np.all(rgb >= -tol) and np.all(rgb <= 1 + tol))


@dataclass(frozen=True)
class GamutColor:
    """An sRGB color with requested and attained OKLCH chroma."""

    rgb: tuple[float, float, float]
    lightness: float
    hue: float
    requested_chroma: float
    actual_chroma: float

    @property
    def reduced(self) -> bool:
        """Whether the chroma constraint required relaxation."""
        return self.actual_chroma < self.requested_chroma


def map_oklch(lightness: float, chroma: float, hue: float) -> GamutColor:
    """Reduce chroma at fixed OKLCH lightness and hue to fit sRGB.

    Bisection retains an in-gamut candidate on the ray from neutral.
    The returned chroma is feasible to numerical precision, not a
    certification of global maximality. Only boundary roundoff is clipped.
    At zero chroma, hue has no perceptual meaning.
    """
    if not all(map(math.isfinite, (lightness, chroma, hue))):
        raise ValueError("OKLCH coordinates must be finite.")
    if not 0 <= lightness <= 1 or not 0 <= chroma <= 1:
        raise ValueError("Require lightness and chroma in [0, 1].")
    hue %= 360
    if lightness in (0.0, 1.0):
        return GamutColor((lightness,) * 3, lightness, hue, chroma, 0.0)
    lo, hi = 0.0, chroma
    rgb = oklch_to_linear_srgb(lightness, chroma, hue)
    if in_srgb_gamut(rgb, tol=1e-14 * lightness**3):
        lo = chroma
    else:
        rgb = oklch_to_linear_srgb(lightness, 0, hue)
        for _ in range(48):
            midpoint = (lo + hi) / 2
            candidate = oklch_to_linear_srgb(lightness, midpoint, hue)
            if in_srgb_gamut(candidate, tol=1e-14 * lightness**3):
                lo, rgb = midpoint, candidate
            else:
                hi = midpoint
    encoded = linear_to_srgb(rgb, clip=True)
    return GamutColor(tuple(map(float, encoded)), lightness, hue, chroma, lo)

"""D65 sRGB transfer functions and OKLab/OKLCH (Ottosson, 2020)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .parsing import RGBLike, _as_rgb_array


def srgb_to_linear(rgb: RGBLike) -> np.ndarray:
    """Decode sRGB channels to linear-light RGB."""
    c = _as_rgb_array(rgb)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear_rgb: Sequence[float] | np.ndarray, *, clip: bool = False) -> np.ndarray:
    """Encode linear-light RGB as sRGB.

    Parameters
    ----------
    linear_rgb:
        Linear RGB triple. Values may be outside ``[0, 1]`` while checking
        gamut feasibility.
    clip:
        If true, clip encoded values to the sRGB gamut.
    """
    x = np.asarray(linear_rgb, dtype=float)
    if x.shape != (3,) or not np.all(np.isfinite(x)):
        raise ValueError("linear_rgb must contain exactly three finite channels.")
    c = np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055,
    )
    return np.clip(c, 0, 1) if clip else c


def oklch_to_linear_srgb(lightness: float, chroma: float, hue: float) -> np.ndarray:
    """Convert OKLCH to linear sRGB without gamut clipping.

    ``hue`` is expressed in degrees.
    """
    if not all(map(math.isfinite, (lightness, chroma, hue))) or chroma < 0:
        raise ValueError("OKLCH coordinates must be finite and chroma nonnegative.")
    h = math.radians(hue % 360.0)
    a = chroma * math.cos(h)
    b = chroma * math.sin(h)

    l_ = lightness + 0.3963377774 * a + 0.2158037573 * b
    m_ = lightness - 0.1055613458 * a - 0.0638541728 * b
    s_ = lightness - 0.0894841775 * a - 1.2914855480 * b

    l = l_**3
    m = m_**3
    s = s_**3

    return np.array(
        [
            4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
        ],
        dtype=float,
    )


def srgb_to_oklab(color: RGBLike) -> np.ndarray:
    """Convert an sRGB color to OKLab coordinates."""
    r, g, b = srgb_to_linear(color)
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_, m_, s_ = np.cbrt([l, m, s])
    return np.array(
        [
            0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        ],
        dtype=float,
    )


def delta_e_ok(color_a: RGBLike, color_b: RGBLike) -> float:
    """Euclidean color distance in OKLab."""
    return float(np.linalg.norm(srgb_to_oklab(color_a) - srgb_to_oklab(color_b)))


def oklab_to_linear_srgb(lightness: float, a: float, b: float) -> np.ndarray:
    """Convert finite OKLab coordinates to unclipped D65 linear sRGB."""
    if not all(map(math.isfinite, (lightness, a, b))):
        raise ValueError("OKLab coordinates must be finite.")
    return oklch_to_linear_srgb(lightness, math.hypot(a, b), math.degrees(math.atan2(b, a)))


def srgb_to_oklch(color: RGBLike) -> np.ndarray:
    """Return OKLCH (lightness, chroma, hue in degrees), with neutral hue zero."""
    lightness, a, b = srgb_to_oklab(color)
    chroma = math.hypot(a, b)
    hue = math.degrees(math.atan2(b, a)) % 360 if chroma > 1e-7 else 0.0
    return np.array([lightness, chroma, hue])

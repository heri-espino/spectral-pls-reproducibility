"""WCAG relative luminance and contrast of opaque encoded sRGB colors."""

from .conversions import srgb_to_linear
from .parsing import RGBLike


def relative_luminance(color: RGBLike) -> float:
    """Return WCAG relative luminance ``Y`` in ``[0, 1]``."""
    r, g, b = srgb_to_linear(color)
    return float(0.2126 * r + 0.7152 * g + 0.0722 * b)


def contrast_ratio(color_a: RGBLike, color_b: RGBLike) -> float:
    """Return the WCAG contrast ratio between two opaque sRGB colors."""
    ya = relative_luminance(color_a)
    yb = relative_luminance(color_b)
    hi, lo = max(ya, yb), min(ya, yb)
    return (hi + 0.05) / (lo + 0.05)

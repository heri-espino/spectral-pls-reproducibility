"""RGB inputs and 8-bit hexadecimal interchange."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

RGBLike = str | Sequence[float] | np.ndarray


def _as_rgb_array(color: RGBLike) -> np.ndarray:
    """Convert a hex string or RGB triple to an sRGB array in ``[0, 1]``."""
    if isinstance(color, str):
        value = color.strip()
        if value.startswith("#"):
            hex_value = value[1:]
            if len(hex_value) == 3:
                hex_value = "".join(ch * 2 for ch in hex_value)
            if len(hex_value) != 6:
                raise ValueError(f"Expected #RRGGBB or #RGB, got {color!r}.")
            try:
                return np.array(
                    [int(hex_value[i : i + 2], 16) / 255 for i in (0, 2, 4)],
                    dtype=float,
                )
            except ValueError as exc:
                raise ValueError(f"Invalid hex color {color!r}.") from exc

        if value.lower() in {"black", "white"}:
            return np.full(3, float(value.lower() == "white"))
        # Follow Matplotlib's normal color syntax for named colors, Tableau
        # colors, CSS4 names, etc.  Import lazily to keep this low-level
        # module lightweight at import time.
        try:
            from matplotlib.colors import to_rgb as mpl_to_rgb

            return np.asarray(mpl_to_rgb(value), dtype=float)
        except ImportError as exc:
            raise ValueError(
                "Use RGB or hexadecimal inputs, or install awesomefigures[plot] for named colors."
            ) from exc
        except ValueError as exc:
            raise ValueError(f"Invalid Matplotlib color {color!r}.") from exc

    arr = np.asarray(color, dtype=float)
    if arr.shape != (3,):
        raise ValueError("RGB colors must contain exactly three channels.")
    if np.any(~np.isfinite(arr)):
        raise ValueError("RGB channels must be finite.")
    if np.any((arr < 0) | (arr > 1)):
        raise ValueError("RGB channels must lie in [0, 1].")
    return arr


def to_rgb(color: RGBLike) -> np.ndarray:
    """Return an sRGB triple in ``[0, 1]``."""
    return _as_rgb_array(color).copy()


def to_hex(color: RGBLike) -> str:
    """Return ``#RRGGBB`` for an sRGB triple or hex input."""
    rgb = _as_rgb_array(color)
    values = np.clip(np.rint(rgb * 255), 0, 255).astype(int)
    return "#" + "".join(f"{value:02X}" for value in values)

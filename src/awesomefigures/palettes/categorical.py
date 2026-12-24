"""Hue-parameterized categorical palettes and finite-domain maximin selection."""

import math
from collections.abc import Sequence

import numpy as np

from ..colors import RGBLike, contrast_ratio, map_oklch, srgb_to_oklab
from .model import GeneratedPalette


def categorical(
    hues: Sequence[float],
    *,
    lightness: float = 0.55,
    chroma: float = 0.15,
    background: RGBLike = "#FFFFFF",
    min_contrast: float = 1.0,
) -> GeneratedPalette:
    """Construct colors at specified OKLCH lightness/chroma and hue (degrees).

    Chroma is reduced if necessary. Reject, rather than silently changing
    lightness, if any opaque color misses the background contrast threshold.
    """
    if len(hues) == 0:
        raise ValueError("At least one hue is required.")
    if not math.isfinite(min_contrast) or not 1 <= min_contrast <= 21:
        raise ValueError("min_contrast must be in [1, 21].")
    samples = tuple(map_oklch(lightness, chroma, hue) for hue in hues)
    if any(contrast_ratio(sample.rgb, background) < min_contrast for sample in samples):
        raise ValueError("At least one mapped color fails background contrast.")
    return GeneratedPalette("categorical", samples)


def maximin(
    n: int,
    *,
    hues: Sequence[float] = tuple(range(0, 360, 10)),
    lightness_levels: Sequence[float] = (0.40, 0.55, 0.70),
    chroma: float = 0.15,
    background: RGBLike = "#FFFFFF",
    min_contrast: float = 3.0,
    min_distance: float = 0.0,
) -> GeneratedPalette:
    """Select a deterministic greedy maximin subset of an OKLCH candidate grid.

    Maximize the smallest Euclidean OKLab distance to already selected
    candidates at each step. Initialize with maximum background contrast;
    ties resolve by candidate order. Reject threshold failures explicitly.
    No global optimum or universal accessibility is implied.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer.")
    if not 1 <= min_contrast <= 21 or not math.isfinite(min_distance) or min_distance < 0:
        raise ValueError("Invalid contrast or distance threshold.")
    candidates = [
        map_oklch(lightness, chroma, hue) for lightness in lightness_levels for hue in hues
    ]
    candidates = [
        sample for sample in candidates if contrast_ratio(sample.rgb, background) >= min_contrast
    ]
    # Different requested hues may collapse to the same neutral color.
    candidates = list({sample.rgb: sample for sample in candidates}.values())
    if len(candidates) < n:
        raise ValueError("Insufficient distinct feasible candidates.")
    lab = np.array([srgb_to_oklab(sample.rgb) for sample in candidates])
    first = int(np.argmax([contrast_ratio(sample.rgb, background) for sample in candidates]))
    chosen = [first]
    distance = np.linalg.norm(lab - lab[first], axis=1)
    distance[first] = -np.inf
    while len(chosen) < n:
        index = int(np.argmax(distance))
        if distance[index] < min_distance or distance[index] <= 1e-12:
            raise ValueError("Greedy selection cannot satisfy requested separation.")
        chosen.append(index)
        distance = np.minimum(distance, np.linalg.norm(lab - lab[index], axis=1))
        distance[chosen] = -np.inf
    return GeneratedPalette("categorical", tuple(candidates[i] for i in chosen))

"""Results of penalized trend estimation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FitResult:
    """Output of a finite-difference penalized least-squares fit.

    Attributes
    ----------
    trend : numpy.ndarray
        Estimated in-sample trend.
    residual : numpy.ndarray
        Observed values minus the fitted trend.
    lambda_ : float
        Penalty parameter, possibly positive infinity.
    order : int
        Finite-difference order.
    mu : float
        Fixed or observed-difference plug-in reference mean.
    edf_conditional : float
        Trace of the smoothing operator, conditional on fixed mu.
    smoothness : float
        Normalized trace-based smoothness on [0, 1].
    guerrero_smoothness : float
        Original Guerrero trace-based smoothness index.
    """

    trend: np.ndarray
    residual: np.ndarray
    lambda_: float
    order: int
    mu: float
    edf_conditional: float
    smoothness: float
    guerrero_smoothness: float



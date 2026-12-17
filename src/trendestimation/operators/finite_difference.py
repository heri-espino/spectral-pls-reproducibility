"""Finite-difference operators for equally spaced observations."""
from __future__ import annotations

from math import comb

import numpy as np


def difference_matrix(n: int, order: int) -> np.ndarray:
    """Build the order-d forward-difference matrix.

    Parameters
    ----------
    n : int
        Number of equally spaced observations; must be positive.
    order : int
        Nonnegative difference order strictly less than n.

    Returns
    -------
    numpy.ndarray
        Array with shape (n - order, n). The order-zero matrix is
        the n-by-n identity.

    Notes
    -----
    For order two, each row contains the stencil [1, -2, 1].
    """
    if int(n) != n or int(order) != order or not 0 <= order < n:
        raise ValueError("Require integer n >= 1 and 0 <= order < n.")
    n, order = int(n), int(order)
    if order == 0:
        return np.eye(n)
    matrix = np.zeros((n - order, n), dtype=float)
    rows = np.arange(n - order)
    for j in range(order + 1):
        matrix[rows, rows + j] = (-1.0) ** (order - j) * comb(order, j)
    return matrix



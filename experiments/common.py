"""Shared spectral PLS calculations used by the paper experiments."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from scipy.optimize import minimize_scalar
from scipy.special import expit

CRITERIA = ("cv", "gcv", "sure")
SIGMA2 = 0.25


def difference_matrix(n: int, d: int) -> np.ndarray:
    return np.diff(np.eye(n), n=d, axis=0)


class Prepared:
    """Fixed-reference spectral representation with deletion-fold references."""

    def __init__(self, y: np.ndarray, d: int):
        self.y = np.asarray(y, dtype=float)
        self.d = d
        self.D = difference_matrix(len(self.y), d)
        u, singular, vt = svd(self.D, full_matrices=False, lapack_driver="gesvd")
        self.V = vt.T
        self.rho = singular**2
        self.B = self.V**2
        self.g = u.sum(axis=0) / singular
        self.gamma = u.sum(axis=0) ** 2 / (len(self.y) - d)
        differences = self.D @ self.y
        self.mu = float(differences.mean())
        valid = self.D == 0
        if np.any(valid.sum(axis=0) == 0):
            raise ValueError("No complete difference stencil remains in a deletion fold")
        self.fold_mu = (valid.T @ differences) / valid.sum(axis=0)
        self.z = vt @ self.y - self.mu * self.g

    def weights(self, log_lambda: float) -> np.ndarray:
        if np.isneginf(log_lambda):
            return np.zeros_like(self.rho)
        if np.isposinf(log_lambda):
            return np.ones_like(self.rho)
        return expit(np.log(self.rho) + log_lambda)

    def evaluate(self, weights: np.ndarray, criterion: str) -> np.ndarray:
        w = np.asarray(weights, dtype=float)
        if w.ndim == 1:
            w = w[:, None]
        residual = self.V @ (w * self.z[:, None])
        n = len(self.y)
        if criterion == "cv":
            shift = self.V @ (w * self.g[:, None])
            deleted = (residual + (self.mu - self.fold_mu)[:, None] * shift) / (self.B @ w)
            return np.mean(deleted**2, axis=0)
        removed = (1 - self.gamma) @ w
        rss = np.sum(residual**2, axis=0)
        if criterion == "gcv":
            return n * rss / removed**2
        if criterion == "sure":
            return rss / n + SIGMA2 * (1 - 2 * removed / n)
        raise ValueError(f"Unknown criterion: {criterion}")

    def fit(self, weights: np.ndarray) -> np.ndarray:
        return self.y - self.V @ (np.asarray(weights) * self.z)

    def select(self, criterion: str, grid_size: int = 6001):
        grid = np.linspace(-25, 35, grid_size)
        chunks = np.array_split(grid, 24)
        scores = np.concatenate(
            [self.evaluate(expit(np.log(self.rho)[:, None] + part), criterion) for part in chunks]
        )

        def objective(value: float) -> float:
            return float(self.evaluate(self.weights(value), criterion)[0])

        candidates = [(float(scores[0]), grid[0]), (float(scores[-1]), grid[-1])]
        minima = np.flatnonzero((scores[1:-1] < scores[:-2]) & (scores[1:-1] < scores[2:])) + 1
        for i in minima:
            refined = minimize_scalar(objective, bounds=(grid[i - 1], grid[i + 1]), method="bounded")
            candidates.extend(((float(scores[i]), grid[i]), (float(refined.fun), float(refined.x))))
        lower_score = SIGMA2 if criterion == "sure" else float(
            self.evaluate(self.rho / self.rho.max(), criterion)[0]
        )
        candidates.extend(((lower_score, -np.inf), (float(self.evaluate(np.ones_like(self.rho), criterion)[0]), np.inf)))
        score, log_lambda = min(candidates, key=lambda item: item[0])
        weights = self.weights(log_lambda)
        penalty = 0.0 if np.isneginf(log_lambda) else (np.inf if np.isposinf(log_lambda) else float(np.exp(log_lambda)))
        return {
            "score": score,
            "smoothness": float(weights.mean()),
            "lambda": penalty,
            "fit": self.fit(weights),
        }


def continuation(fit: np.ndarray, d: int, mu: float, horizon: int, window: int = 8) -> np.ndarray:
    """Endpoint-anchored degree-(d-1) continuation with d-th difference mu."""
    history = np.arange(1 - window, 1, dtype=float)
    future = np.arange(1, horizon + 1, dtype=float)
    historical_reference = mu * history**d / math.factorial(d)
    future_reference = mu * future**d / math.factorial(d)
    if d == 1:
        return fit[-1] + future_reference
    design = (history[:, None] / (window - 1)) ** np.arange(1, d)
    future_design = (future[:, None] / (window - 1)) ** np.arange(1, d)
    coefficients = np.linalg.lstsq(
        design, fit[-window:] - fit[-1] - historical_reference, rcond=None
    )[0]
    return fit[-1] + future_reference + future_design @ coefficients


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

"""Alternative backends for *full trend reconstruction* in PLS smoothing.

This module deliberately does not replace TrendSmoother's SVD-based
selection-criterion implementation. It compares equivalent, reusable
full-trend fitters without silently claiming Cholesky can supply exact
spectral EDF, CV leverages or smoothness indices at the same cost.

Methods
-------
svd: full SVD of the finite-difference matrix (existing baseline).
eigh: symmetric eigen-decomposition of the formed D.T @ D.
cholesky: positive-definite Cholesky factorization in lower band storage
          of I + lambda * D.T @ D, newly computed for each lambda.

Full SVD and eigh reuse dense spectral bases across penalties; Cholesky
builds the penalty directly in banded form without a dense n-by-n Q.
The fit-only convenience interfaces now default to full SVD; explicit
banded Cholesky remains available for timing-sensitive workloads. TrendSmoother and select_lambda retain
their spectral backend because EDF/smoothness and CV/GCV selection need
spectral summaries or hat-matrix diagnostics, not just a fitted curve.
"""
from __future__ import annotations

from math import comb
from typing import Literal

import numpy as np
from scipy.linalg import (
    cho_solve_banded, cholesky_banded, eigh, svd,
)
from scipy.special import binom

from ..operators import difference_matrix
from .._structured_solvers import StructuredSystem

FitBackend = Literal["svd", "eigh", "cholesky", "banded_lu", "sparse_lu", "sparse_cholesky", "pcg"]


def _penalty_lower_bands(n: int, d: int) -> np.ndarray:
    """Return the lower-band representation of D_d.T @ D_d.

    bands[k, i] stores Q[i+k, i]; only d+1 diagonals are allocated.
    """
    bands = np.zeros((d + 1, n), dtype=float)
    coeff = [(-1) ** (d - j) * comb(d, j) for j in range(d + 1)]
    for first in range(n - d):
        for a, ca in enumerate(coeff):
            for b in range(a, d + 1):
                bands[b - a, first + a] += ca * coeff[b]
    return bands


class PreparedPLSSolver:
    """Fit the *same* PLS trends with dense, banded, sparse, or iterative backends.

    Parameters
    ----------
    n : int
        Series length, at least one.
    order : int, default=2
        Forward difference order with 0 <= order < n.
    method : {"svd", "eigh", "cholesky", "banded_lu", "sparse_lu", "sparse_cholesky", "pcg"}, default="svd"
        Solver used for the fitted trend. The default is full spectral SVD
        with shift-free trend reconstruction. Measured runtimes depend on
        n, d, the number of fits, and hardware; explicit svd and eigh
        remain supported. Criterion selection and EDF are not computed here.

    Notes
    -----
    Unlike TrendSmoother.fit, fit returns only the reconstructed 1-D trend;
    EDF, normalized smoothness, CV, GCV, AICc, BIC and MLE are handled by
    the existing spectral API. This prevents hiding expensive spectral work
    inside a supposedly fast Cholesky fit.
    """

    def __init__(
        self, n: int, order: int = 2, *, method: FitBackend = "svd",
        preconditioner: str = "fft", cg_rtol: float = 1e-9,
        cg_maxiter: int | None = None, factor_cache: bool = False,
    ) -> None:
        if (isinstance(n, (bool, np.bool_)) or
                not isinstance(n, (int, np.integer)) or n < 1):
            raise ValueError("n must be a positive integer.")
        if (isinstance(order, (bool, np.bool_)) or
                not isinstance(order, (int, np.integer)) or not 0 <= order < n):
            raise ValueError("order must be an integer in [0, n).")
        if method not in ("svd", "eigh", "cholesky", "banded_lu",
                          "sparse_lu", "sparse_cholesky", "pcg"):
            raise ValueError("Unknown fit-only backend.")

        self.n = int(n)
        self.order = int(order)
        self.method = method
        self.eigenvectors: np.ndarray | None = None
        self.eigenvalues: np.ndarray | None = None
        self.penalty_bands: np.ndarray | None = None
        self.left_singular_vectors: np.ndarray | None = None
        self.singular_values: np.ndarray | None = None
        self.structured: StructuredSystem | None = None
        self._band_factors: dict[float, np.ndarray] = {}
        self._factor_cache = bool(factor_cache)

        if method in StructuredSystem.METHODS:
            self.structured = StructuredSystem(
                self.n, self.order, method,
                preconditioner=preconditioner, cg_rtol=cg_rtol,
                cg_maxiter=cg_maxiter, factor_cache=factor_cache,
            )
        elif method == "cholesky":
            self.penalty_bands = _penalty_lower_bands(self.n, self.order)
        else:
            D = difference_matrix(self.n, self.order)
            if method == "svd":
                left, singular, vh = svd(D, full_matrices=True, check_finite=True)
                self.left_singular_vectors = left
                self.singular_values = singular
                self.eigenvectors = vh.T
                self.eigenvalues = np.r_[
                    singular * singular, np.zeros(self.order),
                ]
            else:
                values, vectors = eigh(D.T @ D, check_finite=True)
                # The d exactly unpenalized modes are the first d sorted
                # eigenpairs. Floating-point roundoff may perturb zero.
                values[:self.order] = 0.0
                if np.any(values[self.order:] <= 0):
                    raise ArithmeticError(
                        "eigh could not resolve the positive penalty spectrum; "
                        "use method='svd' for this ill-conditioned case."
                    )
                self.eigenvectors = vectors
                self.eigenvalues = values

    def _prepare(
        self, y, mu: float | Literal["data"],
    ) -> tuple[np.ndarray, np.ndarray]:
        observed = np.asarray(y, dtype=float)
        if (observed.ndim != 1 or observed.size != self.n
                or not np.all(np.isfinite(observed))):
            raise ValueError("y must be a finite one-dimensional array of length n.")
        if mu == "data":
            # np.diff avoids allocating an n-by-n difference matrix.
            reference_mean = float(np.mean(np.diff(observed, n=self.order)))
        else:
            reference_mean = float(mu)
        if not np.isfinite(reference_mean):
            raise ValueError("mu must be finite.")
        if self.order == 0:
            reference = np.full(self.n, reference_mean)
        else:
            reference = reference_mean * binom(
                np.arange(self.n, dtype=float), self.order,
            )
        if not np.all(np.isfinite(reference)):
            raise OverflowError("The polynomial reference is not representable.")
        return observed, reference

    def _fit_prepared(
        self,
        observed: np.ndarray,
        reference: np.ndarray,
        lam: float,
        coordinates: np.ndarray | None,
    ) -> np.ndarray:
        if np.isnan(lam) or lam < 0:
            raise ValueError("lambda_ must be nonnegative, possibly infinity.")
        if lam == 0:
            return observed.copy()

        if self.method == "svd":
            # The full SVD supports stable, shift-free PLS reconstruction.
            # Avoid forming p_mu + H(y-p_mu), which can lose significant
            # digits when p_mu is a high-degree polynomial.
            assert self.eigenvectors is not None
            assert self.left_singular_vectors is not None
            assert self.singular_values is not None
            r = self.n - self.order
            sigma = self.singular_values
            vectors = self.eigenvectors[:, :r]
            mean = float(reference[self.order])
            weights = (
                np.ones(r, dtype=float) if np.isinf(lam)
                else np.exp(-np.logaddexp(
                    0.0, -(np.log(lam) + 2.0 * np.log(sigma)),
                ))
            )
            shift = self.left_singular_vectors.T @ np.ones(r)
            coordinates = (
                weights * (vectors.T @ observed)
                - mean * (weights / sigma) * shift
            )
            return observed - vectors @ coordinates

        centered = observed - reference
        if self.method == "cholesky":
            if np.isinf(lam):
                if self.order == 0:
                    return reference.copy()
                # Orthonormal polynomial space, independent of lambda.
                # Legendre basis avoids a poorly scaled raw Vandermonde.
                grid = np.linspace(-1.0, 1.0, self.n)
                basis = np.polynomial.legendre.legvander(
                    grid, self.order - 1,
                )
                projected = basis @ np.linalg.lstsq(
                    basis, centered, rcond=None,
                )[0]
                return reference + projected
            assert self.penalty_bands is not None
            factor = self._band_factors.get(lam)
            if factor is None:
                ab = lam * self.penalty_bands.copy()
                ab[0, :] += 1.0
                if not np.all(np.isfinite(ab)):
                    raise OverflowError("The banded system overflows float64.")
                factor = cholesky_banded(
                    ab, lower=True, overwrite_ab=True, check_finite=False,
                )
                if self._factor_cache:
                    self._band_factors[lam] = factor
            solution = cho_solve_banded(
                (factor, True), centered, check_finite=False,
            )
            return reference + solution

        assert self.eigenvalues is not None
        assert self.eigenvectors is not None
        alpha = (
            (self.eigenvalues == 0).astype(float)
            if np.isinf(lam)
            else 1.0 / (1.0 + lam * self.eigenvalues)
        )
        if coordinates is None:
            coordinates = self.eigenvectors.T @ centered
        return reference + self.eigenvectors @ (alpha * coordinates)

    def fit(
        self, y, *, lambda_: float,
        mu: float | Literal["data"] = 0.0,
    ) -> np.ndarray:
        """Compute one full fitted trend, without spectral diagnostics."""
        if self.structured is not None:
            return self._fit_structured(y, float(lambda_), mu)
        observed, reference = self._prepare(y, mu)
        return self._fit_prepared(
            observed, reference, float(lambda_), None,
        )

    def fit_many(
        self, y, lambdas, *, mu: float | Literal["data"] = 0.0,
    ) -> np.ndarray:
        """Compute fitted trends for multiple penalties, reusing projections.

        Returns an array with one fitted trend per row. For dense spectral
        methods the projection of y-p_mu is shared. Cholesky refactorizes
        the banded system for each distinct finite positive penalty.
        """
        penalties = np.asarray(lambdas, dtype=float)
        if penalties.ndim != 1 or not np.all(~np.isnan(penalties)):
            raise ValueError("lambdas must be a one-dimensional non-NaN array.")
        if np.any(penalties < 0):
            raise ValueError("lambdas must be nonnegative.")
        if self.structured is not None:
            return np.asarray([
                self._fit_structured(y, float(lam), mu) for lam in penalties
            ]).reshape(penalties.size, self.n)
        observed, reference = self._prepare(y, mu)
        coords = None
        if self.eigenvectors is not None and self.method != "svd":
            coords = self.eigenvectors.T @ (observed - reference)
        return np.asarray([
            self._fit_prepared(observed, reference, float(lam), coords)
            for lam in penalties
        ]).reshape(penalties.size, self.n)

    def _fit_structured(self, y, lam, mu):
        observed = np.asarray(y, dtype=float)
        if observed.ndim != 1 or observed.size != self.n or not np.all(np.isfinite(observed)):
            raise ValueError("y must be a finite one-dimensional array of length n.")
        if np.isnan(lam) or lam < 0:
            raise ValueError("lambda_ must lie in [0, infinity].")
        mean = (float(np.mean(np.diff(observed, n=self.order)))
                if mu == "data" else float(mu))
        if not np.isfinite(mean):
            raise ValueError("mu must be finite or 'data'.")
        if lam == 0:
            return observed.copy()
        if np.isinf(lam):
            if self.order == 0:
                return np.full(self.n, mean)
            reference = mean * binom(np.arange(self.n, dtype=float), self.order)
            if not np.all(np.isfinite(reference)):
                raise OverflowError("Polynomial constrained limit overflows.")
            z = np.linspace(-1., 1., self.n)
            V = np.polynomial.legendre.legvander(z, self.order-1)
            return reference + V @ np.linalg.lstsq(V, observed-reference, rcond=None)[0]
        assert self.structured is not None
        return self.structured.solve(observed, lam, mean)

    @property
    def cg_iterations(self) -> int | None:
        """Iterations in the last PCG call; None for direct methods."""
        return None if self.structured is None else self.structured.last_iterations

    @property
    def cg_relative_residual(self) -> float | None:
        """Relative normal-equation residual after the last PCG call."""
        return None if self.structured is None else self.structured.last_relative_residual

    @property
    def cached_factor_count(self) -> int:
        """Number of sparse factors cached across penalties."""
        return len(self._band_factors) + (
            0 if self.structured is None else self.structured.cached_factor_count)

    @property
    def stored_bytes(self) -> int:
        """Direct bytes of long-lived ndarray state (not process RSS)."""
        dense = sum(
            a.nbytes for a in (
                self.eigenvectors, self.eigenvalues, self.penalty_bands,
                self.left_singular_vectors, self.singular_values,
            ) if a is not None
        )
        band_cached = sum(f.nbytes for f in self._band_factors.values())
        return dense + band_cached + (
            0 if self.structured is None else self.structured.stored_bytes)


def fit_penalized(
    y, *, lambda_: float, order: int = 2,
    mu: float | Literal["data"] = 0.0,
    method: FitBackend = "svd",
    preconditioner: str = "fft", cg_rtol: float = 1e-9,
    cg_maxiter: int | None = None, factor_cache: bool = False,
) -> np.ndarray:
    """Fit one trend with a chosen backend, returning its 1-D values.

    The default uses a full SVD and a shift-free spectral fit for
    numerical consistency. For the banded solver use method="cholesky".
    No universal fastest-runtime claim is implied.
    Construct PreparedPLSSolver explicitly for repeated penalty fits and
    to amortize the selected backend's setup cost.

    To compute EDF, smoothness or classical CV/GCV/AICc/BIC scores, use
    TrendSmoother and select_lambda, which remain spectral by default.
    """
    values = np.asarray(y, dtype=float)
    if values.ndim != 1:
        raise ValueError("y must be one-dimensional.")
    return PreparedPLSSolver(
        len(values), order=order, method=method,
        preconditioner=preconditioner, cg_rtol=cg_rtol,
        cg_maxiter=cg_maxiter, factor_cache=factor_cache,
    ).fit(values, lambda_=lambda_, mu=mu)

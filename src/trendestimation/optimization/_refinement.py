"""Local one-dimensional candidate refinement."""
from __future__ import annotations

import numpy as np
from scipy.optimize import bisect, brentq, minimize, minimize_scalar


def _refine_root(derivative, curvature, left, right, method, *, tol, maxiter):
    """Bracket-preserving refinement of a sign-changing stationary root."""
    if method in {"derivative", "brentq"}:
        return brentq(derivative, left, right, xtol=tol, maxiter=maxiter)
    if method in {"bisect", "bisection"}:
        return bisect(derivative, left, right, xtol=tol, maxiter=maxiter)

    fl, fr = derivative(left), derivative(right)
    if fl == 0:
        return left
    if fr == 0:
        return right
    if not np.isfinite(fl) or not np.isfinite(fr) or np.signbit(fl) == np.signbit(fr):
        raise ValueError("Refinement requires a finite sign-changing bracket.")
    x = left + (right - left) / 2
    fx = derivative(x)
    for _ in range(maxiter):
        if fx == 0 or right - left <= tol:
            return x
        if not np.isfinite(fx):
            raise ValueError("Nonfinite CV derivative during refinement.")
        if np.signbit(fx) == np.signbit(fl):
            left, fl = x, fx
        else:
            right, fr = x, fx
        width = right - left
        midpoint = left + width / 2
        if width <= tol or midpoint in (left, right):
            return midpoint
        candidate = midpoint
        if method == "newton":
            second = curvature(x)
            if np.isfinite(second) and second != 0:
                candidate = x - fx / second
        else:  # bracket-safeguarded secant
            scale = max(abs(fl), abs(fr))
            if scale > 0:
                f_left, f_right = fl / scale, fr / scale
                candidate = left - f_left * width / (f_right - f_left)
        # Require contraction of the bracket even for nearly flat roots.
        if not left + 0.1 * width < candidate < right - 0.1 * width:
            candidate = midpoint
        x = candidate
        fx = derivative(x)
    raise RuntimeError("CV root refinement did not converge within maxiter.")


def _refine_valley(objective, derivative, left, right, method, *, tol, maxiter):
    """Locally minimize within a sampled valley; return a converged point."""
    if method == "lbfgsb":
        width = right - left
        scale = max(abs(objective(left)), abs(objective(right)),
                    abs(objective(left + width / 2)), np.finfo(float).tiny)

        def fun(x):
            point = left + width * float(x[0])
            return objective(point) / scale, np.array([derivative(point) * width / scale])

        result = minimize(
            fun, np.array([0.5]), jac=True, method="L-BFGS-B",
            bounds=[(0.0, 1.0)],
            options={"ftol": np.finfo(float).eps, "gtol": tol, "maxiter": maxiter},
        )
        if result.success:
            return left + width * float(result.x[0])
        raise RuntimeError(str(result.message))
    result = minimize_scalar(
        objective, bounds=(left, right), method="bounded",
        options={"xatol": tol, "maxiter": maxiter},
    )
    if result.success:
        return float(result.x)
    raise RuntimeError(str(result.message))



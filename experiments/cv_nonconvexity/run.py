"""Exact four-point CV witness and the fixed-seed beta-mixture illustration."""
from __future__ import annotations

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import beta

import awesomefigures as af
from experiments.common import difference_matrix, write_csv

Y = np.array([0.0, -3.0, 0.0, 2.0])
D = difference_matrix(4, 1)
Q = D.T @ D
_, SINGULAR, VT = np.linalg.svd(D, full_matrices=False)
V, RHO, B, Z = VT.T, SINGULAR**2, VT.T**2, VT @ Y
POLYNOMIAL = [2052, 10314, 17361, 4896, -19657, -27618, -16900, -5652, -1074, -114, -6]


def weights(lam):
    return np.ones_like(RHO) if np.isinf(lam) else lam * RHO / (1 + lam * RHO)


def score(lam):
    w = RHO if lam == 0 else weights(lam)
    return float(np.mean(((V @ (w * Z)) / (B @ w)) ** 2))


def exact_score(x):
    residuals = [(x*x+9*x+3)/((x+1)*(3*x+1)),
                 -(11*x*x+20*x+6)/(3*x*x+6*x+2),
                 (x*x+1)/(3*x*x+6*x+2), (9*x+2)/(3*x+1)]
    return sum(value * value for value in residuals) / 4


def exact_s(x):
    return 2*x*(6*x*x+10*x+3)/(3*(2*x+1)*(2*x*x+4*x+1))


def poly_eval(coefficients, x):
    value = F(0)
    for coefficient in coefficients:
        value = value * x + coefficient
    return value


def remainder(p, q):
    p = p.copy()
    while p and len(p) >= len(q):
        factor = p[0] / q[0]
        for i, coefficient in enumerate(q):
            p[i] -= factor * coefficient
        while p and p[0] == 0:
            p.pop(0)
    return p


def variations(values):
    signs = [(value > 0) - (value < 0) for value in values if value]
    return sum(a != b for a, b in zip(signs, signs[1:]))


def certificate():
    p = list(map(F, POLYNOMIAL))
    derivative = [p[i] * (len(p) - 1 - i) for i in range(len(p) - 1)]
    sequence = [p, derivative]
    while len(sequence[-1]) > 1:
        rem = [-value for value in remainder(sequence[-2], sequence[-1])]
        sequence.append([value / abs(rem[0]) for value in rem])
    at_zero = [item[-1] for item in sequence]
    at_infinity = [item[0] for item in sequence]
    assert variations(at_zero) - variations(at_infinity) == 1
    lo, hi = F("1.23420283"), F("1.23420285")
    assert poly_eval(POLYNOMIAL, lo) < 0 < poly_eval(POLYNOMIAL, hi)
    x0, x1, x2 = F(1, 16), F(1, 8), F(1, 4)
    s0, s1, s2 = map(exact_s, (x0, x1, x2))
    theta = (s1 - s0) / (s2 - s0)
    gap = exact_score(x1) - (1 - theta) * exact_score(x0) - theta * exact_score(x2)
    assert gap > 0
    return {"positive_stationary_roots": 1, "root_bracket": [str(lo), str(hi)],
            "jensen_penalties": [str(x0), str(x1), str(x2)], "exact_jensen_gap": str(gap)}


def lambda_for_s(s):
    if s == 0: return 0.0
    if s == 1: return np.inf
    odds = s / (1 - s)
    return brentq(lambda value: weights(value).mean() - s,
                  odds / RHO.max(), odds / RHO.min(), xtol=1e-13)


def four_point(output: Path):
    cert = certificate()
    root = brentq(lambda x: float(poly_eval(POLYNOMIAL, F(str(x)))), 1.23420283, 1.23420285)
    for lam in (0.02, root, 10.0):
        errors = []
        for i in range(4):
            mask = np.ones(4); mask[i] = 0
            fit = np.linalg.solve(np.diag(mask) + lam * Q, mask * Y)
            errors.append((Y[i] - fit[i]) ** 2)
        np.testing.assert_allclose(score(lam), np.mean(errors), rtol=1e-10)
    smoothness = np.linspace(0, 1, 1001)
    rmse = np.sqrt([score(lambda_for_s(s)) for s in smoothness])
    fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
    ax.plot(smoothness, rmse, color="#222222")
    optimum_s = weights(root).mean()
    ax.scatter([optimum_s], [np.sqrt(score(root))], label="stationary minimum")
    ax.set(xlabel="Normalized smoothness", ylabel="CV RMSE")
    ax.legend(frameon=False)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(output / f"cv_nonconvex.{ext}", dpi=300)
    plt.close(fig)
    cert.update({"lambda": root, "smoothness": float(optimum_s), "cv_rmse": float(np.sqrt(score(root)))})
    (output / "cv_nonconvex.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")


def beta_illustration(output: Path, grid_size=6001):
    x = np.linspace(0, 1, 64)
    signal = 0.6 * beta.pdf(x, 30, 17) + 0.4 * beta.pdf(x, 3, 11)
    y = signal + 0.5 * np.random.default_rng(32).normal(size=len(x))
    matrix = difference_matrix(len(y), 3)
    _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    vectors, rho, leverage_basis, coefficients = vt.T, singular**2, vt.T**2, vt @ y
    grid = np.linspace(-15, 35, grid_size)
    w = expit(np.log(rho)[:, None] + grid)
    dw = w * (1 - w)
    residual = vectors @ (w * coefficients[:, None])
    leverage = leverage_basis @ w
    deleted = residual / leverage
    derivative = 2 * np.mean(deleted * (vectors @ (dw * coefficients[:, None]) - deleted * (leverage_basis @ dw)) / leverage, axis=0)

    def values(t):
        wt = expit(np.log(rho) + t); dwt = wt * (1 - wt)
        e, a = vectors @ (wt * coefficients), leverage_basis @ wt
        de, da = vectors @ (dwt * coefficients), leverage_basis @ dwt
        q = e / a
        return float(wt.mean()), float(np.sqrt(np.mean(q*q))), float(2*np.mean(q*(de-q*da)/a))

    stationary = []
    for i in np.flatnonzero(derivative[:-1] * derivative[1:] < 0):
        root = brentq(lambda t: values(t)[2], grid[i], grid[i + 1])
        s, rmse, _ = values(root)
        stationary.append({"type": "minimum" if derivative[i] < 0 else "maximum",
                           "log_lambda": root, "lambda": float(np.exp(root)),
                           "smoothness": s, "cv_rmse": rmse, "direct_rmse": ""})
    minima = [row for row in stationary if row["type"] == "minimum"]
    assert len(minima) >= 2
    for row in minima:
        direct = []
        for i in range(len(y)):
            mask = np.ones(len(y)); mask[i] = 0
            fit = np.linalg.solve(np.diag(mask) + row["lambda"] * matrix.T @ matrix, mask * y)
            direct.append((y[i] - fit[i]) ** 2)
        row["direct_rmse"] = float(np.sqrt(np.mean(direct)))
        np.testing.assert_allclose(row["cv_rmse"], row["direct_rmse"], rtol=1e-8, atol=1e-8)
    write_csv(output / "stationary_points.csv", stationary)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 3.25), layout="constrained")
    left.scatter(x, y, s=12, color="#888888", label="Observations")
    left.plot(x, signal, "k--", label="Signal")
    for i, row in enumerate(minima):
        wt = expit(np.log(rho) + row["log_lambda"])
        left.plot(x, y - vectors @ (wt * coefficients), label=f"Minimum {i + 1}")
    left.set(xlabel="$x$", ylabel="Value", title="(a) Competing trend fits"); left.legend(frameon=False, fontsize=7)
    right.plot(w.mean(axis=0), np.sqrt(np.mean(deleted**2, axis=0)), color="#222222")
    for row in stationary:
        right.scatter(row["smoothness"], row["cv_rmse"], s=22)
    right.set(xlabel="Normalized smoothness", ylabel="CV RMSE", title="(b) Stationary points")
    for ext in ("pdf", "png", "svg"):
        fig.savefig(output / f"beta_illustration.{ext}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    af.set_style("heri", font="STIXGeneral", use_tex=False, rasterize=True)
    four_point(args.output)
    beta_illustration(args.output, 2001 if args.smoke else 6001)


if __name__ == "__main__":
    main()

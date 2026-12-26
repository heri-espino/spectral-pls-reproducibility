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

from experiments.figure_style import COLORS, paper_style, save_figure, style_axes
from experiments.common import Prepared, difference_matrix, write_csv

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
    optimum_s = weights(root).mean()
    plot_four_point(output, root)
    cert.update({"lambda": root, "smoothness": float(optimum_s), "cv_rmse": float(np.sqrt(score(root)))})
    (output / "cv_nonconvex.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")


@paper_style()
def plot_four_point(output, root):
    smoothness = np.linspace(0, 1, 1001)
    rmse = np.sqrt([score(lambda_for_s(s)) for s in smoothness])
    fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
    ax.plot(smoothness, rmse, color="#222222", label="CV RMSE")
    optimum_s = weights(root).mean()
    ax.scatter(optimum_s, np.sqrt(score(root)), color=COLORS[0], marker="o", s=22,
               zorder=3, label=rf"Minimum ($s={optimum_s:.4f}$, $\lambda={root:.4f}$)")
    ax.set(xlabel="Normalized smoothness", ylabel="CV RMSE")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncols=2, fontsize=8)
    style_axes(ax, (0, 1))
    save_figure(fig, output, "cv_nonconvex")


def _direct_deletions(y, matrix, penalty):
    """Refit the original grid with each held-out fidelity term removed."""
    differences = np.diff(y, n=3)
    starts = np.arange(len(differences))
    scale = np.sqrt(penalty)
    identity = np.eye(len(y))
    residuals = np.empty_like(y)
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        reference = differences[(starts > i) | (starts + 3 < i)].mean()
        design = np.vstack((identity[keep], scale * matrix))
        target = np.r_[y[keep], np.full(len(matrix), scale * reference)]
        fit = np.linalg.lstsq(design, target, rcond=None)[0]
        residuals[i] = y[i] - fit[i]
    return residuals


def beta_illustration(output: Path, grid_size=6001):
    x = np.linspace(0, 1, 64)
    signal = 0.6 * beta.pdf(x, 30, 17) + 0.4 * beta.pdf(x, 3, 11)
    y = signal + 0.5 * np.random.default_rng(32).normal(size=len(x))
    model = Prepared(y, 3)
    # The fold-specific numerator is linear in w, as is the leverage complement.
    numerator = model.V * (model.z + (model.mu - model.fold_mu[:, None]) * model.g)

    def evaluate(t):
        w = expit(np.log(model.rho)[:, None] + np.atleast_1d(t))
        dw = w * (1 - w)
        a = model.B @ w
        q = (numerator @ w) / a
        dq = (numerator @ dw - q * (model.B @ dw)) / a
        return w, q, 2 * np.mean(q * dq, axis=0)

    grid = np.linspace(-15, 35, grid_size)
    weights, residuals, derivative = evaluate(grid)
    stationary, fits = [], []
    for i in np.flatnonzero(derivative[:-1] * derivative[1:] < 0):
        t = brentq(lambda value: evaluate(value)[2][0], grid[i], grid[i + 1])
        w, q, _ = evaluate(t)
        if not 0.001 < w.mean() < 0.99999:
            continue
        penalty = float(np.exp(t))
        direct = _direct_deletions(y, model.D, penalty)
        np.testing.assert_allclose(q[:, 0], direct, rtol=1e-10, atol=1e-10)
        fit = model.fit(w[:, 0])
        kind = "minimum" if derivative[i] < 0 else "maximum"
        if kind == "minimum":
            fits.append(fit)
        stationary.append({
            "type": kind, "log_lambda": t, "lambda": penalty,
            "smoothness": w.mean(), "cv_rmse": np.sqrt(np.mean(q**2)),
            "direct_rmse": np.sqrt(np.mean(direct**2)), "mu": model.mu,
            "reconstruction_rmse": np.sqrt(np.mean((fit - signal)**2)),
        })
    if [r["type"] for r in stationary] != ["minimum", "maximum", "minimum"]:
        raise ValueError("Unexpected stationary points for the seed-32 illustration")
    write_csv(output / "stationary_points.csv", stationary)
    plot_beta(output, x, signal, y, weights.mean(axis=0),
              np.sqrt(np.mean(residuals**2, axis=0)), stationary, fits)


@paper_style()
def plot_beta(output, x, signal, y, smoothness, rmse, stationary, fits):
    """Figure 1, showing the CV range around the two local minima."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.15, 3.50), layout="constrained")
    left.scatter(x, y, s=12, color="#999999", label="Observations")
    left.plot(x, signal, "k--", label="Signal")
    curve, = right.plot(smoothness, rmse, color="#222222", label="CV RMSE")
    curve.set_clip_path(plt.Rectangle((0, .5), 1, .5, transform=right.transData))

    def mark(row, name, color, marker):
        label = f"{name}\n$s={row['smoothness']:.4f}$\n$\\lambda={row['lambda']:.4f}$"
        right.scatter(row["smoothness"], row["cv_rmse"], s=22, color=color,
                      marker=marker, label=label, zorder=3, clip_on=False)

    # STIX manuscript palette, including the 80% alpha channel.
    for j, (fit, color, marker) in enumerate(zip(fits, COLORS[:2], ("o", "^"))):
        name = f"Minimum {j + 1}"
        left.plot(x, fit, color=color, label=name, marker="None", linestyle="-")
        mark(stationary[2 * j], name, color, marker)
    mark(stationary[1], "Maximum", "#777777", "s")
    left.set(xlabel="$x$", ylabel="Value", ylim=(-1, 5), yticks=range(-1, 5),
             title="(a) Competing trend fits")
    right.set(xlabel="Normalized smoothness", ylabel="CV RMSE", ylim=(.50, 1.10),
              yticks=np.linspace(.5, 1, 6), title="(b) Detected stationary points")
    right.yaxis.set_major_formatter("{x:.2f}")
    for ax, bounds, spacing in ((left, (-1, 4), 1.0), (right, (.5, 1), .7)):
        ax.legend(loc="upper center", ncols=4, frameon=False, fontsize=7,
                  handlelength=1.6, handletextpad=.4, columnspacing=spacing,
                  borderaxespad=.2, borderpad=.2)
        style_axes(ax, (0, 1), bounds)
    save_figure(fig, output, "beta_illustration")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--beta-only", action="store_true", help="Generate manuscript Figure 1 only")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if not args.beta_only:
        four_point(args.output)
    beta_illustration(args.output, 2001 if args.smoke else 6001)


if __name__ == "__main__":
    main()

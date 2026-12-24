"""Independent dense checks of the spectral identities and numerical scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.common import CRITERIA, SIGMA2, Prepared, difference_matrix, write_csv


def validate(output: Path, orders=(1, 2, 3), lambdas=(0.02, 1.0, 100.0)) -> None:
    rows = []
    for d in orders:
        y = np.random.default_rng(100 + d).normal(size=18)
        prepared = Prepared(y, d)
        D = difference_matrix(len(y), d)
        Q = D.T @ D
        reference_vector = D.T @ np.ones(len(D))
        for lam in lambdas:
            weights = lam * prepared.rho / (1 + lam * prepared.rho)
            H = np.linalg.solve(np.eye(len(y)) + lam * Q, np.eye(len(y)))
            k = lam * H @ reference_vector
            a = D.mean(axis=0)
            smoother = H + np.outer(k, a)
            dense_fit = smoother @ y
            spectral_fit = prepared.fit(weights)
            fit_error = float(np.max(np.abs(dense_fit - spectral_fit)))
            residual = y - dense_fit
            expected = {
                "gcv": float(np.mean(residual**2) / (1 - np.trace(smoother) / len(y)) ** 2),
                "sure": float(np.mean(residual**2) + SIGMA2 * (2 * np.trace(smoother) / len(y) - 1)),
            }
            deleted = []
            for i in range(len(y)):
                mask = np.ones(len(y)); mask[i] = 0
                valid = D[:, i] == 0
                fold_mu = float((D[valid] @ y).mean())
                fold_fit = np.linalg.solve(
                    np.diag(mask) + lam * Q,
                    mask * y + lam * fold_mu * reference_vector,
                )
                deleted.append((y[i] - fold_fit[i]) ** 2)
            expected["cv"] = float(np.mean(deleted))
            for criterion in CRITERIA:
                actual = float(prepared.evaluate(weights, criterion)[0])
                error = abs(actual - expected[criterion])
                np.testing.assert_allclose(actual, expected[criterion], rtol=1e-6, atol=1e-7)
                rows.append({"d": d, "lambda": lam, "criterion": criterion,
                             "spectral_score": actual, "dense_score": expected[criterion],
                             "absolute_score_error": error, "maximum_fit_error": fit_error})
            np.testing.assert_allclose(spectral_fit, dense_fit, rtol=1e-6, atol=1e-7)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "validation.csv", rows)
    summary = {"cases": len(rows), "orders": list(orders), "lambdas": list(lambdas),
               "maximum_score_error": max(r["absolute_score_error"] for r in rows),
               "maximum_fit_error": max(r["maximum_fit_error"] for r in rows)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    validate(args.output, orders=(1,) if args.smoke else (1, 2, 3),
             lambdas=(1.0,) if args.smoke else (0.02, 1.0, 100.0))


if __name__ == "__main__":
    main()

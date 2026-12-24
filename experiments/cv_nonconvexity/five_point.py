"""Exact rational certificate for the five-point CV example (Proposition 10)."""
import argparse
import json
from pathlib import Path


def verify():
    from sympy import Matrix, Poly, QQ, Rational, Symbol, cancel, diag, oo

    y = Matrix([2, -5, -2, 1, 5])
    n = len(y)
    lam = Symbol("lambda")
    difference = Matrix(n - 1, n, lambda i, j: int(j == i + 1) - int(j == i))
    penalty = difference.T * difference
    squared_errors = []
    for omitted in range(n):
        mask = diag(*(int(i != omitted) for i in range(n)))
        # With mu fixed at zero, each deletion solves (mask + lambda D'D) f = mask y.
        fit = (mask + lam * penalty).inv(method="DM") * mask * y
        squared_errors.append(cancel((y[omitted] - fit[omitted]) ** 2))
    objective = cancel(sum(squared_errors) / n)
    numerator, denominator = cancel(objective.diff(lam)).as_numer_denom()
    p = Poly(numerator, lam, domain=QQ)
    q = Poly(denominator, lam, domain=QQ)
    if q.count_roots(0, oo):
        raise ArithmeticError("Expected the reduced derivative to have no nonnegative poles")

    # Isolate every positive root over QQ. Rational roots may have singleton intervals.
    roots = [(interval, multiplicity)
             for interval, multiplicity in p.intervals(inf=0, eps=Rational(1, 10**10))
             if interval[1] > 0]
    if not roots or roots[0][0][0] <= 0:
        raise ArithmeticError("Expected positive stationary points isolated away from zero")
    if p.count_roots(0, oo) != len(roots) + int(p.eval(0) == 0):
        raise ArithmeticError("Positive-root isolation and exact root count disagree")

    gaps = [roots[0][0][0] / 2]
    gaps.extend((left[0][1] + right[0][0]) / 2 for left, right in zip(roots, roots[1:]))
    gaps.append(roots[-1][0][1] + 1)
    signs = [int((p.eval(x) / q.eval(x)).is_positive) -
             int((p.eval(x) / q.eval(x)).is_negative) for x in gaps]
    if 0 in signs:
        raise ArithmeticError("Derivative sign sample is a stationary point")
    stationary = []
    for ((lo, hi), multiplicity), left, right in zip(roots, signs, signs[1:]):
        kind = {(-1, 1): "minimum", (1, -1): "maximum"}.get((left, right), "stationary inflection")
        stationary.append({"lambda_bracket": [str(lo), str(hi)],
                           "multiplicity": multiplicity, "type": kind})
    if [item["type"] for item in stationary if item["type"] != "stationary inflection"] != [
        "minimum", "maximum", "minimum"
    ]:
        raise ArithmeticError("Expected two strict CV minima separated by a strict maximum")

    return {
        "y": list(map(int, y)), "d": 1, "mu": 0, "objective": str(objective),
        "derivative_numerator": str(p.as_expr()), "derivative_denominator": str(q.as_expr()),
        "stationary_points": stationary,
    }


def verify_to_file(output: Path):
    certificate = verify()
    with output.open("x", encoding="utf-8") as stream:
        json.dump(certificate, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    verify_to_file(args.output)


if __name__ == "__main__":
    main()

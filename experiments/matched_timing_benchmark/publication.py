"""Validate and summarize the three-order publication benchmark from its CSV."""
import csv
import json
from collections import Counter, defaultdict
from math import isfinite
from statistics import median

from .records import CRITERIA, GRIDS, METHODS, ORDERS, SIZES, load_checkpoint, timing_key, timing_keys

TIMES = ("total_ms", "first_ms", "setup_ms", "scoring_ms", "fit_ms")
DISCREPANCIES = (
    "profile_error", "fit_error", "smoothness_error", "regret",
    "selected_score_error", "fit_rmse_vs_svd",
)
METHOD_LABELS = {
    "SVD": "Two-sided SVD",
    "Right": "Right-only SVD",
    "Gram": "Gram eigendecomposition",
    "Banded": "Banded Cholesky",
    "Naive": "Explicit dense inversion",
}
KEYS = ("d", "n", "M", "criterion", "method")
ROW_END = r" \\"


def read_benchmark(source):
    expected = timing_keys()
    rows, seen = load_checkpoint(source / "new_timings.csv", expected)
    if seen != expected:
        raise ValueError(f"Publication archive is missing {len(expected - seen)} search keys")
    index = {timing_key(row): row for row in rows}
    for key, row in index.items():
        reference = index[key[:-1] + ("SVD",)]
        row["agreement"] = None
        if row["status"] == "complete":
            selected = int(row["best_index"])
            if not 1 <= selected <= key[2]:
                raise ValueError(f"Selected index out of range: {key}")
            if not row["first_ms"] or row["error"]:
                raise ValueError(f"Invalid successful search: {key}")
            if reference["status"] == "complete":
                row["agreement"] = selected == int(reference["best_index"])
                if int(row["same_minimum"]) != row["agreement"]:
                    raise ValueError(f"Selected index and agreement flag disagree: {key}")
                if any(not row[metric] for metric in DISCREPANCIES):
                    raise ValueError(f"Missing paired discrepancy: {key}")

    environment = json.loads((source / "environment.json").read_text(encoding="utf-8"))
    sessions = json.loads((source / "timing_sessions.json").read_text(encoding="utf-8"))
    completed = sum(row["status"] == "complete" for row in rows)
    if (environment["searches"], environment["complete_searches"], environment["failed_searches"]) != (
        len(rows), completed, len(rows) - completed
    ):
        raise ValueError("Environment record totals disagree with the archived CSV")
    legacy = sessions["legacy_records_without_session_metadata"]
    offsets = [session["start_record"] for session in sessions["sessions"]]
    if not offsets or offsets != sorted(offsets) or not 0 <= legacy == offsets[0] <= offsets[-1] <= len(rows):
        raise ValueError("Invalid archived session start offsets")
    if offsets[-1] != environment["resumed_from_records"]:
        raise ValueError("Final session offset disagrees with the environment record")
    return rows, legacy


def values(rows, metric):
    numbers = [float(row[metric]) for row in rows if row[metric] != ""]
    if any(not isfinite(value) for value in numbers):
        raise ValueError(f"Nonfinite value in {metric}")
    if metric in TIMES and any(value < 0 for value in numbers):
        raise ValueError(f"Negative elapsed time in {metric}")
    return numbers


def discrepancy_stats(rows):
    result = {}
    for metric in DISCREPANCIES:
        numbers = values(rows, metric)
        result[f"{metric}_max"] = max(numbers) if numbers else None
        result[f"{metric}_median"] = median(numbers) if numbers else None
    return result


def completion(rows):
    return {
        "searches": len(rows),
        "complete_searches": sum(row["status"] == "complete" for row in rows),
        "failed_searches": sum(row["status"] == "failed" for row in rows),
        "criterion_evaluations": sum(int(row["completed"]) for row in rows),
        "nonreference_paired_comparisons": sum(row["method"] != "SVD" and row["agreement"] is not None for row in rows),
        "selected_index_agreements": sum(row["method"] != "SVD" and row["agreement"] is True for row in rows),
        "selected_index_differences": sum(row["method"] != "SVD" and row["agreement"] is False for row in rows),
    }


def summarize(rows):
    cells = defaultdict(list)
    paired_by_order = defaultdict(list)
    for row in rows:
        d, n, grid, criterion, _, method = timing_key(row)
        cells[d, n, grid, criterion, method].append(row)
        if method != "SVD" and row["agreement"] is not None:
            paired_by_order[d, method].append(row)
    summary = {}
    for key, cell in sorted(cells.items()):
        successful = [row for row in cell if row["status"] == "complete"]
        paired = [row for row in cell if row["method"] != "SVD" and row["agreement"] is not None]
        item = {**dict(zip(KEYS, key)), **completion(cell)}
        for metric in TIMES:
            numbers = values(successful, metric)
            item[f"{metric}_count"] = len(numbers)
            item[f"{metric}_median"] = median(numbers) if numbers else None
        item.update(discrepancy_stats(paired))
        summary[key] = item
    discrepancies = [
        {"d": d, "method": method, "paired_comparisons": len(cell), **discrepancy_stats(cell)}
        for (d, method), cell in sorted(paired_by_order.items())
    ]
    return summary, discrepancies


def timings_by_configuration(summary):
    rankings = []
    for d in ORDERS:
        for n in SIZES:
            for grid in GRIDS:
                for criterion in CRITERIA:
                    config = (d, n, grid, criterion)
                    entry = dict(zip(KEYS[:-1], config))
                    for metric in TIMES[:2]:
                        medians = {method: summary[config + (method,)][f"{metric}_median"]
                                   for method in METHODS}
                        available = {m: value for m, value in medians.items() if value is not None}
                        minimum = min(available.values(), default=None)
                        winners = [m for m, value in available.items() if value == minimum]
                        entry[f"{metric}_winner"] = "|".join(winners)
                    rankings.append(entry)
    return rankings


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_tex(path, columns, header, rows):
    lines = [r"\begin{tabular}{@{}" + columns + "@{}}", r"\toprule",
             " & ".join(header) + ROW_END, r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + ROW_END for row in rows)
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def timing_tables(summary, output):
    for d in ORDERS:
        for criterion in CRITERIA:
            table = []
            for n in SIZES:
                for grid in GRIDS:
                    row = {"n": n, "M": grid}
                    for metric in TIMES:
                        for method in METHODS:
                            item = summary[d, n, grid, criterion, method]
                            row[f"{method}_{metric}"] = item[f"{metric}_median"]
                    table.append(row)
            name = f"timing_d{d}_{criterion}"
            write_csv(output / f"{name}.csv", table)
            combined = []
            for metric, metric_name, label in (
                ("total_ms", "total", "Total"), ("first_ms", "first_score", "First")
            ):
                rows = [
                    [row["n"], row["M"], *[
                        f"{row[f'{method}_{metric}']:.2f}" if row[f"{method}_{metric}"] is not None else "--"
                        for method in METHODS
                    ]]
                    for row in table
                ]
                write_tex(output / f"{name}_{metric_name}.tex", "rr" + "r" * len(METHODS),
                          ("$n$", "$M$", *METHODS), rows)
                combined.append([[n, grid, label, *values] for n, grid, *values in rows])
            if d == 3 and criterion == "cv":
                write_tex(output / f"{name}.tex", "rrl" + "r" * len(METHODS),
                          ("$n$", "$M$", "Time (ms)", *METHODS),
                          [row for pair in zip(*combined) for row in pair])


def scientific(value):
    significand, exponent = f"{value:.2e}".split("e")
    return rf"\({significand}\times 10^{{{int(exponent)}}}\)" if value else r"\(0\)"


def discrepancy_tables(discrepancies, output):
    index = {(row["d"], row["method"]): row for row in discrepancies}
    for metric, name in (("profile_error", "criterion_profile"), ("fit_error", "fitted_trend")):
        rows = [{"method": METHOD_LABELS[m], **{
            f"d{d}_maximum": index[d, m][f"{metric}_max"] for d in ORDERS
        }} for m in METHODS[1:]]
        write_csv(output / f"{name}_discrepancies.csv", rows)
        write_tex(output / f"{name}_discrepancies.tex", "lrrr",
                  ("Implementation", *[f"$d={d}$" for d in ORDERS]),
                  [[row["method"], *[scientific(row[f"d{d}_maximum"]) for d in ORDERS]] for row in rows])
    write_tex(output / "selection_discrepancies.tex", "rlrrrr",
              ("$d$", "Implementation", r"\shortstack{Smoothness\\max.}",
               r"\shortstack{Smoothness\\med.}", r"\shortstack{Regret\\max.}",
               r"\shortstack{Regret\\med.}"),
              [[row["d"], METHOD_LABELS[row["method"]], *[
                  scientific(row[f"{metric}_{stat}"])
                  for metric in ("smoothness_error", "regret") for stat in ("max", "median")
              ]] for row in discrepancies])


def completion_by_order(rows):
    summaries = []
    for d in (*ORDERS, "all"):
        cell = [row for row in rows if d == "all" or int(row["d"]) == d]
        result = dict(d=d, **completion(cell))
        result["matched_five_method_groups"] = len({timing_key(row)[:-1] for row in cell})
        result["configurations"] = len({timing_key(row)[:4] for row in cell})
        summaries.append(result)
    return summaries


def build(source, output):
    rows, legacy = read_benchmark(source)
    summary, discrepancies = summarize(rows)
    rankings = timings_by_configuration(summary)
    completed = completion_by_order(rows)
    report = {
        **completed[-1],
        "searches_without_session_metadata": legacy,
        **{f"{metric}_winner_counts": dict(Counter(row[f"{metric}_winner"] for row in rankings))
           for metric in TIMES[:2]},
    }
    del report["d"]
    write_csv(output / "benchmark_summary.csv", list(summary.values()))
    write_csv(output / "benchmark_completion.csv", completed)
    write_csv(output / "timing_winners.csv", rankings)
    write_csv(output / "discrepancies_by_order.csv", discrepancies)
    write_tex(output / "benchmark_completion.tex", "lrrrrrr",
              ("$d$", "Complete", "Failed", "Evaluations", "Pairs", "Agree", "Differ"),
              [[row[key] for key in ("d", "complete_searches", "failed_searches",
                                     "criterion_evaluations", "nonreference_paired_comparisons",
                                     "selected_index_agreements", "selected_index_differences")]
               for row in completed])
    timing_tables(summary, output)
    discrepancy_tables(discrepancies, output)
    return summary, report

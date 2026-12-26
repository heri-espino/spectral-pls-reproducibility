"""Regression checks against the archived manuscript benchmark; run no experiments."""
import csv
import hashlib
from pathlib import Path

import pytest

from experiments.matched_timing_benchmark.publication import build, read_benchmark
from experiments.matched_timing_benchmark.records import FIELDS, load_checkpoint, timing_key, timing_keys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BENCHMARK = RESULTS / "published" / "matched_timing_benchmark"


def test_archive_checksums():
    paths = set()
    manifest = RESULTS / "checksums.sha256"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        assert path not in paths
        paths.add(path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    assert paths == {p for p in RESULTS.rglob("*") if p.is_file() and p != manifest}
    assert len(paths) == 96


def test_replay_preserves_five_point_certificate(tmp_path):
    from experiments.publication import replay

    archive = RESULTS / "published"
    replay(archive, tmp_path)
    certificate = archive / "cv_nonconvexity" / "cv_five_point.json"
    assert (tmp_path / "numerical_validation" / certificate.name).read_bytes() == certificate.read_bytes()


def test_publication_summary(tmp_path):
    summary, report = build(BENCHMARK, tmp_path)
    assert report == {
        "searches": 19530,
        "complete_searches": 19530,
        "failed_searches": 0,
        "criterion_evaluations": 4882500,
        "nonreference_paired_comparisons": 15624,
        "selected_index_agreements": 15624,
        "selected_index_differences": 0,
        "matched_five_method_groups": 3906,
        "configurations": 126,
        "searches_without_session_metadata": 0,
        "total_ms_winner_counts": {"Right": 90, "Banded": 19, "Gram": 17},
        "first_ms_winner_counts": {"Banded": 66, "Naive": 60},
    }
    methods = ("SVD", "Right", "Gram", "Banded", "Naive")
    expected_total = ("5760.91", "4400.20", "3986.18", "4573.94", "152719.95")
    expected_first = ("4805.56", "3382.94", "2999.17", "17.39", "377.72")
    for metric, expected in (("total_ms", expected_total), ("first_ms", expected_first)):
        assert tuple(f"{summary[3, 2048, 400, 'cv', m][f'{metric}_median']:.2f}" for m in methods) == expected
    for metric in ("smoothness_error", "regret"):
        assert all(row[f"{metric}_max"] == 0 for row in summary.values() if row["method"] != "SVD")


@pytest.mark.parametrize(("file", "rounded"), [
    ("criterion_profile", [
        ("3.77e-15", "7.06e-12", "1.31e-09"), ("3.91e-13", "1.38e-06", "9.81e-03"),
        ("1.60e-13", "1.46e-07", "1.60e-03"), ("3.12e-13", "1.60e-07", "1.59e-03"),
    ]),
    ("fitted_trend", [
        ("1.11e-16", "1.18e-13", "3.80e-12"), ("9.95e-14", "2.43e-08", "4.96e-05"),
        ("1.47e-14", "8.53e-11", "4.26e-07"), ("2.49e-13", "1.03e-09", "1.25e-06"),
    ]),
])
def test_discrepancy_tables(tmp_path, file, rounded):
    build(BENCHMARK, tmp_path)
    with (tmp_path / f"{file}_discrepancies.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [tuple(f"{float(row[f'd{d}_maximum']):.2e}" for d in (1, 2, 3))
            for row in rows] == rounded


def test_checkpoint_rejects_duplicate_and_partial_groups(tmp_path):
    rows, _ = read_benchmark(BENCHMARK)
    key = timing_key(rows[0])[:-1]
    group = [{field: row[field] for field in FIELDS} for row in rows if timing_key(row)[:-1] == key]
    csv_file = tmp_path / "checkpoint.csv"
    for invalid, message in ((group + group[:1], "duplicate"), (group[:-1], "Incomplete matched group")):
        with csv_file.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(invalid)
        with pytest.raises(ValueError, match=message):
            load_checkpoint(csv_file, timing_keys())


def test_historical_benchmark():
    rows = []
    for path in (RESULTS / "published_timing").glob("*.csv"):
        with path.open(newline="", encoding="utf-8") as stream:
            rows.extend(csv.DictReader(stream))
    assert len(rows) == len({timing_key(row) for row in rows}) == 6510
    assert {row["d"] for row in rows} == {"3"}


def test_beta_illustration_stationary_points():
    path = RESULTS / "published/cv_nonconvexity/stationary_points.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["type"] for r in rows] == ["minimum", "maximum", "minimum"]
    for field, expected in {
        "smoothness": [0.31783384, 0.64901847, 0.84831718],
        "cv_rmse": [0.56670531, 0.59703051, 0.56860513],
        "reconstruction_rmse": [0.38518370, 0.23525110, 0.16703631],
    }.items():
        assert [float(r[field]) for r in rows] == pytest.approx(expected, abs=1e-8)
    for row in rows:
        assert float(row["mu"]) == pytest.approx(0.0005865443814)
        assert float(row["direct_rmse"]) == pytest.approx(float(row["cv_rmse"]), abs=1e-10)


def test_session_coverage_and_observed_reference():
    import json
    import numpy as np
    from scipy.stats import beta

    rows, legacy = read_benchmark(BENCHMARK)
    assert legacy == 0
    sessions = json.loads((BENCHMARK / "timing_sessions.json").read_text())["sessions"]
    offset = 0
    for session in sessions:
        assert session["start_record"] == offset
        end = session["end_record_exclusive"]
        assert offset <= end <= len(rows)
        assert session["started_utc"] and session["platform"] and session["processor"]
        assert (session["python"], session["numpy"], session["scipy"]) == (
            "3.11.18", "2.4.6", "1.17.1")
        pools = [p for p in session["threadpools"] if p["user_api"] == "blas"]
        assert pools and all(p["internal_api"] == "mkl" and p["num_threads"] == 1 for p in pools)
        for row in rows[offset:end]:
            d, n, grid, _, _, _ = timing_key(row)
            replaced = d == 1 and (n, grid) != (2048, 400)
            assert session["source"] == ("replication" if replaced else "original")
        offset = end
    assert offset == len(rows) == 19530

    provenance = json.loads((BENCHMARK / "replication_verification.json").read_text())
    data = (BENCHMARK / "new_timings.csv").read_bytes()
    assert hashlib.sha256(data).hexdigest() == provenance["canonical_sha256"]
    subset = b"".join(data.splitlines(True)[:6046])
    # The Windows replication used CRLF for its header.
    subset = subset.replace(b"error\n", b"error\r\n", 1)
    assert hashlib.sha256(subset).hexdigest() == provenance["replacement_sha256"]
    references = {}
    for row in rows:
        d, n, grid, _, seed, _ = timing_key(row)
        assert row["status"] == "complete"
        assert all(int(row[k]) == grid for k in ("planned", "attempted", "completed"))
        key = (d, n, seed)
        if key not in references:
            x = np.linspace(0, 1, n)
            y = .6 * beta.pdf(x, 30, 17) + .4 * beta.pdf(x, 3, 11)
            y += .5 * np.random.default_rng(seed).normal(size=n)
            references[key] = np.diff(y, n=d).mean()
        assert abs(float(row["mu"]) - references[key]) < 1e-13

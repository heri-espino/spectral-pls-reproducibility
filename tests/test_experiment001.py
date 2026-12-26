"""Check the archived selection without running the benchmark."""
from experiment001 import plan
from experiments.matched_timing_benchmark.records import timing_keys


def test_selected_archive_keys():
    old, cells = plan()
    assert len(cells) == 39
    assert set(old) == {k for k in timing_keys() if k[0] == 1 and k[1:3] != (2048, 400)}


def test_archived_replication():
    import json
    from pathlib import Path

    from experiments.matched_timing_benchmark.records import load_checkpoint, timing_key

    original, _ = plan()
    folder = Path(__file__).resolve().parents[1] / "results/replications/experiment001"
    rows, keys = load_checkpoint(folder / "new_timings.csv", set(original))
    assert keys == set(original)
    assert all(row["status"] == "complete" for row in rows)
    assert all(row["best_index"] == original[timing_key(row)]["best_index"] for row in rows)
    delta = max(
        abs(float(row["best_score"]) - float(original[timing_key(row)]["best_score"]))
        / max(1.0, abs(float(original[timing_key(row)]["best_score"])))
        for row in rows
    )
    assert json.loads((folder / "comparison.json").read_text()) == {
        "searches": 6045, "changed_indices": [], "max_normalized_score_change": delta,
    }

"""Check the archived selection without running the benchmark."""
from experiment001 import plan
from experiments.matched_timing_benchmark.records import timing_keys


def test_selected_archive_keys():
    old, cells = plan()
    assert len(cells) == 39
    assert set(old) == {k for k in timing_keys() if k[0] == 1 and k[1:3] != (2048, 400)}

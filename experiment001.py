"""Re-measure only the 39 complete cells without original session records."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from experiments.matched_timing_benchmark.records import load_checkpoint, timing_key, timing_keys
from experiments.matched_timing_benchmark.run import run_timing, write_json

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'results/published/matched_timing_benchmark'
OUT = ROOT / 'runs/experiment001'


def plan():
    for line in (ROOT / 'results/checksums.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Archive checksum mismatch: {name}')
    history = json.loads((SOURCE / 'timing_sessions.json').read_text())
    count = history['legacy_records_without_session_metadata']
    keys = timing_keys()
    rows, seen = load_checkpoint(SOURCE / 'new_timings.csv', keys)
    old = {timing_key(row): row for row in rows[:count]}
    cells = {k[:4] for k in old}
    if (seen != keys or count != 6045 or len(cells) != 39 or
            {k[0] for k in cells} != {1} or
            set(old) != {k for k in keys if k[:4] in cells}):
        raise ValueError('Unexpected archive selection')
    return old, cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    old, cells = plan()
    seconds = sum(float(r['total_ms']) for r in old.values()) / 1000
    print(f'Archive verified. {len(cells)} cells, {len(old)} searches. '
          f'Original summed search time: {seconds/3600:.2f} hours.')
    versions = (platform.node(), platform.python_version(), np.__version__, scipy.__version__)
    with threadpool_limits(limits=1):
        blas = [(p['internal_api'], p['num_threads']) for p in threadpool_info()
                if p['user_api'] == 'blas']
    print('Host, Python, NumPy, SciPy:', versions, 'BLAS:', blas, flush=True)
    if not (args.run or args.resume):
        return
    if versions != ('PCAG103A-15', '3.11.18', '2.4.6', '1.17.1') or set(blas) != {('mkl', 1)}:
        raise SystemExit('Environment mismatch. Inspect before measuring.')
    if args.resume and not (OUT/"timing_sessions.json").is_file():
        raise SystemExit("No logged session to resume. Use --run for a new measurement.")
    if not args.resume:
        OUT.mkdir(parents=True, exist_ok=False)
    run_timing(OUT, False, resume=args.resume and (OUT/'new_timings.csv').exists(), cells=cells)
    rows, seen = load_checkpoint(OUT/'new_timings.csv', set(old))
    if seen != set(old) or any(r['status'] != 'complete' for r in rows):
        raise ValueError('Incomplete rerun. Inspect the checkpoint.')
    changes = [timing_key(r) for r in rows if r['best_index'] != old[timing_key(r)]['best_index']]
    delta = max(abs(float(r['best_score']) - float(old[timing_key(r)]['best_score']))
                / max(1., abs(float(old[timing_key(r)]['best_score']))) for r in rows)
    report = dict(searches=len(rows), changed_indices=changes, max_normalized_score_change=delta)
    write_json(OUT/'comparison.json', report)
    print(f'{len(changes)} changed indices. Maximum normalized score change: {delta:.4g}')
    print('Review fresh measurements in', OUT)


if __name__ == '__main__':
    main()

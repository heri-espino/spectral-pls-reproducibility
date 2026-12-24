"""CSV schema and matched-group checks shared by checkpointing and replay."""
import csv
from itertools import product

ORDERS = (1, 2, 3)
METHODS = ("SVD", "Right", "Gram", "Banded", "Naive")
CRITERIA = ("cv", "gcv", "sure")
SIZES = (32, 64, 128, 256, 512, 1024, 2048)
GRIDS = (100, 400)
SEEDS = tuple(range(31))
FIELDS = (
    "n M d seed criterion method mu status planned attempted completed "
    "setup_ms first_ms scoring_ms fit_ms total_ms elapsed_until_failure_ms "
    "best_index best_score best_lambda best_s profile_error selected_score_error "
    "fit_error fit_rmse_vs_svd smoothness_error regret same_minimum signal_rmse error"
).split()


def timing_keys(sizes=SIZES, grids=GRIDS, seeds=SEEDS):
    return set(product(ORDERS, sizes, grids, CRITERIA, seeds, METHODS))


def timing_key(row):
    return (int(row['d']), int(row['n']), int(row['M']),
            row['criterion'], int(row['seed']), row['method'])


def load_checkpoint(file, expected_keys):
    """Accept only unique, complete matched five-method groups (including failures)."""
    with file.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError(f'Unexpected checkpoint CSV schema: {file}')
        rows = list(reader)
    seen = set()
    for row in rows:
        if None in row or None in row.values():
            raise ValueError('Truncated or malformed checkpoint row')
        key = timing_key(row)
        if key not in expected_keys or key in seen:
            raise ValueError(f'Unexpected or duplicate timing key: {key}')
        if row['status'] not in ('complete', 'failed'):
            raise ValueError(f'Invalid timing status: {key}')
        planned, attempted, completed = (int(row[k]) for k in ('planned', 'attempted', 'completed'))
        if planned != key[2] or not 0 <= completed <= attempted <= planned:
            raise ValueError(f'Invalid candidate counts: {key}')
        if row['status'] == 'complete' and (completed != planned or not row['total_ms']):
            raise ValueError(f'Incomplete successful record: {key}')
        if row['status'] == 'failed' and not row['error']:
            raise ValueError(f'Missing failure reason: {key}')
        seen.add(key)
    for key in seen:
        if any(key[:-1] + (m,) not in seen for m in METHODS):
            raise ValueError(f'Incomplete matched group: {key[:-1]}; preserve CSV for inspection')
    return rows, seen

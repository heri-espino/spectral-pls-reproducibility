"""Master entry point for the paper's computational reproducibility workflows."""
import argparse
import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from itertools import product
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments' / 'matched_timing_benchmark')]
import numpy as np
import scipy
from scipy.linalg import svd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import beta
from threadpoolctl import threadpool_limits, threadpool_info
import original_benchmark as bench
from experiments.cv_nonconvexity.run import four_point, beta_illustration
from experiments.mathematical_validation.run import validate as validate_mathematics
from experiments.matched_timing_benchmark.publication import build as build_publication
from experiments.reference_and_forecasting.run import run as run_forecasting


def validate_backends():
    y = np.random.default_rng(17).normal(size=18)
    for d in (1, 2, 3):
        D = np.diff(np.eye(len(y)), n=d, axis=0)
        mu = np.diff(y, n=d).mean()
        for criterion in bench.CRITERIA:
            for method in bench.METHODS:
                _, score, fit = bench.prepare(y, d, method, criterion)
                for lam in (.02, 1., 100.):
                    actual = fit(lam)
                    expected = np.linalg.solve(np.eye(len(y)) + lam * D.T @ D,
                                               y + lam * mu * D.T @ np.ones(len(y)-d))
                    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-7)
                    if not np.isfinite(score(lam)[0]):
                        raise ValueError('Nonfinite score')
    print('Independent direct-solve fit checks passed for all five methods and d=1,2,3.')


def atomic_write(path, write):
    """Keep the last durable checkpoint if a write is interrupted."""
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                     dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda stream: json.dump(data, stream, indent=2, default=str))


def timing_key(row):
    return (int(row['d']), int(row['n']), int(row['M']),
            row['criterion'], int(row['seed']), row['method'])


def load_checkpoint(file, expected_keys):
    """Accept only unique, complete matched five-method groups (including failures)."""
    with file.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = ('n M d seed criterion method mu status planned attempted completed '
                  'setup_ms first_ms scoring_ms fit_ms total_ms elapsed_until_failure_ms '
                  'best_index best_score best_lambda best_s profile_error selected_score_error '
                  'fit_error fit_rmse_vs_svd smoothness_error regret same_minimum signal_rmse error').split()
        if reader.fieldnames != fields:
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
        if any(key[:-1] + (m,) not in seen for m in bench.METHODS):
            raise ValueError(f'Incomplete matched group: {key[:-1]}; preserve CSV for inspection')
    return rows, seen


def run_timing(out, smoke, resume=False):
    out.mkdir(parents=True, exist_ok=True)
    file = out / 'new_timings.csv'
    if file.exists() and not resume:
        raise FileExistsError(f'Refusing to overwrite {file}')
    if resume and not file.is_file():
        raise FileNotFoundError(f'No existing checkpoint: {file}')
    sizes = (32,) if smoke else (32,64,128,256,512,1024,2048)
    grids = (5,) if smoke else (100,400)
    seeds = (0,) if smoke else tuple(range(31))
    expected_keys = set(product((1, 2, 3), sizes, grids, bench.CRITERIA, seeds, bench.METHODS))
    rows, seen = load_checkpoint(file, expected_keys) if resume else ([], set())
    initial = len(rows)
    print(f'Checkpoint: {initial}/{len(expected_keys)} records; {len(expected_keys)-initial} remaining', flush=True)
    history_path = out / 'timing_sessions.json'
    with threadpool_limits(limits=1):
        validate_backends()
        pools = threadpool_info()
        session = {'started_utc': datetime.now(timezone.utc).isoformat(),
                   'start_record': initial, 'python': platform.python_version(),
                   'platform': platform.platform(), 'processor': platform.processor(),
                   'numpy': np.__version__, 'scipy': scipy.__version__, 'threadpools': pools}
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding='utf-8'))
        else:
            history = {'legacy_records_without_session_metadata': initial, 'sessions': []}
        history['sessions'].append(session)
        write_json(history_path, history)
        for d in (1,2,3):
            bench.D = d
            for n in sizes:
                if all((d,n,M,c,seed,m) in seen for M in grids
                       for c in bench.CRITERIA for seed in seeds for m in bench.METHODS):
                    continue
                x = np.linspace(0, 1, n)
                signal = .6*beta.pdf(x,30,17) + .4*beta.pdf(x,3,11)
                rho = svd(np.diff(np.eye(n), n=d, axis=0), compute_uv=False,
                          lapack_driver='gesvd')**2
                lr = np.log(rho)
                for M in grids:
                    if all((d,n,M,c,seed,m) in seen for c in bench.CRITERIA
                           for seed in seeds for m in bench.METHODS):
                        continue
                    lams = []
                    for j in range(1,M+1):
                        s = j/(M+1)
                        u = np.log(s/(1-s))
                        z = brentq(lambda z: np.mean(expit(z+lr))-s,
                                   u-lr.max()-1e-12, u-lr.min()+1e-12)
                        lams.append(np.exp(z))
                    for c in bench.CRITERIA:
                        before = len(rows)
                        for seed in seeds:
                            if all((d,n,M,c,seed,m) in seen for m in bench.METHODS):
                                continue
                            y = signal + .5*np.random.default_rng(seed).normal(size=n)
                            shift = (seed + bench.CRITERIA.index(c) + (M==400)) % 5
                            order = bench.METHODS[shift:] + bench.METHODS[:shift]
                            results = {m:bench.search(n,M,seed,c,m,lams,y) for m in order}
                            for method in bench.METHODS:
                                bench.compare(results[method], results['SVD'], signal)
                                row = results[method][0]
                                key = timing_key(row)
                                if key in seen or key not in expected_keys:
                                    raise ValueError(f'Unexpected new timing key: {key}')
                                rows.append(row)
                                seen.add(key)
                        # Checkpoint each criterion, preserving complete matched groups.
                        if len(rows) != before:
                            def save(stream):
                                w=csv.DictWriter(stream,fieldnames=rows[0].keys())
                                w.writeheader()
                                w.writerows(rows)
                            atomic_write(file, save)
                            print(f'd={d} n={n} M={M} {c}: {len(rows)}/{len(expected_keys)} records', flush=True)
    expected = 45 if smoke else 19530
    if len(rows) != expected or seen != expected_keys:
        raise RuntimeError(f'Expected {expected} timing searches, wrote {len(rows)}')
    write_json(out/'environment.json', {'python':platform.python_version(),
        'platform':platform.platform(),'processor':platform.processor(),'numpy':np.__version__,
        'scipy':scipy.__version__,'threadpools':pools,'smoke':smoke,
        'orders':[1,2,3],'searches':len(rows),
        'complete_searches':sum(row['status']=='complete' for row in rows),
        'failed_searches':sum(row['status']=='failed' for row in rows),
        'resumed_from_records':initial,
        'session_history':'timing_sessions.json',
        'environment_scope':'current execution only; see session history for earlier records'})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('replay','smoke','full'), default='replay')
    parser.add_argument('--output', type=Path, help='Override results/<mode>')
    parser.add_argument('--resume', action='store_true',
                        help='Resume full/smoke timing from an existing checkpoint on the same machine')
    args=parser.parse_args()
    if args.resume and args.mode == 'replay':
        parser.error('--resume requires --mode full or smoke')
    out = args.output or ROOT / 'results' / args.mode
    supplementary = ROOT / 'supplementary_material' / args.mode
    if args.resume:
        if not supplementary.is_dir():
            raise FileNotFoundError(f'Missing earlier supplementary outputs: {supplementary}')
        for stage in ('cv_nonconvexity', 'reference_and_forecasting'):
            if not (out / stage).is_dir():
                raise FileNotFoundError(f'Missing earlier stage: {out / stage}')
        run_timing(out / 'matched_timing_benchmark', args.mode == 'smoke', resume=True)
        if args.mode == 'full':
            replay = out / 'published_timing_replay'
            replay_supp = supplementary / 'published_timing'
            if not (replay / 'replay_manifest.json').is_file():
                if replay.exists() or replay_supp.exists():
                    raise FileExistsError('Partial replay output exists; back up and move only the replay directories before retrying')
                build_publication(ROOT / 'results' / 'published_timing', replay, replay_supp)
        return
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite existing output directory: {out}')
    if supplementary.exists():
        raise FileExistsError(f'Refusing to overwrite existing supplementary directory: {supplementary}')
    if args.mode == 'replay':
        build_publication(ROOT / 'results' / 'published_timing', out, supplementary)
        return

    smoke = args.mode == 'smoke'
    validate_mathematics(supplementary / 'mathematical_validation',
                         orders=(1,) if smoke else (1, 2, 3),
                         lambdas=(1.0,) if smoke else (0.02, 1.0, 100.0))
    cv_out = out / 'cv_nonconvexity'
    cv_out.mkdir(parents=True, exist_ok=False)
    import awesomefigures as af
    af.set_style('heri', font='STIXGeneral', use_tex=False, rasterize=True)
    four_point(cv_out)
    beta_illustration(cv_out, 2001 if smoke else 6001)
    run_forecasting(out / 'reference_and_forecasting',
                    orders=(1,) if smoke else (1, 2, 3),
                    grid_size=1001 if smoke else 6001)
    run_timing(out / 'matched_timing_benchmark', smoke)
    if args.mode == 'full':
        build_publication(ROOT / 'results' / 'published_timing',
                          out / 'published_timing_replay', supplementary / 'published_timing')

if __name__=='__main__':
    main()

"""Fresh matched timing execution and atomic checkpointing."""
import csv
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import svd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import beta
from threadpoolctl import threadpool_info, threadpool_limits

from . import original_benchmark as bench
from .records import GRIDS, SEEDS, SIZES, load_checkpoint, timing_key, timing_keys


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


def run_timing(out, smoke, resume=False, *, cells=None):
    out.mkdir(parents=True, exist_ok=True)
    file = out / 'new_timings.csv'
    if file.exists() and not resume:
        raise FileExistsError(f'Refusing to overwrite {file}')
    if resume and not file.is_file():
        raise FileNotFoundError(f'No existing checkpoint: {file}')
    sizes = (32,) if smoke else SIZES
    grids = (5,) if smoke else GRIDS
    seeds = (0,) if smoke else SEEDS
    expected_keys = timing_keys(sizes, grids, seeds)
    if cells is not None:
        if not cells or not cells <= {k[:4] for k in expected_keys}:
            raise ValueError("Invalid timing cells")
        expected_keys = {k for k in expected_keys if k[:4] in cells}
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
        if cells is not None:
            session['host'] = platform.node()
            if initial and not history_path.exists():
                raise ValueError("Missing selective session history")
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding='utf-8'))
        else:
            history = {'legacy_records_without_session_metadata': initial, 'sessions': []}
        history['sessions'].append(session)
        write_json(history_path, history)
        for d in (1,2,3):
            bench.D = d
            for n in sizes:
                if cells is not None and not any(k[:2] == (d,n) for k in cells):
                    continue
                if all((d,n,M,c,seed,m) in seen for M in grids
                       for c in bench.CRITERIA for seed in seeds for m in bench.METHODS):
                    continue
                x = np.linspace(0, 1, n)
                signal = .6*beta.pdf(x,30,17) + .4*beta.pdf(x,3,11)
                rho = svd(np.diff(np.eye(n), n=d, axis=0), compute_uv=False,
                          lapack_driver='gesvd')**2
                lr = np.log(rho)
                for M in grids:
                    if cells is not None and not any(k[:3] == (d,n,M) for k in cells):
                        continue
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
                        if cells is not None and (d,n,M,c) not in cells:
                            continue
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
    expected = len(expected_keys) if cells is not None else (45 if smoke else 19530)
    if len(rows) != expected or seen != expected_keys:
        raise RuntimeError(f'Expected {expected} timing searches, wrote {len(rows)}')
    write_json(out/'environment.json', {'python':platform.python_version(),
        'platform':platform.platform(),'processor':platform.processor(),'numpy':np.__version__,
        'scipy':scipy.__version__,'threadpools':pools,'smoke':smoke,
        'orders':sorted({k[0] for k in expected_keys}),'searches':len(rows),
        'complete_searches':sum(row['status']=='complete' for row in rows),
        'failed_searches':sum(row['status']=='failed' for row in rows),
        'resumed_from_records':initial,
        'session_history':'timing_sessions.json',
        'environment_scope':'current execution only; see session history for earlier records'})

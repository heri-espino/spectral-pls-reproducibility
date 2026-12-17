"""Master entry point for the paper's computational reproducibility workflows."""
import argparse
import csv
import json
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


def run_timing(out, smoke):
    out.mkdir(parents=True, exist_ok=True)
    file = out / 'new_timings.csv'
    if file.exists():
        raise FileExistsError(f'Refusing to overwrite {file}')
    sizes = (32,) if smoke else (32,64,128,256,512,1024,2048)
    grids = (5,) if smoke else (100,400)
    seeds = (0,) if smoke else tuple(range(31))
    rows = []
    with threadpool_limits(limits=1):
        validate_backends()
        pools = threadpool_info()
        for d in (1,2,3):
            bench.D = d
            for n in sizes:
                x = np.linspace(0, 1, n)
                signal = .6*beta.pdf(x,30,17) + .4*beta.pdf(x,3,11)
                rho = svd(np.diff(np.eye(n), n=d, axis=0), compute_uv=False,
                          lapack_driver='gesvd')**2
                lr = np.log(rho)
                for M in grids:
                    lams = []
                    for j in range(1,M+1):
                        s = j/(M+1)
                        u = np.log(s/(1-s))
                        z = brentq(lambda z: np.mean(expit(z+lr))-s,
                                   u-lr.max()-1e-12, u-lr.min()+1e-12)
                        lams.append(np.exp(z))
                    for c in bench.CRITERIA:
                        for seed in seeds:
                            y = signal + .5*np.random.default_rng(seed).normal(size=n)
                            shift = (seed + bench.CRITERIA.index(c) + (M==400)) % 5
                            order = bench.METHODS[shift:] + bench.METHODS[:shift]
                            results = {m:bench.search(n,M,seed,c,m,lams,y) for m in order}
                            for method in bench.METHODS:
                                bench.compare(results[method], results['SVD'], signal)
                                rows.append(results[method][0])
                    print(f'd={d} n={n} M={M}: {len(rows)} searches', flush=True)
                    with file.open('w', newline='') as stream:
                        w=csv.DictWriter(stream,fieldnames=rows[0].keys())
                        w.writeheader()
                        w.writerows(rows)
    expected = 45 if smoke else 19530
    if len(rows) != expected:
        raise RuntimeError(f'Expected {expected} timing searches, wrote {len(rows)}')
    (out/'environment.json').write_text(json.dumps({'python':platform.python_version(),
        'platform':platform.platform(),'processor':platform.processor(),'numpy':np.__version__,
        'scipy':scipy.__version__,'threadpools':pools,'smoke':smoke,
        'orders':[1,2,3],'searches':len(rows)},indent=2,default=str))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('replay','smoke','full'), default='replay')
    parser.add_argument('--output', type=Path, help='Override results/<mode>')
    args=parser.parse_args()
    out = args.output or ROOT / 'results' / args.mode
    supplementary = ROOT / 'supplementary_material' / args.mode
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

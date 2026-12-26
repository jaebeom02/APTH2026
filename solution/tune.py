"""Coordinate-wise tuning of policy parameters on tuning seeds; then validate on held-out seeds.

Tuning seeds: 1000 + 7283k. Validation seeds: 500000 + 7283k (disjoint).
"""

import multiprocessing as mp
import os
import sys
import time

import numpy as np

from fast_eval import run_market
from policy import DEFAULTS
from sim import simulate

DAYS = 1000
N_TUNE = int(os.environ.get("N_TUNE", 30))
N_VAL = int(os.environ.get("N_VAL", 30))

GRID = {
    "theta": [0.0, 0.001, 0.003, 0.006],
    "kelly": [0.5, 1.0, 1.5],
    "fcap": [0.1, 0.25, 0.5],
    "total": [0.5, 0.9],
    "kappa": [0.5, 1.0, 2.0],
    "buy": [False, True],
}

_SIMS = {}


def _init(tag, seeds):
    _SIMS[tag] = [simulate(s, DAYS) for s in seeds]


def _score_one(args):
    tag, k, params = args
    return run_market(_SIMS[tag][k], params)[0]


def evaluate(pool, tag, n, params):
    scores = pool.map(_score_one, [(tag, k, params) for k in range(n)], chunksize=1)
    scores = np.array(scores)
    return scores.mean(), scores.std(ddof=1) / np.sqrt(len(scores))


def main():
    tune_seeds = [1000 + 7283 * k for k in range(N_TUNE)]
    val_seeds = [500000 + 7283 * k for k in range(N_VAL)]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    workers = max(1, (os.cpu_count() or 2) - 1)
    # Each worker generates its markets once in the initializer and caches them in _SIMS.
    best = dict(DEFAULTS)
    with ctx.Pool(workers, initializer=_init, initargs=("tune", tune_seeds)) as pool:
        base_mean, base_se = evaluate(pool, "tune", N_TUNE, best)
        print(f"start {best}: {base_mean:.0f} +- {base_se:.0f}", flush=True)
        for name, values in GRID.items():
            results = []
            for v in values:
                trial = dict(best, **{name: v})
                mean, se = evaluate(pool, "tune", N_TUNE, trial)
                results.append((mean, se, v))
                print(f"  {name}={v}: {mean:.0f} +- {se:.0f}", flush=True)
            top = max(results, key=lambda r: r[0])
            best[name] = top[2]
            print(f"-> {name} = {top[2]}", flush=True)

        print(f"\nbest tuning params: {best}", flush=True)
        tune_mean, tune_se = evaluate(pool, "tune", N_TUNE, best)
        print(f"tuning-seed mean  {tune_mean:.0f} +- {tune_se:.0f}", flush=True)

    sims_val = [simulate(s, DAYS) for s in val_seeds]
    _SIMS["val"] = sims_val
    with ctx.Pool(workers, initializer=_init, initargs=("val", val_seeds)) as pool:
        for label, p in (("default", DEFAULTS), ("tuned", best)):
            mean, se = evaluate(pool, "val", N_VAL, p)
            print(f"validation ({label}): {mean:.0f} +- {se:.0f}", flush=True)
    print(f"total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())

"""Compare: no reports vs market-only reports with several purchase hurdles (kappa).

Tuning seeds (1000 + 7283k) are used to pick kappa; validation seeds (500000 + 7283k)
confirm the choice. Both use the tuned policy parameters from DEFAULTS.
"""

import multiprocessing as mp
import os
import time

import numpy as np

from fast_eval import run_market
from policy import DEFAULTS
from sim import simulate

DAYS = 1000
N = int(os.environ.get("N_MARKETS", 30))

SETTINGS = {
    "kelly, no reports": dict(DEFAULTS, buy=False, alloc="kelly"),
    "qp, no reports": dict(DEFAULTS, buy=False, alloc="qp"),
    "qp, all reports k=1": dict(DEFAULTS, buy=True, alloc="qp", kappa=1.0),
    "qp, all reports k=2": dict(DEFAULTS, buy=True, alloc="qp", kappa=2.0),
    "qp, market-only k=1": dict(DEFAULTS, buy=True, alloc="qp", market_only=True, kappa=1.0),
    "qp, sector-only k=1": dict(DEFAULTS, buy=True, alloc="qp", kappa=1.0, sector_only=True),
}

_TASKS = {}


def _score(args):
    name, seed = args
    sim = simulate(seed, DAYS)
    return run_market(sim, SETTINGS[name])[0]


def main():
    tune_seeds = [1000 + 7283 * k for k in range(N)]
    val_seeds = [500000 + 7283 * k for k in range(N)]
    workers = max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for split, seeds in (("tuning", tune_seeds), ("validation", val_seeds)):
            print(f"\n[{split} seeds, {N} markets]", flush=True)
            for name in SETTINGS:
                scores = np.array(pool.map(_score, [(name, s) for s in seeds], chunksize=1))
                se = scores.std(ddof=1) / np.sqrt(len(scores))
                print(f"  {name:20s}: {scores.mean():10.0f} +- {se:6.0f}", flush=True)
    print(f"\nelapsed {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

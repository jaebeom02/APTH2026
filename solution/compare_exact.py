"""Compare allocation solvers on tuning seeds (1000 + 7283k) and validation seeds (500000 + 7283k).

  approx : old heuristic QP (S^-1 g, clip, scale) for VOI and orders
  hybrid : approx QP inside the VOI calculation, exact active-set QP for orders (submitted policy)
  exact  : exact QP everywhere (reference only, too slow for the 2 s limit)
Log: compare_exact_log.txt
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
    "approx k=2": dict(DEFAULTS, buy=True, alloc="qp", kappa=2.0, voi_exact=False, orders_exact=False),
    "hybrid k=2": dict(DEFAULTS, buy=True, alloc="qp", kappa=2.0, voi_exact=False, orders_exact=True),
    "exact k=2": dict(DEFAULTS, buy=True, alloc="qp", kappa=2.0, voi_exact=True, orders_exact=True),
    "hybrid no reports": dict(DEFAULTS, buy=False, alloc="qp", voi_exact=False, orders_exact=True),
}


def _score(args):
    name, seed = args
    sim = simulate(seed, DAYS)
    t = time.perf_counter()
    score = run_market(sim, SETTINGS[name])[0]
    return score, time.perf_counter() - t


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
                res = np.array(pool.map(_score, [(name, s) for s in seeds], chunksize=1))
                scores, times = res[:, 0], res[:, 1]
                se = scores.std(ddof=1) / np.sqrt(len(scores))
                print(f"  {name:20s}: {scores.mean():10.0f} +- {se:6.0f}   "
                      f"(max market time {times.max():.2f}s, mean {times.mean():.2f}s)", flush=True)
    print(f"\nelapsed {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Fresh held-out seeds (800000 + 7283k, never used for tuning) for the candidate policies,
plus the perfect-information oracle as the headroom reference.
Log: compare_candidates_log.txt
"""
import multiprocessing as mp
import os
import time

import numpy as np

from fast_eval import run_market
from policy import DEFAULTS
from sim import oracle_score, simulate

DAYS = 1000
N = int(os.environ.get("N_MARKETS", 60))
SEEDS = [800000 + 7283 * k for k in range(N)]

CANDIDATES = {
    "current (tuned, exact orders)": dict(DEFAULTS),
    "no reports": dict(DEFAULTS, buy=False),
    "exact VOI too (not submittable, too slow)": dict(DEFAULTS, voi_exact=True),
}


def _run(args):
    name, seed = args
    return run_market(simulate(seed, DAYS), CANDIDATES[name])[0]


def _oracle(seed):
    return oracle_score(simulate(seed, DAYS))


def main():
    t0 = time.time()
    workers = max(1, (os.cpu_count() or 2) - 1)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for name in CANDIDATES:
            s = np.array(pool.map(_run, [(name, x) for x in SEEDS], chunksize=1))
            print(f"{name:45s}: {s.mean():10.0f} +- {s.std(ddof=1) / np.sqrt(len(s)):6.0f}", flush=True)
        o = np.array(pool.map(_oracle, SEEDS, chunksize=1))
        print(f"{'oracle (perfect information)':45s}: {o.mean():10.0f} +- {o.std(ddof=1) / np.sqrt(len(o)):6.0f}", flush=True)
    print(f"elapsed {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

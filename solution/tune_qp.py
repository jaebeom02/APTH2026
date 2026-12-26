"""Coordinate-search retuning of theta, fcap, total, kappa for the submitted policy
(joint QP allocation, exact orders, approximate VOI). Selection on tuning seeds
(1000 + 7283k), final report on validation seeds (500000 + 7283k).
Log: tune_qp_log.txt
"""

import multiprocessing as mp
import os
import time

import numpy as np

from fast_eval import run_market
from policy import DEFAULTS
from sim import simulate

DAYS = 1000
N = int(os.environ.get("N_MARKETS", 60))
TUNE = [1000 + 7283 * k for k in range(N)]
VAL = [500000 + 7283 * k for k in range(N)]

GRID = dict(
    theta=[0.0, 0.003, 0.006, 0.01, 0.015],
    fcap=[0.25, 0.35, 0.5, 0.7, 1.0],
    total=[0.7, 0.8, 0.9, 0.95, 1.0],   # must stay <= 1: orders are fractions of cash, sum <= cash
    kappa=[1.0, 2.0, 3.0, 5.0],
)
START = dict(theta=0.006, fcap=0.5, total=0.9, kappa=2.0)


def _score(args):
    params, seed = args
    return run_market(simulate(seed, DAYS), params)[0]


def evaluate(pool, params, seeds):
    scores = np.array(pool.map(_score, [(params, s) for s in seeds], chunksize=1))
    return scores.mean(), scores.std(ddof=1) / np.sqrt(len(scores))


def main():
    t0 = time.time()
    cur = dict(START)
    ctx = mp.get_context("spawn")
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ctx.Pool(workers) as pool:
        def p_of(c):
            return dict(DEFAULTS, buy=True, alloc="qp", voi_exact=False, orders_exact=True, **c)

        best, se = evaluate(pool, p_of(cur), TUNE)
        print(f"start {cur}: tuning {best:.0f} +- {se:.0f}", flush=True)
        for sweep in range(2):
            changed = False
            for key, values in GRID.items():
                scored = []
                for v in values:
                    trial = dict(cur, **{key: v})
                    m, s = evaluate(pool, p_of(trial), TUNE)
                    scored.append((m, v, s))
                    print(f"  sweep{sweep} {key}={v}: {m:.0f} +- {s:.0f}", flush=True)
                m, v, s = max(scored)
                if v != cur[key]:
                    changed = True
                cur[key] = v
                best = m
                print(f"-> {key} = {v}  (tuning {m:.0f})", flush=True)
            if not changed:
                break
        print(f"\nbest {cur}", flush=True)
        tm, ts = evaluate(pool, p_of(cur), TUNE)
        vm, vs = evaluate(pool, p_of(cur), VAL)
        vm0, vs0 = evaluate(pool, p_of(START), VAL)
        print(f"tuning seeds   (best) {tm:.0f} +- {ts:.0f}", flush=True)
        print(f"validation     (best) {vm:.0f} +- {vs:.0f}", flush=True)
        print(f"validation     (old)  {vm0:.0f} +- {vs0:.0f}   {START}", flush=True)
    print(f"elapsed {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

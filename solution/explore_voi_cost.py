"""Does a cheaper VOI (3-point Gauss-Hermite, or no report buying) keep the score?
Fresh seeds 800000+7283k. Log: explore_voi_cost_log.txt"""
import math, multiprocessing as mp, os, time
import numpy as np
import policy
from fast_eval import run_market
from policy import DEFAULTS
from sim import simulate
N = int(os.environ.get("N_MARKETS", 60))
SEEDS = [800000 + 7283 * k for k in range(N)]
Q7 = (policy._QX.copy(), policy._QW.copy())
def _run(a):
    name, seed = a
    if name == "3-point VOI":
        policy._QX = np.array([-math.sqrt(3), 0.0, math.sqrt(3)])
        policy._QW = np.array([1 / 6, 2 / 3, 1 / 6])
    else:
        policy._QX, policy._QW = Q7
    params = dict(DEFAULTS, buy=False) if name == "no reports" else dict(DEFAULTS)
    return run_market(simulate(seed, 1000), params)[0]
def main():
    t0 = time.time(); ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for name in ["7-point VOI (current)", "3-point VOI", "no reports"]:
            s = np.array(pool.map(_run, [(name, x) for x in SEEDS], chunksize=1))
            print(f"{name:24s}: {s.mean():10.0f} +- {s.std(ddof=1)/np.sqrt(len(s)):6.0f}", flush=True)
    print(f"elapsed {time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__":
    main()

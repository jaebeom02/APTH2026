"""Hypothesis test: how much do reports help if bought more aggressively?
Fresh seeds 800000+7283k (not used for tuning). Log: explore_reports_log.txt"""
import multiprocessing as mp, os, time
import numpy as np
from fast_eval import run_market
from policy import DEFAULTS
from sim import simulate
N = int(os.environ.get("N_MARKETS", 60))
SEEDS = [800000 + 7283 * k for k in range(N)]
V = {
    "current (kappa=2)": dict(DEFAULTS),
    "no reports": dict(DEFAULTS, buy=False),
    "kappa=1": dict(DEFAULTS, kappa=1.0),
    "kappa=0.5": dict(DEFAULTS, kappa=0.5),
    "buy every affordable report": dict(DEFAULTS, kappa=-1e9),
}
def _run(a):
    name, seed = a
    return run_market(simulate(seed, 1000), V[name])[0]
def main():
    t0 = time.time(); ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for name in V:
            s = np.array(pool.map(_run, [(name, x) for x in SEEDS], chunksize=1))
            print(f"{name:30s}: {s.mean():10.0f} +- {s.std(ddof=1)/np.sqrt(len(s)):6.0f}", flush=True)
    print(f"elapsed {time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__":
    main()

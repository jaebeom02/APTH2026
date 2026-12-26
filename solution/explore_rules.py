"""Quick test of simpler report-buying rules (numpy fast_eval).
Select lambda on tuning seeds (1000+7283k), confirm on fresh seeds (800000+7283k).
Log: explore_rules_log.txt"""
import math, multiprocessing as mp, os, time
import numpy as np
import fast_eval
import policy
from fast_eval import run_market
from policy import DEFAULTS, decide_report as voi_rule
from sim import simulate

N = int(os.environ.get("N_MARKETS", 60))
TUNE = [1000 + 7283 * k for k in range(N)]
VAL = [800000 + 7283 * k for k in range(N)]

def mi_rule(lam, and_voi):
    def rule(filt, offers, cash, nav, price, target, tau, params=DEFAULTS):
        if nav <= 0 or cash < price or not offers:
            return False
        idx = int(target)
        info = 0.5 * math.log(1.0 + filt.P[idx, idx] / (tau * tau))
        if info <= lam * price / nav:
            return False
        return voi_rule(filt, offers, cash, nav, price, target, tau, params) if and_voi else True
    return rule

def _run(args):
    kind, lam, seed = args
    if kind == "voi":
        fast_eval.decide_report = voi_rule
    elif kind == "mi":
        fast_eval.decide_report = mi_rule(lam, False)
    else:
        fast_eval.decide_report = mi_rule(lam, True)
    return run_market(simulate(seed, 1000), DEFAULTS)[0]

def evaluate(pool, kind, lam, seeds):
    s = np.array(pool.map(_run, [(kind, lam, x) for x in seeds], chunksize=1))
    return s.mean(), s.std(ddof=1) / np.sqrt(len(s))

def main():
    t0 = time.time(); ctx = mp.get_context("spawn")
    configs = [("voi", 0)] + [("mi", l) for l in (5, 10, 20, 40, 80)] + [("mi+voi", l) for l in (5, 20, 80)]
    with ctx.Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        print("[tuning seeds]", flush=True)
        best = None
        for kind, lam in configs:
            m, se = evaluate(pool, kind, lam, TUNE)
            print(f"  {kind:8s} lam={lam:<4}: {m:10.0f} +- {se:6.0f}", flush=True)
            if best is None or m > best[0]:
                best = (m, kind, lam)
        print(f"best on tuning: {best[1]} lam={best[2]}", flush=True)
        print("[fresh seeds 800000+]", flush=True)
        for kind, lam in [("voi", 0), (best[1], best[2])]:
            m, se = evaluate(pool, kind, lam, VAL)
            print(f"  {kind:8s} lam={lam:<4}: {m:10.0f} +- {se:6.0f}", flush=True)
    print(f"elapsed {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

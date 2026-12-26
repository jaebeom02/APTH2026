"""End-to-end check of report rules from the counterfactual analysis (full markets, fast_eval).
Tuning seeds 1000+7283k and fresh seeds 800000+7283k, 60 markets each. Log: explore_rule_e2e_belief_log.txt"""
import multiprocessing as mp, os, time
import numpy as np
import fast_eval
from fast_eval import run_market
from policy import DEFAULTS, decide_report as voi_rule
from sim import simulate
N = 60
TUNE = [1000 + 7283 * k for k in range(N)]
FRESH = [800000 + 7283 * k for k in range(N)]

def make_rule(kind):
    def rule(filt, offers, cash, nav, price, target, tau, params=DEFAULTS):
        if nav <= 0 or cash < price or not offers:
            return False
        cost = price / nav * 1e5
        voi = None
        if kind == "current VOI k=2":
            return voi_rule(filt, offers, cash, nav, price, target, tau, params)
        if kind == "cost<0.4% no-market":
            return cost < 400 and int(target) != 0
        if kind == "cost<0.3% no-market":
            return cost < 300 and int(target) != 0
        if kind == "belief rule: cost<0.4% |m|<0.5 sector":
            return cost < 400 and abs(filt.m[int(target)]) < 0.5 and int(target) != 0
        if kind == "belief rule: cost<0.4% |m|<0.5":
            return cost < 400 and abs(filt.m[int(target)]) < 0.5
        if kind == "VOI>cost & cost<0.4%":
            return cost < 400 and voi_rule(filt, offers, cash, nav, price, target, tau, dict(params, kappa=1.0))
        raise ValueError(kind)
    return rule

KINDS = ["current VOI k=2", "belief rule: cost<0.4% |m|<0.5 sector", "belief rule: cost<0.4% |m|<0.5"]

def _run(a):
    kind, seed = a
    fast_eval.decide_report = make_rule(kind)
    return run_market(simulate(seed, 1000), DEFAULTS)[0]

def main():
    t0 = time.time(); ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for kind in KINDS:
            row = []
            for seeds in (TUNE, FRESH):
                s = np.array(pool.map(_run, [(kind, x) for x in seeds], chunksize=1))
                row.append(f"{s.mean():10.0f} +- {s.std(ddof=1)/np.sqrt(len(s)):5.0f}")
            print(f"{kind:24s} tune {row[0]}   fresh {row[1]}", flush=True)
    print(f"elapsed {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

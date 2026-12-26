"""Counterfactual report dataset (all sampled report days, not only the ones the policy buys).

For a sampled report day: clone the state, force-buy vs force-skip the report that day,
then play both to the end with the no-report policy. gain = 1e5 * (ln W_buy - ln W_skip)
(net of the report cost). Features are recorded before the purchase.
Usage: python gen_report_records.py <split> <seed_base> <n_markets> <samples_per_market>
Writes report_records_<split>.json
"""
import copy, json, math, multiprocessing as mp, os, sys, time
import numpy as np
from engine import State, play_from, step_day
from policy import DEFAULTS
from sim import simulate

DAYS = 1000
PARAMS = dict(DEFAULTS, buy=False, alloc="qp", voi_exact=False)
SEED_BASE = 1000
SAMPLES = 12  # default; overridden by argv


def run_one(args):
    seed, samples = args
    sim = simulate(seed, DAYS)
    rng = np.random.default_rng(seed)
    report_days = [d for d in sim["reports"] if d < DAYS]
    chosen = set(rng.choice(report_days, size=min(samples, len(report_days)), replace=False).tolist())
    records = []
    main = State()
    for day in range(sim["end"] + 1):
        if day in chosen:
            snap = copy.deepcopy(main)
            info = {}
            no = copy.deepcopy(snap)
            step_day(sim, no, day, PARAMS, force_report=False)
            # belief before the report (the filter is not changed by orders)
            m_pre = [float(v) for v in no.filt.m]
            yes = copy.deepcopy(snap)
            step_day(sim, yes, day, PARAMS, force_report=True, info=info)
            if info.get("bought"):
                cash_yes = play_from(sim, yes, day + 1, PARAMS)
                cash_no = play_from(sim, no, day + 1, PARAMS)
                records.append(dict(
                    seed=seed, day=day, target=int(info["target"]), tau=float(info["tau"]),
                    cost_frac=float(info["cost_frac"]), voi=float(info["voi"]),
                    sd_before=float(info["sd_before"]), n_offers=int(info["n_offers"]),
                    cash_over_nav=float(info["cash"] / info["nav"]),
                    days_left=int(DAYS - 1 - day), m_pre=m_pre,
                    gain=100000.0 * (math.log(cash_yes) - math.log(cash_no)),
                ))
        step_day(sim, main, day, PARAMS)
    return records


def main():
    split, base, n_markets, samples = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    seeds = [base + 7283 * k for k in range(n_markets)]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        per = pool.map(run_one, [(s, samples) for s in seeds], chunksize=1)
    recs = [r for rs in per for r in rs]
    with open(f"report_records_{split}.json", "w") as f:
        json.dump(recs, f)
    g = np.array([r["gain"] for r in recs])
    print(f"{split}: {len(recs)} records, mean gain {g.mean():+.1f} +- {g.std(ddof=1)/np.sqrt(len(g)):.1f}, "
          f"share>0 {np.mean(g > 0):.2f}, elapsed {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

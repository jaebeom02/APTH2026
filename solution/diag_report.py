"""Counterfactual diagnostic: what is a report really worth, versus the VOI prediction?

For sampled report days in each market, clone the state, run the same day with
"buy" and "don't buy", then play both to the end with the no-report policy.
gain = 1e5 * (ln W_buy - ln W_nobuy) is the realized score difference.
Compare it with the predicted VOI (log units, scaled to score by 1e5) and the cost.
"""

import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from engine import State, play_from, step_day
from policy import DEFAULTS
from sim import simulate

DAYS = 1000
N_MARKETS = int(os.environ.get("N_MARKETS", 24))
SAMPLES_PER_MARKET = int(os.environ.get("SAMPLES", 12))
SEED_BASE = 1000          # tuning seeds, same as tune.py
PARAMS = dict(DEFAULTS, buy=False, alloc=os.environ.get("ALLOC", "kelly"))  # policy the diagnostic runs around


def run_one(k):
    seed = SEED_BASE + 7283 * k
    sim = simulate(seed, DAYS)
    rng = np.random.default_rng(seed)
    report_days = [d for d in sim["reports"] if d < DAYS]
    chosen = set(rng.choice(report_days, size=min(SAMPLES_PER_MARKET, len(report_days)),
                            replace=False).tolist())
    records = []
    main = State()
    for day in range(sim["end"] + 1):
        if day in chosen:
            snap = copy.deepcopy(main)
            info_yes, info_no = {}, {}
            yes = copy.deepcopy(snap)
            step_day(sim, yes, day, PARAMS, force_report=True, info=info_yes)
            no = copy.deepcopy(snap)
            step_day(sim, no, day, PARAMS, force_report=False, info=info_no)
            if info_yes.get("bought"):
                cash_yes = play_from(sim, yes, day + 1, PARAMS)
                cash_no = play_from(sim, no, day + 1, PARAMS)
                records.append(dict(
                    seed=seed, day=day, target=int(info_yes["target"]), tau=float(info_yes["tau"]),
                    cost_frac=float(info_yes["cost_frac"]), voi=float(info_yes["voi"]),
                    sd_before=float(info_yes["sd_before"]), n_offers=int(info_yes["n_offers"]),
                    cash_over_nav=float(info_yes["cash"] / info_yes["nav"]),
                    days_left=int(DAYS - 1 - day),
                    gain=100000.0 * (math.log(cash_yes) - math.log(cash_no)),
                ))
        step_day(sim, main, day, PARAMS)
    return records


def summarize(records):
    if not records:
        print("no records")
        return
    gain = np.array([r["gain"] for r in records])
    voi = np.array([r["voi"] for r in records]) * 1e5     # predicted, score units
    cost = np.array([r["cost_frac"] for r in records]) * 1e5
    print(f"samples: {len(records)}")
    print(f"realized gain (score points): mean {gain.mean():+.1f} +- {gain.std(ddof=1)/np.sqrt(len(gain)):.1f}"
          f"   median {np.median(gain):+.1f}   share>0 {np.mean(gain > 0):.2f}")
    print(f"predicted VOI   (score points): mean {voi.mean():.1f}   cost mean {cost.mean():.1f}")
    print(f"corr(predicted VOI, realized gain) = {np.corrcoef(voi, gain)[0,1]:+.3f}")
    print(f"ratio realized/predicted VOI (mean) = {gain.mean()/max(voi.mean(),1e-9):+.3f}")

    print("\nBy predicted-VOI quintile:")
    order = np.argsort(voi)
    for q, idx in enumerate(np.array_split(order, 5)):
        print(f"  Q{q+1}: VOI {voi[idx].mean():8.1f}  cost {cost[idx].mean():7.1f}  "
              f"realized {gain[idx].mean():+9.1f}  share>0 {np.mean(gain[idx] > 0):.2f}")

    print("\nBy target:")
    for label, cond in (("market", lambda r: r["target"] == 0), ("sector", lambda r: r["target"] != 0)):
        sel = [i for i, r in enumerate(records) if cond(r)]
        if sel:
            print(f"  {label:7s} n={len(sel):4d} realized {gain[sel].mean():+9.1f} "
                  f"predicted VOI {voi[sel].mean():8.1f}")
    print("\nBy tau:")
    for tau in (0.45, 0.9):
        sel = [i for i, r in enumerate(records) if abs(r["tau"] - tau) < 1e-9]
        if sel:
            print(f"  tau={tau}: n={len(sel):4d} realized {gain[sel].mean():+9.1f} "
                  f"predicted VOI {voi[sel].mean():8.1f}")


def main():
    t0 = time.time()
    ctx = mp.get_context("spawn")
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ctx.Pool(workers) as pool:
        per_market = pool.map(run_one, range(N_MARKETS), chunksize=1)
    records = [r for recs in per_market for r in recs]
    with open(os.path.join(os.path.dirname(__file__), "diag_records.json"), "w") as f:
        json.dump(records, f)
    summarize(records)
    print(f"\nelapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main())

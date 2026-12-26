"""In-process evaluator that mirrors the official accounting in testing_tool.evaluate.

Used for fast parameter tuning. Final numbers should be confirmed with the official
testing_tool.py (via solution.py) on a few markets.
"""

import math

import numpy as np

from kalman import FactorFilter
from policy import DEFAULTS, decide_orders, decide_report
from sim import simulate

FEE = 0.003
INTEREST = 0.001
SCORE_SCALE = 100_000


def run_market(sim, params=DEFAULTS):
    """Play one market with the policy. Returns (score, final_wealth)."""
    m = sim["m"]
    T, end = m["T"], m["end"]
    logP, reports = sim["logP"], sim["reports"]
    filt = FactorFilter()
    cash = 1.0
    holdings = []                      # dicts: paid, stock, logEntry, maturity
    available = {}                     # id -> offer dict
    prev_logs = None

    for day in range(end + 1):
        row = m["days"][day]
        logs = logP[day]
        if day:
            cash *= 1.0 + INTEREST
        pending = []
        for h in holdings:
            if h["maturity"] == day:
                cash += h["paid"] * (1 - FEE) * math.exp(logs[h["stock"]] - h["logEntry"]) * (1 - FEE)
            else:
                pending.append(h)
        holdings = pending
        if day >= T:
            continue

        available = {k: o for k, o in available.items() if o["deadline"] >= day}
        for o in row["offers"]:
            available[o["id"]] = dict(id=o["id"], stock=o["stock"], start=o["start"],
                                      deadline=o["deadline"], length=o["length"])

        if day >= 1:
            filt.step_returns(logs - prev_logs)
        prev_logs = logs

        nav = cash + sum(h["paid"] * (1 - FEE) * math.exp(logs[h["stock"]] - h["logEntry"])
                         for h in holdings)
        offers = list(available.values())

        if day in reports:
            target, tau, value, price_ratio = reports[day]
            price = nav * price_ratio
            if decide_report(filt, offers, cash, nav, price, target, tau, params):
                cash -= price
                filt.update_report(target, tau, value)

        for cid, amount in decide_orders(filt, offers, cash, params):
            if cid not in available or amount <= 0:
                continue
            offer = available.pop(cid)
            amount = min(amount, cash)
            cash -= amount
            holdings.append(dict(paid=amount, stock=offer["stock"], logEntry=logs[offer["stock"]],
                                 maturity=day + offer["length"]))

    score = SCORE_SCALE * math.log(cash) if cash > 1 else 0.0
    return score, cash


def mean_score(sims, params=DEFAULTS):
    scores = [run_market(s, params)[0] for s in sims]
    return float(np.mean(scores)), float(np.std(scores) / math.sqrt(len(scores)))


if __name__ == "__main__":
    import sys
    import time

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    t0 = time.time()
    sims = [simulate(1000 + 7283 * k, days) for k in range(n)]
    print(f"generated {n} markets in {time.time() - t0:.1f}s")
    t1 = time.time()
    for k, s in enumerate(sims):
        score, wealth = run_market(s)
        print(f"market {k}: score {score:.1f}  wealth {wealth:.6g}")
    print(f"played in {time.time() - t1:.1f}s")

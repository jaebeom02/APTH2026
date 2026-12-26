"""Day-by-day engine with copyable state, used for counterfactual diagnostics.

Accounting matches testing_tool.evaluate (verified via fast_eval / official tester).
"""

import copy
import math

from kalman import FactorFilter
from policy import decide_orders, decide_report, voi_of

FEE = 0.003
INTEREST = 0.001


class State:
    def __init__(self):
        self.cash = 1.0
        self.holdings = []          # dicts: paid, stock, logEntry, maturity
        self.available = {}         # id -> offer dict
        self.filt = FactorFilter()
        self.prev_logs = None


def step_day(sim, st, day, params, force_report=None, info=None):
    """Advance state `st` through one day. force_report: None = policy, True/False = forced.

    If info is a dict and a report is offered today, it is filled with diagnostics.
    """
    m = sim["m"]
    logs = sim["logP"][day]
    row = m["days"][day]
    if day:
        st.cash *= 1.0 + INTEREST
    pending = []
    for h in st.holdings:
        if h["maturity"] == day:
            st.cash += h["paid"] * (1 - FEE) * math.exp(logs[h["stock"]] - h["logEntry"]) * (1 - FEE)
        else:
            pending.append(h)
    st.holdings = pending
    if day >= m["T"]:
        return

    st.available = {k: o for k, o in st.available.items() if o["deadline"] >= day}
    for o in row["offers"]:
        st.available[o["id"]] = dict(id=o["id"], stock=o["stock"], start=o["start"],
                                     deadline=o["deadline"], length=o["length"])
    if day >= 1:
        st.filt.step_returns(logs - st.prev_logs)
    st.prev_logs = logs

    nav = st.cash + sum(h["paid"] * (1 - FEE) * math.exp(logs[h["stock"]] - h["logEntry"])
                        for h in st.holdings)
    offers = list(st.available.values())

    if day in sim["reports"]:
        target, tau, value, ratio = sim["reports"][day]
        price = nav * ratio
        if info is not None:
            idx = int(target)
            info.update(day=day, target=target, tau=tau, nav=nav, price=price,
                        cost_frac=ratio, cash=st.cash, n_offers=len(offers),
                        sd_before=math.sqrt(st.filt.P[idx, idx]),
                        voi=voi_of(st.filt, offers, target, tau, params))
        buy = decide_report(st.filt, offers, st.cash, nav, price, target, tau, params) \
            if force_report is None else force_report
        if buy and st.cash >= price:
            st.cash -= price
            st.filt.update_report(target, tau, value)
            if info is not None:
                info["bought"] = True

    for cid, amount in decide_orders(st.filt, offers, st.cash, params):
        if cid not in st.available or amount <= 0:
            continue
        offer = st.available.pop(cid)
        amount = min(amount, st.cash)
        st.cash -= amount
        st.holdings.append(dict(paid=amount, stock=offer["stock"], logEntry=logs[offer["stock"]],
                                maturity=day + offer["length"]))


def play_from(sim, st, start_day, params):
    """Continue the policy from start_day to the end. Returns final cash."""
    for day in range(start_day, sim["end"] + 1):
        step_day(sim, st, day, params)
    return st.cash


def play_market(sim, params):
    st = State()
    for day in range(sim["end"] + 1):
        step_day(sim, st, day, params)
    score = 100000 * math.log(st.cash) if st.cash > 1 else 0.0
    return score, st.cash


__all__ = ["State", "step_day", "play_from", "play_market", "copy"]

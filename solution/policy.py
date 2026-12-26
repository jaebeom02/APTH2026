"""Decision policy: which contracts to accept, how much to invest, and when to buy reports.

Objective: the score is 1e5 * ln(W), so we maximize expected log wealth.
For a contract with predicted log return R ~ N(mu, var) (after fees), the log-utility
optimal fraction of wealth is f = g / var, where g = 2 ln(0.997) + mu, and the
expected log growth is g^2 / (2 var).

Report value of information (VOI): the expected increase of the best achievable
log growth from observing the report, minus the current best. The report costs
price / nav in log-wealth units, so we buy if VOI > kappa * price / nav.
"""

import math

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from kalman import moments
from portfolio import cov_of, mean_of, prepare, solve, solve_approx

FEE_LOG = 2.0 * math.log(0.997)

# Tuned for the exact joint QP (tune_qp.py, 60 tuning seeds) and confirmed on 60 held-out seeds.
DEFAULTS = dict(
    theta=0.0,     # minimum net expected log return g to accept a contract
    kelly=0.5,     # multiplier on the Kelly fraction g / var
    fcap=1.0,      # cap on the fraction of cash in one contract
    total=1.0,     # cap on the total fraction of cash invested per day (must be <= 1)
    kappa=2.0,     # report purchase hurdle multiplier
    buy=True,      # joint-allocation VOI with kappa=2 was best on tuning and validation seeds
    market_only=False,  # if True and buy=True, only market-factor (target 0) reports may be bought
    sector_only=False,  # if True and buy=True, only sector reports may be bought
    alloc="qp",         # "qp": joint allocation (portfolio.solve); "kelly": per-contract Kelly
    voi_exact=False,    # True: exact QP inside the VOI calc too (slow); False: fast approx there
    orders_exact=True,  # True: exact active-set QP for the actual order sizes
)

_QX, _QW = hermegauss(7)
_QW = _QW / _QW.sum()


def _best_value(m, P, offers):
    """Max over offers of the Kelly log growth max(g, 0)^2 / (2 var) under belief (m, P)."""
    best = 0.0
    for o in offers:
        mu, var = moments(m, P, o["stock"], o["length"])
        g = FEE_LOG + mu
        if g > 0 and var > 0:
            best = max(best, g * g / (2.0 * var))
    return best


def report_voi(filt, offers, target, tau):
    """Expected increase in best Kelly log growth from one report (preposterior)."""
    base = _best_value(filt.m, filt.P, offers)
    if not offers:
        return 0.0
    K, sd, P_post = filt.report_update(target, tau)
    expected = 0.0
    for x, w in zip(_QX, _QW):
        m_new = filt.m + K * (sd * x)
        expected += w * _best_value(m_new, P_post, offers)
    return expected - base


def decide_report(filt, offers, cash, nav, price, target, tau, params=DEFAULTS):
    """True if buying the report now is worth its cost."""
    if not params["buy"] or nav <= 0 or cash < price:
        return False
    if params.get("market_only") and int(target) != 0:
        return False
    if params.get("sector_only") and int(target) == 0:
        return False
    voi = voi_of(filt, offers, target, tau, params)
    return voi > params["kappa"] * price / nav


def voi_of(filt, offers, target, tau, params=DEFAULTS):
    """Dispatch: portfolio-level VOI when alloc='qp', else the per-contract Kelly VOI."""
    if params.get("alloc", "kelly") == "qp":
        return portfolio_voi(filt, offers, target, tau, params)
    return report_voi(filt, offers, target, tau)


def _qp_masked(g, S, params, exact):
    """Optimal joint log growth over candidate contracts (g > theta)."""
    mask = g > params["theta"]
    if not mask.any():
        return np.zeros(0), 0.0
    idx = np.ix_(mask, mask)
    solver = solve if exact else solve_approx
    return solver(g[mask], S[idx], params["fcap"], params["total"])


def portfolio_voi(filt, offers, target, tau, params=DEFAULTS):
    """Preposterior expected increase of the joint-allocation log growth from one report."""
    if not offers:
        return 0.0
    exact = bool(params.get("voi_exact", False))
    pre = prepare(offers)
    base = _qp_masked(mean_of(filt.m, pre), cov_of(filt.P, pre), params, exact)[1]
    K, sd, P_post = filt.report_update(target, tau)
    S_post = cov_of(P_post, pre)              # posterior covariance does not depend on y
    expected = 0.0
    for x, w in zip(_QX, _QW):
        g_new = mean_of(filt.m + K * (sd * x), pre)
        expected += w * _qp_masked(g_new, S_post, params, exact)[1]
    return expected - base


def _qp_orders(filt, offers, cash, params):
    if cash <= 0:                        # fully invested earlier: nothing to place (amounts must be > 0)
        return []
    pre = prepare(offers)
    g_all, S_all = mean_of(filt.m, pre), cov_of(filt.P, pre)
    mask = g_all > params["theta"]
    if not mask.any():
        return []
    idx = np.where(mask)[0]
    solver = solve if params.get("orders_exact", True) else solve_approx
    f, _ = solver(g_all[idx], S_all[np.ix_(idx, idx)], params["fcap"], params["total"])
    if f.sum() > params["total"]:       # guard against rounding above the budget
        f = f * (params["total"] / f.sum())
    orders = [(offers[i]["id"], float(fi) * cash) for i, fi in zip(idx, f) if fi > 0]
    return [(cid, amt) for cid, amt in orders if amt > 0]


def decide_orders(filt, offers, cash, params=DEFAULTS):
    """Return a list of (contract_id, amount) to accept today."""
    if params.get("alloc", "kelly") == "qp":
        return _qp_orders(filt, offers, cash, params)
    cands = []
    for o in offers:
        mu, var = moments(filt.m, filt.P, o["stock"], o["length"])
        g = FEE_LOG + mu
        if g <= params["theta"] or var <= 0:
            continue
        f = min(params["fcap"], params["kelly"] * g / var)
        if f > 0:
            cands.append((o["id"], f))
    total = sum(f for _, f in cands)
    if total > params["total"]:
        scale = params["total"] / total
        cands = [(cid, f * scale) for cid, f in cands]
    return [(cid, f * cash) for cid, f in cands if f * cash > 0]

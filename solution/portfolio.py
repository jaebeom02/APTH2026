"""Joint (portfolio-level) moments of several contracts entered today, and a constrained
log-growth allocation.

For contracts c entered today (time t) with lengths l_c and stocks j_c:
  R_c = sum_{k<l_c} r_{t+k, j_c}           (log price change over the contract)
  mu_c  = l_c*C + s0_c * a_c.m
  Cov   = s0_c s0_d a_c P a_d^T + Q (a_c.a_d) sum_i G_ci G_di     (factor part)
        + min(l_c,l_d) * (0.026^2 + 0.045^2 [same sector] + 0.073^2 [same stock])   (noise)
where s0_c = sum_{k<l_c} rho^k, G_ci = sum_{k=i}^{l_c-1} rho^{k-i}, a_c = H[j_c].

Allocation (Gaussian log-utility approximation):
  maximize  f.g - 1/2 f^T Cov f      s.t. 0 <= f_c <= fcap,  sum f_c <= total
with g_c = 2 ln(0.997) + mu_c.  Solved by projected gradient ascent.
"""

import math

import numpy as np

from kalman import C, H, Q, RHO

FEE_LOG = 2.0 * math.log(0.997)


# Lookup tables for the contract lengths in the problem (2, 3, 5, 8).
_S0 = {l: sum(RHO ** k for k in range(l)) for l in (2, 3, 5, 8)}
_GROW = {}
for _l in (2, 3, 5, 8):
    _row = np.zeros(7)
    for _i in range(1, _l):
        _row[_i - 1] = sum(RHO ** (_k - _i) for _k in range(_i, _l))
    _GROW[_l] = _row


def prepare(offers):
    """Belief-independent pieces for a set of offers (computed once per decision)."""
    stocks = np.array([o["stock"] for o in offers], dtype=int)
    ell = np.array([int(o["length"]) for o in offers], dtype=int)
    n = len(offers)
    A = H[stocks]
    s0 = np.array([_S0[int(l)] for l in ell])
    G = np.array([_GROW[int(l)] for l in ell]).reshape(n, 7)
    sector = stocks // 8
    same_sector = (sector[:, None] == sector[None, :]).astype(float)
    same_stock = (stocks[:, None] == stocks[None, :]).astype(float)
    Sn = np.minimum(ell[:, None], ell[None, :]) * (
        0.026 ** 2 + 0.045 ** 2 * same_sector + 0.073 ** 2 * same_stock)
    return dict(A=A, ell=ell, s0=s0, s0s0=np.outer(s0, s0), AAt=A @ A.T, GGt=G @ G.T, Sn=Sn)


def mean_of(m, pre):
    """Net expected log returns g = FEE_LOG + mu under belief mean m."""
    return FEE_LOG + pre["ell"] * C + pre["s0"] * (pre["A"] @ m)


def cov_of(P, pre):
    """Joint covariance of the offers' log returns under belief covariance P."""
    return pre["s0s0"] * (pre["A"] @ P @ pre["A"].T) + Q * pre["AAt"] * pre["GGt"] + pre["Sn"]


def build(m, P, offers):
    """Return (g, Cov) for the offers under belief (m, P)."""
    pre = prepare(offers)
    return mean_of(m, pre), cov_of(P, pre)


def _project(v, cap, total):
    """Euclidean projection onto {0 <= f <= cap, sum f <= total}."""
    f = np.clip(v, 0.0, cap)
    if f.sum() <= total:
        return f
    lo, hi = 0.0, float(v.max())
    for _ in range(50):
        t = 0.5 * (lo + hi)
        if np.clip(v - t, 0.0, cap).sum() > total:
            lo = t
        else:
            hi = t
    return np.clip(v - hi, 0.0, cap)


def solve(g, S, cap, total):
    """Maximizer of f.g - f.S.f/2 under the box and budget constraints (exact, active set)."""
    from qp_exact import solve_exact
    return solve_exact(g, S, cap, total)


def solve_approx(g, S, cap, total):
    """Old heuristic: unconstrained optimum S^{-1} g, clipped to [0, cap], scaled to `total`."""
    n = len(g)
    if n == 0:
        return np.zeros(0), 0.0
    f = np.linalg.solve(S + 1e-12 * np.eye(n), g)
    f = np.clip(f, 0.0, cap)
    s = f.sum()
    if s > total:
        f = f * (total / s)
    return f, float(f @ g - 0.5 * f @ S @ f)

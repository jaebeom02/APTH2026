"""Check qp_exact.solve_exact against a long projected-gradient reference on random QPs,
and verify KKT conditions directly. Run: python test_qp_exact.py"""

import time

import numpy as np

from qp_exact import solve_exact


def _project_fast(v, cap, total):
    """Exact Euclidean projection onto {0<=f<=cap, sum f<=total} (bisection on the multiplier)."""
    f = np.clip(v, 0.0, cap)
    if f.sum() <= total:
        return f
    lo, hi = 0.0, float(v.max())
    for _ in range(60):
        t = 0.5 * (lo + hi)
        if np.clip(v - t, 0.0, cap).sum() > total:
            lo = t
        else:
            hi = t
    return np.clip(v - hi, 0.0, cap)


def pg_reference(g, S, cap, total, iters=1500):
    n = len(g)
    L = np.linalg.eigvalsh(S).max()
    f = np.zeros(n)
    for _ in range(iters):
        f = _project_fast(f + (g - S @ f) / L, cap, total)
    return float(f @ g - 0.5 * f @ S @ f)


def kkt_residual(f, g, S, cap, total):
    """Max violation of KKT for max f.g - f'Sf/2 (returns a number ~0 at optimum)."""
    grad = g - S @ f                  # gradient of the maximized objective
    tol = 1e-9
    worst = 0.0
    # feasibility
    worst = max(worst, (-f).max(), (f - cap).max(), f.sum() - total)
    lam = max(0.0, 0.0)
    # multiplier for budget: lam_b >= 0 if budget active, with grad_i = lam_b + nu_i
    # nu_i (box) : nu_i>=0 at lower, nu_i<=0 at upper (in grad_i = lam_b + mu_up - mu_low form)
    active_budget = total - f.sum() <= tol
    lam_b = 0.0
    if active_budget:
        free = (f > tol) & (f < cap - tol)
        if free.any():
            lam_b = grad[free].mean()
        else:
            lam_b = max(0.0, grad.max())
        lam_b = max(lam_b, 0.0)
    r = grad - lam_b
    # at lower bound (f=0): need r <= 0 ; at upper (f=cap): need r >= 0 ; free: r ~ 0
    lo = f <= tol
    up = f >= cap - tol
    fr = ~lo & ~up
    worst = max(worst, r[lo].max() if lo.any() else 0.0)
    worst = max(worst, (-r[up]).max() if up.any() else 0.0)
    worst = max(worst, np.abs(r[fr]).max() if fr.any() else 0.0)
    if not active_budget and lam_b != 0:
        worst = max(worst, abs(lam_b))
    return worst


def random_instance(rng, n):
    B = rng.normal(size=(n, n)) * 0.05
    S = B @ B.T + np.diag(rng.uniform(0.001, 0.02, n))
    g = rng.uniform(-0.01, 0.06, n)
    cap = rng.uniform(0.1, 0.6)
    total = rng.uniform(0.3, 1.2)
    return g, S, cap, total


def main():
    rng = np.random.default_rng(0)
    worst_gap, worst_kkt, worst_time = 0.0, 0.0, 0.0
    trials = 120
    for t in range(trials):
        n = int(rng.integers(1, 40))
        g, S, cap, total = random_instance(rng, n)
        t0 = time.perf_counter()
        f, val = solve_exact(g, S, cap, total)
        worst_time = max(worst_time, time.perf_counter() - t0)
        ref = pg_reference(g, S, cap, total, iters=1500)
        gap = ref - val                       # exact should be >= reference (up to PG slack)
        worst_gap = max(worst_gap, gap)
        worst_kkt = max(worst_kkt, kkt_residual(f, g, S, cap, total))
        if gap > 1e-7 or val < ref - 1e-7:
            pass
    print(f"trials={trials}")
    print(f"worst (ref - exact) gap        : {worst_gap:.3e}  (should be <= ~0)")
    print(f"worst KKT residual             : {worst_kkt:.3e}  (should be ~0)")
    print(f"worst solve time (ms)          : {worst_time * 1e3:.2f}")


if __name__ == "__main__":
    main()

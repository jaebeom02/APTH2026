"""Exact solver for   max f.g - 1/2 f^T S f   s.t.  0 <= f_i <= cap,  sum f_i <= total.

Primal active-set method (Nocedal & Wright, Alg. 16.3) for a strictly convex QP with
box constraints plus one budget constraint. Warm-started from the cheap heuristic
(clip S^{-1}g, then scale), which is already feasible.

Constraint index r in [0, 2n] (all written as  a_r . f >= b_r):
  r = i        (i < n):    f_i >= 0             a = +e_i,  b = 0
  r = n + i    (i < n):    f_i <= cap           a = -e_i,  b = -cap
  r = 2n:                  sum f <= total       a = -1,    b = -total
"""

import numpy as np

_EPS = 1e-12


def _rows(W, n):
    """Constraint matrix for the working set W (indices as above)."""
    k = len(W)
    M = np.zeros((k, n))
    for pos, r in enumerate(W):
        if r < n:
            M[pos, r] = 1.0
        elif r < 2 * n:
            M[pos, r - n] = -1.0
        else:
            M[pos, :] = -1.0
    return M


def solve_exact(g, S, cap, total):
    """Return (f, value) with value = f.g - f.S.f/2 at the exact optimum."""
    n = len(g)
    if n == 0:
        return np.zeros(0), 0.0
    max_iter = 10 * n + 50

    # Duplicate contracts (same stock and length) make S exactly singular; the optimal value
    # is still well defined, so a tiny ridge only fixes the linear algebra (relative error ~1e-8).
    S = S + 1e-8 * max(1.0, float(np.abs(np.diag(S)).max())) * np.eye(n)

    # Feasible warm start: unconstrained optimum, clipped, then scaled to the budget.
    f = np.clip(np.linalg.solve(S, g), 0.0, cap)
    s = f.sum()
    if s > total:
        f = f * (total / s)

    # Slacks of all 2n+1 constraints (all >= 0 at a feasible point).
    def slacks(x):
        return np.concatenate((x, cap - x, [total - x.sum()]))

    sl = slacks(f)
    active = sl <= _EPS
    W = [int(r) for r in np.where(active[:2 * n])[0]]
    # Budget row is dependent only if all n variables sit on bounds; then leave it out.
    # The method re-adds it on its own if it becomes binding (it can only block a step
    # while some variable is still free).
    if active[2 * n] and len(W) < n:
        W.append(2 * n)

    for _ in range(max_iter):
        grad = S @ f - g
        k = len(W)
        if k:
            AW = _rows(W, n)
            K = np.zeros((n + k, n + k))
            K[:n, :n] = S
            K[:n, n:] = AW.T
            K[n:, :n] = AW
            rhs = np.zeros(n + k)
            rhs[:n] = -grad
            sol = np.linalg.solve(K, rhs)
            p, mu = sol[:n], sol[n:]
        else:
            p = np.linalg.solve(S, -grad)
            mu = None

        if np.abs(p).max() <= 1e-9 * max(1.0, np.abs(f).max()):
            if k == 0:
                break
            lam = -mu                 # multipliers of  grad = sum lam_r a_r,  lam_r >= 0
            j = int(np.argmin(lam))
            if lam[j] >= -_EPS:
                break
            del W[j]                  # release the constraint with the most negative multiplier
            continue

        # Step direction on every constraint row: a_r . p.
        Ap = np.concatenate((p, -p, [-p.sum()]))
        sl = slacks(f)
        blocking = Ap < -_EPS
        if k:
            blocking[W] = False
        alpha = 1.0
        block = -1
        if blocking.any():
            ratios = np.where(blocking, sl / np.where(blocking, -Ap, 1.0), np.inf)
            i = int(np.argmin(ratios))
            if ratios[i] < 1.0:
                alpha = max(float(ratios[i]), 0.0)
                block = i
        f = f + alpha * p
        if block >= 0:
            W.append(block)

    value = float(f @ g - 0.5 * f @ S @ f)
    return f, value

"""Stock-contract participant program, standard library only (no numpy), single file.

Same policy as solution.py (numpy version), ported so it runs where only the Python
standard library is available:
  * Kalman filter kept in information form (the observation noise is constant, so the
    64-dim update reduces to a 9x9 update with precomputed Hᵀ Σ⁻¹ H and Hᵀ Σ⁻¹).
  * Joint QP allocation: exact active-set solver for the orders, cheap heuristic inside
    the report value-of-information calculation.
  * Time guard: each day gets a cumulative time allowance; behind schedule -> cheap
    allocation and no report purchase (protects the 2 s limit).
Optional parameter: --budget=SECONDS (default 1.6, measured from process start).
"""

import math
import sys
import time

_T0 = time.perf_counter()

# ---------------------------------------------------------------- model constants
RHO = 0.84
Q = 1.0 - RHO * RHO
C = 0.0005
FEE_LOG = 2.0 * math.log(0.997)
NX = 9                      # state: market factor + 8 sector factors
NO = 64                     # stocks
SIG_MKT, SIG_SEC, SIG_STOCK = 0.026, 0.045, 0.073
STOCK_DAY_NOISE = SIG_MKT ** 2 + SIG_SEC ** 2 + SIG_STOCK ** 2

# 3-point Gauss-Hermite (probabilists') nodes and weights (same report value as 7 points).
QX = [-math.sqrt(3.0), 0.0, math.sqrt(3.0)]
QW = [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0]


def _gauss(A, B):
    """Solve A X = B (A: n x n, B: n x k) by Gaussian elimination with partial pivoting."""
    n = len(A)
    k = len(B[0])
    M = [A[i][:] + B[i][:] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if p != c:
            M[c], M[p] = M[p], M[c]
        row = M[c]
        piv = row[c]
        tail = [x / piv for x in row[c:]]
        M[c] = row = row[:c] + tail
        for r in range(n):
            if r != c:
                rr = M[r]
                f = rr[c]
                if f != 0.0:
                    M[r] = rr = rr[:c] + [x - f * y for x, y in zip(rr[c:], tail)]
    return [M[i][n:] for i in range(n)]


from operator import mul as _mul


def _dot(a, b):
    return sum(map(_mul, a, b))


def _identity(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _inverse(A):
    """Inverse of a symmetric positive definite matrix via Cholesky (about 2x fewer operations)."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            v = A[i][j] - _dot(L[i][:j], L[j][:j])
            if i == j:
                L[i][i] = math.sqrt(v)
            else:
                L[i][j] = v / L[j][j]
    # Li = L^{-1} (lower triangular)
    Li = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Li[i][i] = 1.0 / L[i][i]
        for j in range(i):
            Li[i][j] = -sum(L[i][k] * Li[k][j] for k in range(j, i)) / L[i][i]
    # A^{-1} = Li^T Li
    LiT = [list(r) for r in zip(*Li)]
    return [[_dot(LiT[i][max(i, j):], LiT[j][max(i, j):]) for j in range(n)]
            for i in range(n)]


def _matvec(A, x):
    return [_dot(row, x) for row in A]


def _matmul(A, B):
    Bt = list(zip(*B))
    return [[_dot(row, col) for col in Bt] for row in A]


def _transpose(A):
    return [list(r) for r in zip(*A)]


# ---------------------------------------------------------------- observation model
H = [[0.0] * NX for _ in range(NO)]
for _j in range(NO):
    H[_j][0] = 0.009
    H[_j][1 + _j // 8] = 0.018


def _sigma(i, j):
    v = SIG_MKT ** 2
    if i // 8 == j // 8:
        v += SIG_SEC ** 2
    if i == j:
        v += SIG_STOCK ** 2
    return v


_SIG = [[_sigma(i, j) for j in range(NO)] for i in range(NO)]
_SIG_INV_H = _gauss(_SIG, H)                       # Σ⁻¹ H, (64 x 9)
WM = _transpose(_SIG_INV_H)                        # Hᵀ Σ⁻¹, (9 x 64)
IF = _matmul(_transpose(H), _SIG_INV_H)            # Hᵀ Σ⁻¹ H, (9 x 9)

# ---------------------------------------------------------------- filter
S0 = {l: sum(RHO ** k for k in range(l)) for l in (2, 3, 5, 8)}
GROW = {}
for _l in (2, 3, 5, 8):
    _row = [0.0] * 7
    for _i in range(1, _l):
        _row[_i - 1] = sum(RHO ** (_k - _i) for _k in range(_i, _l))
    GROW[_l] = _row


class Filter:
    def __init__(self):
        self.m = [0.0] * NX
        self.P = _identity(NX)

    def step_returns(self, r):
        """r = logP[t+1] - logP[t] (64 values). Update belief of x_t, then predict x_{t+1}."""
        d = [r[i] - C for i in range(NO)]
        b = _matvec(WM, d)
        lam_prior = _inverse(self.P)
        eta = [sum(lam_prior[i][j] * self.m[j] for j in range(NX)) + b[i] for i in range(NX)]
        lam_post = [[lam_prior[i][j] + IF[i][j] for j in range(NX)] for i in range(NX)]
        P_post = _inverse(lam_post)
        self.m = _matvec(P_post, eta)
        self.P = _sym([[P_post[i][j] for j in range(NX)] for i in range(NX)])
        # predict
        self.m = [RHO * v for v in self.m]
        self.P = [[RHO * RHO * self.P[i][j] + (Q if i == j else 0.0) for j in range(NX)]
                  for i in range(NX)]

    def update_report(self, target, tau, value):
        K, _, _ = self.report_update(target, tau)
        idx = int(target)
        innov = value - self.m[idx]
        self.m = [self.m[i] + K[i] * innov for i in range(NX)]
        self.P = _sym([[self.P[i][j] - K[i] * self.P[idx][j] for j in range(NX)]
                       for i in range(NX)])

    def report_update(self, target, tau):
        idx = int(target)
        s = self.P[idx][idx] + tau * tau
        K = [self.P[i][idx] / s for i in range(NX)]
        P_post = _sym([[self.P[i][j] - K[i] * self.P[idx][j] for j in range(NX)]
                       for i in range(NX)])
        return K, math.sqrt(s), P_post


def _sym(M):
    n = len(M)
    return [[0.5 * (M[i][j] + M[j][i]) for j in range(n)] for i in range(n)]


# ---------------------------------------------------------------- contract moments
def _gram(l1, l2):
    return sum(a * b for a, b in zip(GROW[l1], GROW[l2]))


_GG = {(l1, l2): _gram(l1, l2) for l1 in (2, 3, 5, 8) for l2 in (2, 3, 5, 8)}
# Each stock loads (0.009 on market, 0.018 on its sector), so inner products are closed-form.
LM, LS = 0.009, 0.018


def prepare(offers):
    return [dict(stock=o["stock"], ell=int(o["length"]), s0=S0[int(o["length"])],
                 sector=o["stock"] // 8) for o in offers]


def mean_of(m, pre):
    out = []
    for p in pre:
        am = LM * m[0] + LS * m[1 + p["sector"]]
        out.append(FEE_LOG + p["ell"] * C + p["s0"] * am)
    return out


def cov_of(P, pre):
    n = len(pre)
    S = [[0.0] * n for _ in range(n)]
    for i in range(n):
        pi = pre[i]
        si = 1 + pi["sector"]
        for j in range(i, n):
            pj = pre[j]
            sj = 1 + pj["sector"]
            same_sec = pi["sector"] == pj["sector"]
            AA = LM * LM + (LS * LS if same_sec else 0.0)
            APA = (LM * LM * P[0][0] + LM * LS * (P[0][sj] + P[si][0])
                   + LS * LS * P[si][sj])
            noise = 0.026 ** 2 + (0.045 ** 2 if same_sec else 0.0)
            if pi["stock"] == pj["stock"]:
                noise += 0.073 ** 2
            v = (pi["s0"] * pj["s0"] * APA + Q * AA * _GG[(pi["ell"], pj["ell"])]
                 + min(pi["ell"], pj["ell"]) * noise)
            S[i][j] = v
            S[j][i] = v
    return S


# ---------------------------------------------------------------- QP
def _chol_factor(A):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Li, Ai = L[i], A[i]
        for j in range(i + 1):
            Lj = L[j]
            v = Ai[j] - _dot(Li[:j], Lj[:j])
            Li[j] = math.sqrt(v) if i == j else v / Lj[j]
    return L


def _chol_apply(L, b):
    """Solve (L L^T) x = b."""
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - _dot(L[i][:i], y[:i])) / L[i][i]
    LT = [list(r) for r in zip(*L)]     # LT[i][k] = L[k][i]: column access without indexing
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - _dot(LT[i][i + 1:], x[i + 1:])) / L[i][i]
    return x


def _solve_sym(M, b):
    """Solve M x = b for symmetric positive definite M; falls back to Gaussian elimination."""
    try:
        return _chol_apply(_chol_factor(M), b)
    except (ValueError, ZeroDivisionError):
        return [x[0] for x in _gauss(M, [[v] for v in b])]


def _ridged(S):
    n = len(S)
    ridge = 1e-8 * max(1.0, max(abs(S[i][i]) for i in range(n)))
    return [[S[i][j] + (ridge if i == j else 0.0) for j in range(n)] for i in range(n)]


def qp_approx(g, S, cap, total):
    n = len(g)
    f = _chol_apply(_chol_factor(_ridged(S)), g)
    f = [min(max(x, 0.0), cap) for x in f]
    s = sum(f)
    if s > total:
        f = [x * total / s for x in f]
    return f, sum(f[i] * g[i] for i in range(n)) - 0.5 * _quad(f, S)


def _quad(f, S):
    return sum(f[i] * _dot(S[i], f) for i in range(len(f)))


def qp_exact(g, S, cap, total):
    """Exact max f.g - f'Sf/2 s.t. 0<=f<=cap, sum f<=total (primal active set, see qp_exact.py).

    S^{-1} is computed once. Constraints are bounds (+-e_i) or the budget (-1), so
    Sinv*a_c needs no matvec: it is a row of Sinv (bounds) or minus the row sums (budget)."""
    n = len(g)
    if n == 0:
        return [], 0.0
    EPS = 1e-12
    S = _ridged(S)
    L = _chol_factor(S)              # S = L L^T; S^{-1} columns are obtained by solves, no full inverse
    max_iter = 10 * n + 50
    cache = {}

    def sv(v):
        return _chol_apply(L, v)

    def sinv_col(j):                  # S^{-1} e_j, cached
        col = cache.get(j)
        if col is None:
            e = [0.0] * n
            e[j] = 1.0
            col = cache[j] = _chol_apply(L, e)
        return col

    ones_sol = []

    def sum_sinv():                   # S^{-1} 1, computed once when needed
        if not ones_sol:
            ones_sol.append(_chol_apply(L, [1.0] * n))
        return ones_sol[0]

    def a_dot(r, v):          # a_r . v  for constraint r
        if r < n:
            return v[r]
        if r < 2 * n:
            return -v[r - n]
        return -sum(v)

    def sinv_a(r):            # S^{-1} a_r
        if r < n:
            return sinv_col(r)
        if r < 2 * n:
            return [-x for x in sinv_col(r - n)]
        return [-x for x in sum_sinv()]

    f = [min(max(x, 0.0), cap) for x in sv(g)]
    s = sum(f)
    if s > total:
        f = [x * total / s for x in f]

    def slacks(x):
        sl = list(x) + [cap - v for v in x]
        sl.append(total - sum(x))
        return sl

    sl = slacks(f)
    W = [r for r in range(2 * n) if sl[r] <= EPS]
    if sl[2 * n] <= EPS and len(W) < n:
        W.append(2 * n)

    for _ in range(max_iter):
        grad = [_dot(S[i], f) - g[i] for i in range(n)]
        k = len(W)
        if k:
            vecs = [sinv_a(r) for r in W]
            M = [[a_dot(W[c], vecs[d]) for d in range(k)] for c in range(k)]
            Sg = sv(grad)
            rhs = [[-a_dot(W[c], Sg)] for c in range(k)]
            mu = _solve_sym(M, [x[0] for x in rhs])
            full = list(grad)
            for c in range(k):
                r = W[c]
                if r < n:
                    full[r] += mu[c]
                elif r < 2 * n:
                    full[r - n] -= mu[c]
                else:
                    for j in range(n):
                        full[j] -= mu[c]
            p = [-x for x in sv(full)]
        else:
            p = [-x for x in sv(grad)]
            mu = []

        if max(abs(x) for x in p) <= 1e-9 * max(1.0, max(abs(x) for x in f)):
            if k == 0:
                break
            lam = [-x for x in mu]
            j = min(range(k), key=lambda q: lam[q])
            if lam[j] >= -EPS:
                break
            del W[j]
            continue

        Ap = list(p) + [-x for x in p] + [-sum(p)]
        sl = slacks(f)
        Wset = set(W)
        alpha = 1.0
        block = -1
        best = None
        for r in range(2 * n + 1):
            if r in Wset or Ap[r] >= -EPS:
                continue
            ratio = sl[r] / (-Ap[r])
            if best is None or ratio < best:
                best = ratio
                block = r
        if block >= 0 and best < 1.0:
            alpha = max(best, 0.0)
        else:
            block = -1
        f = [f[i] + alpha * p[i] for i in range(n)]
        if block >= 0:
            W.append(block)

    value = sum(f[i] * g[i] for i in range(n)) - 0.5 * _quad(f, S)
    return f, value


# ---------------------------------------------------------------- policy
THETA, FCAP, TOTAL, KAPPA = 0.0, 1.0, 1.0, 2.0


def _masked_value(g, S, solver):
    idx = [i for i in range(len(g)) if g[i] > THETA]
    if not idx:
        return [], 0.0
    gm = [g[i] for i in idx]
    Sm = [[S[i][j] for j in idx] for i in idx]
    return solver(gm, Sm, FCAP, TOTAL)


def portfolio_voi(filt, offers, target, tau):
    pre = prepare(offers)
    K, sd, P_post = filt.report_update(target, tau)
    gs = [mean_of(filt.m, pre)]
    for x in QX:
        gs.append(mean_of([filt.m[i] + K[i] * sd * x for i in range(NX)], pre))
    # Only contracts with positive mean in some scenario can matter; build covariances on those.
    U = [i for i in range(len(pre)) if any(g[i] > THETA for g in gs)]
    if not U:
        return 0.0
    preU = [pre[i] for i in U]
    S_base = cov_of(filt.P, preU)
    S_post = cov_of(P_post, preU)

    def value(g, S):
        loc = [a for a, i in enumerate(U) if g[i] > THETA]
        if not loc:
            return 0.0
        gm = [g[U[a]] for a in loc]
        Sm = [[S[a][b] for b in loc] for a in loc]
        return qp_approx(gm, Sm, FCAP, TOTAL)[1]

    base = value(gs[0], S_base)
    expected = 0.0
    for w, g in zip(QW, gs[1:]):
        expected += w * value(g, S_post)
    return expected - base


def decide_report(filt, offers, cash, nav, price, target, tau):
    if nav <= 0 or cash < price or not offers:
        return False
    return portfolio_voi(filt, offers, target, tau) > KAPPA * price / nav


def decide_orders(filt, offers, cash, exact=True):
    if cash <= 0 or not offers:
        return []
    pre = prepare(offers)
    g = mean_of(filt.m, pre)
    idx = [i for i in range(len(offers)) if g[i] > THETA]
    if not idx:
        return []
    gm = [g[i] for i in idx]
    Sm = cov_of(filt.P, [pre[i] for i in idx])
    f, _ = (qp_exact if exact else qp_approx)(gm, Sm, FCAP, TOTAL)
    f = [x if x > 0.0 else 0.0 for x in f]      # rounding can leave tiny negatives; drop them
    # Final check on the exact numbers that will be printed: the tester rejects a line whose
    # total exceeds the cash, so keep the parsed total at most cash * (1 - 1e-7).
    cap_total = cash * (1.0 - 1e-7)
    amts = [f[pos] * cash for pos in range(len(idx))]
    for _ in range(2):
        parsed = [float(f"{a:.17g}") for a in amts]
        tot = sum(parsed)
        if tot <= cap_total:
            break
        amts = [a * cap_total / tot for a in amts]
    orders = []
    for pos, i in enumerate(idx):
        amt = amts[pos]
        if f[pos] > 0 and amt > 0:
            orders.append((offers[i]["id"], amt))
    return orders


# ---------------------------------------------------------------- protocol
def out(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


TIME_BUDGET = 1.3


def main():
    budget = TIME_BUDGET
    buy_reports = True
    for arg in sys.argv[1:]:
        if arg.startswith("--budget="):
            budget = float(arg.split("=", 1)[1])
        elif arg == "--no-reports":
            buy_reports = False
    inp = sys.stdin
    n = int(inp.readline().split()[0])
    filt = Filter()
    prev = None

    for day_index in range(n):
        d, cash, nav, a, h, b = inp.readline().split()
        d, a, h, b = int(d), int(a), int(h), int(b)
        cash, nav = float(cash), float(nav)
        logs = [float(x) for x in inp.readline().split()]
        if d >= 1:
            filt.step_returns([logs[i] - prev[i] for i in range(NO)])
        prev = logs

        offers = []
        for _ in range(a):
            cid, j, i, D, length = inp.readline().split()
            offers.append(dict(id=int(cid), stock=int(j), start=int(i),
                               deadline=int(D), length=int(length)))
        for _ in range(h):
            inp.readline()
        report = None
        if b:
            tgt, tau, price = inp.readline().split()
            report = (int(tgt), float(tau), float(price))

        behind = time.perf_counter() - _T0 > budget * (day_index + 1) / n
        if report is not None and not behind and buy_reports:
            tgt, tau, price = report
            if decide_report(filt, offers, cash, nav, price, tgt, tau):
                out("-1")
                value, cash, nav = inp.readline().split()
                cash = float(cash)
                filt.update_report(tgt, tau, float(value))

        orders = decide_orders(filt, offers, cash, exact=not behind)
        if not orders:
            out("0")
        else:
            out(str(len(orders)) + " " + " ".join(f"{cid} {amt:.17g}" for cid, amt in orders))


if __name__ == "__main__":
    main()

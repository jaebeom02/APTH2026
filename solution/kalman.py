"""Exact Bayesian filter for the hidden factors of the stock-contract market.

State x_t = [F_t, S_{0,t}, ..., S_{7,t}]  (9 dims; F = market, S_g = sector g).

Model (from statement.md, "입력 생성"):
  x_{t+1} = RHO * x_t + sqrt(1 - RHO^2) * w,           w ~ N(0, I)
  r_t     = C + H x_t + nu_t                            (r_t = logP_{t+1} - logP_t, 64 dims)
  nu_t    ~ N(0, SIG), SIG = 0.026^2 * 11^T + 0.045^2 * blockdiag(11^T) + 0.073^2 * I
  report at day t: y = x_t[target] + tau * eta,  eta ~ N(0, 1)

The state is linear-Gaussian, so the Kalman filter is the exact posterior.
Usage per day d (d >= 1): step_returns(logP[d] - logP[d-1]) then maybe update_report.
"""

import numpy as np

RHO = 0.84
Q = 1.0 - RHO * RHO
C = 0.0005
N_STOCK = 64
N_SECTOR = 8
N_STATE = 1 + N_SECTOR

SIG_MKT, SIG_SEC, SIG_STOCK = 0.026, 0.045, 0.073

# Loading matrix: stock j loads 0.009 on market and 0.018 on its sector.
H = np.zeros((N_STOCK, N_STATE))
H[:, 0] = 0.009
for j in range(N_STOCK):
    H[j, 1 + j // 8] = 0.018

# Shock covariance of the 64 daily return residuals.
_block = np.kron(np.eye(N_SECTOR), np.ones((8, 8)))
SIG = (SIG_MKT ** 2) * np.ones((N_STOCK, N_STOCK)) \
    + (SIG_SEC ** 2) * _block \
    + (SIG_STOCK ** 2) * np.eye(N_STOCK)

# Per-stock, per-day residual variance (used for single-contract moments).
STOCK_DAY_NOISE_VAR = SIG_MKT ** 2 + SIG_SEC ** 2 + SIG_STOCK ** 2


class FactorFilter:
    """Gaussian belief over x_t. Call step_returns once per day, then reports."""

    def __init__(self):
        # Day 0: x_0 ~ N(0, I) (all factors drawn independently from N(0,1)).
        self.m = np.zeros(N_STATE)
        self.P = np.eye(N_STATE)
        self.t = 0

    def step_returns(self, r):
        """Observe r = logP_{t+1} - logP_t (64 values), which depends on x_t.

        Updates belief of x_t with the return, then predicts x_{t+1}. Advances t.
        """
        r = np.asarray(r, dtype=float)
        HP = H @ self.P
        S = HP @ H.T + SIG
        K = np.linalg.solve(S, HP).T          # P H^T S^{-1}, shape (9, 64)
        innov = r - C - H @ self.m
        self.m = self.m + K @ innov
        IKH = np.eye(N_STATE) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ SIG @ K.T   # Joseph form, numerically stable

        # Predict x_{t+1}.
        self.m = RHO * self.m
        self.P = RHO * RHO * self.P + Q * np.eye(N_STATE)
        self.P = 0.5 * (self.P + self.P.T)
        self.t += 1

    def update_report(self, target, tau, value):
        """Observe value = x_t[target] + tau * eta for the current day t.

        target 0 = market factor; target k (1..8) = sector k-1 factor (state index k).
        """
        idx = int(target)
        s = self.P[idx, idx] + tau * tau
        K = self.P[:, idx] / s
        self.m = self.m + K * (value - self.m[idx])
        self.P = self.P - np.outer(K, self.P[idx, :])
        self.P = 0.5 * (self.P + self.P.T)

    def contract_moments(self, stock, length, m=None, P=None):
        """Predictive mean and variance of R = logP_{t+length} - logP_t.

        Uses the belief at the current day t (or the given m, P). R is the sum of
        returns r_t..r_{t+length-1}. Fees are not included.
        """
        return moments(self.m if m is None else m, self.P if P is None else P, stock, length)

    def report_update(self, target, tau):
        """Gain K and innovation sd for a report on `target`, plus the posterior covariance."""
        idx = int(target)
        s = self.P[idx, idx] + tau * tau
        K = self.P[:, idx] / s
        P_post = self.P - np.outer(K, self.P[idx, :])
        P_post = 0.5 * (P_post + P_post.T)
        return K, np.sqrt(s), P_post


def moments(m, P, stock, length):
    """Predictive (mu, var) of a single-stock contract's log return under belief (m, P)."""
    a = H[stock]
    ell = int(length)
    s0 = sum(RHO ** k for k in range(ell))
    # G_i = coefficient of w_{t+i} in sum_{k=0}^{ell-1} x_{t+k}.
    G = np.array([sum(RHO ** (k - i) for k in range(i, ell)) for i in range(1, ell)])
    mu = ell * C + s0 * (a @ m)
    var = (s0 * s0) * (a @ P @ a) + Q * (a @ a) * np.sum(G * G) + ell * STOCK_DAY_NOISE_VAR
    return mu, var


def s0_of(length):
    return sum(RHO ** k for k in range(int(length)))

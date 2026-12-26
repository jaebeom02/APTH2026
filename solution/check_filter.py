"""Validate the Kalman filter and contract moments against the official generator.

Checks:
  1. Factor tracking: posterior mean vs hidden z_t (RMSE), and calibration:
     standardized error (m - z)/sd should have mean ~0 and std ~1.
  2. Contract moments: standardized realized log return
     (R - mu)/sd over random (day, stock, length) should have mean ~0 and std ~1.
Run with: python check_filter.py [num_markets] [days]
"""

import sys
import time

import numpy as np

from kalman import FactorFilter, N_STATE
from sim import simulate, oracle_score

LENGTHS = (2, 3, 5, 8)


def run_market(sim, use_reports, rng, contracts_per_day=3):
    logP, z, reports = sim["logP"], sim["z"], sim["reports"]
    days = sim["days"]
    f = FactorFilter()
    fac_err, fac_std, prior_err = [], [], []
    c_z = []
    for d in range(days):
        if d >= 1:
            f.step_returns(logP[d] - logP[d - 1])
        if use_reports and d in reports:
            target, tau, value, _ = reports[d]
            f.update_report(target, tau, value)
        sd = np.sqrt(np.diag(f.P))
        fac_err.append(f.m - z[d])
        fac_std.append((f.m - z[d]) / sd)
        prior_err.append(z[d])
        for _ in range(contracts_per_day):
            stock = int(rng.integers(64))
            length = int(rng.choice(LENGTHS))
            mu, var = f.contract_moments(stock, length)
            realized = logP[d + length, stock] - logP[d, stock]
            c_z.append((realized - mu) / np.sqrt(var))
    return (np.array(fac_err), np.array(fac_std), np.array(prior_err), np.array(c_z))


def main():
    n_markets = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    rng = np.random.default_rng(12345)
    t0 = time.time()
    for use_reports in (False, True):
        errs, stds, priors, cz = [], [], [], []
        for k in range(n_markets):
            sim = simulate(8572001 + 7283 * k, days)
            e, s, p, c = run_market(sim, use_reports, rng)
            errs.append(e); stds.append(s); priors.append(p); cz.append(c)
        errs = np.vstack(errs); stds = np.vstack(stds); priors = np.vstack(priors)
        cz = np.concatenate(cz)
        label = "with reports" if use_reports else "no reports  "
        print(f"[{label}] factor RMSE  market={np.sqrt(np.mean(errs[:,0]**2)):.3f} "
              f"sector_avg={np.sqrt(np.mean(errs[:,1:]**2)):.3f} "
              f"(prior RMSE ~ {np.sqrt(np.mean(priors**2)):.3f})")
        print(f"[{label}] calibration of factor error: mean={stds.mean():+.3f} std={stds.std():.3f} (ideal 0, 1)")
        print(f"[{label}] contract z-score:           mean={cz.mean():+.3f} std={cz.std():.3f} "
              f"n={cz.size} (ideal 0, 1)")
    print(f"elapsed {time.time() - t0:.1f}s")

    # Step 1 harness check: official perfect-information oracle on one market.
    sim = simulate(8572001, days)
    print(f"oracle (perfect info) score, seed 8572001, {days} days: {oracle_score(sim):.3f}")


if __name__ == "__main__":
    main()

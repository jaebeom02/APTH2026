"""Which reports are worth buying? Fit on tuning records, check on fresh records."""
import json
import numpy as np

def load(split):
    return json.load(open(f"report_records_{split}.json"))

def feats(recs):
    cols = []
    for r in recs:
        sd = r["sd_before"]; tau = r["tau"]; c = r["cost_frac"]
        mi = 0.5 * np.log(1 + sd * sd / (tau * tau))
        cols.append([1.0, sd * sd, mi, tau, c * 1e3, float(r["target"] == 0),
                     r["cash_over_nav"], r["days_left"] / 1000, r["n_offers"] / 80,
                     r["voi"] * 1e5 / 1000])
    return np.array(cols)

def report(name, recs, mask):
    g = np.array([r["gain"] for r in recs])
    n = int(mask.sum())
    if n == 0:
        print(f"  {name:34s}: no buys"); return
    m = g[mask].mean(); se = g[mask].std(ddof=1) / np.sqrt(n) if n > 1 else 0
    print(f"  {name:34s}: buys {n:4d}  mean gain {m:+8.1f} +- {se:6.1f}  share>0 {np.mean(g[mask] > 0):.2f}")

tune, fresh = load("tune"), load("fresh")
for split, recs in (("tune", tune), ("fresh", fresh)):
    g = np.array([r["gain"] for r in recs])
    voi = np.array([r["voi"] for r in recs]) * 1e5
    cost = np.array([r["cost_frac"] for r in recs]) * 1e5
    print(f"[{split}] all reports: mean gain {g.mean():+.1f}")
    report("buy all", recs, np.ones(len(recs), bool))
    report("oracle (gain>0)", recs, g > 0)
    for kappa in (1.0, 2.0):
        report(f"current VOI rule kappa={kappa}", recs, voi > kappa * cost)

# learned linear rule: fit on tune, buy if predicted gain > 0 (ridge)
Xt, Xf = feats(tune), feats(fresh)
gt = np.array([r["gain"] for r in tune]); gf = np.array([r["gain"] for r in fresh])
lam = 1.0
w = np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ gt)
print("\nlinear model weights:", np.round(w, 2))
pred_f = Xf @ w
for thr in (0.0, 100.0, 300.0):
    report(f"learned (fresh) thr={thr:.0f}", fresh, pred_f > thr)
# fit-set check of the same rule
pred_t = Xt @ w
for thr in (0.0, 100.0):
    report(f"learned (tune)  thr={thr:.0f}", tune, pred_t > thr)

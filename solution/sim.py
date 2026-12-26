"""Local simulator wrapper around the official generator in stock-contract/testing_tool.py.

market(seed, days) reproduces the hidden generator exactly, so we can read the
hidden factors (z) to measure how well our filter tracks them.
"""

import sys
from pathlib import Path

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent.parent / "stock-contract"
sys.path.insert(0, str(TOOL_DIR))

import testing_tool as tt  # noqa: E402


def simulate(seed, days):
    """Return a dict of numpy arrays describing one market.

    logP:    (end+1, 64)  log prices for every day, including settlement tail
    z:       (end+1, 9)   hidden factors; index 0 = market, 1..8 = sectors 0..7
    reports: {day: (target, tau, value, price_ratio)} for days < days
             (value is the hidden report; cost = price_ratio * nav)
    m:       raw tt.market dict (kept for tt.offline)
    """
    m = tt.market(seed, days)
    logP = np.array([row["logP"] for row in m["days"]], dtype=float)
    z = np.array([row["z"] for row in m["days"]], dtype=float)
    reports = {}
    for day, row in enumerate(m["days"]):
        rep = row["report"]
        if rep is not None:
            reports[day] = (rep["target"], rep["tau"], rep["value"], rep["price"])
    return dict(logP=logP, z=z, reports=reports, m=m, days=days, end=m["end"])


def oracle_score(sim):
    """Perfect-information score from the official offline DP (upper bound)."""
    return tt.offline(sim["m"])["score"]

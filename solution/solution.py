"""Stock-contract participant program (speaks the official line protocol on stdin/stdout).

Run through the official tester, e.g.:
  python ../stock-contract/testing_tool.py --seed 1000 --cases 1 --days 1000 -- python solution.py
Optional parameters: --theta=.. --kelly=.. --fcap=.. --total=.. --kappa=.. --no-reports
Time guard: the market limit is 2 s. Each day gets a cumulative time allowance of
TIME_BUDGET * (day+1)/n; once behind schedule the day uses the cheap approximate allocation
and skips report purchases. Normal runs stay exact; this only protects the time limit.
"""

import sys
import time

_T0 = time.perf_counter()   # process start (before numpy import), for the time guard

import numpy as np

from kalman import FactorFilter
from policy import DEFAULTS, decide_orders, decide_report


def parse_params(argv):
    params = dict(DEFAULTS)
    for arg in argv:
        if arg == "--no-reports":
            params["buy"] = False
        elif arg.startswith("--") and "=" in arg:
            key, value = arg[2:].split("=", 1)
            params[key] = float(value)
    return params


def out(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


TIME_BUDGET = 1.6                    # seconds since process start, for one market (limit is 2 s)


def main():
    t0 = _T0
    params = parse_params(sys.argv[1:])
    budget = params.pop("budget", TIME_BUDGET)
    inp = sys.stdin
    header = inp.readline().split()
    n = int(header[0])               # order days; g and s are not needed
    filt = FactorFilter()
    prev_logs = None

    for day_index in range(n):
        behind = time.perf_counter() - t0 > budget * (day_index + 1) / n
        day_params = dict(params, buy=False, orders_exact=False) if behind else params
        d, cash, nav, a, h, b = inp.readline().split()
        d, a, h, b = int(d), int(a), int(h), int(b)
        cash, nav = float(cash), float(nav)
        logs = np.array(inp.readline().split(), dtype=float)

        if d >= 1:
            filt.step_returns(logs - prev_logs)
        prev_logs = logs

        offers = []
        for _ in range(a):
            cid, j, i, D, length = inp.readline().split()
            offers.append(dict(id=int(cid), stock=int(j), start=int(i),
                               deadline=int(D), length=int(length)))
        for _ in range(h):
            inp.readline()           # holdings: no decision depends on them directly
        report = None
        if b:
            tgt, tau, price = inp.readline().split()
            report = (int(tgt), float(tau), float(price))

        if report is not None:
            target, tau, price = report
            if decide_report(filt, offers, cash, nav, price, target, tau, day_params):
                out("-1")
                value, cash, nav = inp.readline().split()
                cash = float(cash)
                filt.update_report(target, float(tau), float(value))

        orders = decide_orders(filt, offers, cash, day_params)
        if not orders:
            out("0")
        else:
            out(str(len(orders)) + " " + " ".join(f"{cid} {amt:.17g}" for cid, amt in orders))


if __name__ == "__main__":
    main()

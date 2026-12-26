# -*- coding: utf-8 -*-
"""Robustness check: is the higher-order optimum real, or selection bias?

The grid in bbbc_cutoff.py picked (0.07 Hz, order 8) with sel=+0.247 out of 119
cells. Taking the maximum over 119 cells inflates the estimate, so the ranking
must be re-tested on independent injection draws.

Procedure: build the injection set with three different seeds (independent
template choices and jitter positions), evaluate a fixed candidate list on each,
and check whether the ranking is stable.

Usage (run from code/s2_denoise):
    python bbbc_validate.py
"""

import os
import numpy as np

from bbbc_cutoff import build_injections, evaluate, pole_radius, KS, K_MAIN

HERE = os.path.dirname(os.path.abspath(__file__))

# (cutoff, order) candidates: baseline, grid best, its neighbours, low order
CANDIDATES = [
    (0.08, 4),   # published optimum
    (0.07, 8),   # grid best
    (0.07, 7),
    (0.07, 6),
    (0.08, 8),
    (0.08, 6),
    (0.06, 4),
]
SEEDS = [0, 1, 2]


def main():
    out = {}
    for sd in SEEDS:
        inj = build_injections(n_quiet=120, seed=sd)
        row = {}
        for c, o in CANDIDATES:
            pr = pole_radius(c, o)
            if pr >= 1.0 - 1e-9:
                row[(c, o)] = None
                continue
            res = evaluate(inj, c, o)
            row[(c, o)] = (res[K_MAIN][2], res[1.0][2])
        out[sd] = row
        print("seed %d done (%d injections)" % (sd, len(inj)), flush=True)

    print()
    print("%-12s %-6s %-24s %-24s" % ("cutoff", "order", "sel K=0.6 (3 seeds)", "sel K=1.0 (3 seeds)"))
    print("-" * 70)
    summary = {}
    for c, o in CANDIDATES:
        v6 = [out[sd][(c, o)][0] for sd in SEEDS if out[sd][(c, o)]]
        v10 = [out[sd][(c, o)][1] for sd in SEEDS if out[sd][(c, o)]]
        if not v6:
            print("%-12.2f %-6d %-24s %-24s" % (c, o, "REJECTED (unstable)", ""))
            continue
        a6 = np.array(v6)
        a10 = np.array(v10)
        summary[(c, o)] = (a6.mean(), a6.std(), a10.mean(), a10.std())
        print("%-12.2f %-6d mean=%+.4f sd=%.4f (n=%d)  mean=%+.4f sd=%.4f"
              % (c, o, a6.mean(), a6.std(), len(a6), a10.mean(), a10.std()))

    print()
    base, best = (0.08, 4), (0.07, 8)
    if base in summary and best in summary:
        wins = 0
        for sd in SEEDS:
            a = out[sd].get(base)
            b = out[sd].get(best)
            if a and b and b[0] > a[0]:
                wins += 1
        print("VERDICT:")
        print("  (0.08,4) K=0.6 mean = %+.4f" % summary[base][0])
        print("  (0.07,8) K=0.6 mean = %+.4f" % summary[best][0])
        print("  gain = %+.4f" % (summary[best][0] - summary[base][0]))
        print("  (0.07,8) beat (0.08,4) in %d of %d seeds" % (wins, len(SEEDS)))
        if wins == len(SEEDS):
            print("  -> ranking is stable across injection draws")
        else:
            print("  -> ranking is NOT stable; treat the gain as seed-dependent")

    p = os.path.join(HERE, "..", "..", "paper", "data_bbbc_validate.csv")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write("cutoff_hz,order,seed,sel_k06,sel_k10\n")
        for c, o in CANDIDATES:
            for sd in SEEDS:
                v = out[sd].get((c, o))
                if v:
                    f.write("%.2f,%d,%d,%.4f,%.4f\n" % (c, o, sd, v[0], v[1]))
    print()
    print("saved", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

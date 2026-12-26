# -*- coding: utf-8 -*-
"""BB-BC (Big Bang - Big Crunch) applied to the high-pass filter design.

Question: is the reported optimum (0.08 Hz, 4th order) actually optimal when the
filter ORDER is also free? The published sweep only varied the cutoff at order 4.

Landscape:  f(cutoff, order) = sel (K=0.6)   -> maximize
  cutoff in [0.04, 0.20] Hz (continuous)
  order  in [2, 8]        (integer)

Design (all three arms share ONE fixed injection set):
  1. Reference  : evaluate (0.08, 4) - must reproduce the published +0.186
  2. Grid       : 17 cutoffs x 7 orders = 119 evals -> the true optimum
  3. BB-BC      : 40 evals x 5 seeds
  4. Random     : 40 evals x 5 seeds   (equal-budget baseline)

If BB-BC cannot beat equal-budget random search, it adds nothing here.

Usage (run from code/s2_denoise):
    python bbbc_cutoff.py
"""

import os
import csv
import time
import numpy as np
import torch
from scipy.signal import butter, filtfilt, sosfiltfilt, sosfiltfilt

from dataset import InSightMultiModal, _day_index
from preprocess import load_arrivals, load_event_types, read_seis, FS, WIN

PRE_S, POST_S = 2.0, 8.0
TPL = int((PRE_S + POST_S) * FS)
KS = (0.6, 1.0)
K_MAIN = 0.6

LO, HI = 0.04, 0.20
ORD_MIN, ORD_MAX = 2, 8

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "paper")
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    p = os.path.join(HERE, "bbbc.log")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def pole_radius(fc, order):
    """Largest pole modulus of the transfer-function form.

    butter() + filtfilt() silently blows up when this reaches 1.0, which happens
    for order >= 6 at cutoff <= 0.06 Hz (normalised frequency 0.004). Such
    designs are rejected rather than scored: an unstable filter produced a fake
    sel of +41.75 in the first run of this script.
    """
    b, a = butter(int(order), fc / (FS / 2.0), btype="high")
    return float(np.abs(np.roots(a)).max())


def f_hp(x, fc, order):
    sos = butter(int(order), fc / (FS / 2.0), btype="high", output="sos")
    return sosfiltfilt(sos, x - x.mean())


def joint_coef(resid, tpl, bg):
    vals = []
    for i in range(resid.shape[0]):
        A = np.vstack([tpl[i], bg[i]]).T
        c, *_ = np.linalg.lstsq(A, resid[i], rcond=None)
        vals.append(c)
    c = np.mean(vals, axis=0)
    return float(c[0]), float(c[1])


def build_injections(n_quiet=120, seed=0):
    """Build ONE fixed injection set. Every candidate filter sees identical data."""
    rng = np.random.default_rng(seed)
    days = _day_index()
    arr = load_arrivals()
    typ = load_event_types()
    ds = InSightMultiModal(days, arr, typ, mode="val", n_per_day=2)

    from obspy import UTCDateTime
    t0c = {}

    def t0_of(d):
        if d not in t0c:
            _, t = read_seis(d)
            t0c[d] = t
        return t0c[d]

    evs = []
    for i, it in enumerate(ds.items):
        if it[2] != 1:
            continue
        day, start, _, eid = it
        if eid not in arr or "Pg" not in arr[eid]:
            continue
        pg = float(UTCDateTime(arr[eid]["Pg"]) - t0_of(day)) * FS - start
        lo, hi = int(pg - PRE_S * FS), int(pg + POST_S * FS)
        x = ds[i]["x_low"].numpy()
        if lo < 0 or hi > x.shape[-1]:
            continue
        seg = x[:, lo:hi]
        k2 = int(2 * FS)
        r = float((seg[:, k2:2 * k2] ** 2).mean()) / \
            (float((seg[:, :k2] ** 2).mean()) + 1e-30)
        evs.append(dict(tpl=seg.copy(), rise=r, eid=eid))

    chosen = sorted(evs, key=lambda d: abs(d["rise"] - 1.0))[:3]
    log("templates: %s" % [(e["eid"][:12], round(e["rise"], 3)) for e in chosen])

    quiet = [i for i, it in enumerate(ds.items) if it[2] == 0]
    qidx = rng.choice(quiet, size=min(n_quiet, len(quiet)), replace=False)
    log("quiet windows: %d" % len(qidx))

    # Draw the injection parameters ONCE, then reuse for every filter.
    inj = []
    for qi in qidx:
        b = ds[qi]
        x = b["x_low"].clone()
        rms_q = float(torch.sqrt((x ** 2).mean())) + 1e-12
        e = chosen[int(rng.integers(0, len(chosen)))]
        tpl0 = torch.from_numpy(e["tpl"]).float()
        rms_t = float(torch.sqrt((tpl0 ** 2).mean())) + 1e-12
        c = WIN // 2 + int(rng.integers(-200, 200))
        s = c - int(PRE_S * FS)
        if s < 0 or s + TPL > WIN:
            continue
        for K in KS:
            tpl = tpl0 * (K * rms_q / rms_t)
            xi = x.clone()
            xi[:, s:s + TPL] += tpl
            inj.append(dict(K=K, xi=xi.numpy(), tpl=tpl.numpy(),
                            bg=x.numpy()[:, s:s + TPL], s=s))
    log("injections: %d (K=0.6 and 1.0 mixed)" % len(inj))
    return inj


def evaluate(inj, cutoff, order):
    """Return sel for each K. Higher is better. sel = amp_ret - bg_ret."""
    order = int(round(order))
    order = max(ORD_MIN, min(ORD_MAX, order))
    out = {K: dict(amp=[], bg=[]) for K in KS}
    for it in inj:
        r = np.vstack([f_hp(it["xi"][i], cutoff, order) for i in range(3)])
        seg = r[:, it["s"]:it["s"] + TPL]
        ca, cb = joint_coef(seg, it["tpl"], it["bg"])
        out[it["K"]]["amp"].append(ca)
        out[it["K"]]["bg"].append(cb)
    res = {}
    for K in KS:
        am = float(np.mean(out[K]["amp"]))
        bg = float(np.mean(out[K]["bg"]))
        res[K] = (am, bg, am - bg)
    return res


class Objective(object):
    """Caches evaluations so grid / BB-BC / random share work."""

    def __init__(self, inj):
        self.inj = inj
        self.cache = {}
        self.n_eval = 0

    def __call__(self, cutoff, order):
        cut = round(float(cutoff), 4)
        od = int(round(order))
        od = max(ORD_MIN, min(ORD_MAX, od))
        key = (cut, od)
        if key in self.cache:
            return self.cache[key]
        pole = pole_radius(cut, od)
        res = evaluate(self.inj, cut, od)
        res["pole"] = pole
        res["valid"] = bool(pole < 1.0 - 1e-9)
        self.cache[key] = res
        self.n_eval += 1
        return res


def sel_of(res, K=K_MAIN):
    """Score a candidate. Unstable filter designs are rejected, not ranked."""
    if not res.get("valid", True):
        return -9e9
    return res[K][2]


def run_grid(obj):
    """Exhaustive grid. Returns (best, rows, n_rejected)."""
    best = (-9e9, None)
    rows = []
    n_rej = 0
    for c in np.round(np.arange(LO, HI + 1e-9, 0.01), 4):
        for o in range(ORD_MIN, ORD_MAX + 1):
            res = obj(c, o)
            ok = bool(res.get("valid", True))
            if not ok:
                n_rej += 1
            s = sel_of(res)
            am, bg = res[K_MAIN][0], res[K_MAIN][1]
            rows.append((s, float(c), o, am, bg, res.get("pole", 0.0), ok))
            if s > best[0]:
                best = (s, (float(c), o))
    return best, rows, n_rej


def run_bbbc(obj, budget, seed, npop=10):
    """Big Bang - Big Crunch. Returns (best_sel, best_params, evals_used)."""
    rng = np.random.default_rng(seed)
    n_iter = max(1, budget // npop)
    pts = np.column_stack([
        rng.uniform(LO, HI, npop),
        rng.uniform(ORD_MIN, ORD_MAX, npop),
    ])
    best = (-9e9, None)
    span = np.array([HI - LO, float(ORD_MAX - ORD_MIN)])
    used = 0
    for k in range(n_iter):
        fits = np.empty(npop)
        for j, p in enumerate(pts):
            s = sel_of(obj(p[0], p[1]))
            fits[j] = s
            used += 1
            if s > best[0]:
                best = (s, (float(p[0]), int(round(p[1]))))
        # Big Crunch: fitness-weighted centre of mass
        w = fits - fits.min() + 1e-9
        w = w / w.sum()
        com = (pts * w[:, None]).sum(axis=0)
        # Big Bang: scatter around the centre of mass, shrinking each generation
        sigma = 0.5 / (k + 1.0)
        new = com + rng.normal(0.0, 1.0, (npop, 2)) * sigma * span
        new[:, 0] = np.clip(new[:, 0], LO, HI)
        new[:, 1] = np.clip(new[:, 1], ORD_MIN, ORD_MAX)
        new[0] = np.array(best[1], dtype=float)      # elitism
        pts = new
    return best[0], best[1], used


def run_random(obj, budget, seed):
    rng = np.random.default_rng(seed)
    best = (-9e9, None)
    used = 0
    for _ in range(budget):
        c = rng.uniform(LO, HI)
        o = rng.uniform(ORD_MIN, ORD_MAX)
        s = sel_of(obj(c, o))
        used += 1
        if s > best[0]:
            best = (s, (float(c), int(round(o))))
    return best[0], best[1], used


def main():
    t_start = time.time()
    inj = build_injections(n_quiet=120, seed=0)
    obj = Objective(inj)

    # --- 1. Reference point: must reproduce the published +0.186 ---
    ref = obj(0.08, 4)
    log("")
    log("REFERENCE (0.08 Hz, order 4):")
    for K in KS:
        am, bg, s = ref[K]
        log("  K=%.1f  amp_ret=%.3f  bg_ret=%.3f  sel=%+.3f" % (K, am, bg, s))
    log("  published value: sel=+0.186 (K=0.6) / +0.170 (K=1.0)")

    # --- 2. Grid: the true optimum on this landscape ---
    gbest, grows, n_rej = run_grid(obj)
    log("")
    log("GRID (%d cells):" % len(grows))
    log("  rejected as numerically unstable (max|pole| >= 1): %d" % n_rej)
    log("  best sel=%+.3f at cutoff=%.2f Hz, order=%d" % (gbest[0], gbest[1][0], gbest[1][1]))
    g = obj(gbest[1][0], gbest[1][1])
    for K in KS:
        am, bg, s = g[K]
        log("  K=%.1f  amp_ret=%.3f  bg_ret=%.3f  sel=%+.3f" % (K, am, bg, s))
    log("  top-5 valid designs:")
    log("    %-8s %-6s %-9s %-9s %-9s %-9s" %
        ("cutoff", "order", "amp_ret", "bg_ret", "sel", "max|pole|"))
    for s, c, o, am, bg, pr, ok in sorted([r for r in grows if r[6]],
                                          key=lambda t: -t[0])[:5]:
        log("    %-8.2f %-6d %-9.3f %-9.3f %-+9.3f %-9.6f" % (c, o, am, bg, s, pr))

    # --- 3. BB-BC vs random, equal budget, 5 seeds ---
    BUDGET, SEEDS = 40, 5
    bbbc_res, rand_res = [], []
    for sd in range(SEEDS):
        b = run_bbbc(obj, BUDGET, seed=100 + sd)
        r = run_random(obj, BUDGET, seed=200 + sd)
        bbbc_res.append(b)
        rand_res.append(r)
    log("")
    log("BB-BC  (budget=%d, %d seeds):" % (BUDGET, SEEDS))
    for i, (s, p, u) in enumerate(bbbc_res):
        log("  seed%d  sel=%+.3f  at (%.3f Hz, o%d)  evals=%d" % (i, s, p[0], p[1], u))
    b_sel = np.array([x[0] for x in bbbc_res])
    log("  mean=%.4f  max=%.4f  std=%.4f" % (b_sel.mean(), b_sel.max(), b_sel.std()))
    log("")
    log("RANDOM (budget=%d, %d seeds):" % (BUDGET, SEEDS))
    for i, (s, p, u) in enumerate(rand_res):
        log("  seed%d  sel=%+.3f  at (%.3f Hz, o%d)  evals=%d" % (i, s, p[0], p[1], u))
    r_sel = np.array([x[0] for x in rand_res])
    log("  mean=%.4f  max=%.4f  std=%.4f" % (r_sel.mean(), r_sel.max(), r_sel.std()))

    # --- 4. Verdict ---
    log("")
    gap = b_sel.mean() - r_sel.mean()
    log("VERDICT:")
    log("  grid best      = %+.3f" % gbest[0])
    log("  BB-BC  mean    = %+.4f  (%.1f%% of grid best)" %
        (b_sel.mean(), 100.0 * b_sel.mean() / gbest[0]))
    log("  random mean    = %+.4f  (%.1f%% of grid best)" %
        (r_sel.mean(), 100.0 * r_sel.mean() / gbest[0]))
    log("  BB-BC - random = %+.4f" % gap)
    if abs(gap) < 0.005:
        log("  -> no meaningful difference at this budget on a 2-D smooth landscape")
    elif gap > 0:
        log("  -> BB-BC slightly better than equal-budget random search")
    else:
        log("  -> BB-BC worse than equal-budget random search")

    # --- 5. Dump ---
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "data_bbbc.csv")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "sel", "cutoff_hz", "order", "evals"])
        w.writerow(["reference", "-", "%.4f" % ref[K_MAIN][2], "0.08", 4, 1])
        w.writerow(["grid", "-", "%.4f" % gbest[0],
                    "%.2f" % gbest[1][0], gbest[1][1], 119])
        for i, (s, pp, u) in enumerate(bbbc_res):
            w.writerow(["bbbc", i, "%.4f" % s, "%.4f" % pp[0], pp[1], u])
        for i, (s, pp, u) in enumerate(rand_res):
            w.writerow(["random", i, "%.4f" % s, "%.4f" % pp[0], pp[1], u])
    log("")
    log("saved %s" % p)
    log("total evaluations: %d   elapsed: %.1f s" %
        (obj.n_eval, time.time() - t_start))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

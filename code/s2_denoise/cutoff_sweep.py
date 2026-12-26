# -*- coding: utf-8 -*-
"""高通/带通截止频率扫描：既然 hp0.1 最强，最优截止在哪？

依据（diag_specsub 实测）：
  静窗功率 87% 集中在 0.1 Hz 以下，且随频率陡降 500 倍（2.185 -> 0.004）。
  谱减按频点减绝对值，不改变事件/背景的比例，因此无效。
  真正起作用的是**丢掉低频段**。所以直接扫截止频率找最优。

扫描项：
  hp  {0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20}  二阶与四阶各一遍
  bp  {0.10-0.25, 0.12-0.25, 0.10-0.30}           带通（保留上限）

指标与主对照一致：amp_ret、bg_ret、sel（联合回归），K=0.6 与 1.0。
"""

import os
import numpy as np
import torch
from scipy.signal import butter, filtfilt

from dataset import InSightMultiModal, _day_index
from preprocess import (load_arrivals, load_event_types, read_seis, FS, WIN)

PRE_S, POST_S = 2.0, 8.0
TPL = int((PRE_S + POST_S) * FS)
KS = (0.6, 1.0)


def joint_coef(resid, tpl, bg):
    vals = []
    for i in range(resid.shape[0]):
        A = np.vstack([tpl[i], bg[i]]).T
        c, *_ = np.linalg.lstsq(A, resid[i], rcond=None)
        vals.append(c)
    c = np.mean(vals, axis=0)
    return float(c[0]), float(c[1])


def f_hp(x, fc, order):
    b, a = butter(order, fc / (FS / 2.0), btype="high")
    return filtfilt(b, a, x - x.mean())


def f_bp(x, lo, hi, order=4):
    b, a = butter(order, [lo / (FS / 2.0), hi / (FS / 2.0)], btype="band")
    return filtfilt(b, a, x - x.mean())


def main():
    rng = np.random.default_rng(0)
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
    by = {}
    for e in evs:
        by.setdefault("t", []).append(e)
    chosen = sorted(by["t"], key=lambda d: abs(d["rise"] - 1.0))[:3]
    print("templates:", [(e["eid"][:12], round(e["rise"], 3)) for e in chosen])

    quiet = [i for i, it in enumerate(ds.items) if it[2] == 0]
    qidx = rng.choice(quiet, size=min(120, len(quiet)), replace=False)
    print("quiet windows:", len(qidx))

    methods = []
    for fcv in (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20):
        methods.append(("hp%.2f_o2" % fcv, ("hp", fcv, 2)))
        methods.append(("hp%.2f_o4" % fcv, ("hp", fcv, 4)))
    for lo, hi in ((0.10, 0.25), (0.12, 0.25), (0.10, 0.30)):
        methods.append(("bp%.2f-%.2f" % (lo, hi), ("bp", lo, hi)))
    methods.append(("noop", ("noop", 0, 0)))

    res = {m: {K: dict(amp=[], bg=[]) for K in KS} for m, _ in methods}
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
            xi = (x.clone())
            xi[:, s:s + TPL] += tpl
            xin = xi.numpy()
            tpln = tpl.numpy()
            bgn = x.numpy()[:, s:s + TPL]
            for name, spec in methods:
                kind = spec[0]
                if kind == "noop":
                    r = xin
                elif kind == "hp":
                    r = np.vstack([f_hp(xin[i], spec[1], spec[2])
                                   for i in range(3)])
                else:
                    r = np.vstack([f_bp(xin[i], spec[1], spec[2])
                                   for i in range(3)])
                seg = r[:, s:s + TPL]
                ca, cb = joint_coef(seg, tpln, bgn)
                res[name][K]["amp"].append(ca)
                res[name][K]["bg"].append(cb)

    for K in KS:
        print("\n--- K = %.1f ---" % K)
        rows = []
        for name, _ in methods:
            am = float(np.mean(res[name][K]["amp"]))
            bg = float(np.mean(res[name][K]["bg"]))
            rows.append((name, am, bg, am - bg))
        rows.sort(key=lambda t: -t[3])
        print("  %-12s %9s %9s %9s" % ("method", "amp_ret", "bg_ret", "sel"))
        for name, am, bg, sel in rows:
            mark = "  <== best" if name == rows[0][0] else ""
            print("  %-12s %9.3f %9.3f %+9.3f%s" % (name, am, bg, sel, mark))
        print("  top-3: %s" % ", ".join("%s(%+.3f)" % (r[0], r[3])
                                        for r in rows[:3]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""E17e：Pg 处有没有「偏振变化」？——能量没有台阶，偏振呢？

动机：
  E17c/d 证明 0.05–10 Hz 内 Pg 处没有能量台阶。
  若 Pg 仍是一个可测事件，信息可能不在振幅而在偏振态的改变上。
  本脚本把「台阶检验」搬到偏振量上。

度量：
  对 0.5–2 Hz 与 2–6 Hz 两个频带，用 2 s 滑窗、1 s 步长算偏振量的时间序列：
     rect 直线度、plan 平面度、inc 入射角、hv = log10(水平/垂直能量)
  对每个窗长 W，取
     delta = mean(序列[Pg, Pg+W]) - mean(序列[Pg-W, Pg])
  再把事件的 delta 与静窗（同日 2 h 前）的 delta 对比。
  若 Pg 处偏振态发生改变，事件 delta 应显著偏离静窗 delta（Mann-Whitney）。

自检：
  注入一个偏振态改变的合成信号（后段三分量混合比例变化），
  确认 delta 能被测出。否则不得据此下结论。

控制台只输出 ASCII。
"""

import os
import csv
import glob
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import mannwhitneyu
from obspy import read, UTCDateTime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "insight")
V14 = os.path.join(HERE, "data", "processed", "v14")
PROC = os.path.join(HERE, "data", "processed")
FIGS = os.path.join(HERE, "figs")

PRE, POST = 40.0, 60.0
WINS = [1.0, 2.0, 4.0, 8.0, 16.0]
BANDS = [("0.5-2", (0.5, 2.0)), ("2-6", (2.0, 6.0))]
SW, SS = 2.0, 1.0          # 偏振滑窗与步长
QUIET_DT = 2 * 3600.0
NMAX = 120
METRICS = ["rect", "plan", "inc", "hv"]


def bp(x, sr, lo, hi):
    ny = sr / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def pol_series(zne, sr, lo, hi):
    """返回 (t_rel, rect, plan, inc, hv) 滑窗时间序列。"""
    n = zne.shape[1]
    w = max(8, int(SW * sr))
    st = max(1, int(SS * sr))
    centers = np.arange(w // 2, n - w // 2, st)
    X = np.vstack([bp(zne[i], sr, lo, hi) for i in range(3)])
    ts, out = [], {k: [] for k in METRICS}
    for c in centers:
        seg = X[:, c - w // 2:c + w // 2]
        C = np.cov(seg)
        wv, vv = np.linalg.eigh(C)
        o = np.argsort(wv)[::-1]
        wv = np.clip(wv[o], 0, None)
        vv = vv[:, o]
        l1, l2, l3 = wv
        if l1 <= 0:
            continue
        e1 = np.mean(seg[0] ** 2) + 1e-30
        eh = np.mean(seg[1] ** 2) + np.mean(seg[2] ** 2) + 1e-30
        ts.append(c / sr)
        out["rect"].append(1.0 - (l2 + l3) / (2.0 * l1 + 1e-30))
        out["plan"].append(1.0 - 2.0 * l3 / (l1 + l2 + 1e-30))
        out["inc"].append(float(np.degrees(np.arccos(np.clip(abs(vv[0, 0]), 0, 1)))))
        out["hv"].append(float(np.log10(eh / e1)))
    return np.array(ts), {k: np.array(v) for k, v in out.items()}


def one_xyz(path, t0, dur):
    st = read(path, starttime=t0, endtime=t0 + dur)
    pick = {}
    for tr in st:
        k = {"U": "Z", "Z": "Z", "V": "N", "N": "N",
             "W": "E", "E": "E"}.get(tr.stats.channel[-1])
        if k is None:
            continue
        if k not in pick or tr.stats.npts > pick[k].stats.npts:
            pick[k] = tr
    if len(pick) < 3:
        return None, None, None
    n = min(v.stats.npts for v in pick.values())
    arr = []
    for k in ("Z", "N", "E"):
        d = pick[k].data.astype(np.float64)[:n]
        d = d - np.polyval(np.polyfit(np.arange(n), d, 1), np.arange(n))
        arr.append(d)
    sr = float(pick["Z"].stats.sampling_rate)
    return np.vstack(arr), sr, pick["Z"].stats.starttime


def deltas(ts, ser, c, W):
    """返回 {metric: after-before}，c 为相对时刻的参考点（秒）。"""
    out = {}
    for k in METRICS:
        v = ser[k]
        a = v[(ts >= c) & (ts <= c + W)]
        b = v[(ts >= c - W) & (ts < c)]
        if len(a) < 1 or len(b) < 1:
            out[k] = np.nan
        else:
            out[k] = float(np.mean(a) - np.mean(b))
    return out


def self_test(sr=20.0):
    """注入偏振态改变：后段把 Z 的权重调低，hv 与 rect 应随之变化。"""
    rng = np.random.default_rng(0)
    n = int(120 * sr)
    z = rng.normal(0, 1, n)
    h = rng.normal(0, 1, n)
    zne = np.vstack([z, h, h * 0.8])
    c = 60.0
    zne2 = zne.copy()
    zne2[0, int(c * sr):] *= 0.15     # 后段垂直能量骤降 -> hv 上升
    ts, s1 = pol_series(zne, sr, 0.5, 2.0)
    _, s2 = pol_series(zne2, sr, 0.5, 2.0)
    d1 = deltas(ts, s1, c, 8.0)
    d2 = deltas(ts, s2, c, 8.0)
    return d1, d2


def load_pg():
    out = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                out.setdefault(r["event_id"], UTCDateTime(r["time"]))
    return out


def spans():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        if len(h):
            out.append((p, min(t.stats.starttime for t in h),
                        max(t.stats.endtime for t in h)))
    return out


def main():
    print("=== self-test: injected polarisation change ===")
    d0, d1 = self_test()
    print("  metric   baseline   with-change   |diff|")
    good = False
    for k in METRICS:
        print("  %-7s %+8.4f   %+8.4f      %.4f"
              % (k, d0[k], d1[k], abs(d1[k] - d0[k])))
        if k == "hv" and abs(d1[k] - d0[k]) > 0.2:
            good = True
    print("SELF-TEST", "PASSED" if good else "FAILED (hv did not respond)")
    if not good:
        return 1

    print("\n=== real data ===")
    pg = load_pg()
    sp = spans()
    dur = PRE + POST
    cand = []
    for eid, t in sorted(pg.items()):
        for p, s, e in sp:
            if s <= t - QUIET_DT - PRE and t + POST <= e:
                cand.append((eid, t, p))
                break
    print("candidates:", len(cand))

    store = {b[0]: {W: {k: {"ev": [], "q": []} for k in METRICS}
                    for W in WINS} for b in BANDS}
    n = 0
    for eid, t, path in cand[:NMAX]:
        Xe, sr, t0 = one_xyz(path, t - PRE, dur)
        Xq, srq, tq0 = one_xyz(path, t - QUIET_DT - PRE, dur)
        if Xe is None or Xq is None:
            continue
        ce = (t - t0)
        cq = (t - QUIET_DT - tq0)
        for name, (lo, hi) in BANDS:
            tse, se = pol_series(Xe, sr, lo, hi)
            tsq, sq = pol_series(Xq, srq, lo, hi)
            for W in WINS:
                de = deltas(tse, se, ce, W)
                dq = deltas(tsq, sq, cq, W)
                for k in METRICS:
                    if np.isfinite(de[k]) and np.isfinite(dq[k]):
                        store[name][W][k]["ev"].append(de[k])
                        store[name][W][k]["q"].append(dq[k])
        n += 1
        if n % 20 == 0:
            print("  ok", n)

    print("\nn = %d" % n)
    rows = []
    for name, _ in BANDS:
        print("\n--- band %s ---" % name)
        print("  %-6s %-8s %9s %9s %9s %9s" %
              ("W(s)", "metric", "ev_delta", "q_delta", "diff", "p(MWU)"))
        for W in WINS:
            for k in METRICS:
                a = np.array(store[name][W][k]["ev"])
                b = np.array(store[name][W][k]["q"])
                if len(a) < 10 or len(b) < 10:
                    continue
                diff = float(np.median(a) - np.median(b))
                try:
                    _, p = mannwhitneyu(a, b, alternative="two-sided")
                except Exception:
                    p = float("nan")
                star = " *" if (np.isfinite(p) and p < 0.01) else ""
                print("  %-6.1f %-8s %+9.4f %+9.4f %+9.4f %9.2e%s"
                      % (W, k, np.median(a), np.median(b), diff, p, star))
                rows.append(dict(band=name, window_s=W, metric=k,
                                 ev_med=float(np.median(a)),
                                 q_med=float(np.median(b)),
                                 diff=diff, p=float(p), n=len(a)))

    with open(os.path.join(PROC, "e17e_polar_step.csv"), "w",
              encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 5.2))
    for bi, (name, _) in enumerate(BANDS):
        for mi, k in enumerate(METRICS):
            a = ax[bi, mi // 2] if False else ax[bi, mi // 2]
        for mi, k in enumerate(["hv", "rect"]):
            x = []
            ye, yq = [], []
            for W in WINS:
                aa = np.array(store[name][W][k]["ev"])
                bb = np.array(store[name][W][k]["q"])
                if len(aa) < 10:
                    continue
                x.append(W); ye.append(np.median(aa)); yq.append(np.median(bb))
            ax[bi, mi].plot(x, ye, "o-", ms=3, lw=1.1, label="event")
            ax[bi, mi].plot(x, yq, "o--", ms=3, lw=1.0, label="quiet")
            ax[bi, mi].axhline(0, color="k", lw=0.8)
            ax[bi, mi].set_xscale("log")
            ax[bi, mi].set_xlabel("window W (s)")
            ax[bi, mi].set_ylabel("delta " + k)
            ax[bi, mi].set_title("%s  %s" % (name, k), fontsize=8, loc="left")
            ax[bi, mi].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_polar_step.png"), dpi=200)
    print("\nsaved figs/fig_polar_step.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

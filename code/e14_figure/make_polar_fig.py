# -*- coding: utf-8 -*-
"""生成「偏振上也分不开」对比图。

设置严格沿用 E10（code/e10_polar/polar.py）：
  重采样到 100 Hz；窗口 Pg-20 s .. Pg+40 s，PG=2000 采样点；
  ±100 采样点（±1 s）上做 3x3 协方差特征分解；
    rect = 1 - (l2+l3)/(2 l1)
    plan = 1 - 2 l3/(l1+l2)
    inc  = arccos(|v[0,0]|)  （度）
    hv   = log10((E[N]+E[E])/E[Z])
  频带 (0.1,0.3) / (0.3,1.0) / (1.0,3.0) Hz。

静窗：同一 mseed 文件内、事件前 2 h 的等长窗口（同日同仪器状态）。

代表性：扫描若干事件，取「事件-静窗效应量」最接近中位数的那一个做时间曲线。

输出：figs/fig_polarization.png / .pdf
"""

import os
import csv
import glob
import numpy as np
from scipy.signal import butter, filtfilt
from obspy import read, UTCDateTime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "insight")
V14 = os.path.join(HERE, "data", "processed", "v14")
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
PG = int(BEFORE * SR)
HALF = 100               # ±1 s
BANDS = [(0.1, 0.3), (0.3, 1.0), (1.0, 3.0)]
BAND = (0.3, 1.0)        # 作图选中间频带（低频两个量都≈1，区分力更弱）
QUIET_DT = 2 * 3600.0
NMAX = 70


def bp(x, lo, hi):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def pol_at(zne, lo, hi, center):
    """在 center±HALF 上算四个偏振量。zne: (3, n) 已滤波前。"""
    a = center - HALF
    b = center + HALF
    if a < 0 or b > zne.shape[1]:
        return None
    x = np.vstack([bp(tr, lo, hi)[a:b] for tr in zne])
    if x.shape[1] < 50:
        return None
    C = np.cov(x)
    w, v = np.linalg.eigh(C)
    o = np.argsort(w)[::-1]
    w = np.clip(w[o], 0, None)
    v = v[:, o]
    l1, l2, l3 = w
    if l1 <= 0:
        return None
    rect = 1.0 - (l2 + l3) / (2.0 * l1 + 1e-30)
    plan = 1.0 - 2.0 * l3 / (l1 + l2 + 1e-30)
    inc = np.degrees(np.arccos(np.clip(abs(v[0, 0]), 0, 1)))
    hv = np.log10((np.mean(x[1] ** 2) + np.mean(x[2] ** 2) + 1e-30) /
                  (np.mean(x[0] ** 2) + 1e-30))
    return dict(rect=rect, plan=plan, inc=inc, hv=hv)


def pol_series(zne, lo, hi, win_s=2.0, step_s=1.0):
    """滑动窗偏振量时间序列。"""
    n = zne.shape[1]
    w = int(win_s * SR)
    st = int(step_s * SR)
    ts, rs, ps = [], [], []
    for c in range(w // 2, n - w // 2, st):
        x = np.vstack([bp(tr, lo, hi)[c - w // 2: c + w // 2] for tr in zne])
        C = np.cov(x)
        wv, vv = np.linalg.eigh(C)
        o = np.argsort(wv)[::-1]
        wv = np.clip(wv[o], 0, None)
        l1, l2, l3 = wv
        if l1 <= 0:
            continue
        ts.append(c / SR - BEFORE)
        rs.append(1.0 - (l2 + l3) / (2.0 * l1 + 1e-30))
        ps.append(1.0 - 2.0 * l3 / (l1 + l2 + 1e-30))
    return np.array(ts), np.array(rs), np.array(ps)


def load3c(path, t0):
    st = read(path, starttime=t0, endtime=t0 + BEFORE + AFTER)
    pick = {}
    for tr in st:
        c = tr.stats.channel[-1]
        k = {"U": "Z", "Z": "Z", "V": "N", "N": "N",
             "W": "E", "E": "E"}.get(c)
        if k is None:
            continue
        if k not in pick or tr.stats.npts > pick[k].stats.npts:
            pick[k] = tr
    if len(pick) < 3:
        return None
    n = min(t.stats.npts for t in pick.values())
    arr = []
    for k in ("Z", "N", "E"):
        d = pick[k].data.astype(np.float64)[:n]
        d = d - np.polyval(np.polyfit(np.arange(n), d, 1), np.arange(n))
        arr.append(d)
    import scipy.signal as ss
    tgt = int(round((BEFORE + AFTER) * SR))
    arr = [ss.resample(x, tgt) for x in arr]
    return np.vstack(arr)


def load_pg():
    pg = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg.setdefault(r["event_id"], UTCDateTime(r["time"]))
    return pg


def spans():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        if len(h):
            out.append((p, min(t.stats.starttime for t in h),
                        max(t.stats.endtime for t in h)))
    return out


def main():
    pg = load_pg()
    sp = spans()
    cand = []
    for eid, t in sorted(pg.items()):
        for p, s, e in sp:
            if s <= t - QUIET_DT - BEFORE and t + AFTER <= e:
                cand.append((eid, t, p))
                break
    print("candidates:", len(cand))

    rows = []
    for eid, t, path in cand[:NMAX]:
        A = load3c(path, t - BEFORE)
        B = load3c(path, t - QUIET_DT - BEFORE)
        if A is None or B is None:
            continue
        pe = pol_at(A, *BAND, PG)
        pq = pol_at(B, *BAND, PG)
        if pe is None or pq is None:
            continue
        rows.append(dict(eid=eid, t=t, path=path, A=A, B=B, pe=pe, pq=pq))
        if len(rows) % 10 == 0:
            print("  ok", len(rows))

    if not rows:
        print("NO DATA")
        return 1

    keys = ["rect", "plan", "inc", "hv"]
    E = {k: np.array([r["pe"][k] for r in rows]) for k in keys}
    Q = {k: np.array([r["pq"][k] for r in rows]) for k in keys}

    print("n=%d  band %.1f-%.1f Hz" % (len(rows), BAND[0], BAND[1]))
    eff = {}
    for k in keys:
        sd = np.std(np.concatenate([E[k], Q[k]]), ddof=1)
        d = (np.mean(E[k]) - np.mean(Q[k])) / max(sd, 1e-12)
        eff[k] = d
        print("  %-5s event %.4f  quiet %.4f  effect size d=%.3f"
              % (k, np.mean(E[k]), np.mean(Q[k]), d))

    # 代表性：effect size 绝对值中位者
    mag = {r["eid"]: abs(eff["rect"]) for r in rows}
    pick = min(rows, key=lambda r: abs(len(rows) / 2.0 - mag[r["eid"]]))

    tt, rs, ps = pol_series(pick["A"], *BAND)
    tt2, rs2, ps2 = pol_series(pick["B"], *BAND)

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig = plt.figure(figsize=(7.4, 6.7))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.26,
                          left=0.095, right=0.975, top=0.915, bottom=0.12)

    # (a) rect/plan 时间曲线：事件
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(tt, rs, lw=0.9, color="C3", label="rectilinearity")
    ax1.plot(tt, ps, lw=0.9, color="C0", alpha=0.9, label="planarity")
    ax1.axvline(0, color="0.4", lw=0.7, ls=":")
    ax1.set_xlim(-20, 40); ax1.set_ylim(0.9, 1.02)
    ax1.set_xlabel("time (s)", fontsize=7.5)
    ax1.set_title("(a)  event  %s" % pick["eid"], fontsize=8, loc="left")
    ax1.legend(fontsize=6.3, frameon=False, loc="lower right", ncol=2)

    # (b) 静窗
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax2.plot(tt2, rs2, lw=0.9, color="C3")
    ax2.plot(tt2, ps2, lw=0.9, color="C0", alpha=0.9)
    ax2.axvline(0, color="0.4", lw=0.7, ls=":")
    ax2.set_xlim(-20, 40)
    ax2.set_xlabel("time (s)", fontsize=7.5)
    ax2.set_title("(b)  quiet, same day, 2 h earlier", fontsize=8, loc="left")

    # (c) 散点 rect-plan
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(Q["plan"], Q["rect"], s=13, facecolors="none",
                edgecolors="C0", linewidths=0.7, label="quiet")
    ax3.scatter(E["plan"], E["rect"], s=13, facecolors="none",
                edgecolors="C3", linewidths=0.7, label="event")
    ax3.set_xlabel("planarity", fontsize=7.5)
    ax3.set_ylabel("rectilinearity", fontsize=7.5)
    ax3.legend(fontsize=6.3, frameon=False, loc="lower left")
    ax3.set_title("(c)  %d events, 3C polarisation" % len(rows),
                  fontsize=8, loc="left")

    # (d) 效应量
    ax4 = fig.add_subplot(gs[1, 1])
    labels = ["rect", "plan", "inc", "log(H/V)"]
    vals = [eff[k] for k in keys]
    cols = ["C3" if abs(v) >= 0.3 else "0.6" for v in vals]
    ax4.barh(range(4), vals, color=cols, edgecolor="k", linewidth=0.5,
             height=0.62)
    ax4.axvline(0, color="k", lw=0.8)
    for s in (-0.3, 0.3):
        ax4.axvline(s, color="C3", lw=0.8, ls="--")
    ax4.set_yticks(range(4))
    ax4.set_yticklabels(labels, fontsize=7.5)
    ax4.set_xlim(-1.0, 1.0)
    ax4.set_xlabel("effect size  (event $-$ quiet) / $\\sigma$", fontsize=7.5)
    ax4.set_title("(d)  all $|d| < 0.3$ (red lines)", fontsize=8, loc="left")
    ax4.invert_yaxis()

    fig.text(0.095, 0.022,
             "Band %.1f\u2013%.1f Hz, same E10 definitions "
             "(eigen-decomposition of the 3C covariance). "
             "Polarisation does not separate events from noise."
             % BAND, fontsize=6.6, color="0.25")

    png = os.path.join(FIGS, "fig_polarization.png")
    pdf = os.path.join(FIGS, "fig_polarization.pdf")
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    print("saved:", png)

    with open(os.path.join(FIGS, "fig_polarization_info.txt"),
              "w", encoding="utf-8", newline="\n") as f:
        f.write("band %.2f-%.2f Hz (middle band of E10)\n" % BAND)
        f.write("definitions identical to code/e10_polar/polar.py\n")
        f.write("quiet: same file, t-2h, same window length\n")
        f.write("n events: %d\n" % len(rows))
        for k in keys:
            f.write("%s: event %.4f  quiet %.4f  d=%.3f\n"
                    % (k, np.mean(E[k]), np.mean(Q[k]), eff[k]))
        f.write("max |d| = %.3f\n" % max(abs(v) for v in vals))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

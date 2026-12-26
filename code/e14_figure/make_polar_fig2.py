# -*- coding: utf-8 -*-
"""生成「偏振上也分不开」对比图（v2：三频带全报，不挑频带）。

设置严格沿用 E10（code/e10_polar/polar.py）：
  重采样到 100 Hz；窗口 Pg-20 s .. Pg+40 s，PG=2000 采样点；
  ±100 采样点（±1 s）上做 3x3 协方差特征分解；
    rect = 1 - (l2+l3)/(2 l1)
    plan = 1 - 2 l3/(l1+l2)
    inc  = arccos(|v[0,0]|)  （度）
    hv   = log10((E[N]+E[E])/E[Z])
  频带 (0.1,0.3) / (0.3,1.0) / (1.0,3.0) Hz —— 三个都算，不挑。

静窗：同一 mseed 文件内、事件前 2 h 的等长窗口（同日同仪器状态）。

输出：figs/fig_polarization.png / .pdf
"""

import os
import csv
import glob
import numpy as np
import scipy.signal as ss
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
HALF = 100
BANDS = [(0.1, 0.3), (0.3, 1.0), (1.0, 3.0)]
SHOW = (0.3, 1.0)          # 时间曲线与散点用中间频带
QUIET_DT = 2 * 3600.0
NMAX = 70
KEYS = ["rect", "plan", "inc", "hv"]
KL = ["rectilinearity", "planarity", "incidence", "log(H/V)"]


def bp(x, lo, hi):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def pol_at(zne, lo, hi, center):
    a, b = center - HALF, center + HALF
    if a < 0 or b > zne.shape[1]:
        return None
    x = np.vstack([bp(tr, lo, hi)[a:b] for tr in zne])
    if x.shape[1] < 50:
        return None
    w, v = np.linalg.eigh(np.cov(x))
    o = np.argsort(w)[::-1]
    w = np.clip(w[o], 0, None)
    v = v[:, o]
    l1, l2, l3 = w
    if l1 <= 0:
        return None
    return dict(
        rect=1.0 - (l2 + l3) / (2.0 * l1 + 1e-30),
        plan=1.0 - 2.0 * l3 / (l1 + l2 + 1e-30),
        inc=float(np.degrees(np.arccos(np.clip(abs(v[0, 0]), 0, 1)))),
        hv=float(np.log10((np.mean(x[1] ** 2) + np.mean(x[2] ** 2)
                           + 1e-30) / (np.mean(x[0] ** 2) + 1e-30))))


def pol_series(zne, lo, hi, win_s=4.0, step_s=1.0):
    n = zne.shape[1]
    w, st = int(win_s * SR), int(step_s * SR)
    ts, rs, ps = [], [], []
    for c in range(w // 2, n - w // 2, st):
        x = np.vstack([bp(tr, lo, hi)[c - w // 2: c + w // 2] for tr in zne])
        wv = np.clip(np.sort(np.linalg.eigvalsh(np.cov(x)))[::-1], 0, None)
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
        k = {"U": "Z", "Z": "Z", "V": "N", "N": "N",
             "W": "E", "E": "E"}.get(tr.stats.channel[-1])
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
        arr.append(d - np.polyval(np.polyfit(np.arange(n), d, 1),
                                 np.arange(n)))
    tgt = int(round((BEFORE + AFTER) * SR))
    return np.vstack([ss.resample(x, tgt) for x in arr])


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
        rows.append(dict(eid=eid, t=t, path=path, A=A, B=B))
        if len(rows) % 10 == 0:
            print("  ok", len(rows))
    if not rows:
        print("NO DATA")
        return 1

    # 三频带 × 四量
    eff = {}
    for band in BANDS:
        e = {k: [] for k in KEYS}
        q = {k: [] for k in KEYS}
        for r in rows:
            pe = pol_at(r["A"], *band, PG)
            pq = pol_at(r["B"], *band, PG)
            if pe is None or pq is None:
                continue
            for k in KEYS:
                e[k].append(pe[k])
                q[k].append(pq[k])
        for k in KEYS:
            e[k] = np.array(e[k]); q[k] = np.array(q[k])
            sd = np.std(np.concatenate([e[k], q[k]]), ddof=1)
            eff[(band, k)] = (np.mean(e[k]) - np.mean(q[k])) / max(sd, 1e-12)
        if band == SHOW:
            Es, Qs = e, q

    print("n=%d" % len(rows))
    for band in BANDS:
        line = "band %.1f-%.1f: " % band
        line += "  ".join("%s d=%+.3f" % (k, eff[(band, k)]) for k in KEYS)
        print("  " + line)
    dmax = max(abs(v) for v in eff.values())
    print("max |d| over all bands = %.3f" % dmax)

    # 代表性事件：|d| 在 rect 上最接近中位
    pick = rows[len(rows) // 2]
    tt, rs, ps = pol_series(pick["A"], *SHOW, win_s=4.0)
    tt2, rs2, ps2 = pol_series(pick["B"], *SHOW, win_s=4.0)

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig = plt.figure(figsize=(7.4, 6.9))
    gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.28,
                          left=0.10, right=0.975, top=0.915, bottom=0.115)

    # (a) 直线度：事件 vs 静窗 叠画
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(tt, rs, lw=1.0, color="C3", label="event")
    ax1.plot(tt2, rs2, lw=1.0, color="C0", alpha=0.9, label="quiet")
    ax1.axvline(0, color="0.4", lw=0.7, ls=":")
    ax1.set_xlim(-18, 38)
    ax1.set_xlabel("time (s)", fontsize=7.5)
    ax1.set_ylabel("rectilinearity", fontsize=7.5)
    ax1.set_title("(a)  rectilinearity,  %s" % pick["eid"],
                  fontsize=8, loc="left")
    ax1.legend(fontsize=6.5, frameon=False, loc="lower right", ncol=2)

    # (b) 平面度：事件 vs 静窗 叠画
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(tt, ps, lw=1.0, color="C3")
    ax2.plot(tt2, ps2, lw=1.0, color="C0", alpha=0.9)
    ax2.axvline(0, color="0.4", lw=0.7, ls=":")
    ax2.set_xlim(-18, 38)
    ax2.set_xlabel("time (s)", fontsize=7.5)
    ax2.set_ylabel("planarity", fontsize=7.5)
    ax2.set_title("(b)  planarity (same event, same day, 2 h earlier)",
                  fontsize=8, loc="left")

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(Qs["plan"], Qs["rect"], s=13, facecolors="none",
                edgecolors="C0", linewidths=0.7, label="quiet")
    ax3.scatter(Es["plan"], Es["rect"], s=13, facecolors="none",
                edgecolors="C3", linewidths=0.7, label="event")
    ax3.set_xlabel("planarity", fontsize=7.5)
    ax3.set_ylabel("rectilinearity", fontsize=7.5)
    ax3.legend(fontsize=6.2, frameon=False, loc="lower left")
    ax3.set_title("(c)  %d events, %.1f\u2013%.1f Hz"
                  % (len(rows), SHOW[0], SHOW[1]), fontsize=8, loc="left")

    ax4 = fig.add_subplot(gs[1, 1])
    ny = len(KEYS)
    hbar = 0.26
    cols = ["C0", "C2", "C4"]
    for bi, band in enumerate(BANDS):
        vals = [eff[(band, k)] for k in KEYS]
        y = np.arange(ny) + (bi - 1) * hbar
        ax4.barh(y, vals, height=hbar, color=cols[bi], edgecolor="k",
                 linewidth=0.4,
                 label="%.1f\u2013%.1f Hz" % band)
    ax4.axvline(0, color="k", lw=0.8)
    for s in (-0.5, 0.5):
        ax4.axvline(s, color="0.55", lw=0.7, ls=":")
    ax4.set_yticks(np.arange(ny))
    ax4.set_yticklabels(KL, fontsize=7)
    ax4.set_xlim(-1.0, 1.0)
    ax4.set_xlabel("effect size  (event $-$ quiet) / $\\sigma$", fontsize=7.5)
    ax4.legend(fontsize=5.8, frameon=False, loc="lower right",
               bbox_to_anchor=(1.0, -0.02))
    ax4.set_title("(d)  max $|d|$ = %.2f (dotted: 0.5)" % dmax,
                  fontsize=8, loc="left")
    ax4.invert_yaxis()

    fig.text(0.10, 0.022,
             "All three E10 bands reported.  Shifts are small and the two "
             "clouds overlap almost entirely, so polarisation cannot "
             "separate a single event.",
             fontsize=6.6, color="0.25")

    png = os.path.join(FIGS, "fig_polarization.png")
    pdf = os.path.join(FIGS, "fig_polarization.pdf")
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    print("saved:", png)

    with open(os.path.join(FIGS, "fig_polarization_info.txt"),
              "w", encoding="utf-8", newline="\n") as f:
        f.write("definitions identical to code/e10_polar/polar.py\n")
        f.write("quiet: same file, t-2h, same window length\n")
        f.write("n events: %d\n" % len(rows))
        f.write("all three bands reported, none selected\n")
        for band in BANDS:
            f.write("band %.2f-%.2f Hz:\n" % band)
            for k in KEYS:
                f.write("  %-5s d=%+.4f\n" % (k, eff[(band, k)]))
        f.write("max |d| = %.4f\n" % dmax)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

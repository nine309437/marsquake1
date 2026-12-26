# -*- coding: utf-8 -*-
"""生成「信号与噪声不可分」混淆图（v2）。

与 E12 的差别（有意为之）：
  E12 的 0.82 是「逐道峰值归一化」后的包络比，适合做 600 事件的聚合统计；
  本图要给人看，必须用**同一绝对比例尺**，否则「看起来差不多」是归一化造成的假象。
  因此这里不做逐道归一化，事件窗与静窗共用同一个缩放系数。

对照设计：
  同一 mseed 文件内，事件窗 = Pg-20 s .. Pg+40 s；
  静窗 = 同文件 t-2h 起的同长窗口（同日、同仪器状态，最干净的对照）。

代表性：扫描若干事件，算各自「事件/静窗」包络比，取**最接近中位数**的那一个作图。

输出：figs/fig_signal_confusion.png / .pdf
"""

import os
import csv
import glob
import numpy as np
from scipy.signal import butter, filtfilt, hilbert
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

BEFORE, AFTER = 20.0, 40.0
LO, HI = 0.5, 2.0
CEN_HALF = 2.5          # 取比值时的半窗（秒）
SMOOTH_S = 0.5
QUIET_DT = 2 * 3600.0   # 静窗相对事件的偏移


def bandpass(x, sr, lo, hi):
    ny = sr / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def envelope(x, sr):
    e = np.abs(hilbert(x))
    k = max(1, int(SMOOTH_S * sr))
    return np.convolve(e, np.ones(k) / k, mode="same")


def load_pg():
    pg = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg.setdefault(r["event_id"], UTCDateTime(r["time"]))
    return pg


def file_spans():
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        if not len(h):
            continue
        spans.append((p, min(t.stats.starttime for t in h),
                      max(t.stats.endtime for t in h)))
    return spans


def get_z(st):
    """取垂直分量：InSight 为 BHU。"""
    for tr in st:
        c = tr.stats.channel[-1]
        if c in ("Z", "U"):
            return tr
    return None


def prep_trace(path, t0, duration):
    st = read(path, starttime=t0, endtime=t0 + duration)
    z = get_z(st)
    if z is None or z.stats.npts < int(duration * z.stats.sampling_rate) * 0.9:
        return None
    z = z.copy()
    z.data = z.data.astype(np.float64)
    z.detrend("demean")
    z.detrend("linear")
    return z


def three_comp(path, t0):
    """返回 (Z, V, W) 三条已去趋势的道，长度取最短。"""
    st = read(path, starttime=t0, endtime=t0 + BEFORE + AFTER)
    pick = {}
    for tr in st:
        c = tr.stats.channel[-1]
        if c in ("Z", "U"):
            key = "Z"
        elif c == "V":
            key = "V"
        elif c == "W":
            key = "W"
        else:
            continue
        if key not in pick or tr.stats.npts > pick[key].stats.npts:
            pick[key] = tr
    if "Z" not in pick:
        return None
    n = min(x.stats.npts for x in pick.values())
    out = {}
    for k, tr in pick.items():
        d = tr.data.astype(np.float64)[:n]
        out[k] = d - np.polyval(np.polyfit(np.arange(n), d, 1), np.arange(n))
    return out


def main():
    pg = load_pg()
    spans = file_spans()
    print("Pg events:", len(pg), " local files:", len(spans))

    cand = []
    for eid, t in sorted(pg.items()):
        for p, s, e in spans:
            if s <= t - BEFORE and t + AFTER <= e and s <= t - QUIET_DT - BEFORE:
                cand.append((eid, t, p))
                break
    print("events with same-day waveform & quiet window:", len(cand))

    rows = []
    N = 120
    for eid, t, path in cand[:N]:
        a = three_comp(path, t - BEFORE)
        q = three_comp(path, t - QUIET_DT - BEFORE)
        if a is None or q is None:
            continue
        tmp = read(path, starttime=t, endtime=t + 0.04)
        sr = float(tmp[0].stats.sampling_rate) if len(tmp) else 20.0
        n = min(len(a["Z"]), len(q["Z"]))
        if n < int((BEFORE + AFTER) * sr) * 0.9:
            continue
        za = bandpass(a["Z"][:n], sr, LO, HI)
        zq = bandpass(q["Z"][:n], sr, LO, HI)
        ea = envelope(za, sr)
        eq = envelope(zq, sr)
        c = int(BEFORE * sr)
        h = int(CEN_HALF * sr)
        va = float(np.mean(ea[c - h:c + h]))
        vq = float(np.mean(eq[c - h:c + h]))
        if vq <= 0 or va <= 0:
            continue
        rows.append(dict(eid=eid, t=t, path=path, ratio=va / vq,
                         a=a, q=q, sr=sr, n=n, ea=ea, eq=eq))
        if len(rows) % 20 == 0:
            print("  scanned", len(rows))

    if not rows:
        print("NO DATA")
        return 1

    ratios = np.array([r["ratio"] for r in rows])
    med = float(np.median(ratios))
    print("n=%d  ratio median=%.3f  p10=%.3f  p90=%.3f"
          % (len(rows), med, np.percentile(ratios, 10),
             np.percentile(ratios, 90)))

    pick = min(rows, key=lambda r: abs(np.log(r["ratio"] / med)))
    print("picked:", pick["eid"], "ratio=%.3f" % pick["ratio"])

    a, q, sr, n = pick["a"], pick["q"], pick["sr"], pick["n"]
    tt = np.arange(n) / sr - BEFORE

    za = bandpass(a["Z"][:n], sr, LO, HI)
    zq = bandpass(q["Z"][:n], sr, LO, HI)
    va = bandpass(a.get("V", a["Z"])[:n], sr, LO, HI)
    vq = bandpass(q.get("V", q["Z"])[:n], sr, LO, HI)

    # 统一比例尺：用事件窗与静窗的最大值
    scale = max(np.max(np.abs(za)), np.max(np.abs(zq)),
                np.max(np.abs(va)), np.max(np.abs(vq)))

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    fig = plt.figure(figsize=(7.4, 6.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0],
                          height_ratios=[1.0, 1.0],
                          hspace=0.42, wspace=0.22, left=0.085,
                          right=0.975, top=0.915, bottom=0.10)

    # (a) 事件窗
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(tt, za / scale, lw=0.5, color="k")
    ax1.plot(tt, va / scale - 2.0, lw=0.5, color="C0", alpha=0.85)
    ax1.axvline(0, color="r", lw=0.9, ls="--")
    ax1.text(0.8, 1.05, "catalogue Pg", color="r", fontsize=6.5)
    ax1.set_xlim(tt[0], tt[-1]); ax1.set_ylim(-3.0, 1.4)
    ax1.set_yticks([]); ax1.set_xlabel("time (s)", fontsize=7.5)
    ax1.set_title("(a)  marsquake  %s" % pick["eid"], fontsize=8, loc="left")
    ax1.text(0.02, 0.94, "BHZ", transform=ax1.transAxes, fontsize=6,
             va="top", color="k")
    ax1.text(0.02, 0.60, "BHV", transform=ax1.transAxes, fontsize=6,
             va="top", color="C0")

    # (b) 静窗
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(tt, zq / scale, lw=0.5, color="k")
    ax2.plot(tt, vq / scale - 2.0, lw=0.5, color="C0", alpha=0.85)
    ax2.axvline(0, color="0.55", lw=0.8, ls=":")
    ax2.set_xlim(tt[0], tt[-1]); ax2.set_ylim(-3.0, 1.4)
    ax2.set_yticks([]); ax2.set_xlabel("time (s)", fontsize=7.5)
    ax2.set_title("(b)  quiet, same day, 2 h earlier", fontsize=8, loc="left")

    # (c) 包络对比
    ax3 = fig.add_subplot(gs[1, 0])
    ea_n = pick["ea"] / pick["ea"].max()
    eq_n = pick["eq"] / pick["ea"].max()
    ax3.plot(tt, ea_n, lw=0.9, color="C3", label="event")
    ax3.plot(tt, eq_n, lw=0.9, color="C0", alpha=0.9, label="quiet")
    ax3.axvline(0, color="r", lw=0.8, ls="--")
    ax3.set_xlim(tt[0], tt[-1]); ax3.set_ylim(0, 1.12)
    ax3.set_xlabel("time (s)", fontsize=7.5)
    ax3.set_ylabel("normalised envelope", fontsize=7.5)
    ax3.legend(loc="upper right", fontsize=6.5, frameon=False, ncol=2)
    ax3.set_title("(c)  ratio at Pg \u00b1 2.5 s = %.2f" % pick["ratio"],
                  fontsize=8, loc="left")

    # (d) 比值分布
    ax4 = fig.add_subplot(gs[1, 1])
    bins = np.logspace(np.log10(max(ratios.min(), 1e-3)),
                       np.log10(ratios.max()), 22)
    ax4.hist(ratios, bins=bins, color="0.65", edgecolor="k", linewidth=0.4)
    ax4.set_xscale("log")
    ax4.axvline(1.0, color="0.3", lw=0.9, ls="-")
    ax4.axvline(med, color="C3", lw=1.2, ls="--")
    ax4.text(1.06, ax4.get_ylim()[1] * 0.90, "1.0", fontsize=6.5, color="0.3")
    ax4.text(med * 0.92, ax4.get_ylim()[1] * 0.90, "median %.2f" % med,
             fontsize=6.5, color="C3", ha="right")
    ax4.set_xlabel("event / quiet envelope ratio", fontsize=7.5)
    ax4.set_ylabel("number of events", fontsize=7.5)
    ax4.set_title("(d)  %d marsquakes, band %.1f\u2013%.1f Hz"
                  % (len(rows), LO, HI), fontsize=8, loc="left")

    fig.text(0.085, 0.020,
             "(a)/(b) share one absolute scale (no per-channel "
             "normalisation).  Ratio straddles 1.0: not separable "
             "by amplitude.",
             fontsize=6.8, color="0.25")

    png = os.path.join(FIGS, "fig_signal_confusion.png")
    pdf = os.path.join(FIGS, "fig_signal_confusion.pdf")
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    print("saved:", png)

    with open(os.path.join(FIGS, "fig_signal_confusion_info.txt"),
              "w", encoding="utf-8", newline="\n") as f:
        f.write("metric: mean envelope over Pg +/-%.1f s, band %.1f-%.1f Hz\n"
                % (CEN_HALF, LO, HI))
        f.write("quiet reference: same file, t-2h, same window length\n")
        f.write("no per-trace normalisation (common absolute scale)\n")
        f.write("events scanned: %d\n" % len(rows))
        f.write("ratio median: %.4f  p10 %.4f  p90 %.4f\n"
                % (med, np.percentile(ratios, 10), np.percentile(ratios, 90)))
        f.write("picked event: %s  Pg UTC %s\n" % (pick["eid"], pick["t"]))
        f.write("picked ratio: %.4f\n" % pick["ratio"])
        f.write("file: %s\n" % os.path.basename(pick["path"]))
        f.write("sampling rate: %.1f Hz\n" % sr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

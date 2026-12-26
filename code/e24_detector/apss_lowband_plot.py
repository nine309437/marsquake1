# -*- coding: utf-8 -*-
"""换指标版结果图：低频相干分布 + 30 分钟频率分辨相干（三分量正对照）。"""

import os
import csv
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import read, UTCDateTime
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from apss_range import fetch_rows, sol_of

BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
RAW = os.path.join(BASE, "data", "raw", "insight")
FIG = os.path.join(BASE, "figs", "apss_lowband.png")
IN = os.path.join(PROC, "apss_lowband.csv")

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.facecolor": "white"})


def spectrum():
    t0 = UTCDateTime("2019-07-26T15:00:00"); dur = 1800
    st = read(os.path.join(RAW, "XB.ELYSE.02.BH.20190726.mseed"))
    st.merge(method=1, fill_value="interpolate")
    seg = st.slice(t0, t0 + dur, nearest_sample=True)
    ts = float(seg[0].stats.starttime.timestamp)
    w = fetch_rows(sol_of(ts), ts - 2, ts + dur + 2)
    if w is None:
        return None
    tp = np.array([a[0] for a in w]); pv = np.array([a[1] for a in w])
    grid = np.arange(ts, ts + dur, 0.1)
    p = np.interp(grid, tp, pv)
    res = {}
    for comp in ("U", "V", "W"):
        x = np.asarray(seg.select(component=comp)[0].data, dtype=float)
        xb = signal.sosfiltfilt(signal.butter(4, [0.01, 0.5], btype="bandpass",
                                              fs=20.0, output="sos"), x)
        s = np.interp(grid, ts + np.arange(len(xb)) / 20.0, xb)
        f, C = signal.coherence(s - s.mean(), p - p.mean(), fs=10, nperseg=1024)
        res[comp] = (f, C)
    return res


def main():
    rows = [r for r in csv.DictReader(open(IN, encoding="utf-8")) if r["lowband_coherence"].strip()]
    pos = np.array([float(r["lowband_coherence"]) for r in rows if r["kind"] == "pos"])
    fa = np.array([float(r["lowband_coherence"]) for r in rows if r["kind"] == "fa"])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    ax = axes[0]
    bp = ax.boxplot([pos, fa], tick_labels=["事件 (n=%d)" % len(pos), "虚警 (n=%d)" % len(fa)],
                    patch_artist=True, widths=0.5)
    for patch, c in zip(bp["boxes"], ["#C44E52", "#4C72B0"]):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    rng = np.random.default_rng(1)
    for i, v in enumerate([pos, fa]):
        ax.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color="k", alpha=0.45, zorder=3)
    ax.axhline(0.6, color="crimson", ls="--", lw=1.1)
    ax.axhline(0.4, color="gray", ls=":", lw=1.1)
    ax.text(1.55, 0.62, "判据：虚警 >0.6", color="crimson", fontsize=8)
    ax.text(1.55, 0.42, "事件 <0.4", color="gray", fontsize=8)
    ax.set_ylabel("0.02–0.3 Hz 地震与气压相干")
    ax.set_title("A. 换指标后仍无区分（中位 %.3f vs %.3f）" % (np.median(pos), np.median(fa)), fontsize=10)
    ax.set_ylim(0, 1); ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    res = spectrum()
    if res:
        for comp, c in zip(("U", "V", "W"), ["#C44E52", "#55A868", "#4C72B0"]):
            f, C = res[comp]
            m = (f >= 0.01) & (f <= 0.5)
            ax.semilogx(f[m], C[m], lw=1.2, color=c, label=comp)
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_xlabel("频率 / Hz"); ax.set_ylabel("相干")
    ax.set_title("B. 30 分钟正对照：三分量与气压在 0.02–0.3 Hz 几乎不相干", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both"); ax.set_ylim(0, 1)

    fig.suptitle("管线一（换指标）：低频倾斜通道仍无法区分事件与虚警", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG, dpi=300, bbox_inches="tight")
    fig.savefig(FIG.replace(".png", ".pdf"), bbox_inches="tight")
    print("pos n=%d 中位 %.3f | fa n=%d 中位 %.3f" % (len(pos), np.median(pos), len(fa), np.median(fa)))
    print("fig ->", FIG)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""A 步骤：把目录事件的窗口画出来，肉眼确认 Pg 是否对应能量起跳。

一张图判定「时间对齐是否错」：若 Pg 竖线正好落在波形起跳处，对齐没问题；
若起跳明显在别处，说明窗口/时间对错了。

输出：figs/e1_event_windows.png
"""

import sys
import os
import csv
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import read, UTCDateTime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import picking_lib as L

# 中文字体
for f in ("Microsoft YaHei", "SimHei", "DejaVu Sans"):
    try:
        matplotlib.font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")
FIGS = os.path.join(BASE, "figs")
os.makedirs(FIGS, exist_ok=True)

BEFORE, AFTER = 20.0, 40.0


def main():
    cat = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] in ("Pg", "Sg"):
                cat.setdefault(r["event_id"], {})[r["phase"]] = UTCDateTime(r["time"])

    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))

    picked = []
    for eid, ph in sorted(cat.items()):
        if "Pg" not in ph:
            continue
        for p, t0, t1 in spans:
            if t0 <= ph["Pg"] <= t1:
                picked.append((eid, ph, p))
                break
    # 取前 6 个事件
    picked = picked[:6]

    fig, axes = plt.subplots(len(picked), 1, figsize=(11, 2.2 * len(picked)), sharex=False)
    if len(picked) == 1:
        axes = [axes]

    for ax, (eid, ph, path) in zip(axes, picked):
        pg = ph["Pg"]
        st = read(path).slice(pg - BEFORE, pg + AFTER)
        st = L.rename_zne(st)
        for tr in st:
            tr.detrend("demean")
            tr.detrend("linear")
            tr.filter("highpass", freq=0.5, corners=4, zerophase=True)
        st.resample(100.0)
        t0 = min(tr.stats.starttime for tr in st)
        z = st.select(component="Z")[0]
        x = z.data.astype(float)
        tt = np.arange(len(x)) / z.stats.sampling_rate + (t0 - pg)

        ax.plot(tt, x, lw=0.6, color="black")
        ax.axvline(0, color="red", lw=1.2, label="目录 Pg")
        if "Sg" in ph:
            ax.axvline(float(ph["Sg"] - pg), color="tab:blue", lw=1.2, ls="--", label="目录 Sg")
        ax.set_ylabel(eid.replace("mqs", ""), fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        if ax is axes[0]:
            ax.legend(fontsize=7, loc="upper right")

    axes[-1].set_xlabel("相对目录 Pg 的时间（秒）　0 = MQS 标注的 Pg 到时", fontsize=9)
    fig.suptitle("InSight ELYSE 事件窗（0.5 Hz 高通，垂直分量）——红竖线是目录 Pg",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(FIGS, "e1_event_windows.png")
    fig.savefig(out, dpi=150)
    print("已保存:", out, "事件数:", len(picked))

    # 顺带量化：Pg 前后 2 s 的能量比
    print("\n%-12s %10s %10s" % ("event", "Pg前2s能量", "Pg后2s能量"))
    for eid, ph, path in picked:
        pg = ph["Pg"]
        st = L.rename_zne(read(path).slice(pg - 10, pg + 10))
        for tr in st:
            tr.detrend("demean"); tr.detrend("linear")
            tr.filter("highpass", freq=0.5, corners=4, zerophase=True)
        z = st.select(component="Z")[0]
        sr = z.stats.sampling_rate
        x = z.data.astype(float)
        n = int(10 * sr)
        e1 = float(np.mean(x[max(0, n - int(2*sr)):n] ** 2))
        e2 = float(np.mean(x[n:n + int(2*sr)] ** 2))
        print("%-12s %10.3e %10.3e   比值 %.2f" % (eid, e1, e2, e2 / max(e1, 1e-30)))


if __name__ == "__main__":
    main()

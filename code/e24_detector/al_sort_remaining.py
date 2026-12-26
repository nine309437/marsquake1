# -*- coding: utf-8 -*-
"""把剩余未标注的不确定窗按"带内/邻带能量比"降序排好，出图 + 标注单。

带内/邻带比 R = RMS(2.2–2.6 Hz) / sqrt(RMS(1.6–2.0)·RMS(2.8–3.4))。
参考：S0235b 尾波窗 R=1.32，安静窗 R=0.52；R 越大越"像事件"。

输出：
  data/processed/label_sheet_sorted.csv   按 R 降序的标注单（只含有 R 的窗）
  figs/uncertain_sorted.png|.pdf          同序目检图（每格标 #id 与 R）
"""

import os
import sys
import csv
import math
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from scipy import signal
from obspy import read, UTCDateTime

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.facecolor": "white"})

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
RAW = os.path.join(BASE, "data", "raw", "insight")
LAB = os.path.join(PROC, "human_labels.csv")
OUT_CSV = os.path.join(PROC, "label_sheet_sorted.csv")
OUT_PNG = os.path.join(BASE, "figs", "uncertain_sorted.png")

FS, N = 20.0, 1200


def bp(x, f1, f2, order=4):
    return signal.sosfiltfilt(signal.butter(order, [f1, f2], btype="bandpass",
                                            fs=FS, output="sos"), x)


def features(fn, t0, comp="U"):
    st = read(os.path.join(RAW, fn)); st.merge(method=1, fill_value="interpolate")
    seg = st.slice(UTCDateTime(t0), UTCDateTime(t0) + 60, nearest_sample=True)
    x = np.asarray(seg.select(component=comp)[0].data, dtype=float)[:N]
    if len(x) < N:
        x = np.pad(x, (0, N - len(x)), mode="edge")
    x = x - np.median(x)
    inb = np.sqrt(np.mean(bp(x, 2.2, 2.6) ** 2))
    c1 = np.sqrt(np.mean(bp(x, 1.6, 2.0) ** 2))
    c2 = np.sqrt(np.mean(bp(x, 2.8, 3.4) ** 2))
    lf = np.sqrt(np.mean(bp(x, 0.02, 0.3) ** 2))
    return x, inb / (np.sqrt(c1 * c2) + 1e-12), lf


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    rows = list(csv.DictReader(open(LAB, encoding="utf-8-sig")))
    todo = [r for r in rows if not r["label"].strip()]
    print("未标注 %d 窗，开始算带内/邻带比" % len(todo), flush=True)

    rec = []
    for r in todo:
        x, R, lf = features(r["file"], r["t0_iso"])
        rec.append(dict(r, R=R, lf_calc=lf, x=x))
        print("  #%s R=%.2f lf=%.1f" % (r["id"], R, lf), flush=True)
    rec.sort(key=lambda z: -z["R"])

    with open(OUT_CSV, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["rank", "id", "file", "t0_iso", "sol", "p_event", "lf_rms",
                    "band_ratio", "label", "note"])
        for k, r in enumerate(rec):
            w.writerow([k + 1, r["id"], r["file"], r["t0_iso"], r["sol"], r["p_event"],
                        "%.2f" % r["lf_calc"], "%.2f" % r["R"], "", ""])

    n = len(rec)
    ncol = 8
    nrow = math.ceil(n / ncol)
    fig = plt.figure(figsize=(2.55 * ncol, 3.15 * nrow))
    gs = gridspec.GridSpec(nrow, ncol, figure=fig, hspace=0.45, wspace=0.10,
                           left=0.02, right=0.99, top=0.92, bottom=0.02)
    t = np.arange(N) / FS
    for k, r in enumerate(rec):
        rr, cc = divmod(k, ncol)
        cell = gs[rr, cc].subgridspec(2, 1, height_ratios=[1.0, 1.1], hspace=0.05)
        ax1 = fig.add_subplot(cell[0]); ax2 = fig.add_subplot(cell[1])
        x = r["x"]
        mad = 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-12
        ax1.plot(t, np.clip(x / (4 * mad), -1, 1), lw=0.45, color="#1a1a1a")
        env = np.abs(signal.hilbert(bp(x, 2.2, 2.6)))
        e = env / (env.max() + 1e-12) * 0.55
        ax1.fill_between(t, -e, e, color="#d62728", alpha=0.22, lw=0)
        ax1.plot(t, e, lw=0.5, color="#d62728")
        ax1.set_xlim(0, 60); ax1.set_ylim(-1.05, 1.05)
        ax1.set_xticks([]); ax1.set_yticks([])
        ax1.set_title("R%d  #%s  R=%.2f" % (k + 1, r["id"], r["R"]), fontsize=9, pad=1)

        f, tt, S = signal.spectrogram(x, fs=FS, nperseg=256, noverlap=224, window="hann",
                                      detrend="constant", scaling="density")
        keep = f <= 10
        f, S = f[keep], S[keep]
        Sdb = 10 * np.log10(S + 1e-20)
        lo, hi = np.percentile(Sdb, 5), np.percentile(Sdb, 99.5)
        ax2.pcolormesh(tt, f, Sdb, shading="gouraud", cmap="magma", vmin=lo, vmax=hi,
                       rasterized=True)
        ax2.axhline(2.4, color="w", ls="--", lw=0.4, alpha=0.9)
        ax2.set_xlim(0, 60); ax2.set_ylim(0, 10)
        ax2.set_xticks([]); ax2.set_yticks([])

    fig.suptitle("剩余 %d 个不确定窗，按带内/邻带能量比 R 降序（R 越大越像事件；参考：S0235b=1.32，安静=0.52）"
                 % n, fontsize=12)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    print("排序单 ->", OUT_CSV)
    print("图 ->", OUT_PNG)
    print("R 范围 %.2f–%.2f，前 10 个：%s"
          % (rec[-1]["R"], rec[0]["R"], ", ".join("#%s(%.2f)" % (r["id"], r["R"]) for r in rec[:10])))


if __name__ == "__main__":
    main()


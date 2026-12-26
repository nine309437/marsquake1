# -*- coding: utf-8 -*-
"""把用户的人工标签写入 human_labels.csv，并对 #35 做与 #15/#16/#25/#29/#36 同标准的复核。

标签（2026-12-13 用户更正，第二次「16」为笔误，实为 35）：
  event : 15, 16, 29, 36
  unsure: 25, 35
其余 44 行保持空白。

复核指标：低频 RMS、2.4 Hz 包络峰后/峰前、带内/邻带能量比、最近 MQS 到时差。
输出：figs/al_recheck_6.png|.pdf、data/processed/al_recheck_6.csv
"""

import os
import sys
import csv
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
ARR = os.path.join(PROC, "v14", "mqs_arrivals.csv")
OUT_PNG = os.path.join(BASE, "figs", "al_recheck_6.png")
OUT_CSV = os.path.join(PROC, "al_recheck_6.csv")

LABELS = {15: "event", 16: "event", 29: "event", 36: "event",
          25: "unsure", 35: "unsure"}
CHECK = [15, 16, 29, 36, 25, 35]
FS, N = 20.0, 1200


def bp(x, f1, f2, order=4):
    return signal.sosfiltfilt(signal.butter(order, [f1, f2], btype="bandpass",
                                            fs=FS, output="sos"), x)


def reload_rows():
    with open(LAB, encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        return rows, rd.fieldnames


def save_rows(rows, fields):
    with open(LAB, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    rows, fields = reload_rows()
    n_set = 0
    for r in rows:
        i = int(r["id"])
        if i in LABELS:
            r["label"] = LABELS[i]
            r["note"] = "用户人工标注 2026-12-13"
            n_set += 1
    save_rows(rows, fields)
    print("已写入标签 %d 行：%s" % (n_set, LABELS), flush=True)

    arr = []
    for r in csv.DictReader(open(ARR, encoding="utf-8-sig")):
        arr.append((r["event_id"], r["phase"], float(UTCDateTime(r["time"]).timestamp)))
    arr.sort(key=lambda z: z[2])
    at = np.array([a[2] for a in arr])

    by_id = {int(r["id"]): r for r in rows}
    out, data = [], []
    for i in CHECK:
        r = by_id[i]
        t0 = UTCDateTime(r["t0_iso"]); ts = float(t0.timestamp)
        st = read(os.path.join(RAW, r["file"])); st.merge(method=1, fill_value="interpolate")
        x = np.asarray(st.slice(t0, t0 + 60, nearest_sample=True)
                       .select(component="U")[0].data, dtype=float)[:N]
        if len(x) < N:
            x = np.pad(x, (0, N - len(x)), mode="edge")
        x = x - np.median(x)
        b = bp(x, 2.2, 2.6)
        env = np.abs(signal.hilbert(b))
        k = int(np.argmax(env))
        pre = env[max(0, k - 200):k].mean() if k > 20 else env[:max(k, 1)].mean()
        post = env[k:k + 400].mean()
        lf = np.sqrt(np.mean(bp(x, 0.02, 0.3) ** 2))
        inb = np.sqrt(np.mean(b ** 2))
        c1 = np.sqrt(np.mean(bp(x, 1.6, 2.0) ** 2))
        c2 = np.sqrt(np.mean(bp(x, 2.8, 3.4) ** 2))
        ratio = inb / (np.sqrt(c1 * c2) + 1e-12)
        j = int(np.searchsorted(at, ts))
        cand = [(abs(at[m] - ts), m) for m in (j - 1, j, j + 1) if 0 <= m < len(at)]
        dmin, m = min(cand)
        out.append((i, r["label"], r["t0_iso"], "%.1f" % lf, "%.2f" % (post / (pre + 1e-12)),
                    "%.2f" % ratio, "%.0f" % (at[m] - ts), arr[m][0], arr[m][1]))
        data.append((i, r["label"], x, env, t0))

    with open(OUT_CSV, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "t0_iso", "lf_rms", "env_post/pre", "band_ratio",
                    "nearest_arrival_dt_s", "event_id", "phase"])
        w.writerows(out)
    for o in out:
        print("#%-2d %-6s lf=%-7s post/pre=%-5s 带内/邻带=%-5s 最近到时 %s s"
              % (o[0], o[1], o[3], o[4], o[5], o[6]), flush=True)

    fig = plt.figure(figsize=(16, 15))
    gs = gridspec.GridSpec(len(CHECK), 2, figure=fig, width_ratios=[1.15, 1],
                           hspace=0.45, wspace=0.12, left=0.06, right=0.98,
                           top=0.93, bottom=0.04)
    t = np.arange(N) / FS
    for row, (i, lab, x, env, t0) in enumerate(data):
        ax1 = fig.add_subplot(gs[row, 0]); ax2 = fig.add_subplot(gs[row, 1])
        mad = 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-12
        ax1.plot(t, np.clip(x / (4.0 * mad), -1, 1), lw=0.6, color="#1a1a1a")
        e = env / (env.max() + 1e-12) * 0.55
        ax1.fill_between(t, -e, e, color="#d62728", alpha=0.25, lw=0)
        ax1.plot(t, e, lw=0.8, color="#d62728")
        ax1.set_xlim(0, 60); ax1.set_ylim(-1.05, 1.05); ax1.set_yticks([])
        ax1.set_title("#%d  label=%s  %s" % (i, lab, str(t0)[:19]), fontsize=9)
        f, tt, S = signal.spectrogram(x, fs=FS, nperseg=256, noverlap=224, window="hann",
                                      detrend="constant", scaling="density")
        keep = f <= 10
        f, S = f[keep], S[keep]
        Sdb = 10 * np.log10(S + 1e-20)
        lo, hi = np.percentile(Sdb, 5), np.percentile(Sdb, 99.5)
        ax2.pcolormesh(tt, f, Sdb, shading="gouraud", cmap="magma", vmin=lo, vmax=hi,
                       rasterized=True)
        ax2.axhline(2.4, color="w", ls="--", lw=0.8)
        ax2.set_xlim(0, 60); ax2.set_ylim(0, 10)
        ax2.set_yticks([0, 2.4, 5, 10]); ax2.set_yticklabels(["0", "2.4", "5", "10"])
        ax2.set_ylabel("Hz", fontsize=7)
        if row == len(CHECK) - 1:
            ax1.set_xlabel("时间 / s"); ax2.set_xlabel("时间 / s")

    fig.suptitle("人工标签窗复核（event: #15 #16 #29 #36；unsure: #25 #35）\n"
                 "黑=波形（1.4826·MAD 标定），红=2.2–2.6 Hz 包络，下排 0–10 Hz 时频", fontsize=12)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    print("fig ->", OUT_PNG)


if __name__ == "__main__":
    main()


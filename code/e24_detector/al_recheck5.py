# -*- coding: utf-8 -*-
"""复核用户标出的 5 个不确定窗（#15 #16 #25 #29 #36）。

输出：figs/al_recheck_5.png|.pdf、data/processed/al_recheck_5.csv

每个窗给三条证据：
  1) 波形 + 2.2–2.6 Hz 包络（看有无"峰—衰减"）
  2) 0–10 Hz 时频（看是横带还是竖柱）
  3) 与 MQS v14 目录中最近到时的时差（事件窗应落在某个到时 ±120 s 内）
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
OUT_PNG = os.path.join(BASE, "figs", "al_recheck_5.png")
OUT_CSV = os.path.join(PROC, "al_recheck_5.csv")

IDS = [15, 16, 25, 29, 36]
FS, N = 20.0, 1200


def bp(x, f1, f2, order=4):
    return signal.sosfiltfilt(signal.butter(order, [f1, f2], btype="bandpass",
                                            fs=FS, output="sos"), x)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    rows = {int(r["id"]): r for r in csv.DictReader(open(LAB, encoding="utf-8-sig"))}
    arr = []
    for r in csv.DictReader(open(ARR, encoding="utf-8-sig")):
        arr.append((r["event_id"], r["phase"], float(UTCDateTime(r["time"]).timestamp)))
    arr.sort(key=lambda z: z[2])
    at = np.array([a[2] for a in arr])

    out = []
    data = []
    for i in IDS:
        r = rows[i]
        t0 = UTCDateTime(r["t0_iso"])
        ts = float(t0.timestamp)
        st = read(os.path.join(RAW, r["file"]))
        st.merge(method=1, fill_value="interpolate")
        seg = st.slice(t0, t0 + 60, nearest_sample=True)
        x = np.asarray(seg.select(component="U")[0].data, dtype=np.float64)[:N]
        if len(x) < N:
            x = np.pad(x, (0, N - len(x)), mode="edge")
        b = bp(x, 2.2, 2.6)
        env = np.abs(signal.hilbert(b))
        # 峰—衰减比：峰值后 20 s 平均 / 峰前 10 s 平均
        k = int(np.argmax(env))
        pre = env[max(0, k - 200):k].mean() if k > 20 else env[:k].mean()
        post = env[k:k + 400].mean()
        lf = np.sqrt(np.mean(bp(x, 0.02, 0.3) ** 2))
        # 最近到时
        j = int(np.searchsorted(at, ts))
        cand = [(abs(at[m] - ts), m) for m in (j - 1, j, j + 1) if 0 <= m < len(at)]
        dmin, m = min(cand)
        eid, phase, tt = arr[m]
        out.append((i, r["file"], r["t0_iso"], r["sol"], r["p_event"],
                    "%.4f" % lf, "%.3f" % (post / (pre + 1e-12)),
                    "%.1f" % (at[m] - ts), eid, phase))
        data.append((i, x, env, t0))

    with open(OUT_CSV, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["id", "file", "t0_iso", "sol", "p_event", "lf_rms",
                    "env_post/pre", "nearest_arrival_dt_s", "event_id", "phase"])
        w.writerows(out)
    print("\n".join("%s  lf=%s  post/pre=%s  最近到时 %s s  %s %s" % (o[0], o[5], o[6], o[7], o[8], o[9])
                    for o in out), flush=True)

    fig = plt.figure(figsize=(16, 13))
    gs = gridspec.GridSpec(len(IDS), 2, figure=fig, width_ratios=[1.15, 1],
                           hspace=0.42, wspace=0.12, left=0.06, right=0.98, top=0.92, bottom=0.05)
    t = np.arange(N) / FS
    for row, (i, x, env, t0) in enumerate(data):
        ax1 = fig.add_subplot(gs[row, 0]); ax2 = fig.add_subplot(gs[row, 1])
        mad = 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-12
        xr = np.clip((x - np.median(x)) / (4.0 * mad), -1, 1)
        ax1.plot(t, xr, lw=0.6, color="#1a1a1a")
        e = env / (env.max() + 1e-12) * 0.55
        ax1.fill_between(t, -e, e, color="#d62728", alpha=0.25, lw=0)
        ax1.plot(t, e, lw=0.8, color="#d62728")
        ax1.set_xlim(0, 60); ax1.set_ylim(-1.05, 1.05); ax1.set_yticks([])
        ax1.set_title("#%d  %s  sol %s" % (i, str(t0)[:19], [o for o in out if o[0] == i][0][3]),
                      fontsize=9)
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
        if row == len(IDS) - 1:
            ax1.set_xlabel("时间 / s"); ax2.set_xlabel("时间 / s")

    fig.suptitle("复核 5 个不确定窗：#15 #16 #25 #29 #36（黑=波形，红=2.4 Hz 包络，下排时频）",
                 fontsize=13)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    print("fig ->", OUT_PNG)


if __name__ == "__main__":
    main()




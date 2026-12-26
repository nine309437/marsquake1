# -*- coding: utf-8 -*-
"""E17b / L4：不依赖模型——MQS 的 Pg 究竟是「起始」还是「能量峰」？

为什么不用模型：
  E17 实测 PhaseNet 在火星弱事件上的 P 概率峰值中位数仅 0.0003，
  模型根本不响应，"模型峰 vs 目录峰"的偏移只是噪声里的 argmax，无法解释。
  所以改为用数据本身回答标签语义问题。

做法：
  对每个事件，取 0.5-2 Hz 垂直分量包络，在 Pg±10 s 内找包络极大值位置，
  算 envelope_peak - catalogue_Pg（记为 Δ）。
  同时给出 Pg 前后能量的爬升形状（Pg 前 2 s 与后 2 s 的包络比）。

判定：
  - Δ 若显著 > 0（目录 Pg 早于能量峰）→ Pg 标的是「起始」，模型若选能量峰会系统性偏晚；
  - Δ 若 ≈ 0 → Pg 就是能量峰，两者同义；
  - 同时看 Δ 的离散度：若 IQR 与中位数同量级，"系统性偏移"不成立，只是各自随机。

控制台只输出 ASCII。
"""

import os
import csv
import glob
import numpy as np
from scipy.stats import wilcoxon
from scipy.signal import butter, filtfilt, hilbert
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

SR_NATIVE = 20.0
PRE, POST = 20.0, 40.0
SEARCH = 10.0
BAND = (0.5, 2.0)
NMAX = 300


def bp(x, sr, lo=BAND[0], hi=BAND[1]):
    ny = sr / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def env(x, sr, smooth=0.5):
    e = np.abs(hilbert(x))
    k = max(1, int(smooth * sr))
    return np.convolve(e, np.ones(k) / k, mode="same")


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


def z_trace(path, t0):
    st = read(path, starttime=t0, endtime=t0 + PRE + POST)
    for tr in st:
        if tr.stats.channel[-1] in ("Z", "U"):
            d = tr.data.astype(np.float64)
            d = d - np.polyval(np.polyfit(np.arange(len(d)), d, 1),
                               np.arange(len(d)))
            return d, float(tr.stats.sampling_rate), tr.stats.starttime
    return None, None, None


def main():
    print("=== L4b: is catalogue Pg an onset or an energy peak? ===")
    pg = load_pg()
    sp = spans()
    cand = []
    for eid, t in sorted(pg.items()):
        for p, s, e in sp:
            if s <= t - PRE and t + POST <= e:
                cand.append((eid, t, p))
                break
    print("candidates:", len(cand))

    rows = []
    for eid, t, path in cand[:NMAX]:
        d, sr, t0 = z_trace(path, t - PRE)
        if d is None or sr is None:
            continue
        c0 = int((t - t0) * sr)
        e = env(bp(d, sr), sr)
        lo = max(0, c0 - int(SEARCH * sr))
        hi = min(len(e), c0 + int(SEARCH * sr))
        if hi - lo < 10:
            continue
        idx = lo + int(np.argmax(e[lo:hi]))
        delta = (idx - c0) / sr
        # Pg 前后的能量爬升比（后 2 s / 前 2 s）
        w = int(2 * sr)
        pre = np.mean(e[max(0, c0 - w):c0]) if c0 - w >= 0 else np.nan
        post = np.mean(e[c0:c0 + w]) if c0 + w < len(e) else np.nan
        rise = post / pre if (pre and np.isfinite(pre) and pre > 0) else np.nan
        rows.append(dict(eid=eid, delta=delta, rise=rise, sr=sr))
        if len(rows) % 50 == 0:
            print("  ok", len(rows))

    if not rows:
        print("no results")
        return 1

    dlt = np.array([r["delta"] for r in rows])
    rise = np.array([r["rise"] for r in rows])
    print("\nn = %d" % len(rows))
    print("delta (envelope peak - Pg): median %+.3f s  IQR [%.3f, %.3f]"
          % (np.median(dlt), np.percentile(dlt, 25), np.percentile(dlt, 75)))
    print("  |delta| <= 0.5 s : %.1f%%"
          % (100.0 * np.mean(np.abs(dlt) <= 0.5)))
    print("  |delta| <= 2.0 s : %.1f%%"
          % (100.0 * np.mean(np.abs(dlt) <= 2.0)))
    print("rise (post2s/pre2s): median %.2f  p10 %.2f  p90 %.2f"
          % (np.nanmedian(rise), np.nanpercentile(rise, 10),
             np.nanpercentile(rise, 90)))

    nz = dlt[dlt != 0]
    if len(nz) >= 10:
        stat, pval = wilcoxon(nz)
        print("Wilcoxon delta != 0: p = %.4f" % pval)
    else:
        pval = float("nan")

    med = float(np.median(dlt))
    iqr = float(np.percentile(dlt, 75) - np.percentile(dlt, 25))
    if abs(med) < 0.5 and (not np.isfinite(pval) or pval > 0.05):
        verdict = ("Pg and energy peak COINCIDE (no systematic semantic "
                   "difference)")
    elif abs(med) >= 0.5 and np.isfinite(pval) and pval <= 0.05 and iqr < 2 * abs(med):
        verdict = "SYSTEMATIC OFFSET: Pg is an onset, energy peak comes later"
    else:
        verdict = ("NO CONSISTENT SEMANTIC OFFSET: median small or scatter "
                   "comparable to offset")
    print("verdict:", verdict)

    with open(os.path.join(PROC, "e17b_l4_onset.csv"), "w", encoding="utf-8",
              newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["eid", "delta", "rise", "sr"])
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax[0].hist(dlt, bins=30, color="0.6", edgecolor="k", lw=0.4)
    ax[0].axvline(0, color="k", lw=1.0)
    ax[0].axvline(med, color="C3", lw=1.0, ls="--")
    ax[0].set_xlabel("envelope peak minus catalogue Pg (s)")
    ax[0].set_ylabel("events")
    ax[0].set_title("(a)  offset distribution (n=%d)" % len(rows),
                    fontsize=8, loc="left")
    ax[1].hist(np.log10(np.clip(rise, 1e-3, None)), bins=30, color="C0",
               alpha=0.8, edgecolor="k", lw=0.4)
    ax[1].axvline(0, color="k", lw=1.0)
    ax[1].set_xlabel("log10( energy after Pg / before Pg, 2 s each )")
    ax[1].set_ylabel("events")
    ax[1].set_title("(b)  energy step at the catalogue pick",
                    fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_l4_onset.png"), dpi=200)
    print("saved figs/fig_l4_onset.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

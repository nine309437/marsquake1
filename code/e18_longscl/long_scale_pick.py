# -*- coding: utf-8 -*-
"""E18：长窗累积能量特征能否在「单个事件内」把真 Pg 挑出来？

动机：
  E17d 证明 Pg 处存在 10–30 s 尺度的能量抬升（2–6 Hz，30 s 时 +12%，p=1.5e-11）。
  但"群体上显著"不等于"单事件可判别"。本脚本直接测后者。

做法（单事件内比较）：
  每事件取 Pg-180 .. Pg+180 的 6 分钟窗，在 2–6 Hz 上算包络。
  定义候选位置上的特征
      rise(W, c) = mean(env[c, c+W]) / mean(env[c-W, c])
  在窗口内取 20 个"对照时刻"（避开 Pg±40 s），与真 Pg 一起共 21 个位置，
  看真 Pg 的特征值排第几。
  若特征有判别力，真 Pg 应显著偏向第 1 名；随机则约 1/21 = 4.8%。

同时测 1 s / 8 s / 30 s 三种窗长：
  若"错的时间尺度"假设成立，短窗应接近随机，30 s 应明显优于随机。

输出：data/processed/e18_longwindow.csv、figs/fig_e18_rank.png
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
PROC = os.path.join(HERE, "data", "processed")
FIGS = os.path.join(HERE, "figs")

HALF = 180.0               # 窗口 Pg-180 .. Pg+180
BAND = (2.0, 6.0)
WINS = [1.0, 8.0, 30.0]
GUARD = 40.0               # 对照时刻必须离 Pg 至少 40 s
NCTRL = 20
NMAX = 150
seed = 0


def bp(x, sr, lo=BAND[0], hi=BAND[1]):
    ny = sr / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def env(x, sr, smooth=0.5):
    e = np.abs(hilbert(x))
    k = max(1, int(smooth * sr))
    return np.convolve(e, np.ones(k) / k, mode="same")


def rise(e, c, W, sr):
    k = int(W * sr)
    if c - k < 0 or c + k >= len(e):
        return np.nan
    a = np.mean(e[c:c + k])
    b = np.mean(e[c - k:c])
    if b <= 0:
        return np.nan
    return a / b


def ztrace(path, t0, dur):
    st = read(path, starttime=t0, endtime=t0 + dur)
    for tr in st:
        if tr.stats.channel[-1] in ("Z", "U"):
            d = tr.data.astype(np.float64)
            d = d - np.polyval(np.polyfit(np.arange(len(d)), d, 1),
                               np.arange(len(d)))
            return d, float(tr.stats.sampling_rate), tr.stats.starttime
    return None, None, None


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
    rng = np.random.default_rng(seed)
    print("=== E18: single-event discrimination with long-window features ===")
    pg = load_pg()
    sp = spans()
    dur = 2 * HALF
    cand = []
    for eid, t in sorted(pg.items()):
        for p, s, e in sp:
            if s <= t - HALF and t + HALF <= e:
                cand.append((eid, t, p))
                break
    print("candidates with 6-min room:", len(cand))

    rows = []
    n = 0
    for eid, t, path in cand[:NMAX]:
        d, sr, t0 = ztrace(path, t - HALF, dur)
        if d is None:
            continue
        e = env(bp(d, sr), sr)
        c_true = int((t - t0) * sr)
        maxw = max(WINS)
        # 对照时刻：窗口内、离 Pg 至少 GUARD、且不越界
        lo = int(maxw * sr)
        hi = len(e) - int(maxw * sr) - 1
        pool = [c for c in range(lo, hi)
                if abs(c - c_true) > int(GUARD * sr)]
        if len(pool) < NCTRL:
            continue
        pick = rng.choice(pool, size=NCTRL, replace=False)
        pos = [c_true] + list(pick)
        rec = dict(eid=eid)
        ok = True
        for W in WINS:
            vals = np.array([rise(e, c, W, sr) for c in pos])
            if not np.all(np.isfinite(vals)):
                ok = False
                break
            # 排名：1 = 最大
            rank = int(1 + np.sum(vals[1:] > vals[0]))
            rec["rank_%gs" % W] = rank
            rec["val_%gs" % W] = float(vals[0])
            rec["max_%gs" % W] = float(np.max(vals))
        if ok:
            rows.append(rec)
            n += 1
            if n % 20 == 0:
                print("  ok", n)

    print("\nn = %d   (chance top-1 = %.1f%%)"
          % (len(rows), 100.0 / (NCTRL + 1)))
    for W in WINS:
        r = np.array([x["rank_%gs" % W] for x in rows])
        top1 = 100.0 * np.mean(r == 1)
        top3 = 100.0 * np.mean(r <= 3)
        print("  W=%-5.0f top1 %5.1f%%   top3 %5.1f%%   median rank %.0f"
              % (W, top1, top3, np.median(r)))

    with open(os.path.join(PROC, "e18_longwindow.csv"), "w", encoding="utf-8",
              newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for W, c in zip(WINS, ("C0", "C2", "C3")):
        r = np.array([x["rank_%gs" % W] for x in rows])
        ax[0].hist(r, bins=np.arange(0.5, NCTRL + 1.5), alpha=0.55,
                   color=c, edgecolor="k", lw=0.3,
                   label="W=%g s" % W)
    ax[0].axhline(len(rows) / (NCTRL + 1), color="k", lw=0.9, ls="--")
    ax[0].text(NCTRL * 0.55, len(rows) / (NCTRL + 1) * 1.15,
               "chance level", fontsize=6.5)
    ax[0].set_xlabel("rank of the true Pg among 21 positions (1 = highest)")
    ax[0].set_ylabel("events")
    ax[0].legend(fontsize=6, frameon=False)
    ax[0].set_title("(a)  single-event ranking", fontsize=8, loc="left")

    xs = [1, 3, 5, 10, 21]
    for W, c in zip(WINS, ("C0", "C2", "C3")):
        r = np.array([x["rank_%gs" % W] for x in rows])
        ys = [100.0 * np.mean(r <= x) for x in xs]
        ax[1].plot(xs, ys, "o-", ms=3, lw=1.1, color=c, label="W=%g s" % W)
    ax[1].plot(xs, [100.0 * x / (NCTRL + 1) for x in xs], "k--", lw=0.9,
               label="chance")
    ax[1].set_xlabel("top-k")
    ax[1].set_ylabel("% of events with true Pg in top-k")
    ax[1].legend(fontsize=6, frameon=False)
    ax[1].set_title("(b)  cumulative hit rate", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_e18_rank.png"), dpi=200)
    print("saved figs/fig_e18_rank.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

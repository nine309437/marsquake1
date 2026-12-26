# -*- coding: utf-8 -*-
"""E18b：在同一批 STA/LTA 候选上，用 30 s 累积能量特征重排——公平对照。

为什么必须用同一批候选：
  E18 的对手是「同一窗口内的随机时刻」，把真 Pg 排到第 1 只需 35%，
  但 E4b 的对手是约 40 个「能量显著」的 STA/LTA 峰，难度高得多。
  两个数字不可直接比较。本脚本直接沿用 E4b 保存的候选（event_id, dt_s, is_pos），
  只把排序依据从 STA/LTA 换成 30 s 累积能量，其余完全不变。

做法：
  对每个事件读取足够长的窗口（Pg-120 .. Pg+120），在 2-6 Hz 上算包络；
  对每个候选算 rise(W) = mean(env[c,c+W]) / mean(env[c-W,c])；
  按 rise 降序排列，看「正样本候选」（is_pos=1，即落在真值容差内）排第几。
  与「按 f0（STA/LTA）排序」并列比较。

输出：data/processed/e18b_rank.csv、figs/fig_e18b.png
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

BAND = (2.0, 6.0)
WINS = [1.0, 8.0, 30.0]
HALF = 120.0
NMAX_EV = 150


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


def load_candidates():
    ev = {}
    with open(os.path.join(PROC, "e4b_candidates.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ev.setdefault(r["event_id"], []).append(
                dict(dt=float(r["dt_s"]), pos=int(r["is_pos"]),
                     f0=float(r["f0"])))
    return ev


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
    print("=== E18b: same candidates, long-window re-ranking ===")
    cands = load_candidates()
    pg = load_pg()
    sp = spans()
    print("events in e4b csv:", len(cands))

    ev_list = []
    for eid, cl in cands.items():
        if eid not in pg:
            continue
        t = pg[eid]
        npos = sum(c["pos"] for c in cl)
        if npos == 0:
            continue
        for p, s, e in sp:
            if s <= t - HALF and t + HALF <= e:
                ev_list.append((eid, t, p, cl))
                break
    print("events usable (has positive + waveform):", len(ev_list))
    if not ev_list:
        return 1

    rows = []
    n = 0
    for eid, t, path, cl in ev_list[:NMAX_EV]:
        d, sr, t0 = ztrace(path, t - HALF, 2 * HALF)
        if d is None:
            continue
        e = env(bp(d, sr), sr)
        dts = np.array([c["dt"] for c in cl])
        pos = np.array([c["pos"] for c in cl])
        f0 = np.array([c["f0"] for c in cl])
        idxs = [int((t - t0 + dt) * sr) for dt in dts]
        rec = dict(eid=eid, n_cand=len(dts), n_pos=int(pos.sum()))
        ok = True
        for W in WINS:
            vals = np.array([rise(e, c, W, sr) for c in idxs])
            if not np.all(np.isfinite(vals)):
                ok = False
                break
            # 正样本中得分最高者的名次
            order = np.argsort(-vals)
            ranks = np.empty(len(vals), dtype=int)
            ranks[order] = np.arange(1, len(vals) + 1)
            rec["rank_%gs" % W] = int(np.min(ranks[pos == 1]))
        if not ok:
            continue
        # 基线：按 STA/LTA（f0）排序
        order0 = np.argsort(-f0)
        ranks0 = np.empty(len(f0), dtype=int)
        ranks0[order0] = np.arange(1, len(f0) + 1)
        rec["rank_stalta"] = int(np.min(ranks0[pos == 1]))
        rows.append(rec)
        n += 1
        if n % 20 == 0:
            print("  ok", n)

    print("\nn = %d" % len(rows))
    nc = np.median([r["n_cand"] for r in rows])
    print("median candidates per event: %.0f  (chance top-1 = %.1f%%)"
          % (nc, 100.0 / nc))
    keys = ["rank_1s", "rank_8s", "rank_30s", "rank_stalta"]
    labels = ["rise 1 s", "rise 8 s", "rise 30 s", "STA/LTA (E4b baseline)"]
    print("\n%-24s %8s %8s %8s %8s" %
          ("ranker", "top1%", "top3%", "top5%", "med"))
    for k, lab in zip(keys, labels):
        r = np.array([x[k] for x in rows])
        print("%-24s %7.1f%% %7.1f%% %7.1f%% %7.0f"
              % (lab, 100.0 * np.mean(r == 1), 100.0 * np.mean(r <= 3),
                 100.0 * np.mean(r <= 5), np.median(r)))

    with open(os.path.join(PROC, "e18b_rank.csv"), "w", encoding="utf-8",
              newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    cols = ["C0", "C2", "C3", "0.45"]
    for k, lab, c in zip(keys, labels, cols):
        r = np.array([x[k] for x in rows])
        xs = [1, 2, 3, 5, 10, 20]
        ys = [100.0 * np.mean(r <= x) for x in xs]
        ax[0].plot(xs, ys, "o-", ms=3, lw=1.1, color=c, label=lab)
    ax[0].plot(xs, [100.0 * x / nc for x in xs], "k--", lw=0.9, label="chance")
    ax[0].set_xlabel("top-k")
    ax[0].set_ylabel("% of events (positive candidate in top-k)")
    ax[0].legend(fontsize=6, frameon=False)
    ax[0].set_title("(a)  cumulative hit rate", fontsize=8, loc="left")

    data = [np.array([x[k] for x in rows]) for k in keys]
    ax[1].boxplot(data, labels=["1 s", "8 s", "30 s", "STA/LTA"],
                  showfliers=False)
    ax[1].set_ylabel("rank of the positive candidate")
    ax[1].set_title("(b)  rank distribution (lower is better)",
                    fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_e18b.png"), dpi=200)
    print("saved figs/fig_e18b.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

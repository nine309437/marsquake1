# -*- coding: utf-8 -*-
"""E19：Sg 有没有 Pg 缺的那个能量台阶？

动机：
  E17d 证明 Pg 处没有台阶，只有 10–30 s 的缓慢抬升。
  但 MQS 目录同时给了 Sg。若 Sg 处存在台阶，则单台仍有一条路：
  先拾 S，再用 S−P 分布约束 P（E13 已给出 S−P 的量程 32–502 s）。

做法：
  与 E17d 完全相同的多频带 × 多尺度 rise 测量，唯一改动是把参考时刻从 Pg 换成 Sg。
  同时保留静窗对照与 Mann-Whitney 检验。

自检：
  合成台阶注入，确认度量有效（复用 E17d 的判据）。

控制台只输出 ASCII。
"""

import os
import csv
import glob
import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import mannwhitneyu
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

PRE, POST = 40.0, 60.0
WIN = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0]
BANDS = [("broadband", (0.05, None)),
         ("2-6", (2.0, 6.0)),
         ("6-10", (6.0, 10.0)),
         ("0.5-2", (0.5, 2.0))]
QUIET_DT = 2 * 3600.0
NMAX = 150


def filt(x, sr, spec):
    lo, hi = spec
    ny = sr / 2.0
    if hi is None:
        b, a = butter(4, lo / ny, btype="high")
    else:
        b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def env(x, sr, smooth=0.5):
    e = np.abs(hilbert(x))
    k = max(1, int(smooth * sr))
    return np.convolve(e, np.ones(k) / k, mode="same")


def rise_at(e, c, w, sr):
    k = int(w * sr)
    if c - k < 0 or c + k >= len(e):
        return np.nan
    pre = np.mean(e[c - k:c])
    post = np.mean(e[c:c + k])
    if pre <= 0:
        return np.nan
    return post / pre


def ztrace(path, t0, dur):
    st = read(path, starttime=t0, endtime=t0 + dur)
    for tr in st:
        if tr.stats.channel[-1] in ("Z", "U"):
            d = tr.data.astype(np.float64)
            d = d - np.polyval(np.polyfit(np.arange(len(d)), d, 1),
                               np.arange(len(d)))
            return d, float(tr.stats.sampling_rate), tr.stats.starttime
    return None, None, None


def self_test(sr=20.0):
    rng = np.random.default_rng(0)
    n = int(100 * sr)
    x = rng.normal(0, 1, n)
    c = n // 2
    res = {}
    for name, spec in BANDS:
        vals = []
        for R in (1.0, 2.0, 10.0):
            y = x.copy()
            y[c:] *= R
            e = env(filt(y, sr, spec), sr)
            vals.append(float(rise_at(e, c, 2.0, sr)))
        res[name] = vals
    ok = all(v[2] >= 3.0 * max(v[0], 1e-9) for v in res.values())
    for k, v in res.items():
        print("  %-10s %s" % (k, " ".join("%.2f" % z for z in v)))
    return ok


def load_phase(phase):
    out = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == phase:
                t = UTCDateTime(r["time"])
                if r["event_id"] not in out or t < out[r["event_id"]]:
                    out[r["event_id"]] = t
    return out


def spans():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        if len(h):
            out.append((p, min(t.stats.starttime for t in h),
                        max(t.stats.endtime for t in h)))
    return out


def run_phase(phase, sp):
    pg = load_phase(phase)
    dur = PRE + POST
    cand = []
    for eid, t in sorted(pg.items()):
        for p, s, e in sp:
            if s <= t - QUIET_DT - PRE and t + POST <= e:
                cand.append((eid, t, p))
                break
    res = {b[0]: {w: {"ev": [], "q": []} for w in WIN} for b in BANDS}
    n = 0
    for eid, t, path in cand[:NMAX]:
        d, sr, t0 = ztrace(path, t - PRE, dur)
        dq, srq, tq0 = ztrace(path, t - QUIET_DT - PRE, dur)
        if d is None or dq is None:
            continue
        c = int((t - t0) * sr)
        cq = int((t - QUIET_DT - tq0) * srq)
        for name, spec in BANDS:
            e = env(filt(d, sr, spec), sr)
            eq = env(filt(dq, srq, spec), srq)
            for w in WIN:
                r = rise_at(e, c, w, sr)
                rq = rise_at(eq, cq, w, srq)
                if np.isfinite(r) and np.isfinite(rq):
                    res[name][w]["ev"].append(r)
                    res[name][w]["q"].append(rq)
        n += 1
        if n % 50 == 0:
            print("  ok", n)
    return res, n


def main():
    print("=== self-test ===")
    ok = self_test()
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    if not ok:
        return 1

    sp = spans()
    all_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharey=True)
    for pi, phase in enumerate(["Pg", "Sg"]):
        print("\n=== phase %s ===" % phase)
        res, n = run_phase(phase, sp)
        print("n = %d" % n)
        for name, _ in BANDS:
            print("  --- band %s ---" % name)
            for w in WIN:
                a = np.array(res[name][w]["ev"])
                b = np.array(res[name][w]["q"])
                if len(a) < 10:
                    continue
                try:
                    _, pv = mannwhitneyu(a, b, alternative="two-sided")
                except Exception:
                    pv = float("nan")
                star = " *" if (np.isfinite(pv) and pv < 1e-3) else \
                       (" ." if (np.isfinite(pv) and pv < 0.05) else "")
                print("    W=%-5.1f ev %6.3f  q %6.3f  ratio %5.3f  p %.2e%s"
                      % (w, np.median(a), np.median(b),
                         np.median(a) / max(np.median(b), 1e-9), pv, star))
                all_rows.append(dict(phase=phase, band=name, window_s=w,
                                     ev_med=float(np.median(a)),
                                     q_med=float(np.median(b)),
                                     ratio=float(np.median(a) /
                                                 max(np.median(b), 1e-9)),
                                     p=float(pv), n=len(a)))
        for name, _ in BANDS:
            xs, ys = [], []
            for w in WIN:
                a = np.array(res[name][w]["ev"])
                b = np.array(res[name][w]["q"])
                if len(a) < 10:
                    continue
                xs.append(w)
                ys.append(np.median(a) / max(np.median(b), 1e-9))
            axes[pi].plot(xs, ys, "o-", ms=3, lw=1.1, label=name)
        axes[pi].axhline(1.0, color="k", lw=0.9)
        axes[pi].set_xscale("log")
        axes[pi].set_xlabel("window length W (s)")
        axes[pi].set_title("(%s)  %s" % ("ab"[pi], phase), fontsize=8,
                           loc="left")
        axes[pi].legend(fontsize=5.8, frameon=False, loc="upper left")
    axes[0].set_ylabel("rise ratio (event / quiet)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_pg_vs_sg.png"), dpi=200)
    print("\nsaved figs/fig_pg_vs_sg.png")

    with open(os.path.join(PROC, "e19_pg_vs_sg.csv"), "w", encoding="utf-8",
              newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

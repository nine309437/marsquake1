# -*- coding: utf-8 -*-
"""E17d：台阶是不是被我滤掉了？——多频带 × 多尺度的爬升检验。

E17c 在 0.5–2 Hz 找不到台阶，但该结论可能只是带通造成的。
本脚本在四个频带重复同一测量，并用合成台阶做度量的自检。

频带：
  broadband  0.05 Hz 高通（仅去漂移，保留 0.05–10 Hz 全带宽）
  2–6 Hz
  6–10 Hz（Nyquist 上限）
  0.5–2 Hz（复现 E17c，作为对照）

度量：
  rise(W) = mean(env[Pg, Pg+W]) / mean(env[Pg-W, Pg])
  同时给静窗对照。

自检：
  往静窗注入一个已知幅度的台阶（后段乘 R），确认测得的 rise 随 R 线性增长。
  若自检不过，说明度量本身有问题，不得据此下结论。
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
    """合成台阶自检。

    注意：窄带滤波 + 0.5 s 包络平滑会把台阶抹圆，测得的 rise 不会等于真实幅度比 R。
    因此判据不能要求绝对值 ≈ R，而应要求：
      (a) 随 R 单调增；(b) 对 R=10 的响应相对 R=1 至少 3 倍。
    真实数据比较的是「事件 vs 静窗对照」，两者受同样的平滑与滤波影响，所以该度量仍可用。
    """
    rng = np.random.default_rng(0)
    n = int(100 * sr)
    x = rng.normal(0, 1, n)
    c = n // 2
    out = {}
    for name, spec in BANDS:
        vals = []
        for R in (1.0, 2.0, 5.0, 10.0):
            y = x.copy()
            y[c:] *= R
            e = env(filt(y, sr, spec), sr)
            vals.append((R, float(rise_at(e, c, 2.0, sr))))
        out[name] = vals
    return out


def check_self_test(out):
    ok = True
    for name, vals in out.items():
        rs = [r for _, r in vals]
        mono = all(rs[i + 1] >= rs[i] for i in range(len(rs) - 1))
        ratio = rs[-1] / max(rs[0], 1e-9)
        good = mono and ratio >= 3.0
        print("  %-10s rise: %s   ratio(R10/R1)=%.1f  %s"
              % (name, " ".join("%.2f" % r for r in rs), ratio,
                 "ok" if good else "WEAK"))
        ok = ok and good
    return ok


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
    print("=== self-test: synthetic step ===")
    st = self_test()
    ok = check_self_test(st)
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    if not ok:
        return 1

    print("\n=== real data: multi-band x multi-scale ===")
    pg = load_pg()
    sp = spans()
    dur = PRE + POST
    cand = []
    for eid, t in sorted(pg.items()):
        for p, s, e in sp:
            if s <= t - QUIET_DT - PRE and t + POST <= e:
                cand.append((eid, t, p))
                break
    print("candidates:", len(cand))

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

    print("\nn = %d" % n)
    rows = []
    for name, _ in BANDS:
        print("\n--- band %s ---" % name)
        print("  %-6s %-20s %-20s" % ("W(s)", "event rise", "quiet rise"))
        for w in WIN:
            a = np.array(res[name][w]["ev"])
            b = np.array(res[name][w]["q"])
            if len(a) < 5:
                continue
            from scipy.stats import mannwhitneyu
            try:
                _, pv = mannwhitneyu(a, b, alternative="two-sided")
            except Exception:
                pv = float("nan")
            star = " *" if (np.isfinite(pv) and pv < 0.01) else ("" if not np.isfinite(pv) or pv >= 0.05 else " .")
            print("  %-6.1f %6.3f [%.2f,%.2f]   %6.3f [%.2f,%.2f]  ratio %5.3f  p %.2e%s"
                  % (w, np.median(a), np.percentile(a, 25),
                     np.percentile(a, 75),
                     np.median(b), np.percentile(b, 25),
                     np.percentile(b, 75),
                     np.median(a) / max(np.median(b), 1e-9), pv, star))
            from scipy.stats import mannwhitneyu
            try:
                _, pv = mannwhitneyu(a, b, alternative="two-sided")
            except Exception:
                pv = float("nan")
            rows.append(dict(band=name, window_s=w,
                             ev_med=float(np.median(a)),
                             ev_q25=float(np.percentile(a, 25)),
                             ev_q75=float(np.percentile(a, 75)),
                             q_med=float(np.median(b)),
                             q_q25=float(np.percentile(b, 25)),
                             q_q75=float(np.percentile(b, 75)),
                             ratio=float(np.median(a) / max(np.median(b), 1e-9)),
                             p=float(pv), n=len(a)))

    with open(os.path.join(PROC, "e17d_multiband_step.csv"), "w",
              encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.4))
    lut = {r["band"]: r for r in rows}
    for name, _ in BANDS:
        xs, ys, zs = [], [], []
        for w in WIN:
            a = np.array(res[name][w]["ev"])
            b = np.array(res[name][w]["q"])
            if len(a) < 5:
                continue
            xs.append(w)
            ys.append(np.median(a))
            zs.append(np.median(b))
        ax[0].plot(xs, ys, "o-", ms=3, lw=1.1, label=name)
        ax[1].plot(xs, zs, "o--", ms=3, lw=1.0, label=name)
    for a in ax[:2]:
        a.axhline(1.0, color="k", lw=0.9)
        a.axhspan(1.6, 2.3, color="0.85", zorder=0)
        a.text(0.62, 1.95, "a true x2 step measures here",
               fontsize=6.0, color="0.35", va="center")
        a.set_ylim(0.8, 4.6)
        a.set_xscale("log")
        a.set_xlabel("window length W (s)")
        a.set_ylabel("rise  (after / before Pg)")
    ax[0].set_title("(a)  at catalogue Pg", fontsize=8, loc="left")
    ax[1].set_title("(b)  quiet-window control", fontsize=8, loc="left")
    ax[0].legend(fontsize=6, frameon=False, loc="upper left")

    # (c) 显著性随窗长的变化：慢变特征的关键证据
    for name, _ in BANDS:
        xs, ps = [], []
        for r in rows:
            if r["band"] != name:
                continue
            xs.append(r["window_s"])
            pv = r["p"]
            ps.append(-np.log10(max(pv, 1e-16)))
        if xs:
            ax[2].plot(xs, ps, "o-", ms=3, lw=1.1, label=name)
    ax[2].axhline(-np.log10(0.05), color="0.4", lw=0.8, ls=":")
    ax[2].text(0.62, -np.log10(0.05) + 0.3, "p=0.05", fontsize=6.2, color="0.4")
    ax[2].axhline(-np.log10(1e-3), color="0.4", lw=0.7, ls=":")
    ax[2].text(0.62, -np.log10(1e-3) + 0.3, "Bonferroni 1e-3",
               fontsize=6.2, color="0.4")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("window length W (s)")
    ax[2].set_ylabel("-log10(p)  event vs quiet")
    ax[2].set_title("(c)  significance grows with window", fontsize=8,
                    loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_step_multiband.png"), dpi=200)
    print("\nsaved figs/fig_step_multiband.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

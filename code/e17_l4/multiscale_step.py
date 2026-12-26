# -*- coding: utf-8 -*-
"""E17c：能量台阶是否只是「太缓」？——多尺度爬升检验。

E17b 用固定 2 s 窗测「Pg 前后能量比」，得中位 0.98，即看不出台阶。
但缓起震相的爬升可能长达数十秒，2 s 窗自然测不到。
本脚本在多个时间尺度上重复同一测量：

  rise(W) = mean(env[Pg, Pg+W]) / mean(env[Pg-W, Pg])

若 rise 随 W 增大而上升 → 起跳确实存在，只是缓；
若 rise 在所有尺度都 ≈1 → 该频带内确实没有能量爬升。

同时给「噪声对照」：在静窗的对应位置做同样测量，
用以判断 rise 的上升是不是 Pg 特有的。
"""

import os
import csv
import glob
import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "insight")
V14 = os.path.join(HERE, "data", "processed", "v14")
PROC = os.path.join(HERE, "data", "processed")

PRE, POST = 40.0, 60.0
BAND = (0.5, 2.0)
WIN = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0]
QUIET_DT = 2 * 3600.0
NMAX = 200


def bp(x, sr, lo=BAND[0], hi=BAND[1]):
    ny = sr / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def env(x, sr, smooth=0.5):
    e = np.abs(hilbert(x))
    k = max(1, int(smooth * sr))
    return np.convolve(e, np.ones(k) / k, mode="same")


def ztrace(path, t0, dur):
    st = read(path, starttime=t0, endtime=t0 + dur)
    for tr in st:
        if tr.stats.channel[-1] in ("Z", "U"):
            d = tr.data.astype(np.float64)
            d = d - np.polyval(np.polyfit(np.arange(len(d)), d, 1),
                               np.arange(len(d)))
            return d, float(tr.stats.sampling_rate), tr.stats.starttime
    return None, None, None


def rise_at(e, c, w, sr):
    k = int(w * sr)
    if c - k < 0 or c + k >= len(e):
        return np.nan
    pre = np.mean(e[c - k:c])
    post = np.mean(e[c:c + k])
    if pre <= 0:
        return np.nan
    return post / pre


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
    print("=== E17c: multi-scale energy step ===")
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

    ev_rise = {w: [] for w in WIN}
    q_rise = {w: [] for w in WIN}
    n = 0
    for eid, t, path in cand[:NMAX]:
        d, sr, t0 = ztrace(path, t - PRE, dur)
        if d is None:
            continue
        e = env(bp(d, sr), sr)
        c = int((t - t0) * sr)
        # 静窗：同一文件、事件前 2 h 的同位置
        dq, srq, tq0 = ztrace(path, t - QUIET_DT - PRE, dur)
        if dq is None:
            continue
        eq = env(bp(dq, srq), srq)
        cq = int((t - QUIET_DT - tq0) * srq)
        ok = False
        for w in WIN:
            r = rise_at(e, c, w, sr)
            rq = rise_at(eq, cq, w, srq)
            if np.isfinite(r) and np.isfinite(rq):
                ev_rise[w].append(r)
                q_rise[w].append(rq)
                ok = True
        if ok:
            n += 1
            if n % 50 == 0:
                print("  ok", n)

    print("\nn = %d" % n)
    print("%-8s %-22s %-22s" % ("window", "event rise (median)", "quiet rise (median)"))
    rows = []
    for w in WIN:
        a = np.array(ev_rise[w]); b = np.array(q_rise[w])
        if len(a) < 5:
            continue
        print("%-8.1f  %6.3f  [%.3f, %.3f]      %6.3f  [%.3f, %.3f]"
              % (w, np.median(a), np.percentile(a, 25), np.percentile(a, 75),
                 np.median(b), np.percentile(b, 25), np.percentile(b, 75)))
        rows.append(dict(window_s=w, event_med=float(np.median(a)),
                         event_q25=float(np.percentile(a, 25)),
                         event_q75=float(np.percentile(a, 75)),
                         quiet_med=float(np.median(b)),
                         quiet_q25=float(np.percentile(b, 25)),
                         quiet_q75=float(np.percentile(b, 75)),
                         n=len(a)))

    with open(os.path.join(PROC, "e17c_multiscale_step.csv"), "w",
              encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    e16 = [r for r in rows if r["window_s"] == 16.0]
    if e16:
        r = e16[0]
        print("\nrise at 16 s: event %.3f vs quiet %.3f  -> %s"
              % (r["event_med"], r["quiet_med"],
                 "GRADUAL ONSET PRESENT" if r["event_med"] > r["quiet_med"] * 1.2
                 else "no distinguishable rise"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

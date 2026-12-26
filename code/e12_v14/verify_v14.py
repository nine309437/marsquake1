# -*- coding: utf-8 -*-
"""E12：用 MQS v14（611 个 Pg 事件）重验「事件 vs 噪声是否可分」。

背景：
  此前 E9 的结论（事件/静窗包络比 0.83 / 0.91 / 1.15）建立在 **v3 的 244 个事件**上。
  v14 把可评估事件提到 611 个、时间跨 2019–2022（覆盖不同火星季节）。
  按「版本即标准」原则，旧结论必须重验。

对照设计（吸取 E9 的教训）：
  1. 静窗按事件 LMST 分布**配比**抽样，不随机抽全天
  2. 同时给「跨日 LMST 匹配」与「同日静窗」两种对照
  3. 多频带：0.5–2 / 1.5–4 / 2.2–2.6 Hz
  4. 报中位数与分位数分布，不只看均值

用法：
  python code/e12_v14/verify_v14.py --limit 200
  python code/e12_v14/verify_v14.py            # 全部
"""

import sys
import os
import csv
import glob
import argparse
from collections import defaultdict

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import picking_lib as L  # noqa: E402

RAW = os.path.join(BASE, "data", "raw", "insight")
V14 = os.path.join(BASE, "data", "processed", "v14")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
NPTS = int((BEFORE + AFTER) * SR)
PG = int(BEFORE * SR)
HALF = 250
BANDS = [(0.5, 2.0), (1.5, 4.0), (2.2, 2.6)]
SOL = 88775.244
EPOCH = UTCDateTime("2018-11-26T05:00:00")


def lmst_hours(t):
    return ((t - EPOCH) / SOL % 1.0) * 24.0


def bandpass(x, lo, hi):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def env_mean(x, center):
    e = np.abs(hilbert(x))
    k = int(0.5 * SR)
    if k > 1:
        e = np.convolve(e, np.ones(k) / k, mode="same")
    a, b = max(0, center - HALF), min(len(e), center + HALF)
    return float(np.mean(e[a:b]))


def load_events(limit=0):
    pg = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))
    out = []
    for eid, t in sorted(pg.items()):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                out.append((eid, t, p))
                break
    return out[:limit] if limit else out


def event_metrics(events):
    """返回 {band: [包络值]}、lmst 列表、以及同日静窗的比值。"""
    res = {b: [] for b in BANDS}
    lm = []
    same_day_ratio = {b: [] for b in BANDS}
    for eid, t, path in events:
        try:
            st = L.prep(read(path).slice(t - BEFORE, t + AFTER))
        except Exception:
            continue
        if len(st) == 0 or st[0].stats.npts < NPTS - 5:
            continue
        ztr = st.select(component="Z")
        if not ztr:
            continue
        z = ztr[0].data.astype(float)[:NPTS]
        if len(z) < NPTS - 5:
            continue
        lm.append(lmst_hours(t))
        # 同日静窗：取事件前 2 小时
        try:
            q = L.prep(read(path).slice(t - 2 * 3600, t - 2 * 3600 + (BEFORE + AFTER)))
            qz = q.select(component="Z")[0].data.astype(float)
        except Exception:
            qz = None
        for b in BANDS:
            xb = bandpass(z, *b)
            v = env_mean(xb, PG)
            res[b].append(v)
            if qz is not None and len(qz) > NPTS:
                qb = bandpass(qz[:NPTS], *b)
                qv = env_mean(qb, NPTS // 2)
                if qv > 0:
                    same_day_ratio[b].append(v / qv)
    return res, np.array(lm), same_day_ratio


def quiet_matched(events, lm_target, n_target=250, seed=5):
    """按事件 LMST 分布配比抽静窗。"""
    rng = np.random.RandomState(seed)
    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    evt_t = np.array([t.timestamp for _, t, _ in events])
    hist = np.histogram(lm_target, bins=np.arange(0, 25, 1))[0].astype(float)
    w = hist / max(hist.sum(), 1e-9)
    out = {b: [] for b in BANDS}
    got, tries = 0, 0
    while got < n_target and tries < 40000:
        tries += 1
        p = files[rng.randint(len(files))]
        try:
            h = read(p, headonly=True)
        except Exception:
            continue
        t0, t1 = min(x.stats.starttime for x in h), max(x.stats.endtime for x in h)
        if (t1 - t0) < 200:
            continue
        t = t0 + rng.uniform(100, max(200, (t1 - t0) - 100))
        if np.min(np.abs(evt_t - t.timestamp)) < 300:
            continue
        if rng.rand() > w[int(lmst_hours(t)) % 24] * 24:
            continue
        try:
            st = L.prep(read(p).slice(t, t + (BEFORE + AFTER)))
        except Exception:
            continue
        if len(st) == 0 or st[0].stats.npts < NPTS - 5:
            continue
        ztr = st.select(component="Z")
        if not ztr:
            continue
        z = ztr[0].data.astype(float)[:NPTS]
        if len(z) < NPTS - 5:
            continue
        for b in BANDS:
            out[b].append(env_mean(bandpass(z, *b), NPTS // 2))
        got += 1
    return out, got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    events = load_events(limit=args.limit)
    print(f"v14 中本地可评估的 Pg 事件: {len(events)}")

    E, lm, sdr = event_metrics(events)
    print(f"成功 {len(lm)}，LMST 中位 {np.median(lm):.1f} h，"
          f"范围 {lm.min():.1f}–{lm.max():.1f} h")

    print("\n抽取 LMST 匹配静窗…")
    Q, nq = quiet_matched(events, lm)
    print(f"静窗 {nq}")

    print("\n%-14s %12s %12s %10s %10s" % ("频带", "事件中位", "静窗中位", "事件/静窗", "同日/静窗"))
    for b in BANDS:
        e = np.array(E[b])
        q = np.array(Q[b])
        if len(e) < 10 or len(q) < 10:
            print("%-14s 样本不足" % ("%g-%g" % b))
            continue
        me, mq = np.median(e), np.median(q)
        same = np.median(sdr[b]) if len(sdr[b]) > 5 else np.nan
        print("%-14s %12.4e %12.4e %10.2f %10.2f"
              % ("%g-%g Hz" % b, me, mq, me / max(mq, 1e-30), same))

    print("\n事件/静窗 比值的分布（0.5–2 Hz）：")
    e = np.array(E[BANDS[0]]); q = np.array(Q[BANDS[0]])
    if len(e) and len(q):
        # 逐事件与静窗中位数比
        ratios = e / max(np.median(q), 1e-30)
        for p in (10, 25, 50, 75, 90, 99):
            print(f"  P{p}: {np.percentile(ratios, p):.2f}")

    print("\n判读：")
    print("  · 事件/静窗 ≈1 → 与跨日噪声不可分")
    print("  · 同日/静窗 >2 → 同背景下强事件可辨")
    print("  · 若中位仍 ≈1 但 P90/P99 很高，说明只有少数强事件可辨")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""E8：同震源重复事件的相对到时是否可行 + 大气噪声日周期。

两个问题：

一、同震源配对（Marsquake nests）
    绝对到时已被证明不可达。但同一震源的重复事件波形应当相似，
    因此可以用**相对到时**（互相延时）绕开绝对时间基准。
    检验：时间上接近的事件对，波形归一化互相关是否显著高于随机配对？
      若显著  -> 相对到时可行，nests 是真信号
      若不显著 -> 连相对到时也做不了，数据本身就是噪声主导

二、大气噪声的日周期
    火星大气噪声按火星日（sol）调制。若噪声强度随地方时（LMST）有
    显著周期，那么「随机噪声压制」的方法就不对，应当按日周期建模。
    检验：把静窗包络强度对 LMST 分箱，看是否存在强周期结构。

火星地方时用近似公式：MSD = (UTC − 2018-11-26T05:00:00) / 88775.244，
LMST = 小数部分 × 24 h。相位可能与官方 LMST 有偏差，但**周期结构**不受影响。
"""

import sys
import os
import csv
import glob
import argparse
from collections import defaultdict

import numpy as np
from scipy.signal import butter, filtfilt
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
import picking_lib as L  # noqa: E402

BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
NPTS = int((BEFORE + AFTER) * SR)
SOL = 88775.244
EPOCH = UTCDateTime("2018-11-26T05:00:00")


def lmst_hours(t):
    """近似火星地方时（小时）。"""
    d = (t - EPOCH) / SOL
    return (d % 1.0) * 24.0


def bandpass(x, lo=0.5, hi=4.0):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def norm(x):
    x = x - x.mean()
    n = np.sqrt(np.sum(x ** 2)) + 1e-12
    return x / n


def maxcc(a, b, maxlag_s=5.0):
    """归一化互相关的最大值与其滞后（秒）。"""
    a, b = norm(a), norm(b)
    lags = int(maxlag_s * SR)
    c = np.correlate(a, b, mode="full")
    mid = len(b) - 1
    seg = c[mid - lags: mid + lags + 1]
    j = int(np.argmax(np.abs(seg)))
    return float(seg[j]), float((j - lags) / SR)


def load_events():
    pg = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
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
    return out


def get_wave(path, t):
    try:
        st = L.prep(read(path).slice(t - BEFORE, t + AFTER))
    except Exception:
        return None
    if len(st) == 0 or st[0].stats.npts < NPTS - 5:
        return None
    z = st.select(component="Z")[0].data.astype(float)[:NPTS]
    if len(z) < NPTS - 5:
        return None
    return bandpass(z)


def part_pairs(events, n_max=400):
    """比较「时间接近的事件对」与「随机配对」的波形互相关。"""
    rng = np.random.RandomState(0)
    waves = {}
    print("  预载波形…")
    for eid, t, p in events:
        w = get_wave(p, t)
        if w is not None:
            waves[eid] = w
    ids = list(waves.keys())
    times = {eid: t for eid, t, _ in events}
    print(f"  可用波形 {len(ids)}")

    # 时间接近的配对（< 2 sol）
    close = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            dt = abs((times[ids[i]] - times[ids[j]]) / 86400.0)
            if dt < 2.0:
                close.append((ids[i], ids[j]))
    rng.shuffle(close)
    close = close[:n_max]

    # 随机配对对照
    rand = []
    for _ in range(min(n_max, len(close) * 2)):
        a, b = rng.choice(len(ids), 2, replace=False)
        rand.append((ids[a], ids[b]))

    for tag, pairs in (("时间接近(<2 sol)", close), ("随机配对", rand)):
        if not pairs:
            print(f"\n{tag}: 无配对")
            continue
        vals, lags = [], []
        for a, b in pairs:
            cc, lag = maxcc(waves[a], waves[b])
            vals.append(abs(cc))
            lags.append(lag)
        v = np.array(vals)
        print(f"\n{tag}  配对 {len(v)}")
        print(f"   |NCC| 中位 {np.median(v):.3f}  均值 {v.mean():.3f}  "
              f"最大 {v.max():.3f}  >0.5 的比例 {100*np.mean(v>0.5):.1f}%")
        print(f"   |lag| 中位 {np.median(np.abs(lags)):.2f} s")


def part_diurnal(events, n_quiet=300):
    """静窗噪声强度对 LMST 分箱，看日周期。"""
    rng = np.random.RandomState(1)
    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    evt_t = np.array([t.timestamp for _, t, _ in events])
    bins = defaultdict(list)
    got = 0
    for p in files:
        if got >= n_quiet:
            break
        try:
            h = read(p, headonly=True)
        except Exception:
            continue
        t0, t1 = min(x.stats.starttime for x in h), max(x.stats.endtime for x in h)
        for _ in range(30):
            if got >= n_quiet:
                break
            t = t0 + rng.uniform(600, max(700, (t1 - t0) - 600))
            if np.min(np.abs(evt_t - t.timestamp)) < 300:
                continue
            try:
                st = L.prep(read(p).slice(t, t + 60.0))
            except Exception:
                continue
            if len(st) == 0 or st[0].stats.npts < 5000:
                continue
            z = st.select(component="Z")[0].data.astype(float)
            z = bandpass(z)
            rms = float(np.sqrt(np.mean(z ** 2)))
            bins[int(lmst_hours(t) // 2)].append(rms)
            got += 1

    print(f"\n静窗 {got} 个，按 LMST 两小时分箱（噪声 RMS）：")
    print("%-10s %8s %12s" % ("LMST(h)", "样本", "RMS 中位"))
    med = {}
    for b in sorted(bins):
        v = np.array(bins[b])
        med[b] = np.median(v)
        print("%-10s %8d %12.3e" % ("%d-%d" % (b * 2, b * 2 + 2), len(v), med[b]))
    if len(med) >= 6:
        arr = np.array([med[b] for b in sorted(med)])
        print(f"\n  最大值/最小值 = {arr.max()/max(arr.min(),1e-30):.1f}×  "
              f"{'存在明显日周期' if arr.max()/max(arr.min(),1e-30) > 2 else '日周期不明显'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--diurnal", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    do_pairs = args.pairs or args.all or not (args.pairs or args.diurnal)
    do_diur = args.diurnal or args.all

    events = load_events()
    print(f"可用事件 {len(events)}（本地数据覆盖）")
    if do_pairs:
        print("\n【一】同震源配对 vs 随机配对")
        part_pairs(events)
    if do_diur:
        print("\n【二】大气噪声日周期")
        part_diurnal(events)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""E9：2.4 Hz 窄带共振与差分走时检验（火星特有）。

两项独立的、可被现有数据直接检验的火星观测依据：

一、差分走时
    文献指出高频火星震的 Sg-Pg 差分走时集中在 240-260 s。
    用 MQS v3 目录的 Pg/Sg 对直接检验：我们的目录里是否也有这个聚集？

二、2.4 Hz 窄带共振
    火星震（尤其高频类）能量常集中在 2.4 Hz 附近。
    检验：
      a) 事件窗内 2.2-2.6 Hz 窄带包络，是否比静窗显著更强？
      b) 窄带包络的叠加相干性（Pg 居中段）是否高于宽带？

两项都配静窗/随机对照。
"""

import sys
import os
import csv
from collections import defaultdict

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from obspy import UTCDateTime, read

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e8_mars2"))
import picking_lib as L  # noqa: E402
from nests_diurnal import load_events, lmst_hours  # noqa: E402

BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
NPTS = int((BEFORE + AFTER) * SR)
PG = int(BEFORE * SR)
HALF = 250


def bandpass(x, lo, hi):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def env(x):
    e = np.abs(hilbert(x))
    k = int(0.5 * SR)
    return np.convolve(e, np.ones(k) / k, mode="same") if k > 1 else e


def boot_z(M):
    n, m = M.shape
    peak = float(np.max(np.abs(np.sum(M, axis=1))))
    rng = np.random.RandomState(0)
    null = []
    for _ in range(300):
        sh = rng.randint(-n // 3, n // 3, size=m)
        idx = (np.arange(n)[:, None] + sh[None, :]) % n
        null.append(float(np.max(np.abs(np.sum(np.take_along_axis(M, idx, axis=0), axis=1)))))
    null = np.asarray(null)
    return peak, float(null.mean()), float((peak - null.mean()) / (null.std() + 1e-12))


def norm_rows(M):
    M = M - M.mean(axis=0, keepdims=True)
    return M / (np.sqrt((M ** 2).sum(axis=0, keepdims=True)) + 1e-12)


# ---------------------------------------------------------------- 一、差分走时
def part_dt():
    print("【一】MQS 目录里的 Sg-Pg 差分走时")
    pairs = defaultdict(dict)
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] in ("Pg", "Sg"):
                pairs[r["event_id"]][r["phase"]] = UTCDateTime(r["time"])
    dts = []
    for eid, d in pairs.items():
        if "Pg" in d and "Sg" in d:
            dts.append(float(d["Sg"] - d["Pg"]))
    d = np.array(dts)
    print(f"  同时有 Pg 与 Sg 的事件: {len(d)}")
    if len(d) == 0:
        return
    print(f"  差分走时: 最小 {d.min():.0f} s  中位 {np.median(d):.0f} s  最大 {d.max():.0f} s")
    bins = [(0, 100), (100, 200), (200, 240), (240, 260), (260, 300), (300, 400), (400, 999)]
    print("  %-14s %6s %8s" % ("区间(s)", "个数", "占比"))
    for lo, hi in bins:
        n = int(((d >= lo) & (d < hi)).sum())
        if n:
            print("  %-14s %6d %7.1f%%" % ("%d-%d" % (lo, min(hi, 999)), n, 100 * n / len(d)))
    n_hf = int(((d >= 240) & (d <= 260)).sum())
    print(f"\n  落在 240-260 s 的: {n_hf}/{len(d)} ({100*n_hf/len(d):.1f}%)")


# ---------------------------------------------------------------- 二、2.4 Hz
def collect(ev_list, lo, hi):
    segs, envs = [], []
    for eid, t, path in ev_list:
        try:
            st = L.prep(read(path).slice(t - BEFORE, t + AFTER))
        except Exception:
            continue
        if len(st) == 0 or st[0].stats.npts < NPTS - 5:
            continue
        z = st.select(component="Z")[0].data.astype(float)[:NPTS]
        if len(z) < NPTS - 5:
            continue
        xb = bandpass(z, lo, hi)
        segs.append(xb[PG - HALF: PG + HALF])
        envs.append(env(xb)[PG - HALF: PG + HALF])
    return segs, envs


def part_24(ev, quiet):
    print("\n【二】2.4 Hz 窄带共振检验")
    all_ev = load_events()
    sets = [("事件", all_ev), ("静窗", quiet)]
    for name, lo, hi in (("2.2-2.6 Hz（共振带）", 2.2, 2.6),
                         ("1.5-4 Hz（较宽）", 1.5, 4.0),
                         ("0.5-2 Hz（低频）", 0.5, 2.0)):
        print(f"\n  {name}")
        for tag, lst in sets:
            segs, envs = collect(lst, lo, hi)
            if len(segs) < 10:
                print(f"    {tag}: 片段不足 {len(segs)}")
                continue
            E = np.array(envs)
            # 窄带包络的平均强度（归一化后比较形状差异）
            mean_env = float(np.mean([np.mean(e) for e in envs]))
            # 波形的叠加相干性（Pg 居中段）
            pk, mu, z = boot_z(norm_rows(np.column_stack(segs)))
            print(f"    {tag}: 片段 {len(segs):4d}  平均包络 {mean_env:.4e}  叠加 z {z:+.2f}")


def main():
    events = load_events()
    print(f"可用事件 {len(events)}\n")
    part_dt()

    # 静窗
    import glob
    rng = np.random.RandomState(3)
    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    evt_t = np.array([t.timestamp for _, t, _ in events])
    quiet = []
    for p in files:
        if len(quiet) >= 60:
            break
        try:
            h = read(p, headonly=True)
        except Exception:
            continue
        t0, t1 = min(x.stats.starttime for x in h), max(x.stats.endtime for x in h)
        for _ in range(20):
            if len(quiet) >= 60:
                break
            t = t0 + rng.uniform(600, max(700, (t1 - t0) - 600))
            if np.min(np.abs(evt_t - t.timestamp)) < 300:
                continue
            quiet.append(("quiet", t, p))
            break

    part_24(events, quiet)
    print("\n判读：若 240-260 s 有显著聚集，说明差分走时是有效的物理校验；")
    print("      若 2.2-2.6 Hz 的事件/静窗对比明显，说明共振带可作为增强通道。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

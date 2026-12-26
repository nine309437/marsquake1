# -*- coding: utf-8 -*-
"""E7：火星适配的相干性增强 —— 包络重心对齐 / 包络互相关 / 自相关 / 互谱。

为什么不照搬地球做法（本项目实测出的火星差异）：
  1. 采样率 20 Hz（Nyquist 10 Hz），地球模型训练数据是 100 Hz、能量到 50 Hz
  2. 事件远（Sg−Pg = 77–409 s），P 为缓起（emergent），**起跳点不稳定**
  3. <0.1 Hz 被热漂移主导
  4. 相干性实测只在 0.5–1 Hz，1 Hz 以上没有

因此改用三个"相位不敏感"的量：
  A 波形直接叠加        —— 基线（相位敏感，对缓起抖动最脆弱）
  B 包络叠加            —— 对相位/极性不敏感，只保留能量时间结构
  C 重心对齐后包络叠加  —— 先去每个事件自己的能量重心，再叠加
  D 自相关叠加          —— 单台也能做，看是否有稳定重复结构

每个量都用 bootstrap 随机对齐做零假设，并配纯噪声窗对照。
"""

import sys
import os
import csv
import glob
import argparse

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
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
PG = int(BEFORE * SR)
HALF = 250            # ±2.5 s 统计窗
BANDS = [(0.5, 2.0), (0.5, 1.0), (1.0, 2.0)]


def bandpass(x, lo, hi):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def envelope(x):
    """Hilbert 包络后做 0.5 s 平滑。"""
    e = np.abs(hilbert(x))
    k = int(0.5 * SR)
    if k > 1:
        e = np.convolve(e, np.ones(k) / k, mode="same")
    return e


def centroid_idx(x, center, half=HALF):
    """能量重心（以采样点为单位），在 center±half 内计算。"""
    a, b = max(0, center - half), min(len(x), center + half)
    seg = np.abs(x[a:b]) ** 2
    s = seg.sum()
    if s <= 0:
        return center
    t = np.arange(a, b)
    return float((seg * t).sum() / s)


def boot_z(M):
    """M: (时间, 片段)。真实叠加峰 vs 随机循环位移的 z 分数。"""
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
    n = np.sqrt((M ** 2).sum(axis=0, keepdims=True)) + 1e-12
    return M / n


def load_events(limit=0):
    pg = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))
    ev, quiet = [], []
    rng = np.random.RandomState(1)
    for eid, t in sorted(pg.items()):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                ev.append((eid, t, p))
                break
            # 同时取一个远离事件的静窗作对照
        if len(quiet) < 40 and rng.rand() < 0.3:
            for p, t0, t1 in spans:
                tc = t0 + rng.uniform(600, max(700, (t1 - t0) - 600))
                if abs(tc - t) > 300:
                    quiet.append((eid, tc, p))
                    break
    if limit:
        ev = ev[:limit]
        quiet = quiet[:limit]
    return ev, quiet


def collect(ev_list, band):
    """返回 dict: waveform / envelope / centroid_offset，每项一组片段。"""
    ws, es, cents = [], [], []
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
        xb = bandpass(z, *band)
        ws.append(xb)
        eb = envelope(xb)
        es.append(eb)
        cents.append(centroid_idx(eb, PG))
    return {"wave": ws, "env": es, "cent": np.array(cents)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=120)
    args = ap.parse_args()

    ev, quiet = load_events(limit=args.limit)
    print(f"事件 {len(ev)}   静窗对照 {len(quiet)}")

    for band in BANDS:
        E = collect(ev, band)
        Q = collect(quiet, band)
        if len(E["wave"]) < 10 or len(Q["wave"]) < 5:
            print(f"\n频带 {band}: 片段不足")
            continue
        print(f"\n{'='*62}\n频带 {band[0]}–{band[1]} Hz   事件片段 {len(E['wave'])}   静窗片段 {len(Q['wave'])}")

        # A 波形叠加
        M = norm_rows(np.column_stack(E["wave"]))
        pk, mu, z = boot_z(M)
        print(f"  A 波形叠加     峰 {pk:.3f}  随机 {mu:.3f}  z {z:+.2f}")

        # B 包络叠加（按 Pg 对齐）
        M = norm_rows(np.column_stack(E["env"]))
        pk, mu, z = boot_z(M)
        print(f"  B 包络叠加@Pg  峰 {pk:.3f}  随机 {mu:.3f}  z {z:+.2f}")

        # C 先按各自重心对齐，再叠加包络
        c = E["cent"]
        ecols = []
        for eb, ci in zip(E["env"], c):
            sh = int(round(PG - ci))
            ecols.append(np.roll(eb, sh))
        M = norm_rows(np.column_stack(ecols))
        pk, mu, z = boot_z(M)
        print(f"  C 重心对齐包络 峰 {pk:.3f}  随机 {mu:.3f}  z {z:+.2f}")

        # 重心相对 Pg 的离散度
        print(f"  · 重心相对 Pg：中位 {np.median(c-PG)/SR:+.2f} s   "
              f"标准差 {np.std(c-PG)/SR:.2f} s   (越小说明重心越稳定)")

        # 静窗对照：包络叠加
        if len(Q["env"]) >= 5:
            Mq = norm_rows(np.column_stack(Q["env"]))
            pkq, muq, zq = boot_z(Mq)
            print(f"  · 静窗对照 B：峰 {pkq:.3f}  z {zq:+.2f}  "
                  f"{'（假阳性水平）' if zq < 2 else '（异常，需查）'}")

        # D 自相关叠加
        acs = []
        for xb in E["wave"]:
            seg = xb[PG - HALF:PG + HALF]
            seg = seg - seg.mean()
            ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
            if np.max(np.abs(ac)) > 0:
                ac = ac / ac[0]
            acs.append(ac[:HALF])
        M = norm_rows(np.column_stack(acs))
        pk, mu, z = boot_z(M)
        print(f"  D 自相关叠加   峰 {pk:.3f}  随机 {mu:.3f}  z {z:+.2f}")

    print("\n判读：z > 3 才算相干；若 B/C 明显高于 A，说明包络/重心对齐更适合缓起信号。")
    print("      静窗对照 z 若也高，则该量是在叠加噪声结构，不能当信号。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

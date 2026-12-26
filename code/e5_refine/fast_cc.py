# -*- coding: utf-8 -*-
"""超高效互相关（FMF 思路）与模板相干性诊断。

两件事：

一、超高效互相关
    逐个模板算互相关是 O(M·N log N)；利用
        Σ_m (x ⋆ t_m)(τ) = ( x ⋆ Σ_m t_m )(τ)
    把「叠加互相关」压到一次卷积 = O(N log N)，与模板数无关。
    本文件用等价性测试证明 fast 与 loop 结果一致，并计时对比。

二、模板相干性诊断
    模板匹配成立的前提是：按 Pg 对齐后叠加，能出现相干的 P 波包。
    本文件用 bootstrap 比较「叠加峰值」与「随机对齐叠加的峰值分布」，
    给出相干性 z 分数。若 z 不显著，说明事件本身不相干，互相关无从下手。

用法：
  python code/e5_refine/fast_cc.py --smoke
"""

import sys
import os
import csv
import glob
import time
import argparse

import numpy as np
from scipy.signal import fftconvolve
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
TPS = 200                     # 模板半长 = ±2 s
BAND = (0.5, 8.0)


def prep_trace(x):
    from scipy.signal import butter, filtfilt
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    ny = SR / 2.0
    b, a = butter(4, [BAND[0] / ny, min(BAND[1] / ny, 0.99)], btype="band")
    return filtfilt(b, a, x)


# ------------------------------------------------------- 两种互相关实现
def cc_loop(x, templates):
    """逐个模板算互相关再求和（朴素做法）。"""
    out = np.zeros(len(x) + max(len(t) for t in templates) - 1)
    for t in templates:
        c = fftconvolve(x, t[::-1], mode="full")
        out[:len(c)] += c
    return out


def cc_fast(x, templates):
    """超高效：先把模板加起来，再做一次卷积。"""
    T = np.sum(np.asarray(templates, dtype=float), axis=0)
    return fftconvolve(x, T[::-1], mode="full")


def equivalence_test(x, templates):
    t0 = time.time(); a = cc_loop(x, templates); t_loop = time.time() - t0
    t0 = time.time(); b = cc_fast(x, templates); t_fast = time.time() - t0
    diff = float(np.max(np.abs(a - b)))
    scale = float(np.max(np.abs(a)) + 1e-30)
    return diff / scale, t_loop, t_fast


# ------------------------------------------------------- 数据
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
    out = []
    for eid, t in sorted(pg.items()):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                out.append((eid, t, p))
                break
    return out[:limit] if limit else out


def aligned_segments(events, limit=0):
    """取出按 Pg 对齐的 Z 分量片段（带通后、逐个归一化）。"""
    segs = []
    for eid, pg, path in events:
        st = L.prep(read(path).slice(pg - BEFORE, pg + AFTER))
        if st[0].stats.npts < NPTS - 5:
            continue
        z = st.select(component="Z")[0].data.astype(float)[:NPTS]
        idx = int(BEFORE * SR)
        a, b = idx - TPS, idx + TPS
        if a < 0 or b > len(z):
            continue
        s = prep_trace(z[a:b])
        n = np.sqrt(np.sum(s ** 2)) + 1e-12
        segs.append(s / n)
        if limit and len(segs) >= limit:
            break
    return segs


def coherence_test(segs, n_boot=500, rng=None):
    """叠加峰 vs 随机对齐叠加峰的 z 分数。"""
    rng = rng or np.random.RandomState(0)
    # 形状：(时间, 片段)，这样循环位移沿 axis=0 进行
    M = np.asarray(segs).T
    n, m = M.shape
    stack = np.sum(M, axis=1)
    peak = float(np.max(np.abs(stack)))

    null = []
    for _ in range(n_boot):
        shifts = rng.randint(-n // 3, n // 3, size=m)
        idx_cols = (np.arange(n)[:, None] + shifts[None, :]) % n
        Mk = np.take_along_axis(M, idx_cols, axis=0)
        null.append(float(np.max(np.abs(np.sum(Mk, axis=1)))))
    null = np.asarray(null)
    z = (peak - null.mean()) / (null.std() + 1e-12)
    return peak, float(null.mean()), float(null.std()), float(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    events = load_events(limit=60 if args.smoke else 0)
    print(f"事件 {len(events)}")

    segs = aligned_segments(events, limit=60 if args.smoke else 0)
    print(f"对齐片段 {len(segs)}（每段 {2*TPS} 点 = {2*TPS/SR:.0f} s）")
    if len(segs) < 5:
        print("片段不足")
        return 1

    # ---- 一、超高效互相关等价性与计时
    print("\n【一】超高效互相关：等价性与耗时")
    x = segs[0]
    temps = segs[1:21]
    rel, t_loop, t_fast = equivalence_test(x, temps)
    print(f"  模板数 {len(temps)}，信号长 {len(x)}")
    print(f"  最大相对误差 {rel:.2e}  -> {'等价 PASS' if rel < 1e-9 else '不等价 FAIL'}")
    print(f"  朴素 {t_loop*1000:.1f} ms   高效 {t_fast*1000:.1f} ms   "
          f"加速 {t_loop/max(t_fast,1e-9):.1f}×")

    # ---- 二、模板相干性
    print("\n【二】模板相干性：叠加峰 vs 随机对齐")
    peak, mu, sd, z = coherence_test(segs)
    print(f"  真实叠加峰值 {peak:.3f}")
    print(f"  随机对齐峰值 {mu:.3f} ± {sd:.3f}")
    print(f"  z 分数 {z:+.2f}  -> "
          f"{'存在相干信号' if z > 3 else '不显著（叠加未形成相干 P 波包）'}")

    print("\n结论：若 z 不显著，则模板匹配类方法（含 SEC-C）在本数据上无从下手，")
    print("      因为模板本身就没有可锁定的相干波形。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

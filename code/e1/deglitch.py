# -*- coding: utf-8 -*-
"""自实现 glitch（阶跃）检测与修复 —— SEISglitch 的等价替代。

为什么自己写：SEISglitch 未发布到 PyPI，源码仓库含 `?` 文件名，
Windows 无法检出，归档包下载也长时间无进展。

方法（对应 Scholz et al. 2020 的 MPS 思路，但简化）：
  1. 差分 d = diff(x)，用 MAD 估稳健标准差 σ
  2. |d| > k·σ 的位置判为阶跃候选，邻近的合并成一个事件
  3. 每个阶跃处，用前后各 win 秒的中位数之差作为偏移量，
     把阶跃之后的整段平移回去（累积修正）
  4. 记录每天的阶跃数量，供后续统计

用法：
  python code/e1/deglitch.py --dry-run     # 只统计不写文件
  python code/e1/deglitch.py               # 写出到 data/raw/insight_dg/
"""

import sys
import os
import glob
import argparse

import numpy as np
from obspy import read

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(BASE, "data", "raw", "insight")
OUT = os.path.join(BASE, "data", "raw", "insight_dg")

K_SIGMA = 100.0    # 阶跃判定阈值（稳健 σ 的倍数）
# 标定依据（2019-11-19 实测，BHU 道，整日 20 Hz）：
#   k=10  → 159405 个（在抓噪声，不能用）
#   k=30  →  18407 个
#   k=50  →   3130 个
#   k=100 →     91 个  ← 取这个，量级与文献里每天几十到几百个 glitch 相符
#   k=200 →      3 个（过严）
# 最大跳变约 237σ，所以 k=100 不会漏掉真正的大阶跃。
WIN = 3.0          # 计算偏移量用的前后窗长（秒）


def detect_steps(x, sr, k=K_SIGMA, win=WIN):
    """返回阶跃位置列表（采样点索引）。"""
    d = np.diff(x.astype(float))
    if len(d) == 0:
        return []
    mad = np.median(np.abs(d - np.median(d)))
    sigma = 1.4826 * mad
    if sigma <= 0:
        return []
    thr = k * sigma
    idx = np.where(np.abs(d) > thr)[0]
    if len(idx) == 0:
        return []
    # 合并相邻（间隔小于 win 的算同一次扰动）
    gap = int(win * sr)
    merged = [idx[0]]
    for i in idx[1:]:
        if i - merged[-1] > gap:
            merged.append(i)
    return merged


def repair_steps(x, sr, steps, win=WIN):
    """按检测到的阶跃把分段平移回去，返回修正后的数组与偏移量列表。"""
    y = x.astype(float).copy()
    n = int(win * sr)
    offsets = []
    for s in steps:
        lo = max(0, s - n)
        hi = min(len(y), s + n)
        before = y[lo:s]
        after = y[s:hi]
        if len(before) < 5 or len(after) < 5:
            continue
        off = float(np.median(after) - np.median(before))
        if off == 0:
            continue
        y[s:] -= off
        offsets.append(off)
    return y, offsets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--k", type=float, default=K_SIGMA)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    if not files:
        print("没有找到 BH 数据")
        return 1
    if not args.dry_run:
        os.makedirs(OUT, exist_ok=True)

    print("%-32s %8s %10s %12s" % ("文件", "阶跃数", "最大偏移", "偏移植(中位)"))
    total = 0
    for f in files:
        st = read(f)
        sr = st[0].stats.sampling_rate
        counts = []
        offs_all = []
        for tr in st:
            steps = detect_steps(tr.data, sr, k=args.k)
            counts.append(len(steps))
            y, offs = repair_steps(tr.data, sr, steps)
            offs_all.extend(offs)
            tr.data = y.astype(tr.data.dtype)
        nstep = max(counts) if counts else 0
        total += nstep
        absmax = max((abs(o) for o in offs_all), default=0.0)
        med = float(np.median([abs(o) for o in offs_all])) if offs_all else 0.0
        print("%-32s %8d %10.3e %12.3e"
              % (os.path.basename(f), nstep, absmax, med))
        if not args.dry_run:
            st.write(os.path.join(OUT, os.path.basename(f)), format="MSEED")

    print(f"\n共检测到阶跃（按道取最大）累计 {total}")
    if not args.dry_run:
        print(f"已写出到 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

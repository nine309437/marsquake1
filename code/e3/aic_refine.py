# -*- coding: utf-8 -*-
"""③ AIC 到时精修：在模型拾取点附近用 AIC 找真实起跳，把 1 s 级误差压到样本级。

原理（Maeda 1985）：对一个窗口分成前后两段，各自服从不同方差的平稳过程，
AIC(k) = k·log(var(x[1:k])) + (n−k−1)·log(var(x[k+1:n]))
取 AIC 最小处作为到时。

用法：
  python code/e3/aic_refine.py                # 对 L1 融合的 6 个候选做精修
  python code/e3/aic_refine.py --self-test    # 用合成阶跃自检
"""

import sys
import os
import csv
import argparse

import numpy as np
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
import picking_lib as L  # noqa: E402

BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")

SEARCH = 1.5     # 在模型拾取点前后多少秒内搜索（秒）


def aic_pick(x, sr, t_guess, search=SEARCH):
    """在 t_guess 附近用 AIC 找起跳，返回精修后的时刻（相对 x 起点，秒）。"""
    i0 = max(1, int((t_guess - search) * sr))
    i1 = min(len(x) - 2, int((t_guess + search) * sr))
    if i1 - i0 < 20:
        return t_guess
    seg = x[i0:i1].astype(float)
    n = len(seg)
    best_k, best_aic = None, np.inf
    for k in range(5, n - 5):
        v1 = np.var(seg[:k])
        v2 = np.var(seg[k:])
        if v1 <= 0 or v2 <= 0:
            continue
        a = k * np.log(v1) + (n - k - 1) * np.log(v2)
        if a < best_aic:
            best_aic, best_k = a, k
    if best_k is None:
        return t_guess
    return (i0 + best_k) / sr


def self_test():
    """合成一个阶跃，检验 AIC 能否把它找回来。"""
    sr = 100.0
    n = 600
    rng = np.random.RandomState(0)
    x = rng.normal(0, 1, n)
    onset = 300                       # 第 3.00 s 起方差放大 4 倍
    x[onset:] = rng.normal(0, 4, n - onset)
    guess = 3.6                       # 故意给一个偏晚 0.6 s 的初猜
    picked = aic_pick(x, sr, guess, search=1.0)
    err = picked - onset / sr
    print(f"  合成阶跃位于 {onset/sr:.2f} s，初猜 {guess:.2f} s")
    print(f"  AIC 精修 -> {picked:.2f} s，误差 {err:+.2f} s  -> {'PASS' if abs(err) <= 0.15 else 'FAIL'}")
    return 0 if abs(err) <= 0.15 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    # 读 L1 融合结果里的 6 个候选残差（来自 verify_candidates 的输出，这里重算）
    pg = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])

    # 已知的模型拾取（成员, 残差），来自前一轮实测
    cands = [
        ("mqs2019vraw", "wide_ET", -0.11),
        ("mqs2019uygn", "wide_ET", -0.73),
        ("mqs2019onnr", "2-10_PN", +1.31),
        ("mqs2019qrns", "wide_ET", +7.39),
        ("mqs2019wrrc", "wide_ET", +20.77),
        ("mqs2019peee", "wide_PN", +36.46),
    ]

    print("%-14s %10s %12s %12s %10s" % ("事件", "模型残差", "AIC残差", "变化", "是否进±0.1"))
    n_before = n_after = 0
    for eid, member, dt in cands:
        t = pg[eid]
        f = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % t.strftime("%Y%m%d"))
        if not os.path.exists(f):
            continue
        st = L.prep(read(f).slice(t - 20, t + 40))
        band = None
        if member.startswith("2-10"):
            band = (2.0, 10.0)
        if band:
            for tr in st:
                tr.filter("bandpass", freqmin=band[0], freqmax=band[1], corners=4, zerophase=True)
        z = st.select(component="Z")[0]
        x = z.data.astype(float)
        sr = z.stats.sampling_rate
        t0 = min(tr.stats.starttime for tr in st)

        guess = 20.0 + dt          # 模型拾取相对窗起点的位置
        refined = aic_pick(x, sr, guess)
        aic_dt = (t0 + refined) - t

        if abs(dt) <= 0.1:
            n_before += 1
        if abs(aic_dt) <= 0.1:
            n_after += 1
        print("%-14s %+9.2f s %+11.2f s %+11.2f s %10s"
              % (eid, dt, aic_dt, aic_dt - dt, "是" if abs(aic_dt) <= 0.1 else "否"))

    print(f"\n±0.1 s 命中：模型 {n_before}/{len(cands)}  ->  AIC 精修后 {n_after}/{len(cands)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

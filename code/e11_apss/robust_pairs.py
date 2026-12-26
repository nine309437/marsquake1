# -*- coding: utf-8 -*-
"""E11e 稳健性检验：留一事件法 + 事件级 bootstrap。

背景：
  180 对配对（15 事件）给出 0.4–1 Hz 的 CV 0.614 -> 0.434，置换 p<0.001。
  但 CV 是在**事件级比值**（n=15）上算的，样本小，必须检验它是否由个别事件驱动。

三项检验：
  1. 留一事件（LOO）：每次去掉一个事件重跑，看 CV 降幅与 p 是否稳定
  2. 事件级 bootstrap：有放回重抽 15 个事件，看 CV 降幅的置信区间
  3. 换基线：把"未去大气"基线从「该事件静窗均值」改成「全局静窗中位数」，
     看结论是否依赖基线的选法（E11c 的伪影就是基线选法造成的）

用法：
  python code/e11_apss/robust_pairs.py
"""

import sys
import os
import csv

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PAIRS = os.path.join(BASE, "data", "processed", "e11e_pairs.csv")


def cv(x):
    return float(np.std(x) / (np.mean(x) + 1e-30))


def build(sub):
    ps = np.array([float(r["p_std"]) for r in sub])
    pm = np.array([float(r["p_mean"]) for r in sub])
    pt = np.array([float(r["p_trend"]) for r in sub])
    eq = np.array([float(r["E_q"]) for r in sub])
    ee = np.array([float(r["E_ev"]) for r in sub])
    eid = np.array([r["event_id"] for r in sub])
    X = np.column_stack([np.ones_like(ps), ps, pm, pt])
    return X, eq, ee, eid


def ratios(X, eq, ee, eid, base="event_mean", gain="model"):
    coef, *_ = np.linalg.lstsq(X, eq, rcond=None)
    pred = X @ coef
    r0, r1 = [], []
    for e in dict.fromkeys(eid):
        m = eid == e
        if base == "event_mean":
            b0 = np.mean(eq[m])
        else:
            b0 = np.median(eq)
        b1 = np.mean(pred[m]) if gain == "model" else b0
        r0.append(float(ee[m][0] / max(b0, 1e-12)))
        r1.append(float(ee[m][0] / max(b1, 1e-12)))
    return np.array(r0), np.array(r1)


def perm_p(X, eq, ee, eid, rng, n=1000):
    _, r1 = ratios(X, eq, ee, eid)
    c1 = cv(r1)
    null = []
    for _ in range(n):
        perm = rng.permutation(len(eq))
        c2, *_ = np.linalg.lstsq(X, eq[perm], rcond=None)
        p2 = X @ c2
        v = []
        for e in dict.fromkeys(eid):
            m = eid == e
            v.append(float(ee[m][0] / max(np.mean(p2[m]), 1e-12)))
        null.append(cv(np.array(v)))
    null = np.array(null)
    return c1, float(np.mean(null <= c1))


def main():
    rows = list(csv.DictReader(open(PAIRS, encoding="utf-8-sig")))
    print(f"配对 {len(rows)}")
    rng = np.random.RandomState(0)

    for band in sorted({r["band"] for r in rows}):
        sub = [r for r in rows if r["band"] == band]
        if len(sub) < 20:
            continue
        X, eq, ee, eid = build(sub)
        evs = list(dict.fromkeys(eid))
        r0, r1 = ratios(X, eq, ee, eid)

        print(f"\n==== 频带 {band} Hz   配对 {len(sub)}   事件 {len(evs)} ====")
        print(f"  全样本: CV {cv(r0):.3f} -> {cv(r1):.3f}  "
              f"降幅 {100*(cv(r0)-cv(r1))/cv(r0):.1f}%")

        # 1) 留一事件
        print("  留一事件（去掉一个后 CV 降幅是否仍为正/仍显著）:")
        drops = []
        for e in evs:
            keep = eid != e
            if keep.sum() < 10:
                continue
            Xk, eqk, eek, eidk = X[keep], eq[keep], ee[keep], eid[keep]
            a0, a1 = ratios(Xk, eqk, eek, eidk)
            d = (cv(a0) - cv(a1)) / max(cv(a0), 1e-12)
            drops.append(d)
        drops = np.array(drops)
        print(f"    降幅: 最小 {100*drops.min():.1f}%  中位 {100*np.median(drops):.1f}%  "
              f"最大 {100*drops.max():.1f}%   全为正? {'是' if drops.min() > 0 else '否'}")

        # 2) 事件级 bootstrap
        print("  事件级 bootstrap（重抽事件，2000 次）:")
        bs = []
        for _ in range(2000):
            pick = rng.choice(len(evs), len(evs), replace=True)
            idx = np.concatenate([np.where(eid == evs[k])[0] for k in pick])
            if len(idx) < 10:
                continue
            a0, a1 = ratios(X[idx], eq[idx], ee[idx], eid[idx])
            bs.append(cv(a1))
        bs = np.array(bs)
        print(f"    减法后 CV 的 95% 区间: {np.percentile(bs,2.5):.3f} – {np.percentile(bs,97.5):.3f}")

        # 3) 换基线
        print("  换基线（未去大气基线 = 全局静窗中位数）:")
        b0, b1 = ratios(X, eq, ee, eid, base="global")
        print(f"    CV {cv(b0):.3f} -> {cv(b1):.3f}  "
              f"降幅 {100*(cv(b0)-cv(b1))/max(cv(b0),1e-12):.1f}%")

        c1, pv = perm_p(X, eq, ee, eid, rng)
        print(f"  置换 p = {pv:.3f}（重算确认）")

    print("\n判读：")
    print("  · LOO 降幅全为正 -> 不是被个别事件驱动")
    print("  · bootstrap 区间不含全样本原值之外太多 -> 稳定")
    print("  · 换基线后降幅仍为正 -> 不依赖基线选法（E11c 的坑）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

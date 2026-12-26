# -*- coding: utf-8 -*-
"""E11e 分析：小时级真实气压的回归与减法（读 e11e_pairs.csv）。

与 E11c/E11d 的差别：
  - 气压特征来自**真实气压在 ±30 分钟窗内的统计**（不是 5 分钟，也不是 LMST 代理）
  - 样本是「静窗能量 + 当地气压特征」的**配对**，样本量随事件数成倍增加
  - 判据顺序（本项目八查）：先看回归 R^2 > 0 成立，再看 CV 收窄，最后过置换

用法：
  python code/e11_apss/analyze_pairs.py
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


def main():
    if not os.path.exists(PAIRS):
        print("缺配对文件")
        return 1
    rows = list(csv.DictReader(open(PAIRS, encoding="utf-8-sig")))
    print(f"配对样本 {len(rows)}")
    if not rows:
        return 1

    evs = sorted({r["event_id"] for r in rows})
    print(f"事件 {len(evs)}")

    rng = np.random.RandomState(0)
    for band in sorted({r["band"] for r in rows}):
        sub = [r for r in rows if r["band"] == band]
        if len(sub) < 20:
            print(f"\n频带 {band}: 样本 {len(sub)} 不足")
            continue
        ps = np.array([float(r["p_std"]) for r in sub])
        pm = np.array([float(r["p_mean"]) for r in sub])
        pt = np.array([float(r["p_trend"]) for r in sub])
        eq = np.array([float(r["E_q"]) for r in sub])
        ee = np.array([float(r["E_ev"]) for r in sub])
        eid = np.array([r["event_id"] for r in sub])

        print(f"\n==== 频带 {band} Hz   配对 {len(sub)}   事件 {len(set(eid))} ====")
        print(f"  气压标准差 {ps.min():.2f}-{ps.max():.2f} Pa（中位 {np.median(ps):.2f}）")
        print(f"  气压均值   {pm.min():.1f}-{pm.max():.1f} Pa")
        print(f"  静窗能量   {eq.min():.2e}-{eq.max():.2e}")

        X = np.column_stack([np.ones_like(ps), ps, pm, pt])
        coef, *_ = np.linalg.lstsq(X, eq, rcond=None)
        pred = X @ coef
        ss_res = float(np.sum((eq - pred) ** 2))
        ss_tot = float(np.sum((eq - eq.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        print(f"  回归 E_q ~ (p_std, p_mean, p_trend): R^2 = {r2:.3f}")

        # 每事件一个比值
        ratio0, ratio1 = [], []
        for e in dict.fromkeys(eid):
            m = eid == e
            ratio0.append(float(ee[m][0] / np.mean(eq[m])))
            ratio1.append(float(ee[m][0] / max(np.mean(pred[m]), 1e-12)))
        ratio0 = np.array(ratio0); ratio1 = np.array(ratio1)

        print(f"  未去大气   : 中位 {np.median(ratio0):.3f}  CV {cv(ratio0):.3f}  (n={len(ratio0)})")
        print(f"  去小时级气压: 中位 {np.median(ratio1):.3f}  CV {cv(ratio1):.3f}")

        cvs = []
        for _ in range(2000):
            perm = rng.permutation(len(sub))
            c2, *_ = np.linalg.lstsq(X, eq[perm], rcond=None)
            p2 = X @ c2
            v = []
            for e in dict.fromkeys(eid):
                m = eid == e
                v.append(float(ee[m][0] / max(np.mean(p2[m]), 1e-12)))
            cvs.append(cv(np.array(v)))
        cvs = np.array(cvs)
        pv = float(np.mean(cvs <= cv(ratio1)))
        print(f"  置换 CV 中位 {np.median(cvs):.3f} (P5 {np.percentile(cvs,5):.3f} "
              f"P95 {np.percentile(cvs,95):.3f})   p = {pv:.3f}")

        # 判据（八查顺序：回归先成立）
        if not np.isfinite(r2) or r2 <= 0:
            print("  判定: 回归不成立（R^2≤0），减法无依据 → 不予声称")
        elif pv >= 0.05:
            print("  判定: 与置换无法区分 → 伪影")
        else:
            print(f"  判定: 减法优于置换（p={pv:.3f}），效应量 CV {cv(ratio0):.3f}→{cv(ratio1):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

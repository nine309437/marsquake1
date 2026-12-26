# -*- coding: utf-8 -*-
"""E11c：大气预测减法 —— 用 APSS 气压解释并扣除地震背景能量。

数据：
  data/processed/e11b_pressure.csv —— 每个事件时刻 ±300 s 内的气压统计
    （p_mean / p_std / p_min / p_max，单位 Pa）

设计（尽量贴近文献的做法，但受样本量限制做了简化）：

  1. 对每个有气压的事件，取两个地震窗口：
       事件窗  E_ev  : [Pg-20, Pg+40]（60 s）
       同 sol 静窗 E_q : 同一 sol 内、距事件 > 2 h 的随机时刻
     分别算 0.4–1 Hz 与 2.2–2.6 Hz 的包络均值。

  2. 检验大气耦合：
       E_q ~ f(p_std)    —— 静窗能量能否被同 sol 的气压起伏解释？
     报线性拟合的斜率、R² 与相关系数。

  3. 做减法：
       用第 2 步的拟合式预测事件时刻的"应有背景"
       E_q_pred = a + b * p_std(event)
       然后比较两种信噪比：
       原始   SNR0 = E_ev / E_q
       减法后 SNR1 = E_ev / E_q_pred
     若减法有效，SNR1 的分布应比 SNR0 更集中、更少受大气状态影响。

  4. 判据：
       报 E_ev/E_q 与 E_ev/E_q_pred 的中位数、分位数，
       以及两者的离散度（变异系数）。减法有效 = 离散度明显下降。

用法：
  python code/e11_apss/atmos_subtract.py
"""

import sys
import os
import csv
import glob

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import picking_lib as L  # noqa: E402

RAW = os.path.join(BASE, "data", "raw", "insight")
PRES = os.path.join(BASE, "data", "processed", "e11b_pressure.csv")
OUT = os.path.join(BASE, "data", "processed", "e11c_result.csv")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
NPTS = int((BEFORE + AFTER) * SR)
HALF = 250
BANDS = [(0.4, 1.0), (2.2, 2.6)]


def bandpass(x, lo, hi):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def env_mean(x, center=HALF):
    e = np.abs(hilbert(x))
    k = int(0.5 * SR)
    if k > 1:
        e = np.convolve(e, np.ones(k) / k, mode="same")
    a, b = max(0, center - HALF), min(len(e), center + HALF)
    if b - a < 10:
        return np.nan
    return float(np.mean(e[a:b]))


def find_file(t):
    key = t.strftime("%Y%m%d")
    p = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % key)
    return p if os.path.exists(p) else None


def main():
    if not os.path.exists(PRES):
        print(f"缺气压文件: {PRES}")
        return 1
    press = list(csv.DictReader(open(PRES, encoding="utf-8-sig")))
    print(f"有气压的事件: {len(press)}")

    rng = np.random.RandomState(0)
    rows = []
    for i, r in enumerate(press, 1):
        t = UTCDateTime(r["time"])
        f = find_file(t)
        if not f:
            continue
        try:
            st = L.prep(read(f).slice(t - BEFORE, t + AFTER))
        except Exception:
            continue
        if len(st) == 0 or st[0].stats.npts < NPTS - 5:
            continue
        ztr = st.select(component="Z")
        if not ztr:
            continue
        z = ztr[0].data.astype(float)[:NPTS]

        # 同 sol 静窗：距事件 2–6 小时
        tq = t - rng.uniform(2, 6) * 3600
        try:
            qst = L.prep(read(f).slice(tq - BEFORE, tq + AFTER))
            qz = qst.select(component="Z")[0].data.astype(float)[:NPTS]
            if len(qz) < NPTS - 5:
                continue
        except Exception:
            continue

        for lo, hi in BANDS:
            ev = env_mean(bandpass(z, lo, hi))
            qv = env_mean(bandpass(qz, lo, hi), center=NPTS // 2)
            if not np.isfinite(ev) or not np.isfinite(qv) or qv <= 0:
                continue
            rows.append({"event_id": r["event_id"], "band": "%g-%g" % (lo, hi),
                         "p_std": float(r["p_std"]), "p_mean": float(r["p_mean"]),
                         "E_ev": ev, "E_q": qv, "ratio": ev / qv})
        if i % 5 == 0:
            print(f"  {i}/{len(press)}  已得 {len(rows)} 条")

    if len(rows) < 8:
        print(f"样本太少（{len(rows)}），无法回归")
        return 1

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    for band in sorted({r["band"] for r in rows}):
        sub = [r for r in rows if r["band"] == band]
        ps = np.array([r["p_std"] for r in sub])
        eq = np.array([r["E_q"] for r in sub])
        ee = np.array([r["E_ev"] for r in sub])

        print(f"\n==== 频带 {band} Hz   样本 {len(sub)} ====")

        # 1) 大气耦合：静窗能量 vs 气压起伏
        if np.std(ps) > 0 and np.std(eq) > 0:
            a, b = np.polyfit(ps, eq, 1)
            pred = a + b * ps
            ss_res = float(np.sum((eq - pred) ** 2))
            ss_tot = float(np.sum((eq - eq.mean()) ** 2))
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            rc = float(np.corrcoef(ps, eq)[0, 1])
            print(f"  静窗能量 ~ 气压标准差: 斜率 {b:.3e}  R^2 {r2:.3f}  r {rc:+.3f}")
        else:
            a, b = 0.0, 0.0
            r2 = rc = float("nan")
            print("  气压起伏无变化，无法回归")

        # 2) 减法前后比较
        q_pred = a + b * ps
        q_pred = np.where(q_pred > 0, q_pred, np.median(eq))
        ratio0 = ee / eq
        ratio1 = ee / q_pred

        def stat(x, name):
            cv = float(np.std(x) / (np.mean(x) + 1e-30))
            print(f"  {name}: 中位 {np.median(x):.3f}  P25 {np.percentile(x,25):.3f} "
                  f"P75 {np.percentile(x,75):.3f}  变异系数 {cv:.3f}")
            return cv

        cv0 = stat(ratio0, "减法前 E_ev/E_q   ")
        cv1 = stat(ratio1, "减法后 E_ev/E_qpred")
        print(f"  变异系数变化: {cv0:.3f} → {cv1:.3f} "
              f"({'下降，减法有效' if cv1 < cv0 * 0.95 else '未明显下降'})")

    print(f"\n明细: {OUT}")
    print("\n判读要点：")
    print("  · R^2 高 → 气压确实解释背景噪声（大气耦合成立）")
    print("  · 变异系数下降 → 减法让信噪比不再受大气状态污染")
    print("  · 若 R^2 低，减法没有依据，不能宣称有效")
    return 0


if __name__ == "__main__":
    sys.exit(main())

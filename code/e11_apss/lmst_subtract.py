# -*- coding: utf-8 -*-
"""E11d：用 LMST 谐波做大气预测减法（零新增下载，覆盖全部 608 事件）。

动机：
  E11c 用 ±5 分钟气压做回归，R² 为负、减法被置换对照判定为伪影。
  原因是尺度错配——10 分钟尺度的气压起伏只有 0.2 Pa（0.03%）。
  真正含大气信息的是**日周期分量**（E8 实测噪声有 2.8 倍日调制）。

  LMST（火星地方时）就是大气潮汐相位的直接代理，且对全部事件可得。

设计：
  1. 对每个事件，取
       事件窗 [Pg-20, Pg+40]  -> E_ev
       同一 sol 内 4 个静窗（LMST 均匀分布）-> E_q + 各自的 LMST
  2. 用全部静窗样本拟合 LMST 的 1、2 次谐波：
        E_q ≈ a + b1*cos(2π t/24) + c1*sin(2π t/24)
                + b2*cos(4π t/24) + c2*sin(4π t/24)
  3. 在事件时刻的 LMST 上预测背景 E_q_pred，算两种信噪比：
        SNR0 = E_ev / E_q(最近的静窗)        （未去大气）
        SNR1 = E_ev / E_q_pred                （去掉日周期后）
  4. 判据（必须过对照）：
       - 报告 R²（谐波模型能解释多少背景能量方差）
       - 报告 SNR0 / SNR1 的分布与变异系数
       - **置换对照**：打乱静窗的 LMST 标签，重做拟合与减法 2000 次，
         若 CV 下降与置换无法区分，则判为伪影（这正是 E11c 踩的坑）

用法：
  python code/e11_apss/lmst_subtract.py --limit 0     # 全部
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
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import picking_lib as L  # noqa: E402

RAW = os.path.join(BASE, "data", "raw", "insight")
V14 = os.path.join(BASE, "data", "processed", "v14")
OUT = os.path.join(BASE, "data", "processed", "e11d_result.csv")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
NPTS = int((BEFORE + AFTER) * SR)
HALF = 250
BANDS = [(0.4, 1.0), (2.2, 2.6)]
SOL = 88775.244
EPOCH = UTCDateTime("2018-11-26T05:00:00")
N_QUIET = 4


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
    if b - a < 10:
        return np.nan
    return float(np.mean(e[a:b]))


def harmonics(lmst, deg=2):
    """LMST(小时) -> 设计矩阵列。"""
    cols = [np.ones_like(lmst)]
    for k in (1, 2)[:deg]:
        w = 2 * np.pi * k * lmst / 24.0
        cols.append(np.cos(w)); cols.append(np.sin(w))
    return np.column_stack(cols)


def load_events(limit=0):
    pg = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                try:
                    pg[r["event_id"]] = UTCDateTime(r["time"])
                except Exception:
                    pass
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))
    out = []
    for eid, t in sorted(pg.items()):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                out.append((eid, t, p, t0, t1))
                break
    return out[:limit] if limit else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quiet", type=int, default=N_QUIET)
    args = ap.parse_args()

    events = load_events(limit=args.limit)
    print(f"可评估事件 {len(events)}，每事件 {args.quiet} 个静窗")

    recs = []      # 事件记录
    qsamples = []  # 静窗样本 (lmst, band, E)
    rng = np.random.RandomState(0)

    for i, (eid, t, path, t_day0, t_day1) in enumerate(events, 1):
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

        # 事件窗的各频带能量
        ev = {}
        for lo, hi in BANDS:
            v = env_mean(bandpass(z, lo, hi), HALF)
            if np.isfinite(v):
                ev["%g-%g" % (lo, hi)] = v
        if not ev:
            continue

        # 同 sol 内均匀分布的静窗（LMST 覆盖一个日周期）
        quiet_ok = 0
        for k in range(args.quiet):
            frac = (k + 0.5) / args.quiet
            tq = t_day0 + frac * (t_day1 - t_day0)
            if abs(tq - t) < 3600:
                continue
            try:
                qst = L.prep(read(path).slice(tq - BEFORE, tq + AFTER))
            except Exception:
                continue
            if len(qst) == 0 or qst[0].stats.npts < NPTS - 5:
                continue
            qz = qst.select(component="Z")[0].data.astype(float)[:NPTS]
            if len(qz) < NPTS - 5:
                continue
            lm = lmst_hours(tq)
            for lo, hi in BANDS:
                v = env_mean(bandpass(qz, lo, hi), NPTS // 2)
                if np.isfinite(v):
                    qsamples.append({"lmst": lm, "band": "%g-%g" % (lo, hi), "E": v})
            quiet_ok += 1

        if quiet_ok == 0:
            continue
        recs.append({"event_id": eid, "lmst": lmst_hours(t), "ev": ev})
        if i % 25 == 0:
            print(f"  {i}/{len(events)}  事件 {len(recs)}  静窗样本 {len(qsamples)}")

    if len(recs) < 20:
        print(f"事件太少（{len(recs)}）")
        return 1

    print(f"\n事件 {len(recs)}，静窗样本 {len(qsamples)}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    for band in sorted({s["band"] for s in qsamples}):
        qsub = [s for s in qsamples if s["band"] == band]
        esub = [r for r in recs if band in r["ev"]]
        if len(qsub) < 20 or len(esub) < 10:
            continue
        ql = np.array([s["lmst"] for s in qsub])
        qE = np.array([s["E"] for s in qsub])
        el = np.array([r["lmst"] for r in esub])
        eE = np.array([r["ev"][band] for r in esub])

        print(f"\n==== 频带 {band} Hz   事件 {len(esub)}  静窗 {len(qsub)} ====")

        def fit_predict(lq, Eq, le, deg=2):
            X = harmonics(lq, deg)
            coef, *_ = np.linalg.lstsq(X, Eq, rcond=None)
            pred_q = X @ coef
            ss_res = float(np.sum((Eq - pred_q) ** 2))
            ss_tot = float(np.sum((Eq - Eq.mean()) ** 2))
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            Xe = harmonics(le, deg)
            return np.clip(Xe @ coef, 1e-12, None), r2

        pred, r2 = fit_predict(ql, qE, el)
        raw_q = np.full_like(eE, np.median(qE))    # 基线：用静窗中位数
        ratio0 = eE / np.clip(raw_q, 1e-12, None)
        ratio1 = eE / pred

        def cv(x):
            return float(np.std(x) / (np.mean(x) + 1e-30))

        print(f"  谐波模型解释背景方差 R^2 = {r2:.3f}")
        print(f"  未去大气: 中位 {np.median(ratio0):.3f}  CV {cv(ratio0):.3f}")
        print(f"  去日周期: 中位 {np.median(ratio1):.3f}  CV {cv(ratio1):.3f}")

        # 置换对照：打乱静窗 LMST 标签
        cvs = []
        for _ in range(2000):
            perm = rng.permutation(len(ql))
            p2, _ = fit_predict(ql[perm], qE, el)
            cvs.append(cv(eE / p2))
        cvs = np.array(cvs)
        pv = float(np.mean(cvs <= cv(ratio1)))
        print(f"  置换 CV 中位 {np.median(cvs):.3f} (P5 {np.percentile(cvs,5):.3f} "
              f"P95 {np.percentile(cvs,95):.3f})   p(CV<=真实) = {pv:.3f}")
        verdict = ("减法有效（优于置换）" if pv < 0.05 else
                   "与置换无法区分 → 伪影" if pv > 0.2 else "边缘，需更多样本")
        print(f"  判定: {verdict}")

    # 落盘
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["event_id", "lmst", "band", "E_ev"])
        w.writeheader()
        for r in recs:
            for band, v in r["ev"].items():
                w.writerow({"event_id": r["event_id"], "lmst": round(r["lmst"], 2),
                            "band": band, "E_ev": v})
    print(f"\n明细: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

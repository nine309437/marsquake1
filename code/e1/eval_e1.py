# -*- coding: utf-8 -*-
"""E1 评估：用 MQS 目录的 Pg/Sg 到时做基准，评估 PhaseNet 零样本拾取。

流程：
  1. 读目录 → 取带 Pg 的事件
  2. 扫本地 mseed → 找出覆盖该事件的波形
  3. 在 Pg 前后切窗（不告诉模型答案，模型只看波形）
  4. 推理 → 最近拾取与目录到时的差
  5. 容差内记为正确，统计检出率与残差

用法：
  python code/e1/eval_e1.py [--tol 0.2] [--thresholds 0.3,0.05]
"""

import sys
import os
import csv
import glob
import argparse
from collections import defaultdict

import numpy as np
from obspy import read, UTCDateTime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import picking_lib as L

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")

# PhaseNet 的标准输入是 3×3001（100 Hz 下 30.01 s）。
# 窗口必须做成刚好 30 s 左右，且让 Pg 落在窗内约 10 s 处；
# 用 [Pg-30, Pg+90] 会让模型只处理前 30 s，Pg 正好被切在边界外——实测过，全零。
WIN_BEFORE = 10.0     # Pg 之前保留（秒）
WIN_AFTER = 20.01     # Pg 之后保留（秒），合起来约 30 s


def load_catalog():
    """返回 {event_id: {"Pg": t, "Sg": t, ...}}，时间为 UTCDateTime。"""
    path = os.path.join(PROC, "mqs_arrivals.csv")
    ev = defaultdict(dict)
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                ev[r["event_id"]][r["phase"]] = UTCDateTime(r["time"])
            except Exception:
                continue
    return ev


def scan_data():
    """返回 [(path, t_start, t_end, sampling_rate), ...]"""
    out = []
    for p in sorted(glob.glob(os.path.join(RAW, "*.mseed"))):
        try:
            st = read(p, headonly=True)
            t0 = min(tr.stats.starttime for tr in st)
            t1 = max(tr.stats.endtime for tr in st)
            sr = st[0].stats.sampling_rate
            out.append((p, t0, t1, sr))
        except Exception as e:
            print(f"  跳过 {os.path.basename(p)}: {e}")
    return out


def nearest(picks, target, phase_key):
    """在一组到时里找离 target 最近的一个，返回 (dt, 到时) 或 (None, None)。"""
    if not picks:
        return None, None
    best, best_t = None, None
    for t in picks:
        d = abs(t - target)
        if best is None or d < best:
            best, best_t = d, t
    return best, best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=0.2, help="判对容差（秒）")
    ap.add_argument("--thresholds", default="0.3,0.05")
    args = ap.parse_args()
    ths = [float(x) for x in args.thresholds.split(",")]

    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("instance")

    catalog = load_catalog()
    files = scan_data()

    print(f"目录事件: {len(catalog)}   本地波形: {len(files)}")
    for p, t0, t1, sr in files:
        print(f"  {os.path.basename(p):<34} {t0} → {t1}  {sr:g} Hz")

    # 配对：事件 Pg 落在哪个文件里
    pairs = []
    for eid, ph in catalog.items():
        pg = ph.get("Pg")
        if pg is None:
            continue
        for p, t0, t1, sr in files:
            if t0 <= pg <= t1:
                pairs.append((eid, ph, p, sr))
                break

    print(f"可评估事件（Pg 落在本地数据内）: {len(pairs)}")
    if not pairs:
        print("\n没有可评估事件——需要下载覆盖目录事件日期的波形。")
        return 1

    rows = []
    for th in ths:
        stat = {"n": 0, "p_hit": 0, "p_false": 0, "dts": []}
        for eid, ph, path, sr in pairs:
            pg = ph["Pg"]
            st = read(path)
            try:
                st = st.slice(pg - WIN_BEFORE, pg + WIN_AFTER)
                if len(st) == 0:
                    continue
                # 先重采样到 100 Hz 再判长度；20 Hz 原始切片只有 600 点，
                # 若在重采样前判长度会把全部窗口误杀（实测踩过）。
                st = L.prep(st)
                if st[0].stats.npts < 3001:
                    continue
            except Exception:
                continue

            stat["n"] += 1
            detail = L.picks_detail(st, model, th, th)
            t0 = min(tr.stats.starttime for tr in st)

            # 模型输出的到时是相对窗起点，换算成绝对时间
            p_abs = [t0 + t for t, _ in detail.get("P", [])]
            s_abs = [t0 + t for t, _ in detail.get("S", [])]

            dt, hit = nearest(p_abs, pg, "P")
            if dt is not None and dt <= args.tol:
                stat["p_hit"] += 1
                stat["dts"].append(dt)
            elif len(p_abs) > 1:
                stat["p_false"] += max(0, len(p_abs) - 1)

            rows.append({
                "threshold": th, "event_id": eid, "file": os.path.basename(path),
                "sr": sr, "pg_catalog": str(pg),
                "n_p_picks": len(p_abs), "n_s_picks": len(s_abs),
                "dt_p": "" if dt is None else round(dt, 3),
                "hit": "" if dt is None else int(dt <= args.tol),
            })

        if stat["n"]:
            prec = stat["p_hit"] / max(1, stat["p_hit"] + stat["p_false"])
            dts = np.array(stat["dts"]) if stat["dts"] else np.array([np.nan])
            print(f"\n阈值 {th}:  事件 {stat['n']}  "
                  f"P 命中 {stat['p_hit']}  命中率 {stat['p_hit']/stat['n']:.2%}  "
                  f"中位残差 {np.nanmedian(dts):.3f} s  最大 {np.nanmax(dts):.3f} s")

    out = os.path.join(PROC, "e1_results.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n明细已导出: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

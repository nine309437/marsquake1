# -*- coding: utf-8 -*-
"""L1 三件套在事件窗上的评估：多频带集成 / 双模型集成 / 测试时增强。

与 eval_e1.py 的区别：
  - 基线之外再跑三种免训练适配，逐事件对比「有没有拾取」
  - 判据统一：窗口内模型输出至少一个 P 拾取，且该拾取在阈值之上
  - 同时记录每个窗口的最大 P 概率，便于看「差多少」而不只是「有没有」

用法：
  python code/e1/eval_l1.py [--max 67] [--tol 0.2]
"""

import sys
import os
import csv
import glob
import argparse

import numpy as np
from obspy import read, UTCDateTime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import picking_lib as L

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")

WIN_BEFORE, WIN_AFTER = 10.0, 20.01
TH = L.MARS_THRESHOLD


def load_pairs():
    pg = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])

    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))

    pairs = []
    for eid, t in sorted(pg.items()):
        for p, t0, t1 in spans:
            if t0 <= t <= t1:
                pairs.append((eid, t, p))
                break
    return pairs


def pmax_of(st, model):
    ann = model.annotate(st)
    vals = [float(np.max(tr.data)) for tr in ann if tr.id.endswith("PhaseNet_P")]
    return max(vals) if vals else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=0, help="只跑前 N 个事件（0=全部）")
    args = ap.parse_args()

    import seisbench.models as sbm
    pn = sbm.PhaseNet.from_pretrained("instance")
    et = sbm.EQTransformer.from_pretrained("instance")

    pairs = load_pairs()
    if args.max:
        pairs = pairs[:args.max]
    print(f"事件数: {len(pairs)}   阈值: {TH}   容差: 不适用（只统计有无拾取）")

    stats = {"基线": [0, []], "多频带": [0, []], "双模型": [0, []], "TTA": [0, []]}

    for i, (eid, pg, path) in enumerate(pairs, 1):
        st = read(path).slice(pg - WIN_BEFORE, pg + WIN_AFTER)
        if len(st) == 0:
            continue
        st = L.prep(st)
        if st[0].stats.npts < 3001:
            continue

        # 基线
        d = L.picks_detail(st, pn, TH, TH)
        v = pmax_of(st, pn)
        if d.get("P"):
            stats["基线"][0] += 1
        stats["基线"][1].append(v)

        # 多频带集成
        try:
            r = L.band_ensemble(st, pn, p_th=TH, s_th=TH)
            if r["P"]:
                stats["多频带"][0] += 1
            stats["多频带"][1].append(v)
        except Exception as e:
            print("   多频带失败:", str(e)[:60])

        # 双模型集成
        try:
            r = L.model_ensemble(st, [pn, et], p_th=TH, s_th=TH)
            if r["P"]:
                stats["双模型"][0] += 1
            stats["双模型"][1].append(v)
        except Exception as e:
            print("   双模型失败:", str(e)[:60])

        # 测试时增强
        try:
            r = L.tta_picks(st, pn, p_th=TH, s_th=TH)
            if r["P"]:
                stats["TTA"][0] += 1
            stats["TTA"][1].append(v)
        except Exception as e:
            print("   TTA 失败:", str(e)[:60])

        if i % 10 == 0:
            print(f"  已处理 {i}/{len(pairs)}")

    n = len(stats["基线"][1])
    print("\n" + "=" * 62)
    print("%-10s %10s %14s %14s" % ("策略", "有P拾取", "最大P概率", "P概率中位"))
    for k, (hits, probs) in stats.items():
        if not probs:
            continue
        print("%-10s %10s %14.5f %14.5f"
              % (k, f"{hits}/{n}", np.max(probs), np.median(probs)))

    print("\n判定：若四种策略的「有P拾取」都是 0，则免训练适配无法救回，需域内微调。")


if __name__ == "__main__":
    main()

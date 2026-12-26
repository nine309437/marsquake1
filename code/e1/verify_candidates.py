# -*- coding: utf-8 -*-
"""核对概率级融合挑出的候选事件：到时是否对上目录 Pg。

对每个高概率事件，用产生该概率的「模型 + 频带」组合重新推理，
取 classify 的绝对到时，与 MQS Pg 比较。

用法：python code/e1/verify_candidates.py
"""

import sys
import os
import csv

import numpy as np
from obspy import read, UTCDateTime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import picking_lib as L

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")
INSPECT_DIR = os.environ.get("INSIGHT_DIR", RAW)

BEFORE, AFTER = 20.0, 40.01
TOLS = [0.1, 0.2, 0.5, 1.0, 2.0]   # 同时报多档容差，便于看「大致对」与「精确对」的差别


def main():
    import seisbench.models as sbm
    pn = sbm.PhaseNet.from_pretrained("instance")
    et = sbm.EQTransformer.from_pretrained("instance")
    models = {"PN": pn, "ET": et}

    bands = {"wide": None}
    for lo, hi in L.BANDS:
        bands["%g-%g" % (lo, hi)] = (lo, hi)

    pg = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])

    rows = list(csv.DictReader(open(os.path.join(PROC, "e1_prob_fusion.csv"), encoding="utf-8-sig")))
    # 取所有 max_member > 0.05 的事件
    cands = [r for r in rows if r["max_member"] and float(r["max_member"]) > 0.05]
    print(f"候选事件 {len(cands)} 个（max_member > 0.05）\n")

    hits = 0
    residuals = []
    for r in sorted(cands, key=lambda x: -float(x["max_member"])):
        eid = r["event_id"]
        # 找出哪个成员贡献了最大概率
        best_key, best_val = None, -1.0
        for k, v in r.items():
            if k in ("event_id", "max_member", "mean_member") or not v:
                continue
            try:
                fv = float(v)
            except ValueError:
                continue
            if fv > best_val:
                best_val, best_key = fv, k
        if best_key is None:
            continue
        # 解析成员名：<band>_<model>，band 可能是 wide 或 "1-5" 这种
        if best_key.endswith("_ET"):
            model_name, band_key = "ET", best_key[:-3]
        else:
            model_name, band_key = "PN", best_key[:-3]
        band = bands.get(band_key)

        t = pg[eid]
        f = os.path.join(INSPECT_DIR, "XB.ELYSE.02.BH.%s.mseed" % t.strftime("%Y%m%d"))
        if not os.path.exists(f):
            print(f"{eid}: 缺数据文件")
            continue
        st = L.prep(read(f).slice(t - BEFORE, t + AFTER))
        if band:
            for tr in st:
                tr.filter("bandpass", freqmin=band[0], freqmax=band[1], corners=4, zerophase=True)
        if st[0].stats.npts < 6001:
            print(f"{eid}: 窗口太短 {st[0].stats.npts}")
            continue

        d = L.picks_detail(st, models[model_name], 0.05, 0.05)
        t0 = min(x.stats.starttime for x in st)
        plist = [(t0 + x, v) for x, v in d.get("P", [])]

        best_dt = None
        for at, v in plist:
            dt = float(at - t)
            if best_dt is None or abs(dt) < abs(best_dt):
                best_dt = dt

        ok = best_dt is not None and abs(best_dt) <= 2.0
        if ok:
            hits += 1
        if best_dt is not None:
            residuals.append((eid, best_dt))
        print("%-14s 成员=%-10s 概率=%.4f  P拾取数=%d  最近残差=%s  -> %s"
              % (eid, best_key, best_val, len(plist),
                 ("%+.2f s" % best_dt) if best_dt is not None else "无拾取",
                 "命中" if best_dt is not None and abs(best_dt) <= 0.1 else "未命中(±0.1s)"))

    print(f"\n命中 {hits}/{len(cands)}（容差 ±2 s）")
    print("\n各容差下的命中数：")
    for tol in TOLS:
        n_hit = sum(1 for _, dt in residuals if abs(dt) <= tol)
        print("  ±%-5.1f s : %d/%d" % (tol, n_hit, len(cands)))
    print("\n全部候选残差（按绝对值升序）：")
    for eid, dt in sorted(residuals, key=lambda x: abs(x[1])):
        print("  %-14s %+7.2f s" % (eid, dt))


if __name__ == "__main__":
    main()

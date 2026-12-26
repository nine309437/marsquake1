# -*- coding: utf-8 -*-
"""概率级融合：修正上一轮「pick 级投票」的结构性缺陷。

问题：L1 三件套用的是拾取级投票——先要求每个成员产出拾取，再看票数。
      当所有成员都静默（概率低于阈值）时，投票必然为空，
      所以「三件套也 0 检出」是**自动成立**的，不能算独立证据。

本脚本改为在**概率曲线**层面融合：
  - 每个成员给出窗口内最大 P 概率
  - 融合方式：取最大值（OR 逻辑）与取平均（均值逻辑）
  - 统计有多少事件在融合后越过阈值

这样才真正回答「免训练适配能不能把低于阈值的东西推过阈值」。

用法：python code/e1/eval_prob_fusion.py [--max N]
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
INSPECT_DIR = os.environ.get("INSIGHT_DIR", RAW)

BEFORE, AFTER = 20.0, 40.01   # 60 s 窗口。
# 不能只用 30 s：EQTransformer 需要 6000 个采样点（60 s），
# 给 30 s 会直接返回空流（实测：annotate 输出 0 道），
# 于是「双模型」里 EQTransformer 从未被真正评估过。
BANDS = L.BANDS


def pmax_of(st, model):
    """取某个成员的最大 P 概率。

    过滤条件必须写成 endswith("_P")，不能写 endswith("PhaseNet_P")：
    EQTransformer 的输出通道叫 EQTransformer_P，硬编码模型名会把它漏掉。
    """
    ann = model.annotate(st)
    vals = []
    for tr in ann:
        last = tr.id.split(".")[-1]
        if last.endswith("_P"):
            vals.append(float(np.max(tr.data)))
    return max(vals) if vals else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=0)
    args = ap.parse_args()

    import seisbench.models as sbm
    pn = sbm.PhaseNet.from_pretrained("instance")
    et = sbm.EQTransformer.from_pretrained("instance")

    pg = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])

    spans = []
    for p in sorted(glob.glob(os.path.join(INSPECT_DIR, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))

    pairs = []
    for eid, t in sorted(pg.items()):
        for p, t0, t1 in spans:
            if t0 <= t <= t1:
                pairs.append((eid, t, p))
                break
    if args.max:
        pairs = pairs[:args.max]

    rows = []
    print(f"事件数 {len(pairs)}；逐事件计算各成员的最大 P 概率…")
    for i, (eid, t, path) in enumerate(pairs, 1):
        st = read(path).slice(t - BEFORE, t + AFTER)
        if len(st) == 0:
            continue
        st = L.prep(st)
        if st[0].stats.npts < 3001:
            continue

        vals = {}
        vals["wide_PN"] = pmax_of(st, pn)
        vals["wide_ET"] = pmax_of(st, et)
        for lo, hi in BANDS:
            s = st.copy()
            for tr in s:
                tr.filter("bandpass", freqmin=lo, freqmax=hi, corners=4, zerophase=True)
            vals[f"{lo:g}-{hi:g}_PN"] = pmax_of(s, pn)

        v = np.array([x for x in vals.values() if not np.isnan(x)])
        rows.append({
            "event_id": eid, **{k: round(float(x), 6) for k, x in vals.items()},
            "max_member": round(float(v.max()), 6) if len(v) else np.nan,
            "mean_member": round(float(v.mean()), 6) if len(v) else np.nan,
        })
        if i % 10 == 0:
            print(f"  {i}/{len(pairs)}")

    out = os.path.join(PROC, "e1_prob_fusion.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    arr_max = np.array([r["max_member"] for r in rows])
    arr_mean = np.array([r["mean_member"] for r in rows])

    print("\n" + "=" * 58)
    print(f"事件数: {len(rows)}")
    print("%-22s %10s %10s %10s" % ("指标", "最大", "中位", ">0.05 个数"))
    print("%-22s %10.5f %10.5f %10d" % ("单成员最大（基线标准）", arr_max.max(),
                                        np.median(arr_max), int((arr_max > 0.05).sum())))
    print("%-22s %10.5f %10.5f %10d" % ("取平均后", arr_mean.max(),
                                        np.median(arr_mean), int((arr_mean > 0.05).sum())))
    for th in (0.02, 0.01):
        print("  阈值 %.2f 时，融合后越线事件数: max=%d  mean=%d"
              % (th, int((arr_max > th).sum()), int((arr_mean > th).sum())))

    print("\n明细:", out)
    print("判定：若融合后最大概率仍远低于 0.05，说明不是阈值问题，是模型确实判为噪声。")


if __name__ == "__main__":
    main()

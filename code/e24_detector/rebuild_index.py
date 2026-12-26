# -*- coding: utf-8 -*-
"""重建 E24 数据集的"样本索引 → (文件, 起始时刻)"映射（只记录元数据，不存波形）。

为什么需要：e24_ds.npz 只存了裁剪后的数组，没有时间戳；而"法医比对"要求
从原始 MSEED 重新切窗。build_dataset.py 的抽取过程是确定性的（rng=RandomState(7)，
文件按名排序，事件按 id 排序），因此按同样顺序重跑一遍即可复刻索引映射。

输出：data/processed/e24_window_index.csv
      sample_index,kind,file,t0_iso,event_id
"""

import os
import sys
import csv
import glob
import numpy as np
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
V14 = os.path.join(BASE, "data", "processed", "v14")
OUT = os.path.join(BASE, "data", "processed", "e24_window_index.csv")
E23 = os.path.join(BASE, "data", "processed", "e23_downgrade.csv")

FS = 20.0
NS = 1200
BEFORE, AFTER = 20.0, 40.0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    pg, allt = {}, []
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            t = UTCDateTime(r["time"]); allt.append(float(t))
            if r["phase"] == "Pg":
                pg[r["event_id"]] = t
    allt = np.array(sorted(allt))

    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    day_of = {p: os.path.basename(p).split(".")[-2] for p in files}
    spans = []
    for p in files:
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))

    def pick_file(t):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                return p
        return None

    rows = []
    idx = 0
    # ---- 正样本：事件窗（顺序 = 事件 id 排序）----
    for eid, t in sorted(pg.items()):
        p = pick_file(t)
        if p is None:
            continue
        rows.append((idx, "pos", p, t - BEFORE, eid)); idx += 1
    n_pos = idx
    print("pos", n_pos, flush=True)

    # ---- 负样本：每文件 7 个随机窗（与 build_dataset.py 完全同一 rng 序列）----
    rng = np.random.RandomState(7)
    for p, t0, t1 in spans:
        dur = float(t1 - t0)
        if dur < 3000:
            continue
        for _ in range(7):
            off = rng.uniform(60, max(61, dur - 120))
            tq = t0 + off
            if np.any(np.abs(allt - float(tq)) < 120):
                continue
            rows.append((idx, "neg", p, tq, "")); idx += 1
    print("total", idx, "neg", idx - n_pos, flush=True)

    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["sample_index", "kind", "file", "t0_iso", "event_id"])
        for i, k, p, t, eid in rows:
            w.writerow([i, k, os.path.basename(p), t.isoformat(), eid])
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""复刻 E24 的按天切分，给出 Xte 每个样本的 (文件, 起始时刻, 事件 id)。

依据 build_dataset.py：文件按名排序、事件按 id 排序、RandomState(7) 先抽负样本再洗牌天。
输出：data/processed/e24_test_index.csv（idx_in_Xte, kind, file, t0_iso, event_id）
并打印 3 个样本的波形相关系数自检。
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
OUT = os.path.join(BASE, "data", "processed", "e24_test_index.csv")
E23 = os.path.join(BASE, "data", "processed", "e23_downgrade.csv")
FS, NS = 20.0, 1200
BEFORE, AFTER = 20.0, 40.0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    pg, allt = {}, []
    with open(os.path.join(V14, "mqss_arrivals.csv" if False else "mqs_arrivals.csv"),
              encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            t = UTCDateTime(r["time"]); allt.append(float(t))
            if r["phase"] == "Pg":
                pg[r["event_id"]] = t
    allt = np.array(sorted(allt))
    ext = set()
    if os.path.exists(E23):
        for r in csv.DictReader(open(E23, encoding="utf-8")):
            ext.add(r["event"])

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

    pos = []                       # (file, t0, day, eid)
    for eid, t in sorted(pg.items()):
        p = pick_file(t)
        if p is None:
            continue
        pos.append((p, t - BEFORE, day_of[p], eid))

    rng = np.random.RandomState(7)
    neg = []
    for p, t0, t1 in spans:
        dur = float(t1 - t0)
        if dur < 3000:
            continue
        h = read(p, headonly=True)
        st = h.select(component="U") + h.select(component="V") + h.select(component="W")
        if len(st) < 3:
            # 仍需消耗 7 次随机数，保持与建库一致的序列
            for _ in range(7):
                rng.uniform(60, max(61, dur - 120))
            continue
        n = min(tr.stats.npts for tr in st)
        for _ in range(7):
            off = rng.uniform(60, max(61, dur - 120))
            i0 = int(off * FS)
            if i0 + NS > n:
                continue
            tq = t0 + off
            if np.any(np.abs(allt - float(tq)) < 120):
                continue
            neg.append((p, tq, day_of[p], ""))

    print("pos", len(pos), "neg", len(neg), flush=True)
    days = sorted({d for _, _, d, _ in pos} | {d for _, _, d, _ in neg})
    rng.shuffle(days)
    ntest = max(1, int(0.15 * len(days)))
    nval = max(1, int(0.15 * len(days)))
    test_days = set(days[:ntest])
    val_days = set(days[ntest:ntest + nval])
    train_days = set(days[ntest + nval:])
    print("days %d -> test %d val %d train %d" % (len(days), len(test_days), len(val_days), len(train_days)))

    e_test = [(p, t0, eid) for p, t0, d, eid in pos if d in test_days and eid not in ext]
    n_test = [(p, t0) for p, t0, d, _ in neg if d in test_days]
    print("Xte: pos %d + neg %d = %d（npz 记录 75 + 429 = 504）"
          % (len(e_test), len(n_test), len(e_test) + len(n_test)), flush=True)

    rows = []
    for i, (p, t0, eid) in enumerate(e_test):
        rows.append((i, "pos", os.path.basename(p), t0.isoformat(), eid))
    for j, (p, t0) in enumerate(n_test):
        rows.append((len(e_test) + j, "neg", os.path.basename(p), t0.isoformat(), ""))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["idx", "kind", "file", "t0_iso", "event_id"])
        w.writerows(rows)
    print("wrote", OUT)

    # 自检：抽 3 个样本，按声称时刻重切，与 npz 波形比对
    d = np.load(os.path.join(BASE, "data", "processed", "e24_ds.npz"), allow_pickle=True)
    Xte = d["Xte"]
    def z(x):
        m = np.median(x, axis=-1, keepdims=True)
        s = np.median(np.abs(x - m), axis=-1, keepdims=True) * 1.4826
        s[s < 1e-9] = 1e-9
        return (x - m) / s
    for k in (0, 40, 300):
        p, t0, eid = (rows[k][2], UTCDateTime(rows[k][3]), rows[k][4])
        st = read(os.path.join(RAW, p)); st.merge(method=1, fill_value=0)
        seg = st.slice(t0, t0 + 60)
        arr = []
        for c in ("U", "V", "W"):
            a = np.asarray(seg.select(component=c)[0].data, dtype=np.float32)
            arr.append(a[:NS] if len(a) >= NS else np.pad(a, (0, NS - len(a)), mode="edge"))
        x = z(np.stack(arr, 0))
        best = max(np.corrcoef(x[i].ravel(), z(Xte[k])[i].ravel())[0, 1] for i in range(3))
        print("自检 idx %d (%s) 三通道最大相关 %.4f" % (k, rows[k][1], best))


if __name__ == "__main__":
    main()

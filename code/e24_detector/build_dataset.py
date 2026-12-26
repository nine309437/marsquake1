# -*- coding: utf-8 -*-
"""E24 数据构建：检测器训练集（真实事件窗 + 实录噪声窗）。

正样本：608 个 Pg 事件，60 s 窗 [Pg−20, Pg+40]，20 Hz 三分量（BHU/V/W）。
负样本：同一批文件里随机取 60 s 窗，剔除任何目录到时 ±120 s 内的窗（避免把事件当噪声）。
切分：按“文件/天”分 train/val/test，防同一天的噪声泄漏；E23 的 98 个事件从所有切分中剔除，
      作为外部测试集。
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
OUT = os.path.join(BASE, "data", "processed", "e24_ds.npz")
E23 = os.path.join(BASE, "data", "processed", "e23_downgrade.csv")

FS = 20.0
NS = 1200          # 60 s
BEFORE, AFTER = 20.0, 40.0


def main():
    # 事件与全部到时
    pg = {}
    allt = []
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            t = UTCDateTime(r["time"])
            allt.append(float(t))
            if r["phase"] == "Pg":
                pg[r["event_id"]] = t
    allt = np.array(sorted(allt))
    # E23 外部测试事件
    ext = set()
    if os.path.exists(E23):
        for r in csv.DictReader(open(E23, encoding="utf-8")):
            ext.add(r["event"])
    print("events", len(pg), "external(E23)", len(ext))

    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    day_of = {p: os.path.basename(p).split(".")[-2] for p in files}

    # 文件覆盖
    spans = []
    for p in files:
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h),
                      max(t.stats.endtime for t in h)))

    def pick_file(t):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                return p
        return None

    Xe, ye, de, ide = [], [], [], []
    for eid, t in sorted(pg.items()):
        p = pick_file(t)
        if p is None:
            continue
        try:
            st = read(p).slice(t - BEFORE, t + AFTER).copy()
            st.merge(method=1, fill_value=0)
        except Exception:
            continue
        st = st.select(component="U") + st.select(component="V") + st.select(component="W")
        if len(st) < 3:
            continue
        arr = []
        for tr in st:
            d = np.asarray(tr.data, dtype=np.float32)
            if len(d) < NS:
                d = np.pad(d, (0, NS - len(d)), mode="edge")
            arr.append(d[:NS])
        x = np.stack(arr, 0)
        if not np.isfinite(x).all():
            continue
        m = np.median(x, axis=1, keepdims=True)
        s = np.median(np.abs(x - m), axis=1, keepdims=True) * 1.4826
        s[s < 1e-9] = 1e-9
        x = (x - m) / s
        Xe.append(x.astype(np.float32))
        de.append(day_of[p])
        ide.append(eid)
    Xe = np.stack(Xe)
    print("pos", Xe.shape)

    # 负样本：每个文件取 7 个窗
    rng = np.random.RandomState(7)
    Xn, dn = [], []
    for p, t0, t1 in spans:
        dur = float(t1 - t0)
        if dur < 3000:
            continue
        try:
            st = read(p).copy()
            st.merge(method=1, fill_value=0)
        except Exception:
            continue
        st = st.select(component="U") + st.select(component="V") + st.select(component="W")
        if len(st) < 3:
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
            arr = []
            ok = True
            for tr in st:
                d = np.asarray(tr.data[i0:i0 + NS], dtype=np.float32)
                if len(d) < NS:
                    ok = False
                    break
                arr.append(d)
            if not ok:
                continue
            x = np.stack(arr, 0)
            m = np.median(x, axis=1, keepdims=True)
            s = np.median(np.abs(x - m), axis=1, keepdims=True) * 1.4826
            s[s < 1e-9] = 1e-9
            Xn.append(((x - m) / s).astype(np.float32))
            dn.append(day_of[p])
    Xn = np.stack(Xn)
    print("neg", Xn.shape)

    # 按天切分；E23 事件只进外部测试，不进训练/验证
    days = sorted(set(de) | set(dn))
    rng.shuffle(days)
    ntest = max(1, int(0.15 * len(days)))
    nval = max(1, int(0.15 * len(days)))
    test_days = set(days[:ntest])
    val_days = set(days[ntest:ntest + nval])
    train_days = set(days[ntest + nval:])

    ext_set = np.array([eid in ext for eid in ide])
    # 事件按天 + E23 排除
    e_train = np.array([(d in train_days) and (eid not in ext) for d, eid in zip(de, ide)])
    e_val = np.array([(d in val_days) and (eid not in ext) for d, eid in zip(de, ide)])
    e_test = np.array([(d in test_days) and (eid not in ext) for d, eid in zip(de, ide)])
    n_train = np.array([d in train_days for d in dn])
    n_val = np.array([d in val_days for d in dn])
    n_test = np.array([d in test_days for d in dn])

    Xtr = np.concatenate([Xe[e_train], Xn[n_train]])
    ytr = np.concatenate([np.ones(e_train.sum()), np.zeros(n_train.sum())]).astype(np.float32)
    Xva = np.concatenate([Xe[e_val], Xn[n_val]])
    yva = np.concatenate([np.ones(e_val.sum()), np.zeros(n_val.sum())]).astype(np.float32)
    Xte = np.concatenate([Xe[e_test], Xn[n_test]])
    yte = np.concatenate([np.ones(e_test.sum()), np.zeros(n_test.sum())]).astype(np.float32)

    np.savez_compressed(OUT,
                        Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
                        Xext=Xe[ext_set], yext=np.ones(int(ext_set.sum()), dtype=np.float32),
                        ide_ext=np.array(ide, dtype=object)[ext_set])
    print("train %d (pos %d)  val %d (pos %d)  test %d (pos %d)  ext %d"
          % (len(ytr), int(ytr.sum()), len(yva), int(yva.sum()),
             len(yte), int(yte.sum()), int(ext_set.sum())))
    print("days train/val/test", len(train_days), len(val_days), len(test_days))
    print("->", OUT)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""E28：多 seed 汇总 + 留出集合并 ROC（检测层验证报告的数据源）。

对每个 seed 的模型，在 test、E23、以及 val+test+E23 合并集上算 AUC 与 TPR@FPR5%；
输出均值/标准差。注意：2715 个目录事件里只有 608 个有本地波形，所以“全库”能评的上限是
“608 中有波形的子集”；这里用 val+test+E23（262 正）代表未参与训练的样本。
"""

import os
import sys
import csv
import glob
import numpy as np
import torch
from obspy import read, UTCDateTime
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
E23 = os.path.join(BASE, "data", "processed", "e23_downgrade.csv")
PROC = os.path.join(BASE, "data", "processed")
OUT = os.path.join(PROC, "e28_seeds.txt")
FS = 20.0
NS = 1200
BEFORE, AFTER = 20.0, 40.0
sys.path.insert(0, os.path.join(BASE, "code", "e24_detector"))
from train_cnn import Net, predict   # noqa: E402


def norm(x):
    m = np.median(x, axis=-1, keepdims=True)
    s = np.median(np.abs(x - m), axis=-1, keepdims=True) * 1.4826
    s[s < 1e-9] = 1e-9
    return ((x - m) / s).astype(np.float32)


def load_e23():
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h),
                      max(t.stats.endtime for t in h)))
    X, y = [], []
    for r in csv.DictReader(open(E23, encoding="utf-8")):
        t = UTCDateTime(r["t"])
        path = None
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                path = p
                break
        if path is None:
            continue
        st = read(path).slice(t - BEFORE, t + AFTER).copy()
        st.merge(method=1, fill_value=0)
        st = st.select(component="U") + st.select(component="V") + st.select(component="W")
        if len(st) < 3:
            continue
        arr = []
        for tr in st:
            d = np.asarray(tr.data, dtype=np.float32)
            if len(d) < NS:
                d = np.pad(d, (0, NS - len(d)), mode="edge")
            arr.append(d[:NS])
        X.append(norm(np.stack(arr, 0)))
        y.append(1 if r["kind"] == "event" else 0)
    return np.stack(X), np.array(y)


def tpr5(y, p):
    order = np.argsort(-p)
    yy = y[order]
    npos, nneg = int(yy.sum()), int(len(yy) - yy.sum())
    fp = tp = 0
    best = 0.0
    for v in yy:
        tp += int(v)
        fp += int(1 - v)
        if fp / max(nneg, 1) <= 0.05:
            best = max(best, tp / max(npos, 1))
    return best


def main():
    d = np.load(os.path.join(PROC, "e24_ds.npz"), allow_pickle=True)
    Xva, yva = d["Xva"], d["yva"]
    Xte, yte = d["Xte"], d["yte"]
    Xe, ye = load_e23()
    Xc = np.concatenate([Xva, Xte, Xe])
    yc = np.concatenate([yva, yte, ye])
    rows = []
    models = [("s0", os.path.join(PROC, "e24_detector.pt"))]
    for s in (1, 2, 3):
        p = os.path.join(PROC, "e24_detector_s%d.pt" % s)
        if os.path.exists(p):
            models.append(("s%d" % s, p))
    for tag, path in models:
        m = Net()
        m.load_state_dict(torch.load(path))
        m.eval()
        rec = {"model": tag}
        for name, X, y in (("test", Xte, yte), ("e23", Xe, ye), ("combined", Xc, yc)):
            p = predict(m, X)
            rec[name + "_auc"] = roc_auc_score(y, p)
            rec[name + "_tpr5"] = tpr5(y, p)
        rows.append(rec)
    keys = ["test_auc", "test_tpr5", "e23_auc", "e23_tpr5", "combined_auc", "combined_tpr5"]
    lines = ["model " + " ".join("%-12s" % k for k in keys)]
    for r in rows:
        lines.append("%-5s " % r["model"] + " ".join("%-12.4f" % r[k] for k in keys))
    lines.append("")
    for k in keys:
        v = np.array([r[k] for r in rows])
        lines.append("%-14s mean %.4f  sd %.4f  min %.4f  max %.4f"
                     % (k, v.mean(), v.std(), v.min(), v.max()))
    txt = "\n".join(lines)
    open(OUT, "w", encoding="utf-8", newline="\n").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""E24 外部评测：把训练好的检测器用在 E23 的 98 事件 / 98 静窗上。

注意：E23 的事件没有参与训练（build 时已剔除），但“试 2.4 Hz 特征”这个决定参考过 E23，
所以这里报的是“外部参考”，主指标仍是按天留出的 test AUC。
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
MODEL = os.path.join(BASE, "data", "processed", "e24_detector.pt")
OUT = os.path.join(BASE, "data", "processed", "e24_e23_eval.txt")
FS = 20.0
NS = 1200
BEFORE, AFTER = 20.0, 40.0
sys.path.insert(0, HERE)
from train_cnn import Net, predict   # noqa: E402


def main():
    import torch
    m = Net()
    m.load_state_dict(torch.load(MODEL))
    m.eval()
    rows = list(csv.DictReader(open(E23, encoding="utf-8")))
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h),
                      max(t.stats.endtime for t in h)))

    def pick_file(t):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                return p
        return None

    X, y = [], []
    for r in rows:
        t = UTCDateTime(r["t"])
        p = pick_file(t)
        if p is None:
            continue
        st = read(p).slice(t - BEFORE, t + AFTER).copy()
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
        x = np.stack(arr, 0)
        mm = np.median(x, axis=1, keepdims=True)
        ss = np.median(np.abs(x - mm), axis=1, keepdims=True) * 1.4826
        ss[ss < 1e-9] = 1e-9
        X.append(((x - mm) / ss).astype(np.float32))
        y.append(1 if r["kind"] == "event" else 0)
    X = np.stack(X)
    y = np.array(y)
    p = predict(m, X)
    auc = roc_auc_score(y, p)
    # TPR @ FPR 5%
    order = np.argsort(-p)
    yy = y[order]
    npos, nneg = int(yy.sum()), int(len(yy) - yy.sum())
    fp = tp = 0
    tpr5 = 0.0
    for v in yy:
        if v:
            tp += 1
        else:
            fp += 1
        if fp / max(nneg, 1) <= 0.05:
            tpr5 = max(tpr5, tp / max(npos, 1))
    txt = ("E23 外部参考：n=%d（事件 %d / 静窗 %d）AUC=%.3f  TPR@FPR5%%=%.2f\n"
           % (len(y), npos, nneg, auc, tpr5))
    open(OUT, "w", encoding="utf-8", newline="\n").write(txt)
    print(txt)
    # 逐窗分数与“检测+包络到时”的端到端命中
    pred_csv = os.path.join(BASE, "data", "processed", "e24_e23_pred.csv")
    with open(pred_csv, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["kind", "event", "t", "prob"])
        for r, pr in zip(rows, p):
            w.writerow([r["kind"], r["event"], r["t"], round(float(pr), 5)])
    # 阈值取静窗 95 分位；端到端 = 检测到 且 包络到时在容差内
    q = np.array([pr for pr, yy_ in zip(p, y) if yy_ == 0])
    thr = float(np.percentile(q, 95))
    ev = [(r, pr) for r, pr, yy_ in zip(rows, p, y) if yy_ == 1]
    onset = {r["event"]: r.get("onset_dt", "") for r in csv.DictReader(open(E23, encoding="utf-8"))
             if r["kind"] == "event"}
    lines = ["threshold(FPR5%%)=%.3f  detected events=%d/%d"
             % (thr, sum(1 for _, pr in ev if pr >= thr), len(ev))]
    for tol in (5, 10, 20):
        n = 0
        for r, pr in ev:
            o = onset.get(r["event"], "")
            if pr >= thr and o not in ("", None):
                try:
                    if abs(float(o)) <= tol:
                        n += 1
                except ValueError:
                    pass
        lines.append("end-to-end（检测+包络onset）±%ds: %d/%d = %.0f%%"
                     % (tol, n, len(ev), 100 * n / max(len(ev), 1)))
    txt2 = "\n".join(lines)
    open(os.path.join(BASE, "data", "processed", "e24_e2e.txt"), "w",
         encoding="utf-8", newline="\n").write(txt2 + "\n")
    print(txt2)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""E23 汇总：检测 AUC / 命中率，包络到时（峰与上升）的偏移与稳定度。"""

import os
import csv
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
CSV = os.path.join(BASE, "data", "processed", "e23_downgrade.csv")
OUT = os.path.join(BASE, "data", "processed", "e23_summary.txt")


def tpr_at_fpr(score, y, fpr=0.05):
    order = np.argsort(-score)
    y = y[order]
    npos, nneg = int(y.sum()), int(len(y) - y.sum())
    fp = tp = 0
    best = 0.0
    for v in y:
        if v:
            tp += 1
        else:
            fp += 1
        if fp / max(nneg, 1) <= fpr:
            best = max(best, tp / max(npos, 1))
    return best


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    y = np.array([1 if r["kind"] == "event" else 0 for r in rows])
    lines = ["n=%d（事件 %d / 静窗 %d）" % (len(rows), int(y.sum()), int(len(y) - y.sum()))]
    lines.append("\n检测（事件=1）:")
    for key in ("pmax", "eratio", "slmax"):
        s = np.array([float(r[key]) for r in rows])
        auc = roc_auc_score(y, s)
        lines.append("  %-7s AUC=%.3f  TPR@FPR5%%=%.2f" % (key, auc, tpr_at_fpr(s, y)))
    ev = [r for r in rows if r["kind"] == "event"]
    for key in ("peak_dt", "onset_dt"):
        d = np.array([float(r[key]) for r in ev])
        ok = np.isfinite(d)
        if ok.sum() == 0:
            lines.append("\n%s: 全部无效" % key)
            continue
        q = d[ok]
        lines.append("\n%s（n=%d/%d 有效）: 中位 %+.1fs  IQR[%+.1f,%+.1f]  "
                     "±5s %d  ±10s %d  ±20s %d"
                     % (key, int(ok.sum()), len(ev), float(np.median(q)),
                        float(np.percentile(q, 25)), float(np.percentile(q, 75)),
                        int((np.abs(q) <= 5).sum()), int((np.abs(q) <= 10).sum()),
                        int((np.abs(q) <= 20).sum())))
    # 事件侧检测分数的分位数，便于看“能不能分开”
    lines.append("\n分数分位数（中位 / 90%分位）:")
    for key in ("pmax", "eratio", "slmax"):
        a = np.array([float(r[key]) for r in rows if r["kind"] == "event"])
        b = np.array([float(r[key]) for r in rows if r["kind"] == "quiet"])
        lines.append("  %-7s 事件 %.3f / %.3f   静窗 %.3f / %.3f"
                     % (key, np.median(a), np.percentile(a, 90),
                        np.median(b), np.percentile(b, 90)))
    txt = "\n".join(lines)
    open(OUT, "w", encoding="utf-8", newline="\n").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""E22 汇总：三种处理下的拾取精度、置信度与“置信度—精度”关系。"""

import os
import csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
CSV = os.path.join(BASE, "data", "processed", "e22_wavelet_picks.csv")
OUT = os.path.join(BASE, "data", "processed", "e22_wavelet_summary.txt")


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    lines = ["n = %d" % len(rows)]
    for name in "ABC":
        d = np.array([float(r["d_" + name]) for r in rows])
        p = np.array([float(r["p_" + name]) for r in rows])
        q = d[np.isfinite(d)]
        lines.append(
            "%s: |dP|中位 %.1fs  dP中位 %+.1fs  IQR[%+.1f,%+.1f]  "
            "±0.5s %d  ±2s %d  ±5s %d  Pmax中位 %.3f"
            % (name, float(np.median(np.abs(q))), float(np.median(q)),
               float(np.percentile(q, 25)), float(np.percentile(q, 75)),
               int((np.abs(q) <= 0.5).sum()), int((np.abs(q) <= 2).sum()),
               int((np.abs(q) <= 5).sum()), float(np.median(p))))
    da = np.array([float(r["d_A"]) for r in rows])
    for name in "BC":
        db = np.array([float(r["d_" + name]) for r in rows])
        ok = np.isfinite(da) & np.isfinite(db)
        win = int((np.abs(db[ok]) < np.abs(da[ok])).sum())
        loss = int((np.abs(db[ok]) > np.abs(da[ok])).sum())
        lines.append("配对 A->%s: |dP| 变小 %d / 变大 %d / 持平 %d"
                     % (name, win, loss, int(ok.sum()) - win - loss))
    # 置信度 vs 精度
    lines.append("\n置信度分档（按 B 的 Pmax）:")
    for name in "AB":
        p = np.array([float(r["p_" + name]) for r in rows])
        d = np.array([float(r["d_" + name]) for r in rows])
        for lo, hi, tag in ((0, 0.05, "<0.05"), (0.05, 0.3, "0.05-0.3"),
                            (0.3, 1.01, ">0.3")):
            sel = (p >= lo) & (p < hi) & np.isfinite(d)
            if sel.sum() == 0:
                continue
            lines.append("  %s %s: n=%d  |dP|中位 %.1fs  ±2s %d"
                         % (name, tag, int(sel.sum()),
                            float(np.median(np.abs(d[sel]))),
                            int((np.abs(d[sel]) <= 2).sum())))
    txt = "\n".join(lines)
    open(OUT, "w", encoding="utf-8", newline="\n").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

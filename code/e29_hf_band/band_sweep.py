# -*- coding: utf-8 -*-
"""E29b：高频判据的频带扫描——中心频率 × 带宽的敏感性。

目的：证明 2.2–2.6 Hz 不是“挑出来的一个刚好对的带”。
判据 C(c,w) = log RMS([c-w/2, c+w/2]) − log RMS(1.0–9.9 Hz)。
扫描 c ∈ [1.4, 6.0]（步长 0.2 Hz），w ∈ {0.2, 0.4, 0.6, 0.8, 1.0} Hz；
在 val 与 test 上分别算 AUC，输出 CSV 与热图。

输出：data/processed/e29_band_sweep.csv、figs/e29_band_sweep.png|.pdf
"""

import os
import sys
import csv
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
FIG = os.path.join(BASE, "figs")
DS = os.path.join(PROC, "e24_ds.npz")
FS = 20.0


def auc(s, y):
    y = np.asarray(y).astype(int)
    r = rankdata(s)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bp_all(X, lo, hi):
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, X.astype(np.float64), axis=-1)


def lr(Y):
    # Y: (n,3,1200) -> (n,)
    return np.log(np.sqrt((Y ** 2).mean(axis=(-2, -1))) + 1e-12)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    d = np.load(DS, allow_pickle=True)
    Xte, yte = d["Xte"], d["yte"]
    Xva, yva = d["Xva"], d["yva"]

    base_te = lr(bp_all(Xte, 1.0, 9.9))
    base_va = lr(bp_all(Xva, 1.0, 9.9))

    centers = np.round(np.arange(1.4, 6.0 + 1e-9, 0.2), 2)
    widths = [0.2, 0.4, 0.6, 0.8, 1.0]
    rows = []
    for w in widths:
        for c in centers:
            lo, hi = c - w / 2, c + w / 2
            if lo < 1.0 or hi > 9.9:
                continue
            cte = lr(bp_all(Xte, lo, hi)) - base_te
            cva = lr(bp_all(Xva, lo, hi)) - base_va
            rows.append(dict(center=float(c), width=float(w), lo=float(lo), hi=float(hi),
                             auc_test=auc(cte, yte), auc_val=auc(cva, yva)))
    with open(os.path.join(PROC, "e29_band_sweep.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["center", "width", "lo", "hi", "auc_test", "auc_val"])
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.4f" % v) for k, v in r.items()})

    # 打印前 10
    top = sorted(rows, key=lambda r: -r["auc_test"])[:10]
    print("top-10 by test AUC:")
    for r in top:
        print("  c=%.2f w=%.2f  test=%.4f val=%.4f" % (r["center"], r["width"],
                                                     r["auc_test"], r["auc_val"]))
    print("total points:", len(rows))

    # 热图 center x width
    M = np.full((len(widths), len(centers)), np.nan)
    for r in rows:
        i = widths.index(r["width"])
        j = int(np.argmin(np.abs(centers - r["center"])))
        M[i, j] = r["auc_test"]
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(M, aspect="auto", origin="lower", cmap="viridis",
                   extent=[centers.min() - 0.1, centers.max() + 0.1, -0.5, len(widths) - 0.5])
    ax.set_yticks(range(len(widths)))
    ax.set_yticklabels([str(w) for w in widths])
    ax.set_xlabel("中心频率 / Hz")
    ax.set_ylabel("带宽 / Hz")
    ax.axvline(2.4, color="w", ls="--", lw=1)
    fig.colorbar(im, ax=ax, label="test AUC")
    ax.set_title("E29 判据：中心频率 × 带宽 的 test AUC", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e29_band_sweep.png"), dpi=300)
    fig.savefig(os.path.join(FIG, "e29_band_sweep.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()

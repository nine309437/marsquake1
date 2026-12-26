# -*- coding: utf-8 -*-
"""管线一结果图：气压相干分布（事件 vs 虚警）+ 正对照。"""

import os
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
})

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC = os.path.join(BASE, "data", "processed")
FIG = os.path.join(BASE, "figs", "apss_coherence.png")


def load(p, col="coherence"):
    rows = [r for r in csv.DictReader(open(p, encoding="utf-8")) if r[col].strip()]
    return rows


def main():
    rows = load(os.path.join(PROC, "apss_coherence.csv"))
    pos = np.array([float(r["coherence"]) for r in rows if r["kind"] == "pos"])
    fa = np.array([float(r["coherence"]) for r in rows if r["kind"] == "fa"])

    ctl = load(os.path.join(PROC, "apss_coherence_control.csv"))
    cw = np.array([float(r["coherence"]) for r in ctl])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)
    ax = axes[0]
    bp = ax.boxplot([pos, fa], tick_labels=["事件 (n=%d)" % len(pos), "虚警 (n=%d)" % len(fa)],
                    patch_artist=True, widths=0.5, showfliers=True)
    for patch, c in zip(bp["boxes"], ["#C44E52", "#4C72B0"]):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    rng = np.random.default_rng(0)
    for i, v in enumerate([pos, fa]):
        ax.scatter(i + 1 + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color="k", alpha=0.45, zorder=3)
    ax.axhline(0.7, color="crimson", ls="--", lw=1.2)
    ax.axhline(0.5, color="gray", ls=":", lw=1.2)
    ax.text(1.55, 0.72, "否决判据：虚警 >0.7", color="crimson", fontsize=8)
    ax.text(1.55, 0.52, "事件 <0.5", color="gray", fontsize=8)
    ax.set_ylabel("2.4 Hz 包络与 dP/dt 的相干（0.02–0.5 Hz 均值）")
    ax.set_title("A. 事件与虚警的相干分布（判据未达成）", fontsize=10)
    ax.set_ylim(0, 1); ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    bp = ax.boxplot([fa, cw], tick_labels=["全部虚警 (n=%d)" % len(fa), "最强低频虚警 (n=%d)" % len(cw)],
                    patch_artist=True, widths=0.5)
    for patch, c in zip(bp["boxes"], ["#4C72B0", "#55A868"]):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    for i, v in enumerate([fa, cw]):
        ax.scatter(i + 1 + rng.uniform(-0.1, 0.1, len(v)), v, s=14, color="k", alpha=0.5, zorder=3)
    ax.axhline(0.7, color="crimson", ls="--", lw=1.2)
    ax.set_title("B. 正对照：风最强的那批窗相干也不高 → 指标本身不敏感", fontsize=10)
    ax.set_ylim(0, 1); ax.grid(alpha=0.3, axis="y")
    ax.set_ylabel("相干")

    fig.suptitle("管线一：用 APSS 气压否决 2.4 Hz 虚警 —— 判据 0.7/0.5 未达成", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG, dpi=300, bbox_inches="tight")
    fig.savefig(FIG.replace(".png", ".pdf"), bbox_inches="tight")
    print("events n=%d 中位 %.3f | fa n=%d 中位 %.3f | control n=%d 中位 %.3f"
          % (len(pos), np.median(pos), len(fa), np.median(fa), len(cw), np.median(cw)))
    print("fig ->", FIG)


if __name__ == "__main__":
    main()


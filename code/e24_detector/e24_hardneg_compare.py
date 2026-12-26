# -*- coding: utf-8 -*-
"""对照：基线 E24 vs hard-negative 重训版（同一冻结硬负测试集）。

只做推理与绘图，不训练。读 e24_detector.pt / e24_detector_hn.pt /
e24_hn_hardneg_idx.npz。
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
FIGS = os.path.join(BASE, "figs")
DS = os.path.join(PROC, "e24_ds.npz")
IDX = os.path.join(PROC, "e24_hn_hardneg_idx.npz")
OUT_PNG = os.path.join(FIGS, "e24_hardneg_compare.png")
OUT_TXT = os.path.join(PROC, "e24_hardneg_compare.txt")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fe = nn.Sequential(
            nn.Conv1d(3, 24, 9, stride=2, padding=4), nn.BatchNorm1d(24), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 48, 7, stride=2, padding=3), nn.BatchNorm1d(48), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(48, 96, 5, stride=2, padding=2), nn.BatchNorm1d(96), nn.ReLU(),
            nn.Conv1d(96, 128, 3, stride=2, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(64, 1))

    def feat(self, x):
        h = self.fe(x)
        return torch.cat([h.mean(-1), h.max(-1).values], 1)

    def forward(self, x):
        h = self.fe(x)
        h = torch.cat([h.mean(-1), h.max(-1).values], 1)
        return self.head(h).squeeze(1)


def load(p):
    m = Net(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)); m.eval()
    return m


def pred(m, X, bs=256):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(m(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def rank_auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    d = np.load(DS, allow_pickle=True)
    Xte, yte = d["Xte"], d["yte"].astype(int)
    Xext = d["Xext"]
    z = np.load(IDX, allow_pickle=True)
    hard = z["hard_test"]

    base = load(os.path.join(PROC, "e24_detector.pt"))
    hn = load(os.path.join(PROC, "e24_detector_hn.pt"))
    pb, pn = pred(base, Xte), pred(hn, Xte)
    peb, pen = pred(base, Xext), pred(hn, Xext)

    easy = np.setdiff1d(np.where(yte == 0)[0], hard)
    ev = np.where(yte == 1)[0]

    def thr(p, y=yte):
        neg = np.sort(p[y == 0])[::-1]
        return float(neg[int(np.ceil(0.05 * len(neg))) - 1])


    tb, tn = thr(pb), thr(pn)

    L = []
    L.append("整体 test AUC：基线 %.4f | 重训 %.4f" % (rank_auc(pb, yte), rank_auc(pn, yte)))
    L.append("E23 外部事件平均 p：基线 %.3f | 重训 %.3f" % (peb.mean(), pen.mean()))
    yh = np.r_[np.ones(len(ev), int), np.zeros(len(hard), int)]
    L.append("冻结硬负集（75 事件 vs 75 硬负）：基线 AUC %.3f | 重训 AUC %.3f"
             % (rank_auc(np.r_[pb[ev], pb[hard]], yh), rank_auc(np.r_[pn[ev], pn[hard]], yh)))
    L.append("硬负 p 中位：基线 %.3f | 重训 %.3f；事件 p 中位：基线 %.3f | 重训 %.3f"
             % (np.median(pb[hard]), np.median(pn[hard]), np.median(pb[ev]), np.median(pn[ev])))
    L.append("FPR5%% 阈值：基线 %.3f | 重训 %.3f；硬负超阈：基线 %.0f%% | 重训 %.0f%%"
             % (tb, tn, 100 * (pb[hard] > tb).mean(), 100 * (pn[hard] > tn).mean()))
    L.append("事件召回（阈值下）：基线 %.0f%% | 重训 %.0f%%"
             % (100 * (pb[ev] > tb).mean(), 100 * (pn[ev] > tn).mean()))
    L.append("硬负 vs 易负 的 p 差：基线 %.3f | 重训 %.3f"
             % (np.median(pb[hard]) - np.median(pb[easy]), np.median(pn[hard]) - np.median(pn[easy])))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)
    ax = axes[0]
    data = [pb[ev], pn[ev], pb[hard], pn[hard], pb[easy], pn[easy]]
    labels = ["事件\n基线", "事件\n重训", "硬负\n基线", "硬负\n重训", "易负\n基线", "易负\n重训"]
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], ["#C44E52"] * 2 + ["#8172B2"] * 2 + ["#4C72B0"] * 2):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    ax.set_ylabel("p(检测为事件)")
    ax.set_title("A. 输出分布：重训把硬负拉低了多少", fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    x = np.arange(3)
    ax.bar(x - 0.2, [rank_auc(pb, yte), rank_auc(np.r_[pb[ev], pb[hard]], yh), peb.mean()],
           0.4, label="基线", color="#7f7f7f")
    ax.bar(x + 0.2, [rank_auc(pn, yte), rank_auc(np.r_[pn[ev], pn[hard]], yh), pen.mean()],
           0.4, label="重训", color="#4C72B0")
    ax.set_xticks(x)
    ax.set_xticklabels(["整体 test AUC", "硬负集 AUC", "E23 平均 p"], fontsize=9)
    ax.set_ylim(0, 1.05); ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.legend(fontsize=9)
    ax.set_title("B. 三种设定：整体没掉，硬负只涨一点", fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("E24 hard-negative 重训对照（2:1、硬负权重 2.0、冻结硬负测试集）", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=400, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()



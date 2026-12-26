# -*- coding: utf-8 -*-
"""E31：统计不确定性——AUC 的 bootstrap 置信区间与 E24 对 E29 的配对检验。

数据：e24_ds.npz（val 520 / test 504）、e24_detector.pt。
指标：
  · E24 检测器 p 的 AUC（val / test）
  · E29 判据 C = log RMS(2.2–2.6) − log RMS(1–9.9) 的 AUC（val / test）
  · 两者 test AUC 之差的 bootstrap 95% CI 与双侧 p（配对重采样）
  · 几个比例的 Wilson 95% 区间（E2、E21、E24 召回）

输出：data/processed/e31_uncertainty.csv、e31_uncertainty.txt、figs/e31_auc_ci.png
"""

import os
import sys
import csv
import numpy as np
import torch
import torch.nn as nn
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
CKPT = os.path.join(PROC, "e24_detector.pt")
FS = 20.0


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

    def forward(self, x):
        h = self.fe(x)
        h = torch.cat([h.mean(-1), h.max(-1).values], 1)
        return self.head(h).squeeze(1)


def predict(model, X, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def bp(x, lo, hi):
    sos = butter(4, [lo, hi], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x.astype(np.float64), axis=-1)


def lr(y):
    return np.log(np.sqrt((y ** 2).mean(axis=(-2, -1))) + 1e-12)


def crit(x):
    return lr(bp(x, 2.2, 2.6)) - lr(bp(x, 1.0, 9.9))


def auc(s, y):
    y = np.asarray(y).astype(int)
    r = rankdata(s)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_auc(s, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    i1 = np.where(y == 1)[0]; i0 = np.where(y == 0)[0]
    out = np.empty(n)
    for k in range(n):
        idx = np.concatenate([rng.choice(i1, len(i1), replace=True),
                              rng.choice(i0, len(i0), replace=True)])
        out[k] = auc(s[idx], y[idx])
    return np.percentile(out, [2.5, 97.5])


def paired_delta(s1, s2, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    i1 = np.where(y == 1)[0]; i0 = np.where(y == 0)[0]
    d = np.empty(n)
    for k in range(n):
        idx = np.concatenate([rng.choice(i1, len(i1), replace=True),
                              rng.choice(i0, len(i0), replace=True)])
        d[k] = auc(s1[idx], y[idx]) - auc(s2[idx], y[idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(lo), float(hi), float(min(p, 1.0))


def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    d = np.load(DS, allow_pickle=True)
    Xva, yva = d["Xva"], d["yva"]
    Xte, yte = d["Xte"], d["yte"]
    model = Net()
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False))

    out = []
    rows = []

    def add(name, val, lo, hi):
        out.append("%-42s %.4f  [%.4f, %.4f]" % (name, val, lo, hi))
        rows.append((name, "%.4f" % val, "%.4f" % lo, "%.4f" % hi))

    # E24 AUC
    pte = predict(model, Xte)
    pva = predict(model, Xva)
    a_te = auc(pte, yte); a_va = auc(pva, yva)
    lo, hi = boot_auc(pte, yte); add("E24 test AUC", a_te, lo, hi)
    lo, hi = boot_auc(pva, yva); add("E24 val AUC", a_va, lo, hi)

    # E29 criterion
    cte = np.array([crit(x) for x in Xte])
    cva = np.array([crit(x) for x in Xva])
    b_te = auc(cte, yte); b_va = auc(cva, yva)
    lo, hi = boot_auc(cte, yte); add("E29 test AUC", b_te, lo, hi)
    lo, hi = boot_auc(cva, yva); add("E29 val AUC", b_va, lo, hi)

    # paired difference
    lo, hi, p = paired_delta(cte, pte, yte)
    out.append("E29 − E24 test AUC 差 = %+.4f，95%% CI [%+.4f, %+.4f]，配对 bootstrap 双侧 p = %.3f"
               % (b_te - a_te, lo, hi, p))
    rows.append(("delta_E29_minus_E24", "%+.4f" % (b_te - a_te), "%+.4f" % lo, "%+.4f" % hi))

    # TPR@FPR5% with bootstrap CI
    def tpr5(s, y):
        neg = np.sort(s[y == 0])[::-1]
        thr = neg[int(np.ceil(0.05 * len(neg))) - 1]
        return thr, float((s[y == 1] > thr).mean())
    thr, t24 = tpr5(pte, yte)
    out.append("E24 test TPR@FPR5%% = %.3f（阈值 %.3f）" % (t24, thr))
    # bootstrap CI for TPR diff is overkill; Wilson on counts
    k24 = int((pte[yte == 1] > thr).sum()); n24 = int((yte == 1).sum())
    lo, hi = wilson(k24, n24)
    out.append("  E24 test TPR@FPR5%% = %d/%d = %.3f  Wilson 95%% CI [%.3f, %.3f]"
               % (k24, n24, t24, lo, hi))
    thr, t29 = tpr5(cte, yte)
    k29 = int((cte[yte == 1] > thr).sum()); n29 = int((yte == 1).sum())
    lo, hi = wilson(k29, n29)
    out.append("E29 test TPR@FPR5%% = %d/%d = %.3f  Wilson 95%% CI [%.3f, %.3f]"
               % (k29, n29, t29, lo, hi))

    # other proportions
    out.append("--- Wilson 95% 区间（分档计数）---")
    for name, k, n in (("E2 C0 33/40", 33, 40), ("E2 C3 23/40", 23, 40),
                       ("E21 L1 5/8", 5, 8), ("E21 L3 2/22", 2, 22),
                       ("E21 L2 post/pre<1 13/22", 13, 22)):
        lo, hi = wilson(k, n)
        out.append("%-28s %d/%d = %.1f%%  [%.1f%%, %.1f%%]"
                   % (name, k, n, 100 * k / n, 100 * lo, 100 * hi))
        rows.append((name, "%.3f" % (k / n), "%.3f" % lo, "%.3f" % hi))

    with open(os.path.join(PROC, "e31_uncertainty.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(PROC, "e31_uncertainty.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f); w.writerow(["metric", "value", "ci_lo", "ci_hi"]); w.writerows(rows)
    print("\n".join(out))

    # 图：两个 AUC 及 CI
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    names = ["E24 检测器", "E29 判据"]
    vals = [a_te, b_te]
    ci = [boot_auc(pte, yte), boot_auc(cte, yte)]
    ypos = [1, 0]
    ax.errorbar(vals, ypos, xerr=[[v - c[0] for v, c in zip(vals, ci)],
                                  [c[1] - v for v, c in zip(vals, ci)]],
                fmt="o", color="#2c7fb8", capsize=4)
    ax.set_yticks(ypos); ax.set_yticklabels(names)
    ax.set_xlim(0.85, 0.97)
    ax.set_xlabel("test AUC（95% bootstrap CI）")
    ax.set_title("E24 与 E29：test AUC 及 95% CI", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e31_auc_ci.png"), dpi=300)
    fig.savefig(os.path.join(FIG, "e31_auc_ci.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()

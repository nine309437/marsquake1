# -*- coding: utf-8 -*-
"""E29（工作项 #10）：L2 高频段 1–10 Hz 判据。

问题：S2 的结论只覆盖 0.02–0.30 Hz（低频截止边界）。高频段 1–10 Hz 是否存在
可用的判别信息？判据、注入对照与消融都在同一批 E24 窗口上完成。

设计：
  1) 判据 C = log RMS(2.2–2.6 Hz) − log RMS(1.0–9.9 Hz)，三分量合并；
  2) 在 train / val / test 上各算 AUC（E24 原 test AUC 0.9246）；
  3) 随机窄带对照：300 个宽 0.4 Hz 的随机带（中心 1.2–9.5 Hz）的 AUC 分布，
     给出 2.4 Hz 带的百分位；
  4) 消融：把 2.2–2.6 Hz 做陷波（bandstop）后再过 E24 检测器，看 AUC 掉多少；
  5) S2 式注入：把事件窗的高频段 10 s 模板注入静窗，K=0.3/0.6/1.0/2.0 × 静窗 RMS，
     看判据随 K 的响应。

输出：data/processed/e29_hf_band_criterion.csv、e29_hf_band_summary.txt、
figs/e29_hf_band_criterion.png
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

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
FIG = os.path.join(BASE, "figs")
DS = os.path.join(PROC, "e24_ds.npz")
CKPT = os.path.join(PROC, "e24_detector.pt")

FS = 20.0
N = 1200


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


def bp(x, lo, hi, order=4):
    sos = butter(order, [lo, hi], btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def bandstop(x, lo, hi, order=4):
    sos = butter(order, [lo, hi], btype="bandstop", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def lr(x, lo, hi):
    y = bp(x.astype(np.float64), lo, hi)
    return np.log(np.sqrt((y ** 2).mean()) + 1e-12)


def crit(x):
    return lr(x, 2.2, 2.6) - lr(x, 1.0, 9.9)


def auc(score, y):
    y = np.asarray(y).astype(int)
    r = rankdata(score)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def predict(model, X, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def zs(x):
    m = np.median(x, axis=-1, keepdims=True)
    s = np.median(np.abs(x - m), axis=-1, keepdims=True) * 1.4826
    s[s < 1e-9] = 1e-9
    return (x - m) / s


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    d = np.load(DS, allow_pickle=True)
    Xtr, ytr = d["Xtr"], d["ytr"]
    Xva, yva = d["Xva"], d["yva"]
    Xte, yte = d["Xte"], d["yte"]

    out = []
    out.append("E29 / 工作项 #10：L2 高频段 1–10 Hz 判据")
    out.append("数据：e24_ds.npz（train 2368 / val 520 / test 504），20 Hz 三分量 60 s 窗")
    out.append("判据 C = log RMS(2.2–2.6 Hz) − log RMS(1.0–9.9 Hz)")

    res = {}
    for tag, X, y in (("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)):
        s = np.array([crit(x) for x in X])
        res[tag] = auc(s, y)
        out.append("  %-5s  AUC(C) = %.4f  (n=%d, 正样本=%d)" % (tag, res[tag], len(y), int(y.sum())))

    # 随机窄带对照
    rng = np.random.default_rng(0)
    ctrls = []
    for _ in range(300):
        lo = float(rng.uniform(1.2, 9.1))
        s = np.array([lr(x, lo, lo + 0.4) - lr(x, 1.0, 9.9) for x in Xte])
        ctrls.append(auc(s, yte))
    ctrls = np.array(ctrls)
    pct = float((ctrls < res["test"]).mean() * 100)
    out.append("随机窄带对照（300 次，宽 0.4 Hz，1.2–9.5 Hz）：AUC 中位 %.3f，"
               "5–95%% 区间 %.3f–%.3f，最大 %.3f"
               % (np.median(ctrls), np.percentile(ctrls, 5), np.percentile(ctrls, 95), ctrls.max()))
    out.append("2.4 Hz 带 AUC=%.4f 落在随机带分布的 %.1f 百分位" % (res["test"], pct))

    # 消融：陷波 2.2–2.6 后 E24 检测器 AUC
    model = Net()
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False))
    p_raw = predict(model, Xte)
    auc_raw = auc(p_raw, yte)
    Xnotch = np.stack([zs(bandstop(x.astype(np.float64), 2.2, 2.6)) for x in Xte]).astype(np.float32)
    p_notch = predict(model, Xnotch)
    auc_notch = auc(p_notch, yte)
    out.append("消融：E24 检测器 test AUC 原 0.9246（复算 %.4f）；去掉 2.2–2.6 Hz 后 %.4f"
               % (auc_raw, auc_notch))

    # S2 式注入：事件窗 10 s 高频段模板注入静窗
    quiet = Xte[yte == 0]
    pos = Xte[yte == 1]
    # 模板：第一个正样本的 1–9.9 Hz 段 [18,28] s（Pg 前 2 s 到后 8 s）
    tpl_full = bp(pos[0].astype(np.float64), 1.0, 9.9)
    tpl = tpl_full[:, 360:560]                      # 10 s, (3,200)
    tpl_rms = float(np.sqrt((tpl ** 2).mean())) + 1e-12
    q = quiet[rng.choice(len(quiet), size=min(120, len(quiet)), replace=False)]
    thr = float(np.percentile([crit(x) for x in quiet], 95))
    out.append("注入：模板=事件窗 1–9.9 Hz 段 [18,28] s（n=120 静窗，阈值=静窗 C 的 95%% 分位 %.4f）" % thr)
    inj_rows = []
    for K in (0.3, 0.6, 1.0, 2.0):
        cs = []
        for x0 in q:
            xh = bp(x0.astype(np.float64), 1.0, 9.9)
            rms_q = float(np.sqrt((xh ** 2).mean())) + 1e-12
            s = 400 + int(rng.integers(-200, 200))
            s = min(max(s, 0), N - 200)
            xi = x0.astype(np.float64).copy()
            xi[:, s:s + 200] += tpl * (K * rms_q / tpl_rms)
            cs.append(crit(xi))
        cs = np.array(cs)
        det = float((cs > thr).mean())
        inj_rows.append((K, float(np.median(cs)), det))
        out.append("  K=%.1f  median C=%.4f  超过静窗 95%% 阈值比例=%.2f" % (K, np.median(cs), det))

    # 保存
    with open(os.path.join(PROC, "e29_hf_band_criterion.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["set", "auc"])
        for k in ("train", "val", "test"):
            w.writerow([k, "%.4f" % res[k]])
        w.writerow(["random_control_median", "%.4f" % np.median(ctrls)])
        w.writerow(["random_control_p5", "%.4f" % np.percentile(ctrls, 5)])
        w.writerow(["random_control_p95", "%.4f" % np.percentile(ctrls, 95)])
        w.writerow(["pct_of_2.4band", "%.1f" % pct])
        w.writerow(["e24_auc_raw", "%.4f" % auc_raw])
        w.writerow(["e24_auc_notch", "%.4f" % auc_notch])
        for K, mc, det in inj_rows:
            w.writerow(["inject_K%.1f_medianC" % K, "%.4f" % mc])
            w.writerow(["inject_K%.1f_det" % K, "%.3f" % det])

    with open(os.path.join(PROC, "e29_hf_band_summary.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))

    # 图
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.hist(ctrls, bins=30, color="#9ecae1", edgecolor="white")
    ax.axvline(res["test"], color="#d62728", lw=1.8)
    ax.set_xlabel("AUC（随机窄带 vs 1–9.9 Hz 能量比）")
    ax.set_ylabel("次数")
    ax.set_title("随机窄带对照（红线 = 2.4 Hz 带 AUC %.3f）" % res["test"], fontsize=10)
    ax = axes[1]
    ks = [r[0] for r in inj_rows]
    ax.plot(ks, [r[1] for r in inj_rows], "o-", color="#2c7fb8")
    ax.axhline(thr, color="#999999", ls="--", lw=1)
    ax.set_xlabel("注入强度 K（× 静窗高频 RMS）")
    ax.set_ylabel("判据 C 中位")
    ax.set_title("注入响应（虚线 = 静窗 95% 阈）", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e29_hf_band_criterion.png"), dpi=300)
    fig.savefig(os.path.join(FIG, "e29_hf_band_criterion.pdf"))
    plt.close(fig)
    print("saved ->", os.path.join(FIG, "e29_hf_band_criterion.png"))


if __name__ == "__main__":
    main()

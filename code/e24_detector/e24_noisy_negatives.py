# -*- coding: utf-8 -*-
"""E24 换负样本：火星震 vs 三类静窗，看"分得开"有多依赖负样本的挑法。

三类负样本（都来自现有静窗，不造数据）：
  N1 带内嘈杂：1.8–3.8 Hz 带内 RMS 最高的 75 个  ← 直觉上的"对抗样本"
  N2 安静：带内 RMS 最低的 100 个
  N3 硬负样本：256 维特征上离事件质心最近的 75 个  ← 真正"像事件"的静窗

输出：figs/e24_noisy_negatives.png|.pdf、data/processed/e24_noisy_negatives.txt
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
CKPT = os.path.join(PROC, "e24_detector.pt")
DS = os.path.join(PROC, "e24_ds.npz")
OUT_PNG = os.path.join(FIGS, "e24_noisy_negatives.png")
OUT_TXT = os.path.join(PROC, "e24_noisy_negatives.txt")
FS, N, SEED = 20.0, 1200, 7
THR = 0.823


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


def embed_prob(model, X, bs=128):
    model.eval()
    F, P = [], []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs])
            F.append(model.feat(xb).numpy())
            P.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(F), np.concatenate(P)


def bandrms(X, f1=1.8, f2=3.8):
    F = np.fft.rfft(X, axis=-1)
    fr = np.fft.rfftfreq(N, 1 / FS)
    F[..., (fr < f1) | (fr > f2)] = 0
    Y = np.fft.irfft(F, n=N, axis=-1)
    return np.sqrt((Y ** 2).mean(axis=(1, 2)))


def stalta_max(X, sta=1.0, lta=20.0):
    a = X.mean(1)
    e = a ** 2
    ks, kl = int(sta * FS), int(lta * FS)
    out = []
    for r in e:
        cs = np.cumsum(np.r_[0, r])
        s = (cs[ks:] - cs[:-ks]) / ks
        l = (cs[kl:] - cs[:-kl]) / kl
        m = min(len(s), len(l))
        out.append(float(np.max(s[:m] / (l[:m] + 1e-20))))
    return np.array(out)


def zscore(Z):
    return (Z - Z.mean(0)) / (Z.std(0) + 1e-12)


def pca2(Zs):
    U, S, Vt = np.linalg.svd(Zs - Zs.mean(0), full_matrices=False)
    return (Zs - Zs.mean(0)) @ Vt[:2].T


def silhouette(Z, y):
    D = np.sqrt(np.maximum(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1), 0))
    s = np.zeros(len(Z))
    for i in range(len(Z)):
        same = y == y[i]; same[i] = False
        a = D[i, same].mean() if same.any() else 0
        b = min(D[i, y == c].mean() for c in np.unique(y) if c != y[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0
    return float(s.mean())


def lda_fit(P, y, lam=1e-2):
    m1, m0 = P[y == 1].mean(0), P[y == 0].mean(0)
    S = np.cov(P.T) + lam * np.eye(P.shape[1])
    w = np.linalg.solve(S, m1 - m0)
    return w, float(0.5 * (m1 + m0) @ w)


def rank_auc(s, y):
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cv_auc(P, y, k=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    sc = np.zeros(len(y))
    for f in np.array_split(idx, k):
        tr = np.setdiff1d(idx, f)
        w, b = lda_fit(P[tr], y[tr])
        sc[f] = P[f] @ w - b
    return rank_auc(sc, y)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    d = np.load(DS, allow_pickle=True)
    Xte, yte = d["Xte"], d["yte"].astype(int)
    xpos, xneg = Xte[yte == 1], Xte[yte == 0]

    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = Net(); m.load_state_dict(sd); m.eval()
    torch.manual_seed(SEED)
    rnd = Net(); rnd.eval()

    Fp, pp = embed_prob(m, xpos)
    Fn_all, pn_all = embed_prob(m, xneg)
    Fnr, _ = embed_prob(rnd, xneg)
    Fpr, _ = embed_prob(rnd, xpos)

    b = bandrms(xneg)
    sl = stalta_max(xneg)
    n_ev = len(xpos)
    idx_e = np.argsort(b)[::-1][:n_ev]          # N1 带内嘈杂
    idx_c = np.argsort(b)[:100]                 # N2 安静
    Zall = zscore(np.vstack([Fp, Fn_all]))
    Zp, Zn_all = Zall[:n_ev], Zall[n_ev:]
    dist = np.linalg.norm(Zn_all - Zp.mean(0), axis=1)
    idx_h = np.argsort(dist)[:n_ev]             # N3 硬负样本

    groups = {
        "N1 带内嘈杂": (Fn_all[idx_e], pn_all[idx_e], xneg[idx_e]),
        "N2 安静": (Fn_all[idx_c], pn_all[idx_c], xneg[idx_c]),
        "N3 硬负样本": (Fn_all[idx_h], pn_all[idx_h], xneg[idx_h]),
    }

    L = []
    L.append("事件 %d 窗；测试集静窗 %d 个" % (n_ev, len(xneg)))
    L.append("带内(1.8–3.8 Hz) RMS 中位：事件 %.3f｜嘈杂 %.3f｜安静 %.3f｜硬负 %.3f"
             % (np.median(bandrms(xpos)), np.median(b[idx_e]), np.median(b[idx_c]), np.median(b[idx_h])))
    L.append("STA/LTA 峰中位：事件 %.2f｜嘈杂 %.2f｜安静 %.2f｜硬负 %.2f"
             % (np.median(stalta_max(xpos)), np.median(sl[idx_e]), np.median(sl[idx_c]), np.median(sl[idx_h])))
    L.append("")
    L.append("模型 p(event)（阈值 %.3f）：" % THR)
    L.append("  事件      中位 %.3f IQR %.3f–%.3f  超阈 %.0f%%"
             % (np.median(pp), np.percentile(pp, 25), np.percentile(pp, 75), 100 * (pp > THR).mean()))
    for k, (F, p, X) in groups.items():
        L.append("  %-10s 中位 %.3f IQR %.3f–%.3f  超阈 %.0f%%"
                 % (k, np.median(p), np.percentile(p, 25), np.percentile(p, 75), 100 * (p > THR).mean()))

    L.append("")
    L.append("事件 vs 负样本（256 维特征 → PCA 2 维，5 折 CV）：")
    aucs = {}
    for k, (F, p, X) in groups.items():
        y = np.r_[np.ones(n_ev, int), np.zeros(len(F), int)]
        P = pca2(zscore(np.vstack([Fp, F])))
        a, s = cv_auc(P, y), silhouette(P, y)
        aucs[k] = a
        L.append("  %-10s 2D-LDA AUC=%.3f  silhouette=%+.3f  (n=%d)" % (k, a, s, len(y)))
    y = np.r_[np.ones(n_ev, int), np.zeros(n_ev, int)]
    L.append("  对照 随机初始化(硬负) AUC=%.3f"
             % cv_auc(pca2(zscore(np.vstack([Fpr, Fnr[idx_h]]))), y))
    Xh = np.vstack([xpos, xneg[idx_h]]).reshape(2 * n_ev, -1)
    L.append("  对照 原始输入(硬负) AUC=%.3f" % cv_auc(pca2(zscore(Xh)), y))

    # ---------- 图 ----------
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.6), dpi=200)
    specs = [("N1 带内嘈杂", axes[0, 0]), ("N2 安静", axes[0, 1]), ("N3 硬负样本", axes[0, 2])]
    for k, ax in specs:
        F = groups[k][0]
        P = pca2(zscore(np.vstack([Fp, F])))
        y = np.r_[np.ones(n_ev, int), np.zeros(len(F), int)]
        ax.scatter(P[y == 0, 0], P[y == 0, 1], s=15, c="#4C72B0", alpha=0.75, label=k)
        ax.scatter(P[y == 1, 0], P[y == 1, 1], s=15, c="#C44E52", alpha=0.75, label="火星震")
        ax.set_title("%s：PCA→2D\nAUC(CV)=%.3f  sil=%+.3f"
                     % (k, cv_auc(P, y), silhouette(P, y)), fontsize=10)
        ax.legend(fontsize=8); ax.set_xticks([]); ax.set_yticks([])

    ax = axes[1, 0]
    data = [pp] + [groups[k][1] for k in groups]
    names = ["事件"] + list(groups.keys())
    bp = ax.boxplot(data, tick_labels=names, patch_artist=True, widths=0.55)
    for patch, c in zip(bp["boxes"], ["#C44E52", "#4C72B0", "#55A868", "#8172B2"]):
        patch.set_facecolor(c); patch.set_alpha(0.55)
    ax.axhline(THR, color="k", ls="--", lw=1, label="FPR5%% 阈值 %.3f" % THR)
    ax.set_ylabel("p(检测为事件)")
    ax.set_title("检测器输出分布", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    t = np.arange(N) / FS
    i_h = int(np.argmax(groups["N3 硬负样本"][1]))
    ax.plot(t, xpos[0].mean(0), lw=0.8, color="#C44E52", label="事件")
    ax.plot(t, groups["N3 硬负样本"][2][i_h].mean(0), lw=0.8, color="#8172B2", alpha=0.85,
            label="最像事件的静窗 p=%.2f" % groups["N3 硬负样本"][1][i_h])
    ax.set_xlabel("时间 / s"); ax.set_ylabel("幅值")
    ax.set_title("波形对照（原始幅值）", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 2]
    ks = list(groups.keys())
    ax.bar(range(len(ks)), [aucs[k] for k in ks], color=["#4C72B0", "#55A868", "#8172B2"])
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, fontsize=8)
    ax.set_ylim(0, 1.05); ax.axhline(0.5, color="gray", ls=":", lw=1)
    for i, k in enumerate(ks):
        ax.text(i, aucs[k] + 0.02, "%.3f" % aucs[k], ha="center", fontsize=9)
    ax.set_ylabel("2D-LDA AUC(CV)")
    ax.set_title("负样本越像事件，可分性越低", fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("E24：换三类负样本后还能分得开吗（负样本的挑法决定结论）", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=400, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("fig -> " + OUT_PNG)


if __name__ == "__main__":
    main()

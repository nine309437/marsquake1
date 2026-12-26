# -*- coding: utf-8 -*-
"""E24 倒数第二层特征的可分性：PCA / 核 PCA 散点 + 三组对照（纯 numpy，无 sklearn）。

背景：本机 envs\\cnn（torch 2.11/3.11）没有 sklearn，pip 装包被沙箱拒写
（Errno 13，临时目录与 --target 均被拒），故 PCA / 核 PCA / 轮廓系数 / 5-NN /
线性判别全部用 numpy 实现；非线性二维视图用 RBF 核 PCA 代替 t-SNE
（t-SNE 的邻域结构由图 D 的 5-NN 与对照承担）。

问题：网络是否把"火星震 vs 静窗"在 256 维里分开（"升维掰开"）。

对照（缺一不可）：
  C1 原始输入 3600 维直接 PCA
  C2 随机初始化网络的特征
  C3 验证集抽样（同训练分布）
"""

import os
import sys
import json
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
OUT_PNG = os.path.join(FIGS, "e24_feature_pca.png")
OUT_TXT = os.path.join(PROC, "e24_feature_metrics.txt")
OUT_NPZ = os.path.join(PROC, "e24_feature_pca.npz")
NPER, SEED = 100, 7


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


def embed(model, X, bs=128):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model.feat(torch.from_numpy(X[i:i + bs])).numpy())
    return np.concatenate(out)


def zscore(Z):
    return (Z - Z.mean(0)) / (Z.std(0) + 1e-12)


def pca2(Zs):
    U, S, Vt = np.linalg.svd(Zs - Zs.mean(0), full_matrices=False)
    P = (Zs - Zs.mean(0)) @ Vt[:2].T
    ev = S ** 2 / (S ** 2).sum()
    return P, ev[:2]


def kpca2(Zs, gamma=None):
    n = len(Zs)
    if gamma is None:
        gamma = 1.0 / Zs.shape[1]
    sq = (Zs ** 2).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2 * Zs @ Zs.T
    K = np.exp(-gamma * np.maximum(D2, 0))
    one = np.ones((n, n)) / n
    Kc = K - one @ K - K @ one + one @ K @ one
    w, V = np.linalg.eigh(Kc)
    idx = np.argsort(w)[::-1][:2]
    return Kc @ V[:, idx] * np.sqrt(np.maximum(w[idx], 0))


def silhouette(Z, y):
    D = np.sqrt(np.maximum(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1), 0))
    n = len(Z)
    s = np.zeros(n)
    for i in range(n):
        same = (y == y[i]); same[i] = False
        a = D[i, same].mean() if same.any() else 0.0
        b = min(D[i, y == c].mean() for c in np.unique(y) if c != y[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def knn_loo(Z, y, k=5):
    D = np.sqrt(np.maximum(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1), 0))
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1)[:, :k]
    pred = (y[idx].mean(1) > 0.5).astype(int)
    return float((pred == y).mean())


def lda_fit(P, y, lam=1e-2):
    m1, m0 = P[y == 1].mean(0), P[y == 0].mean(0)
    S = np.cov(P.T) + lam * np.eye(P.shape[1])
    w = np.linalg.solve(S, m1 - m0)
    return w, float(0.5 * (m1 + m0) @ w)


def cv_lda_auc(P, y, k=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    sc = np.zeros(len(y))
    for f in np.array_split(idx, k):
        tr = np.setdiff1d(idx, f)
        w, b = lda_fit(P[tr], y[tr])
        sc[f] = P[f] @ w - b
    return rank_auc(sc, y)


def rank_auc(s, y):
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def lda_auc(P, y):
    m1, m0 = P[y == 1].mean(0), P[y == 0].mean(0)
    Sw = np.cov(P[y == 1].T.reshape(2, -1)) + np.cov(P[y == 0].T.reshape(2, -1))
    w = np.linalg.solve(Sw + 1e-9 * np.eye(2), m1 - m0)
    s = P @ w
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    rng = np.random.default_rng(SEED)
    d = np.load(DS, allow_pickle=True)
    Xte, yte = d["Xte"], d["yte"].astype(int)
    Xva, yva = d["Xva"], d["yva"].astype(int)

    def pick(X, y, n=NPER):
        n1 = min(n, int((y == 1).sum()))
        n0 = min(n, int((y == 0).sum()))
        i1 = rng.choice(np.where(y == 1)[0], n1, replace=False)
        i0 = rng.choice(np.where(y == 0)[0], n0, replace=False)
        idx = np.concatenate([i1, i0])
        return X[idx], np.concatenate([np.ones(n1, int), np.zeros(n0, int)])

    Xs, ys = pick(Xte, yte)
    Xv, yv = pick(Xva, yva)

    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = Net(); m.load_state_dict(sd); m.eval()
    torch.manual_seed(SEED)
    rnd = Net(); rnd.eval()

    F, Fv, Fr = embed(m, Xs), embed(m, Xv), embed(rnd, Xs)
    Xraw = Xs.reshape(len(Xs), -1)

    L = []
    L.append("样本：测试集 事件 %d + 静窗 %d（测试集全量 %d/%d）；特征 = head 前 256 维 cat[mean,max]"
             % (int(ys.sum()), int((ys == 0).sum()), int(yte.sum()), int((yte == 0).sum())))
    L.append("参考：该模型 test AUC=0.9246（n=504），best val AUC=0.9388")
    L.append("")
    L.append("== 全维（对数不考虑 2D 投影）==")
    rows = [("训练后特征 256d", F, ys), ("随机初始化 256d", Fr, ys),
            ("原始输入 3600d", Xraw, ys), ("训练后特征 验证集", Fv, yv)]
    for tag, Z, y in rows:
        Zs = zscore(Z)
        L.append("%-22s silhouette=%+.3f  5NN-LOO acc=%.3f" %
                 (tag, silhouette(Zs, y), knn_loo(Zs, y)))

    L.append("")
    L.append("== 2 维视图 ==")
    res = {}
    for tag, Z, y in [("训练后 PCA", F, ys), ("训练后 核PCA", F, ys),
                      ("随机初始化 PCA", Fr, ys), ("原始输入 PCA", Xraw, ys)]:
        Zs = zscore(F if Z is F else (Fr if Z is Fr else Z))
        P = pca2(Zs)[0] if "核" not in tag else kpca2(Zs)
        auc, sil = cv_lda_auc(P, y), silhouette(P, y)
        res[tag] = (P, auc, sil)
        L.append("%-18s 2D-LDA AUC(CV)=%.3f  silhouette=%+.3f  (累计解释方差 %.2f)" %
                 (tag, auc, sil, float(pca2(Zs)[1].sum()) if "核" not in tag else np.nan))

    # ---------- 图 ----------
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10), dpi=200)

    def sc(ax, P, title, sub):
        ax.scatter(P[ys == 0, 0], P[ys == 0, 1], s=16, c="#4C72B0", alpha=0.75, label="静窗")
        ax.scatter(P[ys == 1, 0], P[ys == 1, 1], s=16, c="#C44E52", alpha=0.75, label="火星震")
        ax.set_title(title + "\n" + sub, fontsize=10)
        ax.legend(fontsize=8, loc="best")
        ax.set_xticks([]); ax.set_yticks([])

    sc(axes[0, 0], res["训练后 PCA"][0], "A. 训练后特征 PCA→2D",
       "2D-LDA AUC(CV)=%.3f  sil=%+.3f" % (res["训练后 PCA"][1], res["训练后 PCA"][2]))
    sc(axes[0, 1], res["训练后 核PCA"][0], "B. 训练后特征 RBF 核 PCA→2D（代替 t-SNE）",
       "2D-LDA AUC(CV)=%.3f  sil=%+.3f" % (res["训练后 核PCA"][1], res["训练后 核PCA"][2]))
    sc(axes[0, 2], res["原始输入 PCA"][0], "C. 对照：原始输入 PCA→2D",
       "2D-LDA AUC(CV)=%.3f  sil=%+.3f" % (res["原始输入 PCA"][1], res["原始输入 PCA"][2]))
    sc(axes[1, 0], res["随机初始化 PCA"][0], "D. 对照：随机初始化特征 PCA→2D",
       "2D-LDA AUC(CV)=%.3f  sil=%+.3f" % (res["随机初始化 PCA"][1], res["随机初始化 PCA"][2]))

    ax = axes[1, 1]
    names = ["训练后\nPCA", "训练后\n核PCA", "原始输入\nPCA", "随机初始化\nPCA"]
    keys = ["训练后 PCA", "训练后 核PCA", "原始输入 PCA", "随机初始化 PCA"]
    xx = np.arange(len(names))
    ax.bar(xx - 0.2, [res[k][1] for k in keys], 0.4, label="2D-LDA AUC(CV)", color="#4C72B0")
    ax.bar(xx + 0.2, [res[k][2] for k in keys], 0.4, label="silhouette", color="#55A868")
    ax.axhline(0.5, color="gray", ls=":", lw=1)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(-0.5, 1.05)
    ax.set_title("E. 四组 2D 视图的指标", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 2]; ax.axis("off")
    txt = ("样本：事件 %d + 静窗 %d（测试集抽样）\n"
           "特征：head 前 256 维；模型 test AUC=0.925\n\n"
           "256 维 silhouette / 5NN-LOO：\n"
           "  训练后 %.2f / %.2f\n  随机初始化 %.2f / %.2f\n"
           "  原始输入 %.2f / %.2f\n\n"
           "2D-LDA AUC(CV)：训练 PCA %.2f｜核PCA %.2f\n"
           "  原始 PCA %.2f｜随机 PCA %.2f"
           % (int(ys.sum()), int((ys == 0).sum()),
              silhouette(zscore(F), ys), knn_loo(zscore(F), ys),
              silhouette(zscore(Fr), ys), knn_loo(zscore(Fr), ys),
              silhouette(zscore(Xraw), ys), knn_loo(zscore(Xraw), ys),
              res["训练后 PCA"][1], res["训练后 核PCA"][1],
              res["原始输入 PCA"][1], res["随机初始化 PCA"][1]))
    ax.text(0.0, 0.98, txt, va="top", fontsize=9.5, family="Microsoft YaHei")

    fig.suptitle("E24 倒数第二层特征：火星震与静窗在 256 维里分得开吗（含三组对照）", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=400, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

    np.savez(OUT_NPZ, F=F, Fv=Fv, Fr=Fr, ys=ys, yv=yv,
             pca_F=res["训练后 PCA"][0], kpca_F=res["训练后 核PCA"][0],
             pca_raw=res["原始输入 PCA"][0], pca_rnd=res["随机初始化 PCA"][0])
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("fig -> " + OUT_PNG)


if __name__ == "__main__":
    main()




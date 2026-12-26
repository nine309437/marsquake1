# -*- coding: utf-8 -*-
"""E24 hard-negative mining 重训：只从训练集挖硬负样本，测试集硬负样本冻结留出。

规则（按用户方案，逐条落地）：
  1) 比例：原始负样本 : 硬负样本 = 2 : 1（n_hard = 负样本数 / 2），不整批替换，
     正样本保持原样——避免灾难性遗忘。
  2) 权重：硬负样本的 BCE 损失 ×2.0（per-sample weight，不是复制样本）。
  3) 交叉验证：硬负样本只用训练集日期内的窗（划分本来就是按天做的）；
     测试集硬负样本由 **基线模型** 的特征距离一次性冻结，重训过程完全不看它。

输出：data/processed/e24_detector_hn.pt、e24_hn_history.csv、e24_hn_eval.txt、
      data/processed/e24_hn_hardneg_idx.npz
"""

import os
import sys
import csv
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
DS = os.path.join(PROC, "e24_ds.npz")
BASE_CKPT = os.path.join(PROC, "e24_detector.pt")
OUT_CKPT = os.path.join(PROC, "e24_detector_hn.pt")
OUT_HIST = os.path.join(PROC, "e24_hn_history.csv")
OUT_EVAL = os.path.join(PROC, "e24_hn_eval.txt")
OUT_IDX = os.path.join(PROC, "e24_hn_hardneg_idx.npz")

HARD_W = 2.0          # 硬负样本损失权重
HARD_RATIO = 0.5      # 硬负样本 = 负样本 × 0.5（即 2:1）
SEED = 0
torch.set_num_threads(14)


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


def rank_auc(s, y):
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def predict(model, X, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def feats(model, X, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model.feat(torch.from_numpy(X[i:i + bs])).numpy())
    return np.concatenate(out)


def zs(Z):
    return (Z - Z.mean(0)) / (Z.std(0) + 1e-12)


def mine_hard(F_neg, F_pos, frac):
    """按到事件质心的欧氏距离挑最像事件的负样本。

    注意：z-score 必须在"事件+负样本"合并后统一做（池化统计），
    分别标准化会把两组的尺度信息抵掉，挑出来的会是另一批窗。
    """
    Z = zs(np.vstack([F_pos, F_neg]))
    Zp, Zn = Z[:len(F_pos)], Z[len(F_pos):]
    dist = np.linalg.norm(Zn - Zp.mean(0), axis=1)
    k = int(round(len(F_neg) * frac))
    return np.argsort(dist)[:k]


def augment(x, noise_pool):
    sh = np.random.randint(-40, 41)
    x = np.roll(x, sh, axis=1)
    x = x * np.random.uniform(0.7, 1.4)
    if np.random.rand() < 0.5 and len(noise_pool):
        n = noise_pool[np.random.randint(len(noise_pool))]
        w = np.random.uniform(0.2, 0.6)
        x = (1 - w) * x + w * n * np.random.uniform(0.5, 1.5)
    return x


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    d = np.load(DS, allow_pickle=True)
    Xtr, ytr = d["Xtr"], d["ytr"]
    Xva, yva = d["Xva"], d["yva"]
    Xte, yte = d["Xte"], d["yte"]
    Xext, yext = d["Xext"], d["yext"]
    print("train %s pos %d | val %s | test %s | ext %s"
          % (Xtr.shape, int(ytr.sum()), Xva.shape, Xte.shape, Xext.shape), flush=True)

    base = Net()
    base.load_state_dict(torch.load(BASE_CKPT, map_location="cpu", weights_only=False))
    base.eval()

    # ---------- 挖硬负样本（只用训练集）----------
    idx_neg = np.where(ytr == 0)[0]
    F_neg = feats(base, Xtr[idx_neg])
    F_pos = feats(base, Xtr[ytr == 1])
    hard_local = mine_hard(F_neg, F_pos, HARD_RATIO)
    w_tr = np.ones(len(ytr), np.float64)
    w_tr[idx_neg[hard_local]] = HARD_W
    print("硬负样本 %d / %d 个训练负样本（权重 %.1f）" % (len(hard_local), len(idx_neg), HARD_W), flush=True)

    # ---------- 冻结测试集硬负样本（用基线模型，一次性）----------
    test_neg = np.where(yte == 0)[0]
    Fte_neg = feats(base, Xte[test_neg])
    Fte_pos = feats(base, Xte[yte == 1])
    hard_test_local = mine_hard(Fte_neg, Fte_pos, 75 / len(test_neg))
    hard_test = test_neg[hard_test_local]
    np.savez(OUT_IDX, hard_test=hard_test, hard_train=idx_neg[hard_local])
    print("测试集硬负样本 %d 个（已冻结，不参与训练）" % len(hard_test), flush=True)

    # ---------- 重训 ----------
    neg_pool = Xtr[ytr == 0]
    pos_weight = torch.tensor(float((ytr == 0).sum() / max((ytr == 1).sum(), 1)))
    lossf = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    wt = torch.from_numpy(w_tr).float()

    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, hist = -1.0, None, []
    for ep in range(1, 41):
        model.train()
        idx = np.random.permutation(len(ytr))
        tot = 0.0
        for i in range(0, len(idx), 64):
            b = idx[i:i + 64]
            xb = np.stack([augment(Xtr[j], neg_pool) for j in b]).astype(np.float32)
            yb = torch.from_numpy(ytr[b])
            wb = wt[b]
            opt.zero_grad()
            out = model(torch.from_numpy(xb))
            loss = (lossf(out, yb) * wb).sum() / wb.sum()
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        pva = predict(model, Xva)
        auc = rank_auc(pva, yva.astype(int))
        hist.append((ep, tot / len(ytr), auc))
        print("ep%02d loss %.4f val AUC %.4f" % (ep, tot / len(ytr), auc), flush=True)
        if auc > best:
            best, best_state = auc, {k: v.clone() for k, v in model.state_dict().items()}
        if ep >= 15 and auc <= best - 0.02:
            print("early stop", flush=True)
            break
    model.load_state_dict(best_state)
    torch.save(best_state, OUT_CKPT)
    with open(OUT_HIST, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "loss", "val_auc"])
        w.writerows(hist)

    # ---------- 评估（基线 vs 重训，同一冻结集合）----------
    p_base = predict(base, Xte)
    p_new = predict(model, Xte)
    p_ext_b = predict(base, Xext)
    p_ext_n = predict(model, Xext)

    def thr_fpr5(p, y):
        neg = np.sort(p[y == 0])[::-1]
        return float(neg[int(np.ceil(0.05 * len(neg))) - 1])

    L = []
    L.append("基线模型 test AUC %.4f | 重训 test AUC %.4f"
             % (rank_auc(p_base, yte.astype(int)), rank_auc(p_new, yte.astype(int))))
    L.append("E23 外部集（仅参考）：基线 %.4f | 重训 %.4f（AUC 不可用，事件集无负样本）"
             % (float(np.mean(p_ext_b)), float(np.mean(p_ext_n))))
    L.append("")
    yh = np.r_[np.ones(len(Fte_pos), int), np.zeros(len(hard_test), int)]
    ph_b = np.r_[p_base[yte == 1], p_base[hard_test]]
    ph_n = np.r_[p_new[yte == 1], p_new[hard_test]]
    t_b, t_n = thr_fpr5(p_base, yte.astype(int)), thr_fpr5(p_new, yte.astype(int))
    L.append("冻结硬负样本集（%d 事件 + %d 硬负）：" % (len(Fte_pos), len(hard_test)))
    L.append("  基线 AUC %.3f  p 中位 事件 %.3f / 硬负 %.3f  超阈 %.1f%%（阈值 %.3f）"
             % (rank_auc(ph_b, yh), np.median(p_base[yte == 1]), np.median(p_base[hard_test]),
                100 * (p_base[hard_test] > t_b).mean(), t_b))
    L.append("  重训 AUC %.3f  p 中位 事件 %.3f / 硬负 %.3f  超阈 %.1f%%（阈值 %.3f）"
             % (rank_auc(ph_n, yh), np.median(p_new[yte == 1]), np.median(p_new[hard_test]),
                100 * (p_new[hard_test] > t_n).mean(), t_n))
    L.append("")
    # 有效维度
    for tag, mdl in [("基线", base), ("重训", model)]:
        F = feats(mdl, Xte)
        Z = zs(F)
        S = np.linalg.svd(Z - Z.mean(0), compute_uv=False)
        ev = S ** 2 / (S ** 2).sum()
        pr = (S ** 2).sum() ** 2 / ((S ** 4).sum())
        L.append("%s 特征有效维度 %.2f｜PC1 %.2f｜PC1-3 %.2f" % (tag, pr, ev[0], ev[:3].sum()))

    open(OUT_EVAL, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()


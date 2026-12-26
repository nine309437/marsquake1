# -*- coding: utf-8 -*-
"""E24 训练：20 Hz 三分量 60 s 窗的小型 1D CNN 检测器。

数据：e24_ds.npz（按天切分；E23 的 98 个事件不在训练/验证/测试里，只作参考集）。
训练：BCE + pos_weight，Adam，早停看验证 AUC；增广 = 时间平移 ±2 s、幅值缩放、混入另一窗噪声。
输出：data/processed/e24_detector.pt、e24_history.csv、e24_eval.txt。
"""

import os
import csv
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
DS = os.path.join(PROC, "e24_ds.npz")
MODEL = os.path.join(PROC, "e24_detector.pt")
HIST = os.path.join(PROC, "e24_history.csv")
EVAL = os.path.join(PROC, "e24_eval.txt")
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

    def forward(self, x):
        h = self.fe(x)
        h = torch.cat([h.mean(-1), h.max(-1).values], 1)
        return self.head(h).squeeze(1)


def predict(model, X, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def augment(x, noise_pool):
    # 时间平移
    sh = np.random.randint(-40, 41)   # ±2 s at 20 Hz
    x = np.roll(x, sh, axis=1)
    # 幅值缩放
    x = x * np.random.uniform(0.7, 1.4)
    # 混入一段噪声
    if np.random.rand() < 0.5 and len(noise_pool):
        n = noise_pool[np.random.randint(len(noise_pool))]
        w = np.random.uniform(0.2, 0.6)
        x = (1 - w) * x + w * n * np.random.uniform(0.5, 1.5)
    return x


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", type=str, default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model_path = MODEL if not args.suffix else MODEL.replace(".pt", "_%s.pt" % args.suffix)
    eval_path = EVAL if not args.suffix else EVAL.replace(".txt", "_%s.txt" % args.suffix)
    d = np.load(DS, allow_pickle=True)
    Xtr, ytr = d["Xtr"], d["ytr"]
    Xva, yva = d["Xva"], d["yva"]
    Xte, yte = d["Xte"], d["yte"]
    Xext, yext = d["Xext"], d["yext"]
    print("train", Xtr.shape, "pos", int(ytr.sum()), "| val", Xva.shape,
          "| test", Xte.shape, "| ext", Xext.shape)
    neg_pool = Xtr[ytr == 0]
    pos_weight = torch.tensor(float((ytr == 0).sum() / max((ytr == 1).sum(), 1)))
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best, best_state = -1, None
    hist = []
    for ep in range(1, 41):
        model.train()
        idx = np.random.permutation(len(ytr))
        tot = 0.0
        for i in range(0, len(idx), 64):
            b = idx[i:i + 64]
            xb = np.stack([augment(Xtr[j], neg_pool) for j in b]).astype(np.float32)
            yb = torch.from_numpy(ytr[b])
            opt.zero_grad()
            out = model(torch.from_numpy(xb))
            loss = lossf(out, yb)
            loss.backward()
            opt.step()
            tot += float(loss) * len(b)
        pva = predict(model, Xva)
        auc = roc_auc_score(yva, pva)
        hist.append((ep, tot / len(ytr), auc))
        print("ep%02d loss %.4f val AUC %.4f" % (ep, tot / len(ytr), auc), flush=True)
        if auc > best:
            best, best_state = auc, {k: v.clone() for k, v in model.state_dict().items()}
        if ep >= 15 and auc <= best - 0.02:
            print("early stop")
            break
    model.load_state_dict(best_state)
    torch.save(best_state, model_path)
    with open(HIST, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "loss", "val_auc"])
        w.writerows(hist)
    pte = predict(model, Xte)
    pex = predict(model, Xext)
    lines = ["best val AUC %.4f" % best,
             "test (held-out days) AUC %.4f  n=%d" % (roc_auc_score(yte, pte), len(yte)),
             "E23 external AUC %.4f  n=%d（特征/阈值曾用 E23 选过，仅参考）"
             % (roc_auc_score(yext, pex), len(yext))]
    open(eval_path, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

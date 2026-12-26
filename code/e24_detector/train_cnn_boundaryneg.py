# -*- coding: utf-8 -*-
"""方案 B：把人工核验的 not_event 边界窗作低权重负样本，重训一轮并三项对比。

规则：
  - 41 个 not_event 中，6 个落在已定位的测试日文件上（同文件=同日），为防止
    同日泄漏，这 6 个不进训练，只作留出复核；
  - 其余 35 个以权重 0.5 加入训练负样本（原样本权重 1.0，正样本不动）；
  - 超参与基线一致：Adam 1e-3 / wd 1e-4 / batch 64 / ≤40 轮 / 按验证 AUC 早停 /
    seed 0 / 数据增广一致。

输出：e24_detector_bn.pt、e24_bn_history.csv、e24_bn_eval.txt
"""

import os
import sys
import csv
import numpy as np
import torch
import torch.nn as nn
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
RAW = os.path.join(BASE, "data", "raw", "insight")
DS = os.path.join(PROC, "e24_ds.npz")
LAB = os.path.join(PROC, "human_labels.csv")
LOC = os.path.join(PROC, "e24_located_windows.csv")
HN = os.path.join(PROC, "e24_hn_hardneg_idx.npz")
BASE_CKPT = os.path.join(PROC, "e24_detector.pt")
OUT_CKPT = os.path.join(PROC, "e24_detector_bn.pt")
OUT_HIST = os.path.join(PROC, "e24_bn_history.csv")
OUT_EVAL = os.path.join(PROC, "e24_bn_eval.txt")

FS, N = 20.0, 1200
BW = 0.5            # 边界负样本权重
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

    def forward(self, x):
        h = self.fe(x)
        h = torch.cat([h.mean(-1), h.max(-1).values], 1)
        return self.head(h).squeeze(1)


def zs(x):
    m = np.median(x, axis=-1, keepdims=True)
    s = np.median(np.abs(x - m), axis=-1, keepdims=True) * 1.4826
    s[s < 1e-9] = 1e-9
    return (x - m) / s


def rank_auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def predict(model, X, bs=256):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def augment(x, noise_pool):
    sh = np.random.randint(-40, 41)
    x = np.roll(x, sh, axis=1)
    x = x * np.random.uniform(0.7, 1.4)
    if np.random.rand() < 0.5 and len(noise_pool):
        n = noise_pool[np.random.randint(len(noise_pool))]
        w = np.random.uniform(0.2, 0.6)
        x = (1 - w) * x + w * n * np.random.uniform(0.5, 1.5)
    return x


def cut_raw(fn, t0):
    st = read(os.path.join(RAW, fn)); st.merge(method=1, fill_value=0)
    seg = st.slice(UTCDateTime(t0), UTCDateTime(t0) + 60, nearest_sample=True)
    arr = []
    for c in ("U", "V", "W"):
        a = np.asarray(seg.select(component=c)[0].data, dtype=np.float32)
        if len(a) < N:
            a = np.pad(a, (0, N - len(a)), mode="edge")
        arr.append(a[:N])
    return np.stack(arr, 0)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    d = np.load(DS, allow_pickle=True)
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    Xte, yte, Xext, yext = d["Xte"], d["yte"], d["Xext"], d["yext"]

    rows = [r for r in csv.DictReader(open(LAB, encoding="utf-8-sig"))
            if r["label"] == "not_event"]
    loc_files = {r["file"] for r in csv.DictReader(open(LOC, encoding="utf-8-sig"))}
    train_rows = [r for r in rows if r["file"] not in loc_files]
    hold_rows = [r for r in rows if r["file"] in loc_files]
    print("边界负样本 %d：进训练 %d，留出复核 %d" % (len(rows), len(train_rows), len(hold_rows)), flush=True)

    Xb = np.stack([zs(cut_raw(r["file"], r["t0_iso"])) for r in train_rows]).astype(np.float32)
    Xh = np.stack([zs(cut_raw(r["file"], r["t0_iso"])) for r in hold_rows]).astype(np.float32)

    Xtr2 = np.concatenate([Xtr, Xb]); ytr2 = np.concatenate([ytr, np.zeros(len(Xb), np.float32)])
    w = np.concatenate([np.ones(len(Xtr)), np.full(len(Xb), BW)])
    print("训练集 %d（原 %d + 边界负 %d）" % (len(ytr2), len(ytr), len(Xb)), flush=True)

    torch.manual_seed(SEED); np.random.seed(SEED)
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_weight = torch.tensor(float((ytr2 == 0).sum() / max((ytr2 == 1).sum(), 1)))
    lossf = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    wt = torch.from_numpy(w).float()
    neg_pool = Xtr2[ytr2 == 0]

    best, best_state, hist = -1.0, None, []
    for ep in range(1, 41):
        model.train()
        idx = np.random.permutation(len(ytr2))
        tot = 0.0
        for i in range(0, len(idx), 64):
            b = idx[i:i + 64]
            xb = np.stack([augment(Xtr2[j], neg_pool) for j in b]).astype(np.float32)
            yb = torch.from_numpy(ytr2[b]); wb = wt[b]
            opt.zero_grad()
            out = model(torch.from_numpy(xb))
            loss = (lossf(out, yb) * wb).sum() / wb.sum()
            loss.backward(); opt.step()
            tot += float(loss) * len(b)
        auc = rank_auc(predict(model, Xva), yva.astype(int))
        hist.append((ep, tot / len(ytr2), auc))
        print("ep%02d loss %.4f val AUC %.4f" % (ep, tot / len(ytr2), auc), flush=True)
        if auc > best:
            best, best_state = auc, {k: v.clone() for k, v in model.state_dict().items()}
        if ep >= 15 and auc <= best - 0.02:
            break
    model.load_state_dict(best_state)
    torch.save(best_state, OUT_CKPT)
    with open(OUT_HIST, "w", encoding="utf-8", newline="\n") as f:
        ww = csv.writer(f); ww.writerow(["epoch", "loss", "val_auc"]); ww.writerows(hist)

    base = Net(); base.load_state_dict(torch.load(BASE_CKPT, map_location="cpu", weights_only=False)); base.eval()

    pte_n = predict(model, Xte); pte_b = predict(base, Xte)
    hard = np.load(HN, allow_pickle=True)["hard_test"]
    ev = yte == 1
    L = []
    L.append("test AUC：基线 %.4f | 边界负重训 %.4f" % (rank_auc(pte_b, yte.astype(int)), rank_auc(pte_n, yte.astype(int))))
    for tag, p in [("基线", pte_b), ("重训", pte_n)]:
        neg = np.sort(p[~ev])[::-1]
        thr = float(neg[int(np.ceil(0.05 * len(neg))) - 1])
        L.append("%s：FPR5%% 阈值 %.3f，事件召回 %.0f%%（%d/%d），硬负(75)超阈 %.0f%%，硬负 p 中位 %.3f，硬负集 AUC %.3f"
                 % (tag, thr, 100 * (p[ev] > thr).mean(), int((p[ev] > thr).sum()), int(ev.sum()),
                    100 * (p[hard] > thr).mean(), np.median(p[hard]),
                    rank_auc(np.r_[p[ev], p[hard]], np.r_[np.ones(int(ev.sum())), np.zeros(len(hard))])))
    L.append("留出边界负样本（测试日，6 个）p 中位：基线 %.3f | 重训 %.3f"
             % (np.median(predict(base, Xh)), np.median(predict(model, Xh))))
    L.append("训练用边界负样本（35 个）p 中位：基线 %.3f | 重训 %.3f"
             % (np.median(predict(base, Xb)), np.median(predict(model, Xb))))
    pex_b = predict(base, Xext); pex_n = predict(model, Xext)
    L.append("E23 外部事件平均 p：基线 %.3f | 重训 %.3f" % (pex_b.mean(), pex_n.mean()))
    open(OUT_EVAL, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

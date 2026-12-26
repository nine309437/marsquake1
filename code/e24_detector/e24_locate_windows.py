# -*- coding: utf-8 -*-
"""定位 Xte 中指定的样本窗（事件 + 虚警）在原始 MSEED 里的 (文件, 起始时刻)。

方法：用 e24_window_index.csv 的全部候选窗（文件+时刻）建 300 维降采样指纹，
与目标窗做粗匹配取 top-5，再用全分辨率三通道相关复核，要求 r > 0.99。

输出：data/processed/e24_located_windows.csv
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
IDXFILE = os.path.join(PROC, "e24_window_index.csv")
HN = os.path.join(PROC, "e24_hn_hardneg_idx.npz")
CKPT = os.path.join(PROC, "e24_detector.pt")
OUT = os.path.join(PROC, "e24_located_windows.csv")
FS, N, THR = 20.0, 1200, 0.764
SEG = 12                      # 300 / 3 通道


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


def sig(x):
    """300 维降采样指纹：每通道 100 点 → 取 12 段均值 ×3 = 36？这里用 100 点/通道后抽 12 段。"""
    a = x.reshape(3, SEG, N // SEG).mean(-1)       # (3,12)
    return a.reshape(-1)


def cut(st, t0):
    seg = st.slice(t0, t0 + 60)
    arr = []
    for c in ("U", "V", "W"):
        tr = seg.select(component=c)
        if not len(tr):
            return None
        a = np.asarray(tr[0].data, dtype=np.float64)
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
    Xte, yte = d["Xte"], d["yte"].astype(int)
    m = Net(); m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)); m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(torch.from_numpy(Xte))).numpy()

    pos = np.where(yte == 1)[0]
    fa = np.where((yte == 0) & (p >= THR))[0]
    targets = np.concatenate([pos, fa])
    print("目标：事件 %d + 虚警 %d = %d" % (len(pos), len(fa), len(targets)), flush=True)

    T = np.stack([sig(zs(Xte[i])) for i in targets])          # (K, 36)
    T = T - T.mean(1, keepdims=True)
    Tn = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)

    rows = list(csv.DictReader(open(IDXFILE, encoding="utf-8")))
    by_file = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append((UTCDateTime(r["t0_iso"]), r["kind"], r["event_id"]))

    C, meta = [], []
    nfile = 0
    for fn, lst in by_file.items():
        nfile += 1
        try:
            st = read(os.path.join(RAW, fn)); st.merge(method=1, fill_value="interpolate")
        except Exception:
            continue
        for t0, kind, eid in lst:
            w = cut(st, t0)
            if w is None or not np.all(np.isfinite(w)):
                continue
            C.append(sig(zs(w))); meta.append((fn, t0, kind, eid))
        if nfile % 50 == 0:
            print("  files %d, candidates %d" % (nfile, len(C)), flush=True)

    C = np.array(C)
    Cn = C - C.mean(1, keepdims=True)
    Cn = Cn / (np.linalg.norm(Cn, axis=1, keepdims=True) + 1e-12)
    S = Cn @ Tn.T                                             # (cand, K)
    print("候选 %d，粗匹配完成" % len(C), flush=True)

    # 复核 top-5
    out = []
    cache = {}
    for k, ti in enumerate(targets):
        idxs = np.argsort(S[:, k])[::-1][:5]
        best = (-9, None)
        for j in idxs:
            fn, t0, kind, eid = meta[j]
            if fn not in cache:
                s2 = read(os.path.join(RAW, fn)); s2.merge(method=1, fill_value="interpolate")
                cache[fn] = s2
            for dk in (-2, -1, 0, 1, 2):
                w = cut(cache[fn], t0 + dk / FS)
                if w is None:
                    continue
                a, b = zs(Xte[ti]).reshape(-1), zs(w).reshape(-1)
                r = float(np.corrcoef(a, b)[0, 1])
                if r > best[0]:
                    best = (r, (fn, t0 + dk / FS, kind, eid))
        r, hit = best
        out.append((int(ti), "pos" if yte[ti] == 1 else "fa", float(p[ti]), r,
                    hit[0], hit[1].isoformat(), hit[2], hit[3]))
        if k % 20 == 0:
            print("  matched %d/%d  last r=%.4f" % (k + 1, len(targets), r), flush=True)

    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["idx_in_Xte", "kind", "p_event", "r", "file", "t0_iso", "cand_kind", "event_id"])
        w.writerows(out)
    rs = np.array([o[3] for o in out])
    print("完成：r 中位 %.4f，>0.99 的 %d/%d -> %s"
          % (float(np.median(rs)), int((rs > 0.99).sum()), len(rs), OUT))


if __name__ == "__main__":
    main()

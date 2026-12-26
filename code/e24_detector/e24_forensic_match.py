# -*- coding: utf-8 -*-
"""E24 20 个硬负样本的"法医比对"：从原始 MSEED 重新切窗并与 npz 逐窗比对。

流程：
  1. 取 e24_hn_hardneg_idx.npz 的测试集硬负样本，按基线模型 p 降序取前 20；
  2. 对 e24_window_index.csv 里所有候选窗（文件+起始时刻）逐窗 z-score，
     与这 20 个 npz 窗做三通道平均相关系数匹配；
  3. 只有 r > 0.99 才认定命中，记录文件与起始时刻；
  4. 命中窗从原始 mseed 重新切片 → 去线性趋势 → 0.02–10 Hz 带通；
  5. 4×5 网格出图：上排波形（黑=0.02–10 Hz，红=2.2–2.6 Hz 包络），下排 0–10 Hz 时频，
     标题带匹配 r 与模型 p。

输出：figs/e24_20_hardneg_inspection.png|.pdf、data/processed/e24_20_hardneg_match.csv
"""

import os
import sys
import csv
import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from scipy.signal import butter, sosfiltfilt, spectrogram, hilbert
from obspy import read, UTCDateTime

try:
    plt.style.use("seaborn-v0_8-darkgrid")
except Exception:
    plt.style.use("ggplot")
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
FIGS = os.path.join(BASE, "figs")
RAW = os.path.join(BASE, "data", "raw", "insight")
DS = os.path.join(PROC, "e24_ds.npz")
IDX = os.path.join(PROC, "e24_hn_hardneg_idx.npz")
WIN = os.path.join(PROC, "e24_window_index.csv")
CKPT = os.path.join(PROC, "e24_detector.pt")
OUT_PNG = os.path.join(FIGS, "e24_20_hardneg_inspection.png")
OUT_CSV = os.path.join(PROC, "e24_20_hardneg_match.csv")

FS, N = 20.0, 1200
TOPN = 20
R_THR = 0.99
CH = ("U", "V", "W")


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


def bp(x, f1, f2, order=4):
    return sosfiltfilt(butter(order, [f1, f2], btype="bandpass", fs=FS, output="sos"), x)


def cut_raw(st, t0):
    out = []
    for c in CH:
        tr = st.select(component=c)
        if not len(tr):
            return None
        s = tr[0].slice(t0, t0 + N / FS, nearest_sample=True)
        a = np.asarray(s.data, dtype=np.float64)
        if len(a) == 0:
            return None
        if len(a) < N:
            a = np.pad(a, (0, N - len(a)), mode="edge")
        out.append(a[:N])
    return np.stack(out, 0)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    d = np.load(DS, allow_pickle=True)
    Xte, yte = d["Xte"], d["yte"].astype(int)
    hard = np.load(IDX, allow_pickle=True)["hard_test"]

    m = Net(); m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)); m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(torch.from_numpy(Xte[hard]))).numpy()
    order = np.argsort(p)[::-1][:TOPN]
    sel = hard[order]
    p_sel = p[order]
    targets = zs(Xte[sel]).reshape(TOPN, -1)          # (20, 3600)
    print("targets", targets.shape, "p range %.3f-%.3f" % (p_sel.min(), p_sel.max()), flush=True)

    rows = list(csv.DictReader(open(WIN, encoding="utf-8")))
    by_file = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append((UTCDateTime(r["t0_iso"]), r["sample_index"]))

    best_r = np.full(TOPN, -9.0)
    best_hit = [None] * TOPN
    nfile = 0
    for fn, lst in by_file.items():
        nfile += 1
        try:
            st = read(os.path.join(RAW, fn))
            st.merge(method=1, fill_value="interpolate")
        except Exception:
            continue
        cands, meta = [], []
        for t0, si in lst:
            for dk in (-2, -1, 0, 1, 2):      # 允许 ±2 采样点（0.05–0.1 s）对齐误差
                tt0 = t0 + dk / FS
                w = cut_raw(st, tt0)
                if w is None or not np.all(np.isfinite(w)):
                    continue
                cands.append(zs(w).reshape(-1))
                meta.append((fn, tt0, si))
        if not cands:
            continue
        C = np.array(cands)                            # (k,3600)
        Cn = C - C.mean(1, keepdims=True)
        Tn = targets - targets.mean(1, keepdims=True)
        denom = np.linalg.norm(Cn, axis=1, keepdims=True) * np.linalg.norm(Tn, axis=1)[None, :]
        R = (Cn @ Tn.T) / np.maximum(denom, 1e-12)     # (k,20)
        j = np.argmax(R, axis=0)
        for i in range(TOPN):
            if R[j[i], i] > best_r[i]:
                best_r[i] = R[j[i], i]
                best_hit[i] = meta[j[i]]
        if nfile % 50 == 0:
            print("  scanned %d files, r_med=%.3f" % (nfile, float(np.median(best_r))), flush=True)

    np.savez(OUT_CSV.replace(".csv", "_match.npz"), best_r=best_r, sel=sel, p=p_sel,
             hit_file=np.array([h[0] if h else "" for h in best_hit]),
             hit_t0=np.array([str(h[1]) if h else "" for h in best_hit]))
    print("匹配完成：r 范围 %.4f–%.4f；命中(>%.2f) %d/%d"
          % (best_r.min(), best_r.max(), R_THR, int((best_r > R_THR).sum()), TOPN), flush=True)

    # ---------- 重新切片并绘图 ----------
    win = {}
    for i in range(TOPN):
        if best_hit[i] is None or best_r[i] <= R_THR:
            win[i] = None
            continue
        fn, t0, si = best_hit[i]
        st = read(os.path.join(RAW, fn)); st.merge(method=1, fill_value="interpolate")
        x = cut_raw(st, t0)
        if x is None:
            win[i] = None
            continue
        x = x - x.mean(1, keepdims=True)
        t = np.arange(N)
        x = x - np.stack([np.polyval(np.polyfit(t, c, 1), t) for c in x])
        win[i] = (bp(x, 0.02, 9.9), t0, fn)

    with open(OUT_CSV, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["rank", "npz_index", "p_event", "r_match", "file", "t0_iso"])
        for i in range(TOPN):
            hit = best_hit[i]
            w.writerow([i + 1, int(sel[i]), "%.4f" % p_sel[i], "%.4f" % best_r[i],
                        hit[0] if hit else "", str(hit[1]) if hit else ""])

    fig = plt.figure(figsize=(18.5, 15.0))
    gs = gridspec.GridSpec(4, 5, figure=fig, hspace=0.42, wspace=0.16,
                           left=0.05, right=0.93, top=0.92, bottom=0.04)
    tt = np.arange(N) / FS
    mesh = None
    for i in range(TOPN):
        r, c = divmod(i, 5)
        cell = gs[r, c].subgridspec(2, 1, height_ratios=[1.0, 1.2], hspace=0.05)
        ax1 = fig.add_subplot(cell[0]); ax2 = fig.add_subplot(cell[1])
        item = win[i]
        if item is None:
            ax1.text(0.5, 0.5, "未匹配", ha="center", transform=ax1.transAxes)
            ax1.set_xticks([]); ax1.set_yticks([]); ax2.set_xticks([]); ax2.set_yticks([])
            continue
        x, t0, fn = item
        z = x[0]
        zz = z / (np.max(np.abs(z)) + 1e-12)
        b = bp(z, 2.2, 2.6)
        env = np.abs(hilbert(b)); env = env / (env.max() + 1e-12) * 0.55
        ax1.plot(tt, zz, lw=0.55, color="#1a1a1a")
        ax1.plot(tt, env, lw=0.7, color="#d62728", alpha=0.9)
        ax1.fill_between(tt, -env, env, color="#d62728", alpha=0.22, lw=0)
        ax1.set_xlim(0, 60); ax1.set_ylim(-1.05, 1.05)
        ax1.set_xticks([]); ax1.set_yticks([])
        ax1.set_title("#%d  p=%.3f  r=%.3f" % (i + 1, p_sel[i], best_r[i]), fontsize=7.5, pad=1)
        f, tspec, S = spectrogram(z, fs=FS, nperseg=256, noverlap=224,
                                  window="hann", detrend="constant", scaling="density")
        keep = f <= 10.0
        f, S = f[keep], S[keep]
        Sdb = 10 * np.log10(S + 1e-20)
        lo, hi = np.percentile(Sdb, 5), np.percentile(Sdb, 99.5)
        mesh = ax2.pcolormesh(tspec, f, Sdb, shading="gouraud", cmap="magma",
                              vmin=lo, vmax=hi, rasterized=True)
        ax2.axhline(2.4, color="w", ls="--", lw=0.6, alpha=0.9)
        ax2.set_xlim(0, 60); ax2.set_ylim(0, 10)
        ax2.set_yticks([0, 2.4, 5, 10]); ax2.set_yticklabels(["0", "2.4", "5", "10"])
        ax2.tick_params(labelsize=6)
        if c == 0:
            ax2.set_ylabel("Hz", fontsize=6.5)
        if r == 3:
            ax2.set_xlabel("时间 / s", fontsize=6.5)

    cax = fig.add_axes([0.94, 0.10, 0.008, 0.72])
    cb = fig.colorbar(mesh, cax=cax); cb.set_label("PSD / dB", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("E24 Top-20 硬负样本法医比对：从原始 MSEED 重新切窗（0.02–10 Hz），"
                 "标题 r = 与 npz 窗的匹配相关系数（阈值 %.2f）" % R_THR, fontsize=11, y=0.955)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("fig -> " + OUT_PNG)


if __name__ == "__main__":
    main()




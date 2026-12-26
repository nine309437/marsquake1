# -*- coding: utf-8 -*-
"""管线二：主动学习采样（不确定性 + 按 sol 分层）。

流程：
  1) 在 416 天的连续记录上按固定间隔抽 60 s 窗，构成抽样池（每天 36 窗）；
  2) 用 e24_detector.pt 前向推理，取 0.4 < p < 0.8 的"不确定窗"；
  3) 按火星日分层，每 sol 最多 2 窗，按 |p−0.6| 排序取前 50；
  4) 出 5×10 目检图 + 空标注表 human_labels.csv。

说明：图上不含气压通道——管线一已实测该站低频地震与气压几乎不相干，
改用 0.02–0.3 Hz 地震 RMS 作"风况"代理（lf_rms 列）。
"""

import os
import sys
import csv
import glob
import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from scipy import signal
from obspy import read, UTCDateTime

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.facecolor": "white"})

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
RAW = os.path.join(BASE, "data", "raw", "insight")
CKPT = os.path.join(PROC, "e24_detector.pt")
OUT_FIG = os.path.join(BASE, "figs", "uncertain_50_windows.png")
OUT_CSV = os.path.join(PROC, "human_labels.csv")
OUT_POOL = os.path.join(PROC, "al_pool_predictions.csv")

FS, N = 20.0, 1200
PER_DAY = 36
LO, HI = 0.4, 0.8
T235 = UTCDateTime("2019-07-25T16:13:52.687").timestamp
SOL_LEN = 88775.244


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


def sol_of(ts):
    return int(235 + (ts - T235) // SOL_LEN)


def build_pool():
    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    pool = []
    for k, f in enumerate(files):
        try:
            st = read(f); st.merge(method=1, fill_value="interpolate")
        except Exception:
            continue
        day_start = min(t.stats.starttime for t in st)
        day_len = float(max(t.stats.endtime for t in st) - day_start)
        if day_len < 3600:
            continue
        for off in np.linspace(120, day_len - 120, PER_DAY):
            t0 = day_start + float(off)
            seg = st.slice(t0, t0 + 60, nearest_sample=True)
            arr = []
            ok = True
            for c in ("U", "V", "W"):
                tr = seg.select(component=c)
                if not len(tr):
                    ok = False; break
                a = np.asarray(tr[0].data, dtype=np.float32)
                if len(a) < N:
                    a = np.pad(a, (0, N - len(a)), mode="edge")
                arr.append(a[:N])
            if not ok:
                continue
            pool.append((os.path.basename(f), t0.isoformat(), np.stack(arr, 0)))
        if (k + 1) % 60 == 0:
            print("  pooled %d days (%d windows)" % (k + 1, len(pool)), flush=True)
    return pool


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    pool = build_pool()
    print("池子 %d 窗，开始前向推理" % len(pool), flush=True)

    m = Net(); m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)); m.eval()
    X = np.stack([zs(p[2]) for p in pool]).astype(np.float32)
    ps = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            ps.append(torch.sigmoid(m(torch.from_numpy(X[i:i + 256]))).numpy())
    p = np.concatenate(ps)

    with open(OUT_POOL, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["file", "t0_iso", "p_event"])
        for i, (fn, t0, _) in enumerate(pool):
            w.writerow([fn, t0, "%.4f" % p[i]])
    print("池子预测已存 %s；不确定区间内 %d 个"
          % (OUT_POOL, int(((p > LO) & (p < HI)).sum())), flush=True)

    # 按 sol 分层
    cand = []
    for i in np.where((p > LO) & (p < HI))[0]:
        ts = UTCDateTime(pool[i][1]).timestamp
        cand.append((abs(p[i] - 0.6), i, sol_of(ts)))
    cand.sort()
    per_sol, chosen = {}, []
    for d, i, s in cand:
        if per_sol.get(s, 0) >= 2:
            continue
        per_sol[s] = per_sol.get(s, 0) + 1
        chosen.append((i, s))
        if len(chosen) >= 50:
            break
    print("选中 %d 窗，覆盖 %d 个 sol" % (len(chosen), len(per_sol)), flush=True)

    # 低频 RMS（风况代理）
    sos = signal.butter(4, [0.02, 0.3], btype="bandpass", fs=FS, output="sos")
    rows = []
    for i, s in chosen:
        x = zs(pool[i][2])
        rows.append((pool[i][0], pool[i][1], s, float(p[i]),
                     float(np.sqrt(np.mean(signal.sosfiltfilt(sos, x[0]) ** 2)))))
    with open(OUT_CSV, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["id", "file", "t0_iso", "sol", "p_event", "lf_rms",
                    "label", "note"])
        for k, r in enumerate(rows):
            w.writerow([k + 1, r[0], r[1], r[2], "%.4f" % r[3], "%.4f" % r[4], "", ""])
    print("空标注表 ->", OUT_CSV, flush=True)

    # 出图 5×10
    nrow, ncol = 5, 10
    fig = plt.figure(figsize=(30, 14.5))
    gs = gridspec.GridSpec(nrow, ncol, figure=fig, hspace=0.42, wspace=0.12,
                           left=0.025, right=0.985, top=0.93, bottom=0.03)
    t = np.arange(N) / FS
    meshes = []
    for k, (i, s) in enumerate(chosen):
        r, c = divmod(k, ncol)
        cell = gs[r, c].subgridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.06)
        ax1 = fig.add_subplot(cell[0]); ax2 = fig.add_subplot(cell[1])
        x = zs(pool[i][2])[0]
        b = signal.sosfiltfilt(signal.butter(4, [2.2, 2.6], btype="bandpass",
                                             fs=FS, output="sos"), x)
        env = np.abs(signal.hilbert(b)); env = env / (env.max() + 1e-12) * 0.55
        ax1.plot(t, x / (np.max(np.abs(x)) + 1e-12), lw=0.45, color="#1a1a1a")
        ax1.fill_between(t, -env, env, color="#d62728", alpha=0.22, lw=0)
        ax1.plot(t, env, lw=0.5, color="#d62728")
        ax1.set_xlim(0, 60); ax1.set_ylim(-1.05, 1.05)
        ax1.set_xticks([]); ax1.set_yticks([])
        ax1.set_title("#%d sol %d  p=%.2f" % (k + 1, s, p[i]), fontsize=6.5, pad=1)

        f, tt, S = signal.spectrogram(x, fs=FS, nperseg=256, noverlap=224,
                                      window="hann", detrend="constant", scaling="density")
        keep = f <= 10.0
        f, S = f[keep], S[keep]
        Sdb = 10 * np.log10(S + 1e-20)
        lo, hi = np.percentile(Sdb, 5), np.percentile(Sdb, 99.5)
        mesh = ax2.pcolormesh(tt, f, Sdb, shading="gouraud", cmap="magma",
                              vmin=lo, vmax=hi, rasterized=True)
        meshes.append(mesh)
        ax2.axhline(2.4, color="w", ls="--", lw=0.4, alpha=0.9)
        ax2.set_xlim(0, 60); ax2.set_ylim(0, 10)
        ax2.set_yticks([0, 2.4, 5, 10]); ax2.set_yticklabels(["0", "2.4", "5", "10"])
        ax2.tick_params(labelsize=5)
        if c != 0:
            ax2.set_yticks([])
        if r != nrow - 1:
            ax2.set_xticks([])

    fig.suptitle("管线二：50 个不确定窗（0.4 < p < 0.8，按 sol 分层，每 sol ≤2）\n"
                 "黑=波形（逐窗归一化），红=2.2–2.6 Hz 包络；下排 0–10 Hz 时频，白虚线=2.4 Hz",
                 fontsize=13, y=0.975)
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_FIG.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("图 ->", OUT_FIG)


if __name__ == "__main__":
    main()

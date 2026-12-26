# -*- coding: utf-8 -*-
"""E24 硬负样本目检：波形 + 2.2–2.6 Hz 窄带叠加 + 0–5 Hz 时频图（20 个窗，5×4）。

数据来源说明（重要）：
  本流程的窗是 build_dataset.py 从原始连续波形里裁好的数组（3×1200 @20 Hz），
  **没有把 trace id / 起始时间写进 npz**，所以"按时间戳去读原始 MSEED"这一步
  现在无索引可用。脚本因此：
    1) 若存在 data/processed/e24_window_index.csv（列：window_id,file,t0_iso），
       且环境里装了 obspy，则按索引读原始文件；
    2) 否则直接吃 npz 里的窗（当前唯一可用路径）。
  这样既不编造路径，也保留了"以后补上索引就能切到原始数据"的接口。

当前环境实测：obspy 未安装、pip 装包被沙箱拒写（Errno 13），seaborn 同样未安装，
故配色用 matplotlib 内置的 seaborn-v0_8 风格近似，不依赖 seaborn。

输出：
  figs/e24_hardneg_inspection.png / .pdf（300 dpi）
  data/processed/e24_hardneg_inspection.csv（这 20 个窗的选择依据与统计）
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

# ---------- 风格：seaborn 近似（不依赖 seaborn 包）----------
try:
    plt.style.use("seaborn-v0_8-darkgrid")
except Exception:
    plt.style.use("ggplot")
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.titlesize": 8.5,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
FIGS = os.path.join(BASE, "figs")
DS = os.path.join(PROC, "e24_ds.npz")
IDX = os.path.join(PROC, "e24_hn_hardneg_idx.npz")
CKPT = os.path.join(PROC, "e24_detector.pt")          # 基线模型（重训前）
WIN_INDEX = os.path.join(PROC, "e24_window_index.csv")
OUT_PNG = os.path.join(FIGS, "e24_hardneg_inspection.png")
OUT_CSV = os.path.join(PROC, "e24_hardneg_inspection.csv")

FS, N = 20.0, 1200
TOPN = 20
THR = 0.764          # 基线模型在测试集负样本上的 FPR5% 阈值（见 e24_hn_eval.txt）
BP = (2.2, 2.6)      # 窄带
SPEC_FMAX = 5.0
NPERSEG, NOVERLAP = 256, 224     # 12.8 s，Δf ≈ 0.078 Hz，够看清 <0.2 Hz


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


def predict(model, X, bs=128):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def load_raw_if_available(window_ids):
    """有索引表且装了 obspy 时，按索引读原始波形；否则返回 None（回落 npz）。"""
    if not (os.path.exists(WIN_INDEX)):
        return None
    try:
        from obspy import read  # noqa: F401
    except Exception:
        print("[提示] 有索引表但未安装 obspy，回落 npz。", flush=True)
        return None
    from obspy import read, UTCDateTime
    rows = {}
    with open(WIN_INDEX, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows[int(r["window_id"])] = (r["file"], UTCDateTime(r["t0_iso"]))
    out = {}
    for wid in window_ids:
        if wid not in rows:
            continue
        fp, t0 = rows[wid]
        try:
            st = read(fp, starttime=t0, endtime=t0 + 60.0)
            st.detrend("demean")
            tr = st.select(component="Z")[0]
            n = int(round(60.0 * tr.stats.sampling_rate))
            a = tr.data[:n]
            if len(a) < n:
                continue
            out[wid] = a.astype(np.float64)
        except Exception as e:
            print("[提示] 读 %s 失败：%s" % (fp, e), flush=True)
    return out or None


def bandpass(x, f1, f2, fs=FS, order=4):
    sos = butter(order, [f1, f2], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def clean(x):
    """缺测/NaN 处理：线性插值，首尾用最近值。"""
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(len(x))
        x = x.copy()
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def stats_of(x):
    t = np.arange(N) / FS
    bp = bandpass(x, *BP)
    return dict(
        rms=float(np.sqrt(np.mean(x ** 2))),
        bp_rms=float(np.sqrt(np.mean(bp ** 2))),
        gain=float(np.max(np.abs(x)) / (np.max(np.abs(bp)) + 1e-12)),
    )


def draw_cell(fig, cell, x, title, cmap="magma", vlim=None):
    """一个窗：上波形（Z + 2.2–2.6 Hz），下时频（0–5 Hz，对数纵轴）。"""
    gs = cell.subgridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.10)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    t = np.arange(N) / FS
    z = x
    bp = bandpass(z, *BP)
    g = np.max(np.abs(z)) / (np.max(np.abs(bp)) + 1e-12)
    zn = z / (np.max(np.abs(z)) + 1e-12)
    env = np.abs(hilbert(bp))
    env = env / (env.max() + 1e-12) * 0.55      # 包络按 0.55 显示，压在 Z 之下不遮挡

    ax1.plot(t, zn, lw=0.7, color="#2b2b2b", label="Z（归一化）")
    ax1.fill_between(t, -env, env, color="#d62728", alpha=0.30, lw=0)
    ax1.plot(t, env, lw=0.7, color="#d62728", alpha=0.9, label="2.2–2.6 Hz 包络")
    ax1.axhline(0, color="gray", lw=0.4, alpha=0.5)
    ax1.set_xlim(0, 60)
    ax1.set_ylim(-1.08, 1.08)
    ax1.set_yticks([])
    ax1.set_xticks([])
    ax1.set_title(title, fontsize=8, pad=2)
    ax1.legend(fontsize=5.2, loc="upper right", framealpha=0.6, ncol=2,
               handlelength=1.0, borderpad=0.2, columnspacing=0.8, labelspacing=0.2)
    ax1.text(0.01, 0.06, "band×%.0f" % g, transform=ax1.transAxes, fontsize=5.5, color="#d62728")

    f, tt, Sxx = spectrogram(z, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP,
                             window="hann", detrend="constant", scaling="density")
    keep = f <= SPEC_FMAX
    f, Sxx = f[keep], Sxx[keep]
    Sdb = 10 * np.log10(Sxx + 1e-20)
    lo, hi = np.percentile(Sdb, 5), np.percentile(Sdb, 99.5)
    if vlim is not None:
        lo, hi = vlim
    mesh = ax2.pcolormesh(tt, f, Sdb, shading="gouraud", cmap=cmap, vmin=lo, vmax=hi, rasterized=True)
    ax2.axhline(2.4, color="#00d4ff", ls="--", lw=0.8, alpha=0.95)
    ax2.set_yscale("log")
    ax2.set_ylim(max(f[f > 0].min(), 0.05), SPEC_FMAX)
    ax2.set_xlim(0, 60)
    ax2.set_yticks([0.1, 0.2, 0.5, 1, 2.4, 5])
    ax2.set_yticklabels(["0.1", "0.2", "0.5", "1", "2.4", "5"])
    ax2.set_xlabel("时间 / s")
    ax2.set_ylabel("Hz")
    return mesh, (lo, hi)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    d = np.load(DS, allow_pickle=True)
    Xte, yte = d["Xte"], d["yte"].astype(int)
    z = np.load(IDX, allow_pickle=True)
    hard = z["hard_test"]                      # 测试集冻结的 75 个硬负样本

    model = Net()
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False))
    model.eval()

    p_hard = predict(model, Xte[hard])
    order = np.argsort(p_hard)[::-1][:TOPN]
    sel = hard[order]
    p_sel = p_hard[order]

    # 缺失值处理
    Xs = np.array([[clean(Xte[i, c]) for c in range(3)] for i in sel], dtype=np.float64)

    raw = load_raw_if_available([int(i) for i in sel])
    src = "npz 窗（无 trace id，故无时间戳）"
    if raw:
        src = "原始 MSEED（按 e24_window_index.csv 索引）"
        for k, wid in enumerate([int(i) for i in sel]):
            if wid in raw:
                Xs[k, 0] = raw[wid]

    # ---------- 画图 ----------
    nrow, ncol = 5, 4
    fig = plt.figure(figsize=(17.0, 15.2))
    outer = gridspec.GridSpec(nrow, ncol, figure=fig, hspace=0.50, wspace=0.18,
                              left=0.045, right=0.93, top=0.900, bottom=0.040)

    mesh, vlim = None, None
    for k in range(TOPN):
        r, c = divmod(k, ncol)
        x = Xs[k, 0]
        s = stats_of(x)
        flag = "＞阈值" if p_sel[k] > THR else "＜阈值"
        title = "#%d  p=%.3f %s\nbpRMS=%.3g  band×%.0f" % (
            int(sel[k]), p_sel[k], flag, s["bp_rms"], s["gain"])
        m, vl = draw_cell(fig, outer[r, c], x, title)
        mesh, vlim = m, (vlim or vl)

    cax = fig.add_axes([0.945, 0.10, 0.010, 0.78])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("功率谱密度 / dB", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle(
        "E24 硬负样本目检（Top-20 by 基线模型 p）：黑=Z 原始，红=2.2–2.6 Hz 窄带；"
        "下排为 0–5 Hz 时频，青色虚线=2.4 Hz\n"
        "数据源：%s　｜　选择规则：测试集冻结硬负样本中 p 最高 20 个（p 值由基线模型给出，窗本身从未参与训练）"
        % src, fontsize=10.5, y=0.972)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---------- 记录 ----------
    with open(OUT_CSV, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["rank", "test_window_index", "p_event", "over_thr",
                    "z_rms", "bp_rms", "band_gain"])
        for k in range(TOPN):
            s = stats_of(Xs[k, 0])
            w.writerow([k + 1, int(sel[k]), "%.4f" % p_sel[k], int(p_sel[k] > THR),
                        "%.4g" % s["rms"], "%.4g" % s["bp_rms"], "%.1f" % s["gain"]])
    print("选中 %d 个窗；p 范围 %.3f–%.3f；其中 %d 个超过阈值 %.3f"
          % (TOPN, p_sel.min(), p_sel.max(), int((p_sel > THR).sum()), THR))
    print("图 -> " + OUT_PNG)
    print("表 -> " + OUT_CSV)


if __name__ == "__main__":
    main()



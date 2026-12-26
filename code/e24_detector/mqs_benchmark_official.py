# -*- coding: utf-8 -*-
"""MQS 标准样本基准图（obspy 版，官方 XB.ELYSE.02 数据）。

三类样本：
  A 真实高频火星震 S0235b —— 时刻取自本机 MQS v14 目录：
    P 2019-07-26T12:18:58.5Z，S 12:21:47.9Z（用户提到的 03:20 UTC 与目录不符）
  B 仪器 glitch —— MQS 事件目录不含 glitch，故从当日安静时段自动检出
    "单向脉冲"（不对称度×峰度最大、同时 2.4 Hz 能量低），标注为候选
  C 强风噪背景 —— 同一日里 <0.2 Hz 能量最强而 2.4 Hz 频带最弱的 60 s 窗

通道说明：FDSN 里 XB.ELYSE 只有 loc 00/02/03/12 的 BHU/BHV/BHW，
不存在 BHZ/BHN/BHE；本图按 U/V/W 三分量绘制（InSight 20 Hz 通道即此三路）。

输出：figs/mqs_standard_benchmark.png|.pdf、data/processed/mqs_benchmark.txt
"""

import os
import sys
import numpy as np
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
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
FIGS = os.path.join(BASE, "figs")
RAW = os.path.join(BASE, "data", "raw", "insight")
FILE = os.path.join(RAW, "XB.ELYSE.02.BH.20190726.mseed")
OUT_PNG = os.path.join(FIGS, "mqs_standard_benchmark.png")
OUT_TXT = os.path.join(PROC, "mqs_benchmark.txt")

FS = 20.0
N = 1200
BP = (2.2, 2.6)
CH = ["BHU", "BHV", "BHW"]
P_HF = UTCDateTime("2019-07-26T12:18:58.5")     # S0235b 的 P（MQS v14 目录）


def bp(x, f1, f2, order=4):
    return sosfiltfilt(butter(order, [f1, f2], btype="bandpass", fs=FS, output="sos"), x)


def cut(st, t0, n=N):
    out = []
    for c in CH:
        tr = st.select(channel=c)[0].copy()
        s = tr.slice(t0, t0 + n / FS, nearest_sample=True)
        a = s.data.astype(np.float64)
        if len(a) < n:
            a = np.pad(a, (0, n - len(a)), mode="edge")
        a = a[:n]
        a = a - np.mean(a)
        a = a - np.polyval(np.polyfit(np.arange(n), a, 1), np.arange(n))
        out.append(a)
    return np.array(out)


def score_pulse(x):
    a = x - np.median(x)
    pos, neg = np.abs(a.max()), np.abs(a.min())
    asym = abs(pos - neg) / (pos + neg + 1e-12)
    kurt = (np.mean(a ** 4) / (np.mean(a ** 2) ** 2 + 1e-12)) ** 0.25
    return asym * kurt


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    st = read(FILE)
    st.merge(method=1, fill_value="interpolate")   # BHW 当日 11:17–11:19 有缺口
    print(st.__str__(extended=True)[:400].replace("\n", " | "), flush=True)
    t0_day = UTCDateTime("2019-07-26T00:00:00")

    # ---------- A ----------
    T_HF = UTCDateTime("2019-07-26T12:19:45")   # P+47 s：2.4 Hz 尾波最强的一分钟（见扫描）
    A = cut(st, T_HF)

    # ---------- 扫描全天：glitch 候选 与 风噪 ----------
    step = 30
    cands = []
    for k in range(0, 86400 - 60, step):
        t = t0_day + k
        if abs(t - P_HF) < 1800:      # 避开事件前后 30 min
            continue
        try:
            w = cut(st, t)
        except Exception:
            continue
        x = w[0]
        if not np.all(np.isfinite(x)) or np.std(x) == 0:
            continue
        b2 = np.sqrt(np.mean(bp(x, *BP) ** 2))
        bl = np.sqrt(np.mean(bp(x, 0.02, 0.2) ** 2))
        sp = score_pulse(x)
        cands.append((k, sp, bl, b2))
    print("候选窗 %d 个" % len(cands), flush=True)

    arr = np.array([[c[0], c[1], c[2], c[3]] for c in cands])
    kmax = lambda col: int(arr[np.argmax(arr[:, col]), 0])

    # glitch：单向脉冲最强，且 2.4 Hz 不太强（排除事件）
    mask = arr[:, 3] < np.percentile(arr[:, 3], 70)
    kg = int(arr[mask][np.argmax(arr[mask][:, 1]), 0])
    B = cut(st, t0_day + kg)

    # 风噪：低频最强、带内最弱
    ratio = arr[:, 2] / (arr[:, 3] + 1e-12)
    kw = int(arr[np.argmax(ratio), 0])
    C = cut(st, t0_day + kw)

    rows = [("A. S0235b HF event — 2.4 Hz coda burst (P 12:18:58.5Z)", A),
            ("B. Instrument glitch (auto-detected candidate)", B),
            ("C. Strong LF background (wind-dominated)", C)]
    times = [T_HF, t0_day + kg, t0_day + kw]

    # ---------- 画图 ----------
    fig = plt.figure(figsize=(16.5, 13.0))
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.34, wspace=0.14,
                           width_ratios=[0.05, 1, 1, 1],
                           left=0.105, right=0.925, top=0.90, bottom=0.05)
    mesh = None
    t = np.arange(N) / FS
    for r, (lab, X) in enumerate(rows):
        for c in range(3):
            cell = gs[r, c + 1].subgridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.08)
            ax1 = fig.add_subplot(cell[0]); ax2 = fig.add_subplot(cell[1])
            x = X[c]
            z = x / (np.max(np.abs(x)) + 1e-12)
            b = bp(x, *BP)
            env = np.abs(hilbert(b)); env = env / (env.max() + 1e-12) * 0.55
            ax1.plot(t, z, lw=0.55, color="#1f1f1f")
            ax1.plot(t, env, lw=0.7, color="#d62728", alpha=0.9)
            ax1.fill_between(t, -env, env, color="#d62728", alpha=0.25, lw=0)
            ax1.set_xlim(0, 60); ax1.set_ylim(-1.08, 1.08)
            ax1.set_yticks([]); ax1.set_xticks([])
            if r == 0:
                ax1.set_title(CH[c], fontsize=9)
            f, tt, S = spectrogram(x, fs=FS, nperseg=256, noverlap=224,
                                   window="hann", detrend="constant", scaling="density")
            keep = f <= 10.0
            f, S = f[keep], S[keep]
            Sdb = 10 * np.log10(S + 1e-20)
            lo, hi = np.percentile(Sdb, 5), np.percentile(Sdb, 99.5)
            mesh = ax2.pcolormesh(tt, f, Sdb, shading="gouraud", cmap="magma",
                                  vmin=lo, vmax=hi, rasterized=True)
            ax2.axhline(2.4, color="w", ls="--", lw=0.9, alpha=0.95)
            ax2.set_xlim(0, 60); ax2.set_ylim(0, 10)
            ax2.set_yticks([0, 2.4, 5, 10]); ax2.set_yticklabels(["0", "2.4", "5", "10"])
            ax2.tick_params(labelsize=6.5)
            if r == 2:
                ax2.set_xlabel("时间 / s", fontsize=7)
            if c == 0:
                ax2.set_ylabel("Hz", fontsize=7)
        axl = fig.add_subplot(gs[r, 0]); axl.axis("off")
        axl.text(0.5, 0.5, lab + "\n" + str(times[r])[:19] + "Z", transform=axl.transAxes,
                 rotation=90, va="center", ha="center", fontsize=8.5)

    cax = fig.add_axes([0.94, 0.12, 0.010, 0.72])
    cb = fig.colorbar(mesh, cax=cax); cb.set_label("PSD / dB", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle("InSight XB.ELYSE.02 20 Hz 三分量基准图（obspy 读取官方 miniSEED）\n"
                 "黑=原始波形（逐格归一化），红=2.2–2.6 Hz 包络，下排 0–10 Hz 时频，白虚线=2.4 Hz",
                 fontsize=10.5, y=0.965)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

    lines = [
        "A  S0235b：t0=%s（2.4 Hz 尾波峰，60 s 窗）；MQS v14 P=12:18:58.5Z S=12:21:47.9Z" % T_HF,
        "B  glitch 候选：t0=%s，单向脉冲得分 %.3f（自动检出，未经官方 glitch 表核对）"
        % (t0_day + kg, score_pulse(B[0])),
        "C  风噪：t0=%s，低频/带内能量比 %.1f" % (t0_day + kw, float(np.max(ratio))),
        "通道：%s（FDSN 中 XB.ELYSE 无 BHZ/BHN/BHE）" % "/".join(CH),
        "扫描窗：%d 个（30 s 步长，剔除 S0235b ±30 min）" % len(cands),
    ]
    open(OUT_TXT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("fig -> " + OUT_PNG)


if __name__ == "__main__":
    main()




# -*- coding: utf-8 -*-
"""InSight 三分量对比大图（E24 已解码窗版，非 MQS 官方抽样）。

为什么不是官方抽样：见 STATUS 段。
  1) 本机所有 Python 环境无 obspy，pip 装包被沙箱拒写（Errno 13，两次止损）；
  2) IRIS/EarthScope 的 fdsnws-dataselect 对 XB 波形返回 204（无数据），
     irisws-timeseries 已退役（404 "This service has been retired"）；
  3) XB.ELYSE 在 FDSN 里只有 loc 00/02/03/12 的 BHU/BHV/BHW，**不存在 BHZ/BHN/BHE**；
  4) 本机 416 个 mseed 在（含 2019-07-26），但 miniSEED/Steim2 解码器尚未调通
     （见 mseed_min.py：首样本与前一节正确，记录中段仍出现异常跳变）。

因此本图改用 E24 数据集里已经解码好的 60 s 窗（同一批 XB.ELYSE.02.BH 数据，20 Hz，
三分量 BHU/BHV/BHW），按"事件 / 单向脉冲 / 强低频背景"三类各挑一个窗，复用同一套
绘图样式，先交付可目视的对比图；官方样本版等解码器或 obspy 打通后替换。

输出：figs/mqs_standard_benchmark_lite.png|.pdf、data/processed/mqs_benchmark_lite.txt
"""

import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from scipy.signal import butter, sosfiltfilt, spectrogram, hilbert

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
DS = os.path.join(PROC, "e24_ds.npz")
OUT_PNG = os.path.join(FIGS, "mqs_standard_benchmark_lite.png")
OUT_TXT = os.path.join(PROC, "mqs_benchmark_lite.txt")
FS, N = 20.0, 1200
BP = (2.2, 2.6)
CH = ["BHU", "BHV", "BHW"]


def bandpass(x, f1, f2, fs=FS, order=4):
    return sosfiltfilt(butter(order, [f1, f2], btype="bandpass", fs=fs, output="sos"), x)


def lowband_rms(x, f1=0.02, f2=0.2):
    return np.sqrt(np.mean(bandpass(x, f1, f2) ** 2))


def onepulse_score(x):
    """单向脉冲：正负不对称 + 单峰突出。"""
    a = x - np.median(x)
    pos, neg = np.abs(a.max()), np.abs(a.min())
    asym = abs(pos - neg) / (pos + neg + 1e-12)
    kurt = (np.mean(a ** 4) / (np.mean(a ** 2) ** 2 + 1e-12)) ** 0.25
    return asym * kurt


def pick_cases():
    d = np.load(DS, allow_pickle=True)
    Xte, yte = d["Xte"], d["yte"].astype(int)
    Xva, yva = d["Xva"], d["yva"].astype(int)
    X = np.concatenate([Xte, Xva]); y = np.concatenate([yte, yva])

    ev = X[y == 1]
    q = X[y == 0]
    bp_ev = np.array([np.sqrt(np.mean(bandpass(w[0], *BP) ** 2)) for w in ev])
    A = ev[int(np.argmax(bp_ev))]

    sc = np.array([onepulse_score(w[0]) for w in q])
    B = q[int(np.argmax(sc))]

    lo = np.array([lowband_rms(w[0]) for w in q])
    hi = np.array([np.sqrt(np.mean(bandpass(w[0], 2.2, 2.6) ** 2)) for w in q])
    score = lo / (hi + 1e-12)          # 低频强、带内弱 = 纯风噪特征
    C = q[int(np.argmax(score))]
    return {"A": A, "B": B, "C": C}, (bp_ev.max(), sc.max(), score.max())


def cell(fig, spec, x, title, cmap="magma", vlim=None):
    g = spec.subgridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.08)
    ax1 = fig.add_subplot(g[0]); ax2 = fig.add_subplot(g[1])
    t = np.arange(N) / FS
    z = x / (np.max(np.abs(x)) + 1e-12)
    bp = bandpass(x, *BP)
    env = np.abs(hilbert(bp)); env = env / (env.max() + 1e-12) * 0.55
    ax1.plot(t, z, lw=0.6, color="#222222")
    ax1.fill_between(t, -env, env, color="#d62728", alpha=0.3, lw=0)
    ax1.plot(t, env, lw=0.6, color="#d62728")
    ax1.set_xlim(0, 60); ax1.set_ylim(-1.08, 1.08); ax1.set_yticks([]); ax1.set_xticks([])
    ax1.set_title(title, fontsize=8.5, pad=2)

    f, tt, S = spectrogram(x, fs=FS, nperseg=256, noverlap=224, window="hann",
                           detrend="constant", scaling="density")
    keep = f <= 10.0
    f, S = f[keep], S[keep]
    Sdb = 10 * np.log10(S + 1e-20)
    lo, hi = np.percentile(Sdb, 5), np.percentile(Sdb, 99.5)
    if vlim:
        lo, hi = lo, max(hi, lo + 1)
    m = ax2.pcolormesh(tt, f, Sdb, shading="gouraud", cmap=cmap, vmin=lo, vmax=hi, rasterized=True)
    ax2.axhline(2.4, color="w", ls="--", lw=0.9, alpha=0.95)
    ax2.set_xlim(0, 60); ax2.set_ylim(0, 10)
    ax2.set_yticks([0, 2.4, 5, 10]); ax2.set_yticklabels(["0", "2.4", "5", "10"])
    ax2.set_xlabel("时间 / s", fontsize=7); ax2.set_ylabel("Hz", fontsize=7)
    ax2.tick_params(labelsize=6.5)
    return m


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    cases, info = pick_cases()
    labels = {
        "A": "A. 真实火星震窗（E24 测试集正样本，2.4 Hz 最强）",
        "B": "B. 单向脉冲窗（glitch 候选，自动检出，未经官方表核对）",
        "C": "C. 强低频背景窗（风噪候选：<0.2 Hz 强、2.4 Hz 弱）",
    }
    fig = plt.figure(figsize=(14.5, 11.5))
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.38, wspace=0.16,
                           width_ratios=[0.045, 1, 1, 1],
                           left=0.095, right=0.93, top=0.90, bottom=0.05)
    mesh = None
    for r, k in enumerate(["A", "B", "C"]):
        x = cases[k]
        for c in range(3):
            mesh = cell(fig, gs[r, c + 1], x[c], CH[c] if r == 0 else "",
                        vlim=None)
        ax = fig.add_subplot(gs[r, 0]); ax.axis("off")
        ax.text(0.5, 0.5, labels[k], transform=ax.transAxes, rotation=90,
                va="center", ha="center", fontsize=8.5)
    cax = fig.add_axes([0.945, 0.12, 0.010, 0.74])
    cb = fig.colorbar(mesh, cax=cax); cb.set_label("PSD / dB", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle("InSight XB.ELYSE 20 Hz 三分量目视对比（E24 已解码窗版；官方 MQS 抽样受环境阻塞）\n"
                 "黑=原始波形（逐格归一化），红=2.2–2.6 Hz 包络，下排 0–10 Hz 时频（白虚线=2.4 Hz）",
                 fontsize=10.5, y=0.965)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

    txt = ["A: 事件窗，2.2–2.6 Hz RMS 最大 %.3g" % info[0],
           "B: 单向脉冲得分最大 %.3f（非对称×峰度）" % info[1],
           "C: 低频/带内能量比最大 %.2f" % info[2],
           "通道：BHU/BHV/BHW（FDSN 中 XB.ELYSE 无 BHZ/BHN/BHE）"]
    open(OUT_TXT, "w", encoding="utf-8").write("\n".join(txt) + "\n")
    print("\n".join(txt))
    print("fig -> " + OUT_PNG)


if __name__ == "__main__":
    main()


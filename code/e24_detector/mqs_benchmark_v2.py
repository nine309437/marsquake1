# -*- coding: utf-8 -*-
"""MQS 基准图 V2：B 换成 2019-04-07 的阶跃型 glitch，C 换成无长周期扰动的白昼背景窗。

B 的判据（Scholz et al. 2020 的阶跃检测思路，简化版）：
    差分 d=diff(x)，用 MAD 估稳健 σ，|d| > 100σ 判为阶跃，取当日幅度最大的一个，
    60 s 窗以其为中心。
    标注为 "glitch (step-detected, Scholz-2020 criterion)"——不是官方目录条目。

C 的判据（无长周期扰动）：
    白昼 12:00–16:00 UTC（火星当地白天），对所有 60 s 窗计算
        ratio = max|0.02–0.3 Hz| / (1.4826·MAD(0.02–0.3 Hz))
    该比值小 = 无突发长周期扰动；同时要求低频 RMS 高于当日中位数（确实是风主导），
    取满足条件的最小 ratio 窗。

输出：figs/mqs_standard_benchmark_v2.png|.pdf、data/processed/mqs_benchmark_v2.txt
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
    "figure.facecolor": "white", "savefig.facecolor": "white",
})

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
FIGS = os.path.join(BASE, "figs")
RAW = os.path.join(BASE, "data", "raw", "insight")
OUT_PNG = os.path.join(FIGS, "mqs_standard_benchmark_v2.png")
OUT_TXT = os.path.join(PROC, "mqs_benchmark_v2.txt")

FS, N, BP = 20.0, 1200, (2.2, 2.6)
CH = ["BHU", "BHV", "BHW"]
F_HF = "XB.ELYSE.02.BH.20190726.mseed"
F_GL = "XB.ELYSE.02.BH.20190407.mseed"
T_HF = UTCDateTime("2019-07-26T12:19:45")


def bp(x, f1, f2, order=4):
    return sosfiltfilt(butter(order, [f1, f2], btype="bandpass", fs=FS, output="sos"), x)


def load(fn):
    st = read(os.path.join(RAW, fn))
    st.merge(method=1, fill_value="interpolate")
    return st


def cut(st, t0, n=N):
    out = []
    for c in CH:
        tr = st.select(channel=c)[0]
        s = tr.slice(t0, t0 + n / FS, nearest_sample=True)
        a = s.data.astype(np.float64)
        if len(a) == 0:
            raise ValueError("空切片 %s %s" % (c, t0))
        if len(a) < n:
            a = np.pad(a, (0, n - len(a)), mode="edge")
        a = a[:n]
        a -= a.mean()
        a -= np.polyval(np.polyfit(np.arange(n), a, 1), np.arange(n))
        out.append(a)
    return np.array(out)


def find_glitch():
    """2019-04-07 上按 100σ 阶跃判据找最大 glitch。"""
    st = load(F_GL)
    tr = st.select(channel="BHU")[0]
    x = tr.data.astype(np.float64)
    d = np.diff(x)
    sig = 1.4826 * np.median(np.abs(d - np.median(d)))
    hits = np.where(np.abs(d) > 100 * sig)[0]
    if len(hits) == 0:
        raise RuntimeError("未检出阶跃")
    amp = np.abs(d[hits])
    i = int(hits[int(np.argmax(amp))])
    t = tr.stats.starttime + i / FS
    return t, float(np.max(amp) / sig), len(hits)


def pick_quiet(st):
    """白昼 12–16 UTC，找 ratio（长周期突发/稳健 σ）最小的窗。"""
    t0 = UTCDateTime("2019-07-26T12:00:00")
    best = None
    lf_rms_all = []
    cands = []
    for k in range(0, 4 * 3600 - 60, 30):
        t = t0 + k
        try:
            w = cut(st, t)
        except Exception:
            continue
        x = w[0]
        lf = bp(x, 0.02, 0.3)
        mad = 1.4826 * np.median(np.abs(lf - np.median(lf))) + 1e-12
        ratio = np.max(np.abs(lf)) / mad
        cands.append((k, ratio, np.sqrt(np.mean(lf ** 2))))
        lf_rms_all.append(np.sqrt(np.mean(lf ** 2)))
    arr = np.array(cands)
    med = np.median(arr[:, 2])
    ok = arr[arr[:, 2] > med]              # 确实是风主导的低频背景
    k = int(ok[np.argmin(ok[:, 1]), 0])
    return t0 + k, float(np.min(ok[:, 1])), float(med)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    st_hf = load(F_HF)
    A = cut(st_hf, T_HF)

    tg, gamp, ng = find_glitch()
    B = cut(st_hf, tg - 30) if False else cut(load(F_GL), tg - 30)
    print("glitch", tg, "step/σ=%.1f" % gamp, "hits", ng, flush=True)

    tq, qratio, med = pick_quiet(st_hf)
    C = cut(st_hf, tq)
    print("quiet", tq, "ratio=%.2f" % qratio, flush=True)

    rows = [
        ("A. S0235b HF event (P 12:18:58.5Z, 2.4 Hz coda)", A, T_HF),
        ("B. Glitch, 2019-04-07 (step-detected, Scholz-2020 criterion)", B, tg - 30),
        ("C. Daytime background (lowest LF-transient ratio, BHU)", C, tq),
    ]

    fig = plt.figure(figsize=(16.5, 13.0))
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.34, wspace=0.14,
                           width_ratios=[0.05, 1, 1, 1],
                           left=0.105, right=0.925, top=0.90, bottom=0.05)
    mesh = None
    t = np.arange(N) / FS
    for r, (lab, X, tt0) in enumerate(rows):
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
        axl.text(0.5, 0.5, lab + "\n" + str(tt0)[:19] + "Z", transform=axl.transAxes,
                 rotation=90, va="center", ha="center", fontsize=8)

    cax = fig.add_axes([0.94, 0.12, 0.010, 0.72])
    cb = fig.colorbar(mesh, cax=cax); cb.set_label("PSD / dB", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle("InSight XB.ELYSE.02 20 Hz 三分量基准图 V2（obspy 读取官方 miniSEED）\n"
                 "黑=原始波形（逐格归一化），红=2.2–2.6 Hz 包络，下排 0–10 Hz 时频，白虚线=2.4 Hz",
                 fontsize=10.5, y=0.965)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

    lines = [
        "A  S0235b：t0=%s；MQS v14 P=2019-07-26T12:18:58.5Z，S=12:21:47.9Z" % T_HF,
        "B  glitch：t0=%s；2019-04-07 阶跃检测（|d|>100σ），阶跃幅度 %.1fσ，全日命中 %d 处；"
        "非官方目录条目" % (tg - 30, gamp, ng),
        "C  白昼背景：t0=%s；BHU 长周期突发比 %.2f（当日中位低频 RMS %.3g）；W 道仍有阶跃，非纯静风"
        % (tq, qratio, med),
        "通道：BHU/BHV/BHW（FDSN 中 XB.ELYSE 无 BHZ/BHN/BHE）",
    ]
    open(OUT_TXT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("fig -> " + OUT_PNG)


if __name__ == "__main__":
    main()



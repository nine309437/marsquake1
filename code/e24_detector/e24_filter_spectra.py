# -*- coding: utf-8 -*-
"""E24 第一层卷积核频谱分析（回答"神经元是否进化成物理滤波器"）。

输入：data/processed/e24_detector.pt（state_dict）
输出：figs/e24_filter_spectra.png / .pdf，data/processed/e24_filter_spectra.txt

三块内容：
  A. 按题意直接对 fe.0.weight (24,3,9) 做 rfft —— 同时标出它真实的分辨率上限；
  B. 9 抽头 FIR 的解析频率响应 H(f)（可在任意频率求值，不受 FFT 分箱限制），
     看有没有通道真的在 2.4 Hz 或 0.05 Hz 上成峰；
  C. 实测调谐：把纯正弦送进 conv+BN+ReLU，按通道统计响应幅度，
     顺带暴露 stride/pooling 带来的混叠。
"""

import os
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
FIGS = os.path.join(BASE, "figs")
os.makedirs(FIGS, exist_ok=True)

FS = 20.0          # Hz，窗长 1200 点 = 60 s
CKPT = os.path.join(PROC, "e24_detector.pt")
OUT_PNG = os.path.join(FIGS, "e24_filter_spectra.png")
OUT_PDF = os.path.join(FIGS, "e24_filter_spectra.pdf")
OUT_TXT = os.path.join(PROC, "e24_filter_spectra.txt")


def load_w():
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    w = sd["fe.0.weight"].numpy().astype(np.float64)   # (24,3,9)
    b = sd["fe.0.bias"].numpy().astype(np.float64)
    return w, b


def fir_response(w, f):
    """解析频率响应：H_c(f) = sum_k w_c[k] exp(-j2π f k/fs)，k 为抽头序号。"""
    L = w.shape[-1]
    k = np.arange(L)
    ph = np.exp(-2j * np.pi * np.outer(f, k) / FS)      # (nf, L)
    H = np.einsum("clk,fk->cfl", w, ph)                  # (C, nf, 3)
    return np.sqrt((np.abs(H) ** 2).sum(-1))             # 三分量功率合成 -> (C, nf)


def main():
    w, b = load_w()
    C, _, L = w.shape
    lines = []
    lines.append("E24 第一层：Conv1d(3,%d,%d,stride=2,pad=4)  fs=%.1f Hz  抽头 %d 点 = %.3f s" %
                 (C, L, FS, L, L / FS))
    lines.append("DFT 分箱间隔 = fs/L = %.3f Hz；Nyquist = %.1f Hz；可分辨的最低频 ≈ %.2f Hz" %
                 (FS / L, FS / 2, FS / L))

    # ---------- A. 直接 rfft（按题意）----------
    wpad = np.zeros((C, 3, 512))
    wpad[:, :, :L] = w
    A = np.abs(np.fft.rfft(wpad, axis=-1))              # (C,3,257)
    A = np.sqrt((A ** 2).sum(1))                        # 功率合成 (C,257)
    fA = np.fft.rfftfreq(512, d=1 / FS)

    # 真正的信息量只在这 5 个分箱上
    A_raw = np.abs(np.fft.rfft(w, n=L, axis=-1))
    A_raw = np.sqrt((A_raw ** 2).sum(1))                # (C,5)
    f_raw = np.fft.rfftfreq(L, d=1 / FS)

    # ---------- B. 解析响应 ----------
    fB = np.linspace(0.005, FS / 2, 2000)
    HB = fir_response(w, fB)
    HBn = HB / (HB.max(axis=1, keepdims=True) + 1e-12)

    # 每通道峰值频率 + 3 dB 带宽
    pk = fB[np.argmax(HB, axis=1)]
    half = HB >= 0.5 * HB.max(axis=1, keepdims=True)
    bw = np.array([(fB[h].max() - fB[h].min()) if h.any() else np.nan for h in half])
    lines.append("")
    lines.append("每通道 |H(f)| 峰位 / -6dB 带宽（0.005–10 Hz）：")
    for c in range(C):
        lines.append("  ch%02d  峰 %.3f Hz  带宽 %.2f Hz  |H|@2.4Hz=%.4f  |H|@0.05Hz=%.4f  |H|@DC=%.4f" %
                     (c, pk[c], bw[c], HB[c, np.argmin(abs(fB - 2.4))],
                      HB[c, np.argmin(abs(fB - 0.05))], HB[c, 0]))

    # 2.4 Hz 附近是否有"尖峰"：比较局部极大与全带中位数
    near24 = (np.abs(fB - 2.4) < 0.5)
    is_peak_24 = np.array([HB[c, near24].max() > 0.8 * HB[c].max() for c in range(C)])
    lines.append("")
    lines.append("峰值落在 2.4±0.5 Hz 内的通道数：%d / %d" % (int(is_peak_24.sum()), C))
    lines.append("全通道 |H(0.05Hz)| / |H(峰值)| 的中位数 = %.5f（≈1 说明该频点与 DC 无法区分）" %
                 float(np.median(HB[:, np.argmin(abs(fB - 0.05))] / HB.max(axis=1))))

    # ---------- C. 实测调谐（含 BN + ReLU + stride）----------
    conv = torch.nn.Conv1d(3, C, L, stride=2, padding=4)
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(w).float())
        conv.bias.copy_(torch.from_numpy(b).float())
    bn = torch.nn.BatchNorm1d(C)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    with torch.no_grad():
        bn.weight.copy_(sd["fe.1.weight"])
        bn.bias.copy_(sd["fe.1.bias"])
        bn.running_mean.copy_(sd["fe.1.running_mean"])
        bn.running_var.copy_(sd["fe.1.running_var"])
    bn.eval()
    fe1 = torch.nn.Sequential(conv, bn, torch.nn.ReLU()).eval()

    N = 1200
    t = np.arange(N) / FS
    fC = np.concatenate([np.linspace(0.02, 1.0, 25), np.linspace(1.1, 10.0, 45)])
    resp = np.zeros((C, len(fC)))
    for i, f in enumerate(fC):
        x = np.sin(2 * np.pi * f * t)
        xt = torch.from_numpy(np.tile(x, (3, 1))[None]).float()   # 三分量同相
        with torch.no_grad():
            y = fe1(xt)[0].numpy()
        resp[:, i] = np.abs(y).mean(axis=1)
    respn = resp / (resp.max(axis=1, keepdims=True) + 1e-12)
    pkC = fC[np.argmax(resp, axis=1)]
    lines.append("")
    lines.append("实测(正弦扫频) 每通道最敏感频率：")
    for c in range(C):
        lines.append("  ch%02d  %.3f Hz  (归一化响应@2.4Hz=%.3f)" %
                     (c, pkC[c], respn[c, np.argmin(abs(fC - 2.4))]))
    in24 = np.abs(pkC - 2.4) <= 0.5
    lines.append("实测峰位落在 2.4±0.5 Hz 的通道数：%d / %d" % (int(in24.sum()), C))

    # ---------- 画图 ----------
    fig = plt.figure(figsize=(14, 9.2), dpi=200)
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.28,
                          width_ratios=[1.25, 1.0, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    for c in range(C):
        ax.plot(fA, A[c] / (A[c].max() + 1e-12), lw=0.9, alpha=0.75)
    ax.axvline(2.4, color="crimson", ls="--", lw=1.2)
    ax.axvline(FS / L, color="gray", ls=":", lw=1.0)
    ax.set_xlim(0, 10.5)
    ax.set_title("A. 按题意对 9 抽头核做 rfft（512 点零填充）\n真实分箱间隔 Δf = %.2f Hz" % (FS / L), fontsize=10)
    ax.set_xlabel("频率 / Hz")
    ax.set_ylabel("归一化幅度")
    ax.text(2.45, 0.92, "2.4 Hz", color="crimson", fontsize=8)

    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(A_raw / (A_raw.max(axis=1, keepdims=True) + 1e-12),
                   aspect="auto", cmap="magma", origin="lower",
                   extent=[0, len(f_raw) - 1, -0.5, C - 0.5])
    ax.set_xticks(range(len(f_raw)))
    ax.set_xticklabels(["%.2f" % v for v in f_raw], fontsize=7)
    ax.set_title("B. 只用 9 点 DFT 的全部信息量（5 个分箱）", fontsize=10)
    ax.set_xlabel("频率 / Hz")
    ax.set_ylabel("通道")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    ax = fig.add_subplot(gs[0, 1:])
    for c in range(C):
        ax.plot(fB, HBn[c], lw=0.9, alpha=0.75)
    ax.axvline(2.4, color="crimson", ls="--", lw=1.2, label="2.4 Hz")
    ax.axvline(0.05, color="royalblue", ls="--", lw=1.2, label="0.05 Hz")
    ax.set_xlim(0, 10.2)
    ax.set_title("C. 24 个卷积核的解析频率响应 |H(f)|（不受分箱限制，归一化）\n"
                 "9 抽头 / 0.45 s 的物理上限：主瓣宽约 %.1f Hz，无法分辨 2.4 与 0.05 Hz" % (2 * FS / L), fontsize=10)
    ax.set_xlabel("频率 / Hz")
    ax.set_ylabel("归一化 |H(f)|")
    ax.legend(fontsize=8, loc="upper right")

    ax = fig.add_subplot(gs[1, 1])
    im = ax.imshow(respn, aspect="auto", cmap="viridis", origin="lower",
                   extent=[fC[0], fC[-1], -0.5, C - 0.5])
    ax.axvline(2.4, color="crimson", ls="--", lw=1.0)
    ax.set_title("D. 实测调谐（正弦扫入 conv+BN+ReLU）", fontsize=10)
    ax.set_xlabel("频率 / Hz")
    ax.set_ylabel("通道")

    ax = fig.add_subplot(gs[1, 2])
    ax.hist(pkC, bins=np.linspace(0, 10, 21), color="#4C72B0", edgecolor="k", lw=0.5)
    ax.axvline(2.4, color="crimson", ls="--", lw=1.2)
    ax.set_title("E. 实测最敏感频率的分布\n%d/%d 通道落在 2.4±0.5 Hz" % (int(in24.sum()), C), fontsize=10)
    ax.set_xlabel("峰位频率 / Hz")
    ax.set_ylabel("通道数")

    fig.suptitle("E24 检测器第一层：权重频谱能否证明“一个萝卜一个坑”", fontsize=13)
    fig.savefig(OUT_PNG, dpi=400, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("\nfig ->", OUT_PNG)


if __name__ == "__main__":
    main()

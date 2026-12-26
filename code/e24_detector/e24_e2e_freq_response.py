# -*- coding: utf-8 -*-
"""E24 端到端频率响应：整网对纯正弦的响应，与随机初始化同结构网络作正对照。

为什么需要它：第一层核只有 9 抽头（0.45 s），DFT 分箱 2.22 Hz，物理上无法分辨
0.05 Hz，也无法在 2.4 Hz 上形成窄带。要证明"网络进化出物理滤波器"，只能在整网
层面测：扫频 → 看 p(event|sin f) 曲线是否有 2.4 Hz 钟形响应，并用未训练网络作对照。
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
FIGS = os.path.join(BASE, "figs")
CKPT = os.path.join(PROC, "e24_detector.pt")
OUT_PNG = os.path.join(FIGS, "e24_e2e_freq_response.png")
OUT_TXT = os.path.join(PROC, "e24_e2e_freq_response.txt")
FS, N = 20.0, 1200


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


def prob_of(model, f, amp=1.0, phases=(0.0, np.pi / 2, np.pi, 3 * np.pi / 2)):
    t = np.arange(N) / FS
    out = []
    model.eval()
    with torch.no_grad():
        for p in phases:
            x = amp * np.sin(2 * np.pi * f * t + p)
            xt = torch.from_numpy(np.tile(x, (3, 1))[None]).float()
            out.append(torch.sigmoid(model(xt))[0].item())
    return float(np.mean(out))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = Net()
    m.load_state_dict(sd)
    m.eval()

    torch.manual_seed(1234)
    rnd = Net()
    rnd.eval()

    f = np.concatenate([np.linspace(0.02, 1.0, 26), np.linspace(1.1, 10.0, 46)])
    p_tr = np.array([prob_of(m, x) for x in f])
    p_rd = np.array([prob_of(rnd, x) for x in f])

    f24 = f[np.argmin(abs(f - 2.4))]
    lines = []
    lines.append("端到端扫频：sin(2πft) 三分量同相、幅值 1.0、60 s 窗、4 个相位取平均")
    lines.append("训练模型 p(f)：min=%.4f @ %.3f Hz | max=%.4f @ %.3f Hz | 中位=%.4f"
                 % (p_tr.min(), f[np.argmin(p_tr)], p_tr.max(), f[np.argmax(p_tr)], np.median(p_tr)))
    lines.append("随机初始化 p(f)：min=%.4f @ %.3f Hz | max=%.4f @ %.3f Hz"
                 % (p_rd.min(), f[np.argmin(p_rd)], p_rd.max(), f[np.argmax(p_rd)]))
    lines.append("2.4 Hz 处：训练=%.4f 随机=%.4f" % (p_tr[np.argmin(abs(f - 2.4))],
                                                p_rd[np.argmin(abs(f - 2.4))]))
    lo = f < 0.5
    lines.append("0.02–0.5 Hz 平均：训练=%.4f 随机=%.4f" % (p_tr[lo].mean(), p_rd[lo].mean()))
    hi = f > 5
    lines.append("5–10 Hz 平均：训练=%.4f 随机=%.4f" % (p_tr[hi].mean(), p_rd[hi].mean()))
    # 2.4 Hz 附近是否有相对峰：对比邻域
    near = np.abs(f - 2.4) < 0.4
    nb = (np.abs(f - 2.4) > 0.8) & (np.abs(f - 2.4) < 2.0)
    lines.append("2.4±0.4 Hz 均值 %.4f vs 邻域(±0.8–2.0Hz) 均值 %.4f，比值 %.2f"
                 % (p_tr[near].mean(), p_tr[nb].mean(), p_tr[near].mean() / (p_tr[nb].mean() + 1e-9)))

    # 通带边沿 + 混叠自检
    ff = np.arange(1.30, 4.35, 0.10)
    p_ff = np.array([prob_of(m, x) for x in ff])
    edges = ff[p_ff >= 0.95]
    lines.append("")
    lines.append("p≥0.95 的通带：%.2f–%.2f Hz（宽 %.2f Hz）" %
                 (edges.min(), edges.max(), edges.max() - edges.min()))
    fh = np.arange(5.2, 9.85, 0.2)
    p_hi = np.array([prob_of(m, x) for x in fh])
    p_al = np.array([prob_of(m, 10.0 - x) for x in fh])
    lines.append("混叠自检：f(5.2–9.8 Hz) 的响应 vs 其镜像 10−f 的响应，相关系数 r=%.3f" %
                 float(np.corrcoef(p_hi, p_al)[0, 1]))
    lines.append("  例：7.3 Hz→%.3f，其镜像 2.7 Hz→%.3f（不等说明首层卷积在抽取前已衰减高频，仅部分混叠）" %
                 (prob_of(m, 7.3), prob_of(m, 2.7)))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=200)
    ax = axes[0]
    ax.plot(f, p_tr, "o-", ms=3, lw=1.4, label="E24 (trained)")
    ax.plot(f, p_rd, "s--", ms=2.5, lw=1.1, alpha=0.8, label="Random init. (control)")
    ax.axvline(2.4, color="crimson", ls=":", lw=1.2, label="2.4 Hz")
    ax.set_xlabel("f / Hz")
    ax.set_ylabel("p")
    ax.set_title("Frequency response (linear)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.semilogx(f, p_tr, "o-", ms=3, lw=1.4, label="E24 (trained)")
    ax.semilogx(f, p_rd, "s--", ms=2.5, lw=1.1, alpha=0.8, label="Random init. (control)")
    ax.axvline(2.4, color="crimson", ls=":", lw=1.2, label="2.4 Hz")
    ax.axvline(0.05, color="royalblue", ls=":", lw=1.2, label="0.05 Hz")
    ax.set_xlabel("f / Hz")
    ax.set_ylabel("p")
    ax.set_title("Same curve, log frequency")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    ax = axes[2]
    ax.plot(ff, p_ff, "o-", ms=3, lw=1.4, label="E24 (trained)")
    ax.axhline(0.95, color="gray", ls=":", lw=1.0)
    ax.axvline(2.4, color="crimson", ls=":", lw=1.2, label="2.4 Hz")
    ax.set_xlabel("f / Hz")
    ax.set_ylabel("p")
    ax.set_title("Pass-band edge (0.1 Hz sweep): %.2f–%.2f Hz" % (edges.min(), edges.max()))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.text(0.03, 0.06, "Aliasing check r=%.2f: part of 5–10 Hz folds back\ninto the band via stride-2" % float(np.corrcoef(p_hi, p_al)[0, 1]),
            transform=ax.transAxes, fontsize=8, color="#555")

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=400, bbox_inches="tight")
    fig.savefig(OUT_PNG.replace('.png', '.pdf'), bbox_inches="tight")
    plt.close(fig)

    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("fig -> " + OUT_PNG)


if __name__ == "__main__":
    main()



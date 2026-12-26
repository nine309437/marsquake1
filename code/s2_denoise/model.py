# -*- coding: utf-8 -*-
"""MultiModalDenoiseNet：双流跨频带指导 + 气压非线性映射 + 自适应相减。

架构总览（恒定通道宽度的 U-Net，深度可配）
------------------------------------------------------------
   x_high (3,T)                     x_low (3,T) + p (2,T)
        |                                   |
   [hi_proj 1x1]                    [lo_proj 1x1] <-- [PressureBranch]
        |                                   |
   [down x3] --FiLM(逐层)-->          [down x3]
        |                                   |
        +-----------[bottleneck]------------+
                          |
                     [up x3 + skip]
                          |
              +-----------+-----------+
              |                       |
        noise_head (3,T)        gate_head (1,T)

设计理由（逐条对应物理事实）
--------------------------
1. 双流而非单流：>1 Hz 极化差异明显、事件更易识别；<0.3 Hz 被大气耦合主导。
   用高频特征经 FiLM 调制低频支路，相当于给低频支路一个"现在是否有事件"的提示。
   **适用域限制**：LF 事件 >1 Hz 能量很少，此时高频支路无信息可传（见 README）。
2. FiLM 而非 concat：逐参数少、对单台小样本更稳。
3. 门控而非直接相减：gate 有界 [0,1]，天然抑制过度相减。
4. adm_gain 单独输出：仅为监控气压支路是否学到东西，不进主损失。
5. 气压支路刻意做小：物理上是准静态线性映射，高容量只会拟合伪相关。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c):
    return nn.GroupNorm(num_groups=min(8, c), num_channels=c)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=9, stride=1, drop=0.0):
        super().__init__()
        p = k // 2
        self.c1 = nn.Conv1d(cin, cout, k, stride=stride, padding=p)
        self.n1 = _gn(cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=p)
        self.n2 = _gn(cout)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        x = F.gelu(self.n1(self.c1(x)))
        x = self.drop(x)
        x = F.gelu(self.n2(self.c2(x)))
        return x


class FiLM(nn.Module):
    """高频特征 -> 低频特征的逐通道仿射调制。零初始化，训练初期不干扰低频支路。"""

    def __init__(self, c_hi, c_lo):
        super().__init__()
        self.proj = nn.Conv1d(c_hi, 2 * c_lo, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, lo, hi):
        if hi.shape[-1] != lo.shape[-1]:
            hi = F.interpolate(hi, size=lo.shape[-1], mode="linear",
                               align_corners=False)
        gb = self.proj(hi)
        g, b = gb.chunk(2, dim=1)
        return lo * (1.0 + torch.tanh(g)) + b


class PressureBranch(nn.Module):
    """[气压, dp/dt] -> 低频特征，并给出等效增益。低容量，对应准静态线性映射。"""

    def __init__(self, cin=2, c=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cin, c, 15, padding=7), nn.GELU(),
            nn.Conv1d(c, c, 15, padding=7), nn.GELU(),
            nn.Conv1d(c, c, 1),
        )
        self.gain = nn.Linear(c, 1)

    def forward(self, p):
        f = self.net(p)
        return f, self.gain(f.mean(-1))


class MultiModalDenoiseNet(nn.Module):
    def __init__(self, c_hi=3, c_low=3, c_pres=2, width=32, depth=3,
                 dropout=0.1):
        """
        Args:
            c_hi   : 高频输入通道（三分量 -> 3）
            c_low  : 低频输入通道（三分量 -> 3）
            c_pres : 气压输入通道（气压 + 导数 -> 2）
            width  : 通道宽度（恒定，不下采样时加宽，便于小样本训练）
            depth  : 下采样层数，需 >= 2
        """
        super().__init__()
        assert depth >= 2, "depth must be >= 2"
        self.depth = depth
        w = width

        self.pres = PressureBranch(c_pres, 16)
        self.lo_proj = nn.Conv1d(c_low + 16, w, 1)
        self.hi_proj = nn.Conv1d(c_hi, w, 1)

        self.enc_lo = nn.ModuleList(
            [ConvBlock(w, w, stride=2, drop=dropout) for _ in range(depth)])
        self.enc_hi = nn.ModuleList(
            [ConvBlock(w, w, stride=2, drop=dropout) for _ in range(depth)])
        self.films = nn.ModuleList([FiLM(w, w) for _ in range(depth)])

        self.bottleneck = ConvBlock(w, w, drop=dropout)

        self.ups = nn.ModuleList(
            [nn.ConvTranspose1d(w, w, 2, stride=2) for _ in range(depth)])
        # 前 depth-1 次上采样后与 skip 拼接
        self.decs = nn.ModuleList(
            [ConvBlock(2 * w, w, drop=dropout) for _ in range(depth - 1)])
        self.dec_final = ConvBlock(w, w, drop=dropout)

        self.noise_head = nn.Conv1d(w, 3, 1)
        self.gate_head = nn.Conv1d(w, 1, 1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, 2.0)   # 初始 gate ~ 0.88

    def forward(self, x_low, x_high, p):
        """
        Args:
            x_low : (B, 3, T)   低频三分量（已归一化）
            x_high: (B, 3, T)   高频三分量（已归一化）
            p     : (B, 2, T)   气压与其导数
        Returns:
            dict(noise=(B,3,T), gate=(B,1,T), adm_gain=(B,1))
        """
        T = x_low.shape[-1]
        pf, pg = self.pres(p)

        lo = self.lo_proj(torch.cat([x_low, pf], dim=1))   # (B,w,T)
        hi = self.hi_proj(x_high)                          # (B,w,T)

        skips = []
        for i in range(self.depth):
            lo = self.enc_lo[i](lo)                        # 时间减半
            hi = self.enc_hi[i](hi)
            lo = self.films[i](lo, hi)                     # 高频调制低频
            skips.append(lo)

        x = self.bottleneck(skips[-1])
        for j in range(self.depth):
            x = self.ups[j](x)
            if j < self.depth - 1:
                s = skips[self.depth - 2 - j]
                if x.shape[-1] != s.shape[-1]:
                    x = F.interpolate(x, size=s.shape[-1], mode="linear",
                                      align_corners=False)
                x = self.decs[j](torch.cat([x, s], dim=1))
            else:
                x = self.dec_final(x)

        if x.shape[-1] != T:
            x = F.interpolate(x, size=T, mode="linear", align_corners=False)

        noise = self.noise_head(x)
        gate = torch.sigmoid(self.gate_head(x))
        return dict(noise=noise, gate=gate, adm_gain=pg)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, T = 2, 1200
    m = MultiModalDenoiseNet()
    print("params: %.2f M" % (sum(p.numel() for p in m.parameters()) / 1e6))
    out = m(torch.randn(B, 3, T), torch.randn(B, 3, T), torch.randn(B, 2, T))
    for k, v in out.items():
        print("  %-9s %s" % (k, tuple(v.shape)))
    print("gate range: %.3f .. %.3f"
          % (float(out["gate"].min()), float(out["gate"].max())))
    # 非 2 的整数次幂长度也要能跑通（真实窗口可能被裁）
    out2 = m(torch.randn(1, 3, 1000), torch.randn(1, 3, 1000),
             torch.randn(1, 2, 1000))
    print("odd length 1000 ok:", tuple(out2["noise"].shape))

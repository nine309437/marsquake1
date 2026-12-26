# -*- coding: utf-8 -*-
"""物理约束损失与自适应相减。

四项物理约束，每一项都对应一条实测事实，不是凭空加的：

L_lin   直线度约束：预测噪声在滑动窗内应高度线性极化。
        依据：火星低频噪声主要来自准静态载荷与地面倾斜，三分量高度共线。
        注意：这条是**软先验**，前提需在自己的数据上先验证（见 README）。

L_phase 零相位约束：预测的低频 Z 噪声与气压的互谱应近似实数。
        依据：E20b 实测——气压与地震在 0.01-0.2 Hz 内同延迟（滞后 0），
        即准静态加载，导纳是实数量；虚部对应"传播时延"，物理上应接近 0。

L_kurt  低峭度约束：预测噪声不应含瞬变（事件才高峭度）。
        这是**防幻觉的核心**：网络若把事件当成噪声减掉，预测噪声的峭度会升高。

L_keep  保幅约束：事件窗内残差能量不得被削减到阈值以下。
        防止"过度相减"把事件一起抹掉。

自适应相减（adaptive subtraction）
----------------------------------
不用 x - n_hat 直接相减，而用逐窗最优标定：
    a* = <x, n_hat> / <n_hat, n_hat>            （最小二乘最优）
    residual = x - a* * n_hat,   a* 截断到 [0, 1.2]
这是多次波压制里的标准做法，作用是吸收 n_hat 的幅度偏差，
避免固定系数导致的系统性过多或过少相减。
网络输出的 gate 与 a* 相乘，形成双重保险。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


def rectilinearity(x, win=64, hop=16):
    """滑动窗直线度。x:(B,3,T) -> (B,nf)，取值约 [0,1]，越接近 1 越线性。"""
    B, C, T = x.shape
    if T < win:
        return torch.zeros(B, 0, device=x.device)
    frames = x.unfold(2, win, hop)                     # (B,3,nf,win)
    frames = frames - frames.mean(-1, keepdim=True)
    cov = torch.einsum("bcfw,bdfw->bcdf", frames, frames) / win
    cov = cov.permute(0, 3, 1, 2)                      # (B,nf,3,3)
    ev = torch.linalg.eigvalsh(cov)                    # (B,nf,3) 升序
    l3 = ev[..., 0]
    l2 = ev[..., 1]
    l1 = ev[..., 2]
    return 1.0 - (l2 + l3) / (2.0 * l1 + EPS)


def kurtosis(x, dim=-1):
    m = x.mean(dim, keepdim=True)
    s = x.std(dim, keepdim=True) + EPS
    return ((x - m) / s).pow(4).mean(dim)


def zero_phase_penalty(noise_z, pres, nfft=512):
    """互谱虚部 / 模，越接近 0 表示越"零延迟"。"""
    T = noise_z.shape[-1]
    n = min(nfft, T)
    w = torch.hann_window(n, device=noise_z.device)
    X = torch.fft.rfft(noise_z[..., :n] * w, dim=-1)
    P = torch.fft.rfft(pres[..., :n] * w, dim=-1)
    C = X * torch.conj(P)
    return (C.imag.abs().sum(-1)) / (C.abs().sum(-1) + EPS)


def adaptive_scale(x, n, win=256, hop=128):
    """逐窗最小二乘标定系数 a*，截断到 [0, 1.2]。x,n:(B,3,T) -> (B,1,T)"""
    if x.shape[-1] < win:
        num = (x * n).sum((-1, -2), keepdim=True)
        den = n.pow(2).sum((-1, -2), keepdim=True) + EPS
        a = (num / den).clamp(0.0, 1.2)
        return a.expand_as(x[:, :1])
    xs = x.unfold(-1, win, hop)                        # (B,3,nf,win)
    ns = n.unfold(-1, win, hop)
    num = (xs * ns).sum((-1, -2))                      # (B,nf)
    den = ns.pow(2).sum((-1, -2)) + EPS
    a = (num / den).clamp(0.0, 1.2)                    # (B,nf)
    a = a.repeat_interleave(hop, dim=-1)[..., :x.shape[-1]]
    if a.shape[-1] < x.shape[-1]:
        a = F.pad(a, (0, x.shape[-1] - a.shape[-1]), mode="replicate")
    return a.unsqueeze(1)


class DenoiseLoss(nn.Module):
    """总损失 = 重建 + λ1*直线度 + λ2*零相位 + λ3*低峭度 + λ4*保幅。

    λ 的调法见 README：先全部置 0 训到重建收敛，再逐个加、每次乘 3 试，
    直到验证集上残差的"事件保留率"开始下降就退回上一档。
    """

    def __init__(self, lam_lin=0.05, lam_phase=0.10, lam_kurt=0.05,
                 lam_keep=0.15, k_noise=4.0, tau_keep=0.30,
                 rect_lo=0.943, rect_hi=0.967, w_pull=0.1):
        super().__init__()
        self.lam_lin = lam_lin
        self.lam_phase = lam_phase
        self.lam_kurt = lam_kurt
        self.lam_keep = lam_keep
        self.k_noise = k_noise
        self.tau_keep = tau_keep
        self.rect_lo = rect_lo
        self.rect_hi = rect_hi
        self.w_pull = w_pull

    def forward(self, out, x_low, pres, is_event, noise_target=None):
        """
        Args:
            out         : 模型输出 dict(noise, gate, adm_gain)
            x_low       : (B,3,T) 观测低频
            pres        : (B,1,T) 气压（低通）
            is_event    : (B,) 1=事件窗, 0=静窗
            noise_target: (B,3,T) 可选；若提供则加监督项
        """
        noise = out["noise"]
        gate = out["gate"]

        # 自适应相减
        a = adaptive_scale(x_low, noise)
        eff = gate * a
        resid = x_low - eff * noise

        # ---- 重建项：静窗应被减干净；事件窗不应被要求减干净
        is_q = (1.0 - is_event).view(-1, 1, 1)
        e_in = x_low.pow(2).mean((-1, -2))
        e_out = resid.pow(2).mean((-1, -2))
        l_recon_q = (is_q.squeeze(-1) * (e_out / (e_in + EPS))).sum() \
            / (is_q.sum() + EPS)

        l_sup = torch.zeros((), device=x_low.device)
        if noise_target is not None:
            l_sup = F.mse_loss(noise, noise_target)

        # ---- 直线度：双边带状约束，贴住真实静窗分布 [p10, p90]
        # 单边 relu(target - r) 会奖励"比真实噪声还线性"，实测把 rect 推到 0.999
        # （真实噪声仅 0.956），产出平滑假波形。故改成带宽约束。
        r = rectilinearity(noise)
        if r.numel():
            l_lin = (F.relu(self.rect_lo - r)
                     + F.relu(r - self.rect_hi)).mean()
        else:
            l_lin = torch.zeros((), device=x_low.device)

        # ---- 零相位：预测 Z 噪声与气压同延迟
        l_phase = zero_phase_penalty(noise[:, :1], pres[:, :1]).mean()

        # ---- 低峭度：预测噪声不应含瞬变
        k = kurtosis(noise, dim=-1)
        l_kurt = F.relu(k - self.k_noise).mean()

        # ---- 保幅：软铰链在 tau 处形成平衡
        # 低于 tau 重罚（1.0），高于 tau 轻拉（w_pull）：模型会被平缓地拉向 tau 并稳住，
        # 而不是"什么都不减"（keep=1 也得 0 损失）或"一路减到底"。
        keep = e_out / (e_in + EPS)
        is_e = is_event.view(-1)
        below = F.relu(self.tau_keep - keep)
        above = F.relu(keep - self.tau_keep)
        l_keep = (below + self.w_pull * above)[is_e > 0.5]
        l_keep = l_keep.mean() if l_keep.numel() else \
            torch.zeros((), device=x_low.device)

        total = (l_recon_q + 0.5 * l_sup
                 + self.lam_lin * l_lin
                 + self.lam_phase * l_phase
                 + self.lam_kurt * l_kurt
                 + self.lam_keep * l_keep)

        return dict(total=total, recon=l_recon_q.detach(),
                    sup=l_sup.detach(), lin=l_lin.detach(),
                    phase=l_phase.detach(), kurt=l_kurt.detach(),
                    keep=l_keep.detach(), keep_ratio=keep.detach().mean(),
                    gate=eff.detach().mean(), rect=r.mean().detach()
                    if r.numel() else torch.tensor(0.0))


if __name__ == "__main__":
    torch.manual_seed(0)
    B, T = 4, 1200
    x = torch.randn(B, 3, T) * 0.5
    # 注入一个"事件"到前两个样本
    x[:2, :, 500:540] += 3.0 * torch.randn(2, 3, 40)
    pres = torch.randn(B, 1, T)
    is_event = torch.tensor([1.0, 1.0, 0.0, 0.0])

    # 让噪声带一点线性极化，测试直线度项是否响应
    d = torch.randn(B, 1, T)
    noise_like = d * torch.tensor([1.0, 0.7, 0.3]).view(1, 3, 1)
    noise_like.requires_grad_(True)
    out = dict(noise=noise_like,
               gate=torch.full((B, 1, T), 0.9, requires_grad=True),
               adm_gain=torch.zeros(B, 1))

    r = rectilinearity(noise_like)
    print("rect of synthetic linear noise: mean %.3f" % float(r.mean()))
    r2 = rectilinearity(torch.randn(B, 3, T))
    print("rect of white noise:            mean %.3f" % float(r2.mean()))

    L = DenoiseLoss()
    d1 = L(out, x, pres, is_event, noise_target=noise_like)
    for k, v in d1.items():
        print("  %-11s %.4f" % (k, float(v)))
    d1["total"].backward()
    print("backward ok")

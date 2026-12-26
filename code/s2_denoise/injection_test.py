# -*- coding: utf-8 -*-
"""注入正对照：网络是在去噪，还是在把事件一起吃掉？

这是判定"编造/过度相减"的核心检验，**不依赖任何自证型指标**（rect、recon 都不算）。

做法：
  1. 取验证集静窗（真实、无事件）
  2. 注入已知合成事件（Ricker 子波，三分量按 P 波极化方向）
  3. 注入强度按 K = 事件峰值 / 静窗 std 扫描（K = 0.3, 0.6, 1.0, 2.0）
  4. 过模型，算残余 = x - gate * a* * noise_hat
  5. 统计三个量：
        corr(noise_hat, event)   应 LOW  (< 0.3)  —— 高说明把事件当噪声吃了
        corr(residual, event)    应 HIGH (> 0.7)  —— 低说明事件被抹掉
        （keep_E 已删除：用能量差减本底定义不稳，实测出现 >1。事件保留只看 corr(res,ev)。）

判读：
  - corr(noise_hat, event) 高 且 corr(residual, event) 低 -> 严重过度相减，模型在吃事件
  - 两者都好但噪声减得少 -> 欠相减，另说
  - 随 K 增大 corr(residual,event) 应上升（事件越强越保得住）

用法：
    python injection_test.py --ckpt ckpt.pt
    python injection_test.py --ckpt ckpt_l4_03.pt --n 48
"""

import os
import argparse
import numpy as np
import torch

from model import MultiModalDenoiseNet
from losses import adaptive_scale, rectilinearity
from dataset import InSightMultiModal, collate, _day_index
from preprocess import load_arrivals, load_event_types, FS, WIN

KS = [0.3, 0.6, 1.0, 2.0]
EV_LEN = int(3.0 * FS)      # 事件持续 3 s


def ricker(f0, n, fs=FS):
    t = np.arange(n) / fs - (n / 2) / fs
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def make_event(comp, f0=1.5):
    """三分量合成事件：Z 为主，水平分量按 P 波入射角分配。"""
    w = ricker(f0, EV_LEN)
    w = w / (np.abs(w).max() + 1e-12)
    inc = np.deg2rad(45.0)           # 入射角
    azi = np.deg2rad(30.0)
    amp = np.array([np.cos(inc),
                    np.sin(inc) * np.cos(azi),
                    np.sin(inc) * np.sin(azi)])
    return w[None, :] * amp[:, None]      # (3, EV_LEN)


def reg_coef(resid, tmpl):
    """残差对已知波形的回归系数（尺度敏感）。

    形状相关 corr() 对整体缩放不变，一个"全部乘 0.1"的网络也能拿满分。
    回归系数才是"这个波形还剩多少"：1=完整保留，0=完全削掉。
    """
    num = float((resid * tmpl).sum())
    den = float((tmpl * tmpl).sum()) + 1e-30
    return num / den


def corr_abs(a, b):
    """逐道归一化互相关，取绝对值的均值。a,b: (3,n)"""
    out = []
    for i in range(a.shape[0]):
        x = a[i] - a[i].mean()
        y = b[i] - b[i].mean()
        den = np.sqrt((x * x).sum() * (y * y).sum()) + 1e-30
        out.append(abs((x * y).sum()) / den)
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="ckpt.pt")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    days = _day_index()
    k = max(2, len(days) * 3 // 4)
    va_days = days[k:]
    print("val days:", len(va_days), va_days[:4])

    arr = load_arrivals()
    typ = load_event_types()
    ds = InSightMultiModal(va_days, arr, typ, mode="val", n_per_day=40)
    quiet = [i for i, it in enumerate(ds.items) if it[2] == 0]
    print("quiet windows available:", len(quiet))
    if not quiet:
        print("no quiet windows")
        return 1

    model = MultiModalDenoiseNet()
    if os.path.exists(a.ckpt):
        sd = torch.load(a.ckpt, map_location="cpu")
        model.load_state_dict(sd)
        print("loaded", a.ckpt)
    else:
        print("warning: checkpoint not found, using random init:", a.ckpt)
    model.eval()

    ev0 = make_event(0)
    rng = np.random.default_rng(a.seed)
    idxs = rng.choice(quiet, size=min(a.n, len(quiet)), replace=False)

    rows = []
    print("\n%-6s %-10s %-10s %-9s %-9s %-9s %-9s" %
          ("K", "corr(hat,ev)", "corr(res,ev)", "amp_ret", "bg_ret",
           "amp-bg", "rect_res"))
    with torch.no_grad():
        for K in KS:
            ch, cr, rr, ar, br = [], [], [], [], []
            for i in idxs:
                b = ds[i]
                x = b["x_low"].clone()                 # (3,T)
                std = float(x.std()) + 1e-12
                # 注入位置：窗口中部 ±20%
                c = WIN // 2 + int(rng.integers(-WIN // 5, WIN // 5))
                s = c - EV_LEN // 2
                if s < 0 or s + EV_LEN > WIN:
                    continue
                ev = torch.from_numpy(ev0 * K * std)
                xi = x.clone()
                xi[:, s:s + EV_LEN] += ev

                pr = b["pres"].unsqueeze(0)
                out = model(xi.unsqueeze(0), b["x_high"].unsqueeze(0), pr)
                nh = out["noise"][0]
                gate = out["gate"][0]
                aa = adaptive_scale(xi.unsqueeze(0), nh.unsqueeze(0))[0]
                resid = xi - gate * aa * nh

                evn = ev.numpy()
                resn = resid.numpy()[:, s:s + EV_LEN]
                bgn = x.numpy()[:, s:s + EV_LEN]
                ch.append(corr_abs(nh.numpy()[:, s:s + EV_LEN], evn))
                cr.append(corr_abs(resn, evn))
                ar.append(reg_coef(resn, evn))
                br.append(reg_coef(resn, bgn))
                # keep_E 用"能量差减本底"定义不稳（实测出现 >1），已删除；
                # 事件保留只以 corr(res, ev) 为准。
                rr.append(float(rectilinearity(resid.unsqueeze(0)).mean()))

            if not ch:
                continue
            ma, mb = float(np.mean(ar)), float(np.mean(br))
            print("%-6.1f %-10.3f %-10.3f %-9.3f %-9.3f %+9.3f %-9.3f"
                  % (K, np.mean(ch), np.mean(cr), ma, mb, ma - mb,
                     np.mean(rr)))
            rows.append(dict(K=K, corr_hat_ev=float(np.mean(ch)),
                             corr_res_ev=float(np.mean(cr)),
                             amp_ret=ma, bg_ret=mb, amp_minus_bg=ma - mb,
                             rect_res=float(np.mean(rr)), n=len(ch)))

    if rows:
        import csv
        p = os.path.splitext(a.ckpt)[0] + "_injection.csv"
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\nsaved", p)

        # 判读
        worst = max(rows, key=lambda r: r["corr_hat_ev"])
        bad_cr = min(rows, key=lambda r: r["corr_res_ev"])
        print("\nverdict:")
        print("  max corr(noise_hat, event) = %.3f at K=%.1f  %s"
              % (worst["corr_hat_ev"], worst["K"],
                 "OK (<0.3)" if worst["corr_hat_ev"] < 0.3 else "** EATING EVENT **"))
        # corr 对整体缩放不变，只作辅助；判词以尺度敏感的 amp_ret 为准
        worst_amp = min(rows, key=lambda r: r["amp_ret"])
        print("  min amp_ret (event amplitude kept) = %.3f at K=%.1f  %s"
              % (worst_amp["amp_ret"], worst_amp["K"],
                 "OK (>0.7)" if worst_amp["amp_ret"] > 0.7 else "** EVENT ATTENUATED **"))
        sep = min(rows, key=lambda r: r["amp_minus_bg"])
        print("  min (amp_ret - bg_ret)            = %+.3f at K=%.1f  %s"
              % (sep["amp_minus_bg"], sep["K"],
                 "OK (>0.3)" if sep["amp_minus_bg"] > 0.3 else "** NO SELECTIVITY **"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

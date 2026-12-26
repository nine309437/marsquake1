# -*- coding: utf-8 -*-
"""高频支路消融：判别力到底来自"跨频带指导"，还是来自低频本身？

背景：
  气压消融（ablation_pressure.py）已证明气压支路完全无效
  （real vs shift 的 supp 差 0.0001，p=0.114 ns；amp_ret 四条件三位小数相同）。
  但模型仍然表现出很强的选择性（amp_ret≈0.99、bg_ret≈0.1–0.2）。
  那这个判别力从哪来？最可能是 x_high 经 FiLM 注入的低频指导。

三种条件（同一模型、同一批窗口，只改 x_high）：
  A. real : 正常输入 x_high
  B. zero : x_high 全置零（彻底切断高频指导）
  C. rand : x_high 替换为等方差白噪声（保留"有输入"但破坏信息）

指标：
  - 静窗：压制率 supp、预测保真 fid
  - 注入：amp_ret（事件振幅保留）、bg_ret（背景振幅）、选择性 sel = amp-bg、
          corr(noise_hat, ev)

判读（事先定好）：
  - 若 zero/rand 的 sel 断崖式下跌（如从 0.8 掉到 <0.3）
        -> 跨频带指导是判别力的来源，这是正面结论
  - 若三者 sel 几乎相同（差 <0.05）
        -> 高频支路也是惰性的，FiLM 可以删掉，架构需重写
  - 若 zero/rand 反而更好
        -> 高频支路在拖后腿

用法：
    python hf_ablation.py --ckpt ckpt_tau30.pt
"""

import os
import argparse
import numpy as np
import torch
from scipy.stats import wilcoxon

from model import MultiModalDenoiseNet
from losses import adaptive_scale
from dataset import InSightMultiModal, _day_index
from preprocess import load_arrivals, load_event_types
from train import _corr_abs, _reg_coef, EV_LEN, build_injections

CONDS = ["real", "zero", "rand"]
INJ_KS = (0.3, 0.6, 1.0, 2.0)


def perturb_high(xh, cond, gen):
    if cond == "real":
        return xh
    if cond == "zero":
        return torch.zeros_like(xh)
    if cond == "rand":
        return torch.randn_like(xh) * float(xh.std())
    raise ValueError(cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="ckpt_tau30.pt")
    ap.add_argument("--nq", type=int, default=120)
    ap.add_argument("--n_inj", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    days = _day_index()
    k = max(2, len(days) * 3 // 4)
    va_days = days[k:]
    ds = InSightMultiModal(va_days, load_arrivals(), load_event_types(),
                           mode="val", n_per_day=40)

    model = MultiModalDenoiseNet()
    if not os.path.exists(a.ckpt):
        print("warning: missing checkpoint:", a.ckpt)
        return 1
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.eval()
    print("loaded", a.ckpt)

    quiet = [i for i, it in enumerate(ds.items) if it[2] == 0]
    qidx = rng.choice(quiet, size=min(a.nq, len(quiet)), replace=False)
    print("quiet windows:", len(qidx))

    # ---------- 静窗 ----------
    supp = {c: [] for c in CONDS}
    fid = {c: [] for c in CONDS}
    with torch.no_grad():
        for i in qidx:
            b = ds[i]
            x = b["x_low"].unsqueeze(0)
            for c in CONDS:
                xh = perturb_high(b["x_high"], c, rng).unsqueeze(0)
                out = model(x, xh, b["pres"].unsqueeze(0))
                nh, g = out["noise"], out["gate"]
                aa = adaptive_scale(x, nh)
                resid = x - g * aa * nh
                supp[c].append(float(resid.pow(2).mean())
                               / (float(x.pow(2).mean()) + 1e-30))
                fid[c].append(_corr_abs(nh[0].numpy(), x[0].numpy()))

    print("\n=== quiet windows ===")
    print("  %-6s %9s %9s %9s" % ("cond", "supp", "vs real", "fid"))
    base = np.mean(supp["real"])
    for c in CONDS:
        print("  %-6s %9.4f %+9.4f %9.4f"
              % (c, np.mean(supp[c]), np.mean(supp[c]) - base, np.mean(fid[c])))
    print("\n  paired vs real:")
    for c in CONDS[1:]:
        try:
            _, p = wilcoxon(supp["real"], supp[c])
        except Exception:
            p = float("nan")
        print("    real - %-5s %+0.4f  p %.3g  %s"
              % (c, np.mean(supp["real"]) - np.mean(supp[c]), p,
                 "SIGNIFICANT" if (p == p and p < 0.05) else "ns"))

    # ---------- 注入 ----------
    inj = build_injections(ds, n=a.n_inj, ks=INJ_KS, seed=a.seed)
    print("\ninjection probes:", len(inj))

    tab = {}
    with torch.no_grad():
        for c in CONDS:
            acc = {K: dict(amp=[], bg=[], ch=[]) for K in INJ_KS}
            for it in inj:
                b, s, ev = it["base"], it["s"], it["ev"]
                xi = b["x_low"].clone()
                xi[:, s:s + EV_LEN] += ev
                xh = perturb_high(b["x_high"], c, rng).unsqueeze(0)
                out = model(xi.unsqueeze(0), xh, b["pres"].unsqueeze(0))
                nh, g = out["noise"][0], out["gate"][0]
                aa = adaptive_scale(xi.unsqueeze(0), nh.unsqueeze(0))[0]
                resid = xi - g * aa * nh
                resn = resid.numpy()[:, s:s + EV_LEN]
                evn = ev.numpy()
                bgn = b["x_low"].numpy()[:, s:s + EV_LEN]
                acc[it["K"]]["amp"].append(_reg_coef(resn, evn))
                acc[it["K"]]["bg"].append(_reg_coef(resn, bgn))
                acc[it["K"]]["ch"].append(
                    _corr_abs(nh.numpy()[:, s:s + EV_LEN], evn))
            tab[c] = {K: dict(amp=float(np.mean(acc[K]["amp"])),
                              bg=float(np.mean(acc[K]["bg"])),
                              ch=float(np.mean(acc[K]["ch"]))) for K in INJ_KS}

    print("\n=== event amplitude retention (amp_ret) ===")
    print("  %-6s %s" % ("cond", "  ".join("K=%.1f" % K for K in INJ_KS)))
    for c in CONDS:
        print("  %-6s %s" % (c, "  ".join("%.3f" % tab[c][K]["amp"]
                                          for K in INJ_KS)))

    print("\n=== background retention (bg_ret, lower is better) ===")
    for c in CONDS:
        print("  %-6s %s" % (c, "  ".join("%.3f" % tab[c][K]["bg"]
                                          for K in INJ_KS)))

    print("\n=== selectivity  sel = amp_ret - bg_ret  (higher is better) ===")
    print("  %-6s %s" % ("cond", "  ".join("K=%.1f" % K for K in INJ_KS)))
    sel = {}
    for c in CONDS:
        sel[c] = [tab[c][K]["amp"] - tab[c][K]["bg"] for K in INJ_KS]
        print("  %-6s %s" % (c, "  ".join("%+.3f" % v for v in sel[c])))

    print("\n=== corr(noise_hat, ev) ===")
    for c in CONDS:
        print("  %-6s %s" % (c, "  ".join("%.3f" % tab[c][K]["ch"]
                                          for K in INJ_KS)))

    # ---------- 判读 ----------
    print("\n=== verdict ===")
    s_real = np.array(sel["real"])
    s_zero = np.array(sel["zero"])
    s_rand = np.array(sel["rand"])
    drop_zero = s_real - s_zero
    drop_rand = s_real - s_rand
    print("  sel(real) %s" % np.round(s_real, 3))
    print("  sel(zero) %s   drop %s" % (np.round(s_zero, 3),
                                        np.round(drop_zero, 3)))
    print("  sel(rand) %s   drop %s" % (np.round(s_rand, 3),
                                        np.round(drop_rand, 3)))
    worst = float(min(drop_zero.min(), drop_rand.min()))
    best = float(max(drop_zero.max(), drop_rand.max()))
    if worst > 0.3:
        print("  -> HF GUIDANCE IS THE SOURCE: selectivity collapses without it")
    elif best < 0.05:
        print("  -> HF BRANCH ALSO INERT: FiLM contributes nothing")
    else:
        print("  -> PARTIAL: HF guidance matters only at some amplitudes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

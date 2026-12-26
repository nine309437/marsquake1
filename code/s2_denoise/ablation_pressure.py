# -*- coding: utf-8 -*-
"""气压消融：网络到底有没有用到气压，还是只在"整体压低"？

这是区分「物理起作用」与「假进步」的关键对照。
corr(res, ev) 高，可能只是因为减得少；必须证明**减得准**，即气压相干性真的被用上了。

四种条件（同一模型、同一批窗口，只改气压输入）：
  real  : 气压原样
  zero  : 气压两通道全置 0（模型还能看到地震三分量）
  shift : 气压沿时间轴循环平移 300 点（15 s），统计性质不变但时间对齐被破坏
  rand  : 气压替换为等方差白噪声（检验"任何 2 通道输入"是否都同样有用）

指标：
  A. 静窗压制率 supp = mean(E[resid^2] / E[x^2])   —— 噪声减掉多少
  B. 静窗预测保真 fid = mean|c corr(noise_hat, x)| —— 噪声估计与观测有多像
  C. 注入保留 corr(res, ev) 与 corr(noise_hat, ev) 按 K 分层

判读（事先定好，避免事后凑）：
  - 若 real 的 supp 显著优于 zero/shift（Wilcoxon p<0.05 且差值 >5%）
        -> 气压相干性确实在起作用
  - 若四者 supp 几乎相同（差 <2%）
        -> 气压支路没学到东西，去噪完全来自地震通道本身
  - 若 zero/shift 的 corr(res,ev) 反而更高
        -> 气压支路在伤害事件保留

用法：
    python ablation_pressure.py --ckpt ckpt_fix.pt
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
from train import (_event_3c, _corr_abs, EV_LEN, build_injections)
from injection_test import reg_coef

CONDS = ["real", "zero", "shift", "rand"]
SHIFT = 300          # 15 s @ 20 Hz
INJ_KS = (0.3, 0.6, 1.0, 2.0)


def perturb(pres, cond, gen):
    """pres: (2,T) 已标准化 -> 按条件改写。"""
    if cond == "real":
        return pres
    if cond == "zero":
        return torch.zeros_like(pres)
    if cond == "shift":
        return torch.roll(pres, SHIFT, dims=-1)
    if cond == "rand":
        return torch.randn_like(pres) * float(pres.std())
    raise ValueError(cond)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="ckpt_fix.pt")
    ap.add_argument("--nq", type=int, default=120)
    ap.add_argument("--n_inj", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    days = _day_index()
    k = max(2, len(days) * 3 // 4)
    va_days = days[k:]
    arr = load_arrivals()
    typ = load_event_types()
    ds = InSightMultiModal(va_days, arr, typ, mode="val", n_per_day=40)

    model = MultiModalDenoiseNet()
    if os.path.exists(a.ckpt):
        model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
        print("loaded", a.ckpt)
    else:
        print("warning: missing checkpoint:", a.ckpt)
        return 1
    model.eval()

    quiet = [i for i, it in enumerate(ds.items) if it[2] == 0]
    qidx = rng.choice(quiet, size=min(a.nq, len(quiet)), replace=False)
    print("quiet windows:", len(qidx))

    # ---------- A/B: 静窗压制率与预测保真 ----------
    supp = {c: [] for c in CONDS}
    fid = {c: [] for c in CONDS}
    with torch.no_grad():
        for i in qidx:
            b = ds[i]
            x = b["x_low"].unsqueeze(0)
            xh = b["x_high"].unsqueeze(0)
            for c in CONDS:
                pr = perturb(b["pres"], c, rng).unsqueeze(0)
                out = model(x, xh, pr)
                nh = out["noise"]
                g = out["gate"]
                aa = adaptive_scale(x, nh)
                resid = x - g * aa * nh
                e_in = float(x.pow(2).mean()) + 1e-30
                e_out = float(resid.pow(2).mean())
                supp[c].append(e_out / e_in)
                fid[c].append(_corr_abs(nh[0].numpy(), x[0].numpy()))

    print("\n=== quiet-window suppression (lower = more removed) ===")
    print("  %-6s %9s %9s %9s %9s" %
          ("cond", "supp", "vs real", "fid", "vs real"))
    base_s = np.mean(supp["real"])
    base_f = np.mean(fid["real"])
    for c in CONDS:
        print("  %-6s %9.4f %+9.4f %9.4f %+9.4f"
              % (c, np.mean(supp[c]), np.mean(supp[c]) - base_s,
                 np.mean(fid[c]), np.mean(fid[c]) - base_f))

    print("\n=== paired tests vs real (suppression) ===")
    for c in CONDS[1:]:
        d = np.array(supp["real"]) - np.array(supp[c])
        try:
            _, p = wilcoxon(supp["real"], supp[c])
        except Exception:
            p = float("nan")
        print("  real - %-6s mean %+0.4f  p %.3g  %s"
              % (c, d.mean(), p,
                 "SIGNIFICANT" if (p == p and p < 0.05) else "ns"))

    # ---------- C: 注入保留 ----------
    inj = build_injections(ds, n=a.n_inj, ks=INJ_KS, seed=a.seed)
    print("\ninjection probes:", len(inj))
    print("\n=== injection: corr(res, ev) by condition ===")
    print("  %-6s %s" % ("cond", "  ".join("K=%.1f" % K for K in INJ_KS)))
    res_tab = {}
    hat_tab = {}
    amp_tab = {}
    with torch.no_grad():
        for c in CONDS:
            acc = {K: [] for K in INJ_KS}
            acch = {K: [] for K in INJ_KS}
            acca = {K: [] for K in INJ_KS}
            for it in inj:
                b, s, ev = it["base"], it["s"], it["ev"]
                x = b["x_low"].clone()
                xi = x.clone()
                xi[:, s:s + EV_LEN] += ev
                pr = perturb(b["pres"], c, rng).unsqueeze(0)
                out = model(xi.unsqueeze(0), b["x_high"].unsqueeze(0), pr)
                nh = out["noise"][0]
                g = out["gate"][0]
                aa = adaptive_scale(xi.unsqueeze(0), nh.unsqueeze(0))[0]
                resid = xi - g * aa * nh
                acc[it["K"]].append(
                    _corr_abs(resid.numpy()[:, s:s + EV_LEN], ev.numpy()))
                acch[it["K"]].append(
                    _corr_abs(nh.numpy()[:, s:s + EV_LEN], ev.numpy()))
                acca[it["K"]].append(
                    reg_coef(resid.numpy()[:, s:s + EV_LEN], ev.numpy()))
            res_tab[c] = [float(np.mean(acc[K])) for K in INJ_KS]
            hat_tab[c] = [float(np.mean(acch[K])) for K in INJ_KS]
            amp_tab[c] = [float(np.mean(acca[K])) for K in INJ_KS]
            print("  %-6s %s" % (c, "  ".join("%.3f" % v for v in res_tab[c])))

    print("\n=== injection: amp_ret by condition (event amplitude kept) ===")
    for c in CONDS:
        print("  %-6s %s" % (c, "  ".join("%.3f" % v for v in amp_tab[c])))

    print("\n=== injection: corr(noise_hat, ev) by condition (lower is better) ===")
    for c in CONDS:
        print("  %-6s %s" % (c, "  ".join("%.3f" % v for v in hat_tab[c])))

    # ---------- 判读 ----------
    print("\n=== verdict ===")
    d_supp = base_s - np.mean(supp["zero"])
    best_other = max(np.mean(supp[c]) for c in CONDS[1:])
    gap = base_s - best_other
    print("  suppression: real %.4f vs best-other %.4f  gap %+.4f"
          % (base_s, best_other, gap))
    if gap > 0.05:
        print("  -> PRESSURE MATTERS (real suppresses >5% more)")
    elif abs(gap) < 0.02:
        print("  -> PRESSURE BRANCH INERT (four conditions within 2%)")
    else:
        print("  -> INCONCLUSIVE (gap between 2% and 5%)")

    cr_real = np.array(res_tab["real"])
    cr_zero = np.array(res_tab["zero"])
    print("  event retention: real %s vs zero %s"
          % (np.round(cr_real, 3), np.round(cr_zero, 3)))
    if np.all(cr_zero >= cr_real - 0.02):
        print("  -> pressure branch does not harm event retention")
    else:
        print("  -> WARNING: zeroing pressure improves retention")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

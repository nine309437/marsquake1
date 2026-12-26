# -*- coding: utf-8 -*-
"""S2 训练入口 + 快速自检。

用法：
    python train.py --smoke     # 用随机数据跑 3 个 batch，确认前向/反向/损失都通
    python train.py --epochs 30 # 真实训练（需本地有配对日期）

真实训练注意：
    1. 按日期划分 train/val，不要按窗口划分（同一天窗口高度相关，会虚高）
    2. 单台数据样本极少 -> 早停看验证集"静窗残余能量"，不看训练损失
    3. 每轮记录 gate 均值：若 gate 迅速塌到 0，说明网络学会了"不减"
       若 gate 迅速塌到 1 且事件保幅项上升，说明在过度相减
"""

import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from model import MultiModalDenoiseNet
from losses import DenoiseLoss, adaptive_scale, rectilinearity


# ---------------------------------------------------------------- 注入正对照
EV_LEN = int(3.0 * 20.0)      # 3 s 合成事件
INJ_KS = (0.3, 1.0, 2.0)


def _ricker(f0=1.5, n=None, fs=20.0):
    n = n or EV_LEN
    t = np.arange(n) / fs - (n / 2) / fs
    a = (np.pi * f0 * t) ** 2
    w = (1 - 2 * a) * np.exp(-a)
    return w / (np.abs(w).max() + 1e-12)


def _event_3c(f0=1.5):
    w = _ricker(f0)
    inc, azi = np.deg2rad(45.0), np.deg2rad(30.0)
    amp = np.array([np.cos(inc),
                    np.sin(inc) * np.cos(azi),
                    np.sin(inc) * np.sin(azi)])
    return (w[None, :] * amp[:, None]).astype(np.float32)


def _reg_coef(resid, tmpl):
    """残差对已知波形的回归系数（尺度敏感）。1=完整保留，0=完全削掉。"""
    num = float((resid * tmpl).sum())
    den = float((tmpl * tmpl).sum()) + 1e-30
    return num / den


def _corr_abs(a, b):
    out = []
    for i in range(a.shape[0]):
        x = a[i] - a[i].mean()
        y = b[i] - b[i].mean()
        den = np.sqrt((x * x).sum() * (y * y).sum()) + 1e-30
        out.append(abs((x * y).sum()) / den)
    return float(np.mean(out))


def build_injections(ds, n=12, ks=INJ_KS, seed=0):
    """固定一批注入：同一批窗、同一位置、同一幅度，跨 epoch 可比。"""
    quiet = [i for i, it in enumerate(ds.items) if it[2] == 0]
    if not quiet:
        return []
    rng = np.random.default_rng(seed)
    idxs = rng.choice(quiet, size=min(n, len(quiet)), replace=False)
    ev0 = _event_3c()
    out = []
    for i in idxs:
        b = ds[i]
        std = float(b["x_low"].std()) + 1e-12
        c = b["x_low"].shape[-1] // 2 + int(rng.integers(-200, 200))
        s = c - EV_LEN // 2
        if s < 0 or s + EV_LEN > b["x_low"].shape[-1]:
            continue
        for K in ks:
            out.append(dict(base=b, s=s, K=K,
                            ev=torch.from_numpy(ev0 * K * std)))
    return out


def injection_eval(model, inj, device):
    model.eval()
    acc = {}
    with torch.no_grad():
        for it in inj:
            b, s, ev = it["base"], it["s"], it["ev"]
            x = b["x_low"].clone()
            xi = x.clone()
            xi[:, s:s + EV_LEN] += ev
            out = model(xi.unsqueeze(0).to(device),
                        b["x_high"].unsqueeze(0).to(device),
                        b["pres"].unsqueeze(0).to(device))
            nh = out["noise"][0].cpu()
            g = out["gate"][0].cpu()
            a = adaptive_scale(xi.unsqueeze(0), nh.unsqueeze(0))[0]
            resid = xi - g * a * nh
            evn = ev.numpy()
            resn = resid.numpy()[:, s:s + EV_LEN]
            bgn = x.numpy()[:, s:s + EV_LEN]
            ch = _corr_abs(nh.numpy()[:, s:s + EV_LEN], evn)
            cr = _corr_abs(resn, evn)
            ar = _reg_coef(resn, evn)
            br = _reg_coef(resn, bgn)
            acc.setdefault(it["K"], []).append((ch, cr, ar, br))
    return {k: dict(corr_hat=float(np.mean([t[0] for t in v])),
                    corr_res=float(np.mean([t[1] for t in v])),
                    amp_ret=float(np.mean([t[2] for t in v])),
                    bg_ret=float(np.mean([t[3] for t in v])))
            for k, v in acc.items()}


def evaluate(model, loader, loss_fn, device):
    model.eval()
    agg = {}
    n = 0
    with torch.no_grad():
        for b in loader:
            xl = b["x_low"].to(device)
            xh = b["x_high"].to(device)
            pr = b["pres"].to(device)
            ie = b["is_event"].to(device)
            out = model(xl, xh, pr)
            d = loss_fn(out, xl, pr[:, :1], ie)
            for k, v in d.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            n += 1
    return {k: v / max(n, 1) for k, v in agg.items()}


def smoke():
    """随机数据跑通整条链路。"""
    torch.manual_seed(0)
    B, T = 4, 1200
    dev = "cpu"
    model = MultiModalDenoiseNet().to(dev)
    loss_fn = DenoiseLoss()

    xl = torch.randn(B, 3, T)
    xh = torch.randn(B, 3, T)
    pr = torch.randn(B, 2, T)
    ie = torch.tensor([1.0, 1.0, 0.0, 0.0])

    out = model(xl, xh, pr)
    print("forward ok:", {k: tuple(v.shape) for k, v in out.items()})
    d = loss_fn(out, xl, pr[:, :1], ie)
    print("loss terms:")
    for k, v in d.items():
        print("  %-11s %.4f" % (k, float(v)))
    d["total"].backward()
    gnorm = sum(float(p.grad.abs().sum()) for p in model.parameters()
                if p.grad is not None)
    print("backward ok, grad L1 sum = %.3f" % gnorm)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(3):
        opt.zero_grad()
        out = model(xl, xh, pr)
        d = loss_fn(out, xl, pr[:, :1], ie)
        d["total"].backward()
        opt.step()
        print("  step %d  total %.4f" % (step, float(d["total"])))

    # 抗幻觉自检：把"事件"种进静窗，看保幅项能否响应
    print("\nanti-hallucination self-check:")
    xq = torch.randn(1, 3, 1200) * 0.3
    ev = torch.zeros_like(xq)
    ev[:, :, 560:640] = 2.5 * torch.randn(1, 3, 80)
    xe = xq + ev
    noise_hat = torch.zeros_like(xq)          # 假设网络什么也不预测
    L = DenoiseLoss()
    o0 = dict(noise=noise_hat, gate=torch.ones(1, 1, 1200), adm_gain=None)
    d0 = L(o0, xe, pr[:1, :1], torch.tensor([1.0]))
    print("  do-nothing keep_ratio %.3f  keep loss %.4f"
          % (float(d0["keep_ratio"]), float(d0["keep"])))
    o1 = dict(noise=xe.clone(), gate=torch.ones(1, 1, 1200), adm_gain=None)
    d1 = L(o1, xe, pr[:1, :1], torch.tensor([1.0]))
    print("  over-subtract keep_ratio %.3f  keep loss %.4f"
          % (float(d1["keep_ratio"]), float(d1["keep"])))
    print("  -> keep loss should be larger for over-subtract:",
          float(d1["keep"]) > float(d0["keep"]))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default="ckpt.pt")
    a = ap.parse_args()

    if a.smoke or a.epochs == 0:
        return smoke()

    from dataset import InSightMultiModal, collate, _day_index
    from preprocess import load_arrivals, load_event_types

    days = _day_index()
    if len(days) < 4:
        print("need >= 4 paired days, got", len(days))
        return 1
    k = max(2, len(days) * 3 // 4)
    tr_days, va_days = days[:k], days[k:]
    print("train days %d, val days %d" % (len(tr_days), len(va_days)))

    arr = load_arrivals()
    typ = load_event_types()
    ds_tr = InSightMultiModal(tr_days, arr, typ, "train", n_per_day=8)
    ds_va = InSightMultiModal(va_days, arr, typ, "val", n_per_day=8)
    if len(ds_tr) == 0 or len(ds_va) == 0:
        print("empty dataset")
        return 1
    dl_tr = DataLoader(ds_tr, batch_size=a.batch, shuffle=True,
                       collate_fn=collate)
    dl_va = DataLoader(ds_va, batch_size=a.batch, shuffle=False,
                       collate_fn=collate)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    model = MultiModalDenoiseNet().to(dev)
    loss_fn = DenoiseLoss()
    print("loss cfg: lam_keep=%.2f tau=%.2f rect_band=[%.3f,%.3f] w_pull=%.2f"
          % (loss_fn.lam_keep, loss_fn.tau_keep, loss_fn.rect_lo,
             loss_fn.rect_hi, loss_fn.w_pull))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    inj = build_injections(ds_va, n=12, seed=0)
    print("injection probes: %d (K=%s)" % (len(inj), list(INJ_KS)))

    best = 1e9
    hist = []
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for b in dl_tr:
            xl = b["x_low"].to(dev)
            xh = b["x_high"].to(dev)
            pr = b["pres"].to(dev)
            ie = b["is_event"].to(dev)
            opt.zero_grad()
            out = model(xl, xh, pr)
            d = loss_fn(out, xl, pr[:, :1], ie)
            d["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(d["total"])
        sched.step()
        va = evaluate(model, dl_va, loss_fn, dev)
        im = injection_eval(model, inj, dev)
        r1 = im.get(1.0, dict(corr_hat=0, corr_res=0, amp_ret=0, bg_ret=0))
        print("ep %02d  train %.4f  val %.4f  gate %.3f  rect %.3f  keep %.3f"
              % (ep + 1, tot / max(len(dl_tr), 1), va.get("total", 0),
                 va.get("gate", 0), va.get("rect", 0),
                 va.get("keep_ratio", 0)), flush=True)
        print("      K=1.0: amp_ret %.3f  bg_ret %.3f  sel %+.3f  "
              "corr(hat) %.3f  corr(res) %.3f"
              % (r1["amp_ret"], r1["bg_ret"],
                 r1["amp_ret"] - r1["bg_ret"], r1["corr_hat"],
                 r1["corr_res"]), flush=True)
        hist.append(dict(ep=ep + 1, train=tot / max(len(dl_tr), 1), **va,
                         corr_hat=r1["corr_hat"], corr_res=r1["corr_res"],
                         amp_ret=r1["amp_ret"], bg_ret=r1["bg_ret"],
                         sel=r1["amp_ret"] - r1["bg_ret"]))
        if va.get("total", 1e9) < best:
            best = va["total"]
            torch.save(model.state_dict(), a.out)
    print("done, best val %.4f -> %s" % (best, a.out))

    import csv
    hp = os.path.splitext(a.out)[0] + "_hist.csv"
    with open(hp, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
        w.writeheader()
        w.writerows(hist)
    print("history ->", hp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

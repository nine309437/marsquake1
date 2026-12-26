# -*- coding: utf-8 -*-
"""真实 Pg 模板注入 + 传统基线 + 自适应谱减法 对照。

方法（全部作用在同一个注入后的信号 xi 上）：
  noop     : 不减
  hp0.1    : 0.1 Hz 巴特沃斯高通（上一轮的最强者）
  median15 : 15 s 滑动中值减除
  net      : MultiModalDenoiseNet（ckpt_tau30.pt）
  specsub  : 自适应谱减法（本脚本新增）

谱减法设计
----------
1. STFT：nperseg=256（12.8 s @ 20 Hz），75% 重叠，频率分辨率 0.078 Hz。
   x_low 带宽 0.02-0.3 Hz 只有约 7 个可用频点，这是该方法的分辨率上限。
2. 噪声 PSD：在**训练日**的静窗上平均（不用验证静窗，避免自证）。
3. 扣除：P_clean = max(P_obs - alpha_t * P_noise, beta * P_noise)，
   取幅度增益 sqrt(P_clean/P_obs) 并**封顶 1**（不放大），保留原相位，ISTFT 还原。
4. 自适应 alpha_t ∈ [0.5, 1.5]：
   用逐帧能量的**长窗 20 分位**作为局部噪声底（分位数对瞬变不敏感，
   不会被事件抬高 alpha——若用均值/中值，事件反而会导致过度扣除）。
   alpha_t = clip(alpha0 * noise_local / noise_global, 0.5, 1.5)

指标：amp_ret、bg_ret、sel（联合回归的偏系数，尺度敏感）。
  - 必须用**联合回归**：模板与背景相关，单变量回归会互相污染
    （noop 的 amp_ret 会显示 0.76 而非 1.00）。

用法：
    python real_injection.py --ckpt ckpt_tau30.pt
"""

import os
import argparse
import numpy as np
import torch
from scipy.signal import butter, filtfilt, stft, istft
from scipy.ndimage import median_filter as ndi_median
from scipy.ndimage import percentile_filter

from model import MultiModalDenoiseNet
from losses import adaptive_scale
from dataset import InSightMultiModal, _day_index
from preprocess import load_arrivals, load_event_types, read_seis, FS, WIN
from train import _corr_abs

PRE_S, POST_S = 2.0, 8.0
TPL = int((PRE_S + POST_S) * FS)
KS = (0.6, 1.0)
METHODS = ["noop", "hp0.1", "median15", "net", "specsub"]

NPSEG, NOVER = 512, 448          # 25.6 s 窗，87.5% 重叠（带内 7 个频点）
ALPHA0, BETA = 1.0, 0.02


# ---------------------------------------------------------------- 工具
def joint_coef(resid, tpl, bg):
    """联合回归得到无偏偏系数。"""
    vals = []
    for i in range(resid.shape[0]):
        A = np.vstack([tpl[i], bg[i]]).T
        c, *_ = np.linalg.lstsq(A, resid[i], rcond=None)
        vals.append(c)
    c = np.mean(vals, axis=0)
    return float(c[0]), float(c[1])


def bp_hp(x, fc, fs=FS, order=4):
    b, a = butter(order, fc / (fs / 2.0), btype="high")
    return filtfilt(b, a, x - x.mean())


def median_sub(x, win_s=15.0, fs=FS):
    k = max(3, int(win_s * fs))
    if k % 2 == 0:
        k += 1
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        out[i] = x[i] - ndi_median(x[i], size=k, mode="nearest")
    return out


def _stft(x):
    return stft(x, fs=FS, nperseg=NPSEG, noverlap=NOVER,
                boundary=None, padded=False)


def estimate_noise_psd(ds, idxs):
    """在给定静窗集合上平均功率谱，返回一维 (F,)。"""
    acc, n = None, 0
    for i in idxs:
        x = ds[i]["x_low"].numpy()
        for c in range(3):
            _, _, Z = _stft(x[c])
            P = np.abs(Z) ** 2
            if acc is None:
                acc = np.zeros_like(P)
            acc += P
            n += 1
    if acc is None:
        return None
    # 对时间轴也取平均 -> 纯频率域的一维噪声功率谱 (F,)
    return acc.sum(axis=1) / max(n, 1)


def spec_sub_1d(x, psd, alpha0=ALPHA0, beta=BETA):
    """单道自适应谱减。"""
    f, t, Z = _stft(x)
    P = np.abs(Z) ** 2
    Pn = psd[:, None]

    e_t = P.sum(axis=0)
    k = min(15, max(3, len(e_t) // 2))
    if k % 2 == 0:
        k += 1
    e_lo = percentile_filter(e_t, 20, size=k, mode="nearest")
    g = float(np.median(e_lo)) + 1e-30
    a_t = np.clip(alpha0 * (e_lo / g), 0.5, 1.5)

    P_clean = np.maximum(P - a_t[None, :] * Pn, beta * Pn)
    # 关键：增益必须封顶 1。否则在观测功率低于参考噪声的频点上，
    # 下限 beta*Pn 会大于 P，sqrt(P_clean/P) > 1，谱减反而放大噪声
    # （实测 amp_ret/bg_ret 双双 >1.5 就是这个原因）。
    G = np.sqrt(np.minimum(P_clean / (P + 1e-30), 1.0))
    _, y = istft(G * Z, fs=FS, nperseg=NPSEG, noverlap=NOVER, boundary=None)
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y[:len(x)]


def spec_sub(x, psd):
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        out[i] = spec_sub_1d(x[i], psd)
    return out


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="ckpt_tau30.pt")
    ap.add_argument("--nq", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    days = _day_index()
    arr = load_arrivals()
    typ = load_event_types()
    ds = InSightMultiModal(days, arr, typ, mode="val", n_per_day=2)
    print("days:", len(days), "windows:", len(ds))

    from obspy import UTCDateTime
    t0_cache = {}

    def t0_of(day):
        if day not in t0_cache:
            _, t0 = read_seis(day)
            t0_cache[day] = t0
        return t0_cache[day]

    evs = []
    for i, it in enumerate(ds.items):
        if it[2] != 1:
            continue
        day, start, _, eid = it
        if eid not in arr or "Pg" not in arr[eid]:
            continue
        pgpos = float(UTCDateTime(arr[eid]["Pg"]) - t0_of(day)) * FS - start
        lo, hi = int(pgpos - PRE_S * FS), int(pgpos + POST_S * FS)
        x = ds[i]["x_low"].numpy()
        if lo < 0 or hi > x.shape[-1]:
            continue
        seg = x[:, lo:hi]
        k2 = int(2 * FS)
        pre = float((seg[:, :k2] ** 2).mean()) + 1e-30
        post = float((seg[:, k2:2 * k2] ** 2).mean())
        evs.append(dict(tpl=seg.copy(), rise=post / pre,
                        type=(typ.get(eid, "") or "?"), eid=eid))
    print("real templates:", len(evs))
    by_type = {}
    for e in evs:
        by_type.setdefault(e["type"], []).append(e)
    chosen = []
    for t, lst in by_type.items():
        chosen += sorted(lst, key=lambda d: abs(d["rise"] - 1.0))[:3]
    print("selected templates:",
          [(e["eid"][:12], round(e["rise"], 3)) for e in chosen])
    if not chosen:
        return 1

    # 噪声 PSD：训练日静窗
    k = max(2, len(days) * 3 // 4)
    ds_tr = InSightMultiModal(days[:k], arr, typ, mode="train", n_per_day=6)
    tr_quiet = [i for i, it in enumerate(ds_tr.items) if it[2] == 0]
    pick = rng.choice(tr_quiet, size=min(40, len(tr_quiet)), replace=False)
    psd = estimate_noise_psd(ds_tr, pick)
    if psd is None:
        print("PSD estimation failed")
        return 1
    print("noise PSD from %d train quiet windows, shape %s"
          % (len(pick), psd.shape))
    print("  freq bins (Hz): %s"
          % np.round(FS * np.arange(psd.shape[0]) / NPSEG, 3)[:8])

    model = MultiModalDenoiseNet()
    if not os.path.exists(a.ckpt):
        print("warning: missing", a.ckpt)
        return 1
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.eval()
    print("loaded", a.ckpt)

    quiet = [i for i, it in enumerate(ds.items) if it[2] == 0]
    qidx = rng.choice(quiet, size=min(a.nq, len(quiet)), replace=False)
    print("test quiet windows:", len(qidx))

    res = {m: {K: dict(amp=[], bg=[], ch=[]) for K in KS} for m in METHODS}
    with torch.no_grad():
        for qi in qidx:
            b = ds[qi]
            x = b["x_low"].clone()
            rms_q = float(torch.sqrt((x ** 2).mean())) + 1e-12
            e = chosen[int(rng.integers(0, len(chosen)))]
            tpl0 = torch.from_numpy(e["tpl"]).float()
            rms_t = float(torch.sqrt((tpl0 ** 2).mean())) + 1e-12
            c = WIN // 2 + int(rng.integers(-200, 200))
            s = c - int(PRE_S * FS)
            if s < 0 or s + TPL > WIN:
                continue
            for K in KS:
                tpl = tpl0 * (K * rms_q / rms_t)
                xi = x.clone()
                xi[:, s:s + TPL] += tpl

                out = model(xi.unsqueeze(0), b["x_high"].unsqueeze(0),
                            b["pres"].unsqueeze(0))
                nh, g = out["noise"][0], out["gate"][0]
                aa = adaptive_scale(xi.unsqueeze(0), nh.unsqueeze(0))[0]
                resid_net = (xi - g * aa * nh).numpy()

                xin = xi.numpy()
                cand = {
                    "noop": xin,
                    "hp0.1": np.vstack([bp_hp(xin[i], 0.1) for i in range(3)]),
                    "median15": median_sub(xin),
                    "net": resid_net,
                    "specsub": spec_sub(xin, psd),
                }
                tpln = tpl.numpy()
                bgn = x.numpy()[:, s:s + TPL]
                for m, r in cand.items():
                    seg = r[:, s:s + TPL]
                    ca, cb = joint_coef(seg, tpln, bgn)
                    res[m][K]["amp"].append(ca)
                    res[m][K]["bg"].append(cb)
                    res[m][K]["ch"].append(_corr_abs(seg, tpln))

    print("\n=== templates %d ; test quiet %d ; PSD from %d train quiet ==="
          % (len(chosen), len(qidx), len(pick)))
    for K in KS:
        print("\n--- K = %.1f ---" % K)
        print("  %-9s %9s %9s %9s %9s" %
              ("method", "amp_ret", "bg_ret", "sel", "corr"))
        for m in METHODS:
            am = float(np.mean(res[m][K]["amp"]))
            bg = float(np.mean(res[m][K]["bg"]))
            ch = float(np.mean(res[m][K]["ch"]))
            print("  %-9s %9.3f %9.3f %+9.3f %9.3f" % (m, am, bg, am - bg, ch))

    print("\n=== verdict ===")
    for K in KS:
        sels = {m: np.mean(res[m][K]["amp"]) - np.mean(res[m][K]["bg"])
                for m in METHODS}
        order = sorted(sels.items(), key=lambda kv: -kv[1])
        print("  K=%.1f ranking: %s" % (K, " > ".join(
            "%s(%+.3f)" % (m, v) for m, v in order)))
        names = [m for m, _ in order]
        print("        best = %s ; net rank %d/%d ; specsub rank %d/%d"
              % (order[0][0], names.index("net") + 1, len(order),
                 names.index("specsub") + 1, len(order)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

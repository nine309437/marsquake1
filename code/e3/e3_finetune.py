# -*- coding: utf-8 -*-
"""E3：PhaseNet 域内微调（Earth → InSight 火星）。

协议（避免自欺）：
  - 67 个事件做 5 折交叉验证，每折用 4/5 微调、1/5 评估
  - 评估指标：±0.1 / ±0.5 / ±2.0 s 三档命中率，外加「有拾取」比例
  - 对照组：同一个 held-out 折上，未微调的 PhaseNet 零样本表现
  - 微调时的输入与评估完全同 distribution（都走 prep）

两种训练档位：
  A 原始频带：直接微调
  B 频带对齐：训练前把输入低通到 10 Hz（对齐火星 20 Hz 采样率的上限）
     —— 用来验证「频谱错配是否主因」

用法：
  python code/e3_finetune.py --smoke            # 单折 2 轮，先看速度
  python code/e3_finetune.py --folds 5          # 完整 5 折
  python code/e3_finetune.py --mode B           # 频带对齐档
"""

import sys
import os
import csv
import glob
import time
import argparse

import numpy as np
from obspy import read, UTCDateTime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
import picking_lib as L  # noqa: E402

BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")

SR = 100.0
NPTS = 3001          # PhaseNet 原生输入长度（30.01 s）
BEFORE = 10.0        # Pg 之前保留
SIGMA_S = 0.1        # 标签高斯宽度（秒）
LOWPASS = 10.0       # B 档的低通截止（火星 20 Hz 采样率的 Nyquist）


def load_events():
    pg = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])

    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))

    out = []
    for eid, t in sorted(pg.items()):
        for p, t0, t1 in spans:
            if t0 <= t + 25 <= t1 and t - BEFORE >= t0:
                out.append((eid, t, p))
                break
    return out


def make_sample(path, pg, mode, band_limit=None):
    """返回 (x[3,3001], pg_index) 或 None。"""
    after = BEFORE + NPTS / SR
    st = read(path).slice(pg - BEFORE, pg + after)
    if len(st) == 0:
        return None
    st = L.prep(st)
    if st[0].stats.npts < NPTS:
        return None
    st = st.slice(st[0].stats.starttime, st[0].stats.starttime + (NPTS - 1) / SR)
    if len(st) < 3:
        return None
    if band_limit:
        for tr in st:
            tr.filter("lowpass", freq=band_limit, corners=4, zerophase=True)
    order = {"Z": 0, "N": 1, "E": 2}
    x = np.zeros((3, NPTS), dtype=np.float32)
    got = set()
    for tr in st:
        c = tr.stats.channel[-1].upper()
        if c in order:
            seg = tr.data.astype(np.float32)
            n = min(len(seg), NPTS)
            x[order[c], :n] = seg[:n]
            got.add(c)
    if len(got) < 3:
        return None
    pg_idx = int(round(BEFORE * SR))
    return x, pg_idx


def build_labels(pg_idx, npts=NPTS, sigma=SIGMA_S):
    """三通道标签：噪声 / P / S（S 无标注，置 0）。"""
    t = np.arange(npts) / SR
    p = np.exp(-0.5 * ((t - pg_idx / SR) / sigma) ** 2)
    p = p / p.sum()
    y = np.zeros((3, npts), dtype=np.float32)
    y[1] = p
    y[0] = 1.0 - p
    return y


def hit(res_arr, pg_abs, tol):
    """res_arr: 预测到时的绝对时间数组。"""
    if len(res_arr) == 0:
        return False
    d = np.min(np.abs(res_arr - pg_abs))
    return d <= tol


def evaluate(model, samples, torch, tol_list=(0.1, 0.5, 2.0)):
    model.eval()
    stats = {t: 0 for t in tol_list}
    n_pick = 0
    for x, pg_idx, pg_abs in samples:
        xt = torch.tensor(x[None, :, :])
        with torch.no_grad():
            out = model(xt).numpy()[0]      # (3, 3001) 概率
        prob_p = out[1]
        idx = int(np.argmax(prob_p))
        peak = float(prob_p[idx])
        if peak < 0.05:
            continue
        n_pick += 1
        pred_abs = pg_abs + (idx - pg_idx) / SR
        for t in tol_list:
            if abs(pred_abs - pg_abs) <= t:
                stats[t] += 1
    return stats, n_pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mode", default="A", choices=["A", "B"])
    args = ap.parse_args()

    import torch
    import seisbench.models as sbm

    band = LOWPASS if args.mode == "B" else None
    print(f"档位 {args.mode}（低通={band}）  折数={args.folds}  轮数={args.epochs}")

    events = load_events()
    print(f"可用事件: {len(events)}")

    data = []
    for eid, pg, path in events:
        s = make_sample(path, pg, args.mode, band_limit=band)
        if s is not None:
            x, pg_idx = s
            data.append((eid, x, pg_idx, pg))
    print(f"成功切窗: {len(data)}")

    if args.smoke:
        args.folds = 2
        args.epochs = 2

    rng = np.random.RandomState(0)
    idx = rng.permutation(len(data))
    folds = np.array_split(idx, args.folds)

    tot_zero = {t: 0 for t in (0.1, 0.5, 2.0)}
    tot_ft = {t: 0 for t in (0.1, 0.5, 2.0)}
    tot_n = 0
    t_start = time.time()

    for k in range(args.folds):
        test_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(args.folds) if j != k])

        model = sbm.PhaseNet.from_pretrained("instance")
        # 零样本对照（同一批测试样本）
        test_samples = [(data[i][1], data[i][2], data[i][3]) for i in test_idx]
        z_stats, z_pick = evaluate(model, test_samples, torch)
        for t in z_stats:
            tot_zero[t] += z_stats[t]
        tot_n += len(test_idx)
        print(f"  折{k+1} 零样本: 拾取 {z_pick}/{len(test_idx)}  "
              + "  ".join(f"±{t}:{z_stats[t]}" for t in z_stats))

        # 微调
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        for ep in range(args.epochs):
            loss_sum = 0.0
            for i in train_idx:
                eid, x, pg_idx, pg_abs = data[i]
                xt = torch.tensor(x[None, :, :])
                yt = torch.tensor(build_labels(pg_idx)[None, :, :])
                out = model(xt)
                n = min(out.shape[2], yt.shape[2])
                logp = torch.log(out[:, :, :n].clamp_min(1e-8))
                loss = -(yt[:, :, :n] * logp).sum(dim=1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_sum += float(loss)
            if args.smoke and ep == 0:
                print(f"    第1轮 loss={loss_sum/max(1,len(train_idx)):.4f}  "
                      f"已耗时 {time.time()-t_start:.0f}s")

        ft_stats, ft_pick = evaluate(model, test_samples, torch)
        for t in ft_stats:
            tot_ft[t] += ft_stats[t]
        print(f"  折{k+1} 微调后: 拾取 {ft_pick}/{len(test_idx)}  "
              + "  ".join(f"±{t}:{ft_stats[t]}" for t in ft_stats))

    print("\n" + "=" * 62)
    print(f"总测试样本 {tot_n}   总耗时 {time.time()-t_start:.0f}s")
    print("%-12s %10s %10s" % ("容差", "零样本", "微调后"))
    for t in (0.1, 0.5, 2.0):
        print("%-12s %10s %10s" % (f"±{t} s", f"{tot_zero[t]}/{tot_n}", f"{tot_ft[t]}/{tot_n}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

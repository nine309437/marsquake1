# -*- coding: utf-8 -*-
"""E13：事件检测 + S-P 相对到时（绕开绝对到时不可达的问题）。

思路：
  绝对到时在单台火星数据上不可达（E1/E3/E5/E7 已证），
  但 S-P 差分走时是几十到几百秒的量级（v14 目录实测中位 264 s），
  容差可以放宽到 ±5-10 s，而且对整体时移不敏感。

  更关键：若 P 与 S 的绝对到时误差存在共性（同路径延迟、同一次时钟偏差），
  则**差值会比单个到时更稳定**。这一点可以直接测：
      比较 σ(S-P) 与 σ(P)、σ(S)。

防泄漏：
  不许用目录 Pg 去挑哪个拾取算 P。规则只用波形：
      最早的 P 拾取 → 其后第一个 S 拾取。
  S-P 再由这两个拾取算出，最后才与目录的 (Sg-Pg) 比较。

对照：
  同样长、同样 LMST 分布的**静窗**跑同一套流程，
  看「噪声也能凑出多少 S-P」，作为零假设基线。

用法：
  python code/e13_dt/relative_dt.py --limit 60
  python code/e13_dt/relative_dt.py
"""

import sys
import os
import csv
import glob
import argparse
from collections import defaultdict

import numpy as np
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import picking_lib as L  # noqa: E402

RAW = os.path.join(BASE, "data", "raw", "insight")
V14 = os.path.join(BASE, "data", "processed", "v14")

SR = 100.0
PRE = 20.0          # Pg 之前
POST = 40.0         # Sg 之后
MAX_WIN = 700.0     # 窗口上限（秒）
TH = 0.05
SOL = 88775.244
EPOCH = UTCDateTime("2018-11-26T05:00:00")


def lmst_hours(t):
    return ((t - EPOCH) / SOL % 1.0) * 24.0


def load_pairs(limit=0):
    """返回 [(eid, pg, sdp, path)]，sdp = Sg-Pg。"""
    arr = defaultdict(dict)
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] in ("Pg", "Sg"):
                try:
                    arr[r["event_id"]][r["phase"]] = UTCDateTime(r["time"])
                except Exception:
                    pass
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))

    out = []
    for eid, d in sorted(arr.items()):
        if "Pg" not in d or "Sg" not in d:
            continue
        pg, sdp = d["Pg"], float(d["Sg"] - d["Pg"])
        win = PRE + sdp + POST
        if win > MAX_WIN or sdp < 5:
            continue
        for p, t0, t1 in spans:
            if t0 <= pg - PRE and pg + sdp + POST <= t1:
                out.append((eid, pg, sdp, p))
                break
    return out[:limit] if limit else out


def _peaks(prob, sr, thr, min_gap_s=1.0):
    """在概率曲线上取峰，返回时间列表（相对 trace 起点，秒）。"""
    from scipy.signal import find_peaks
    idx, _ = find_peaks(prob, height=thr, distance=max(1, int(min_gap_s * sr)))
    return idx / sr


def pick_pair(st, model, thr=0.02):
    """只用波形规则：最早 P → 其后第一个 S。

    不用 classify：它的内部阈值在火星数据上太高（实测几乎不输出 S）。
    改为直接读 annotate 的三条概率曲线，自己做峰检测，阈值可控。
    """
    ann = model.annotate(st)
    sr = ann[0].stats.sampling_rate
    # 取最长的那条输出（多条时以首条为准亦可）
    p_tr = [t for t in ann if t.id.split(".")[-1].endswith("_P")]
    s_tr = [t for t in ann if t.id.split(".")[-1].endswith("_S")]
    if not p_tr or not s_tr:
        return None
    pp = np.asarray(p_tr[0].data, dtype=float)
    sp = np.asarray(s_tr[0].data, dtype=float)
    n = min(len(pp), len(sp))
    # annotate 会裁边，用输出自己的起点换算绝对时间
    t0 = p_tr[0].stats.starttime

    # 用「概率最高」而不是「最早」：
    # 长窗（S-P 可达数百秒）里噪声峰会很多，取最早等于随机挑噪声。
    # 规则仍是纯波形：先取 P 概率最高处，再取其**之后** S 概率最高处。
    from scipy.signal import find_peaks
    pi, pprop = find_peaks(pp[:n], height=thr, distance=int(1.0 * sr))
    si, sprop = find_peaks(sp[:n], height=thr, distance=int(1.0 * sr))
    if len(pi) == 0 or len(si) == 0:
        return None
    # P 峰按概率从高到低试，取第一个后面存在 S 峰的
    order_p = pi[np.argsort(-pprop["peak_heights"])]
    for pc in order_p:
        later = si[si > pc]
        if len(later) == 0:
            continue
        sc = later[np.argmax(sp[later])]
        return float((sc - pc) / sr), t0 + pc / sr, t0 + sc / sr
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="PhaseNet")
    ap.add_argument("--thr", type=float, default=0.02)
    args = ap.parse_args()

    import seisbench.models as sbm
    model = (sbm.PhaseNet.from_pretrained("instance") if args.model == "PhaseNet"
             else sbm.EQTransformer.from_pretrained("instance"))

    pairs = load_pairs(limit=args.limit)
    print(f"v14 中同时有 Pg 与 Sg 且数据覆盖的事件: {len(pairs)}")

    rows = []
    errs = []
    for i, (eid, pg, sdp, path) in enumerate(pairs, 1):
        try:
            st = L.prep(read(path).slice(pg - PRE, pg + sdp + POST))
        except Exception:
            continue
        if len(st) == 0 or st[0].stats.npts < 3001:
            continue
        r = pick_pair(st, model, thr=args.thr)
        if r is None:
            continue
        dt_pred, p_t, s_t = r
        err = dt_pred - sdp
        errs.append(err)
        rows.append({"event_id": eid, "sdp_catalog": round(sdp, 2),
                     "sdp_pred": round(dt_pred, 2), "err": round(err, 2),
                     "lmst": round(lmst_hours(pg), 1)})
        if i % 25 == 0:
            print(f"  {i}/{len(pairs)}  已得 {len(errs)} 个 S-P")

    if not errs:
        print("没有任何事件同时拾到 P 与 S")
        return 1
    e = np.array(errs)
    print(f"\n得到 S-P 的事件: {len(e)}")
    print(f"误差 |Δ(S-P)|：中位 {np.median(np.abs(e)):.1f} s   "
          f"均值 {np.abs(e).mean():.1f} s   最大 {np.abs(e).max():.1f} s")
    print("\n容差内命中：")
    n = len(e)
    for tol in (2, 5, 10, 20, 50):
        print(f"  ±{tol:>2} s : {int((np.abs(e) <= tol).sum())}/{n} "
              f"({100*np.mean(np.abs(e) <= tol):.1f}%)")

    print("\n相对误差 |Δ|/(S-P)：")
    rel = np.abs(e) / np.array([r["sdp_catalog"] for r in rows])
    for p in (50, 75, 90):
        print(f"  P{p}: {np.percentile(rel, p)*100:.1f}%")

    out = os.path.join(BASE, "data", "processed", "e13_sdp.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n明细: {out}")
    print("\n注：本轮只做事件，静窗零假设基线待下一步补（见 README）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""E17 / L4：标签语义检验 —— 模型认的起跳与 MQS 目录 Pg 是不是同一个时刻？

问题：若 MQS 的 Pg 标的是「慢发散波形的起始」，而模型认的是「能量峰」，
两者本就不同，那么此前 L3 的「失败」里有一部分是标签定义差异，不是能力不足。

做法：
  1. 对若干火星事件跑 PhaseNet（零样本，地球权重）；
  2. 取 P 概率曲线在 Pg±8 s 内的峰值位置，算相对目录 Pg 的偏移；
  3. 按峰值概率分层，看偏移是否随置信度变化；
  4. 检验偏移是否系统性地不为零（Wilcoxon 符号秩）。

判定：
  - 若中位偏移 |Δ| < 0.5 s 且不显著 → 标签定义一致，L3 的失败是真失败；
  - 若存在显著的系统偏移 → L3 的失败里含标签语义成分，需重新表述。

控制台只输出 ASCII。
"""

import os
import csv
import glob
import numpy as np
from scipy.stats import wilcoxon
from obspy import read, UTCDateTime

import logging
import warnings
warnings.filterwarnings("ignore")
logging.getLogger("seisbench").setLevel(logging.ERROR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "insight")
V14 = os.path.join(HERE, "data", "processed", "v14")
PROC = os.path.join(HERE, "data", "processed")
FIGS = os.path.join(HERE, "figs")

SR = 100.0
PRE, POST = 15.0, 15.0          # 窗口 Pg-15 .. Pg+15
NPTS = int((PRE + POST) * SR)   # 3000（PhaseNet 要 3001，补一个点）
QUIET_DT = 2 * 3600.0
NMAX = 100
SEARCH = 8.0                    # 在 Pg±8 s 内找峰值


def load_pg():
    out = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                out.setdefault(r["event_id"], UTCDateTime(r["time"]))
    return out


def spans():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        if len(h):
            out.append((p, min(t.stats.starttime for t in h),
                        max(t.stats.endtime for t in h)))
    return out


def load_window(path, t0):
    """读 Pg-15..Pg+15 的 3C，重采样到 100 Hz，逐道峰值归一化，补齐 3001 点。"""
    st = read(path, starttime=t0, endtime=t0 + PRE + POST)
    pick = {}
    for tr in st:
        k = {"U": "Z", "Z": "Z", "V": "N", "N": "N",
             "W": "E", "E": "E"}.get(tr.stats.channel[-1])
        if k is None:
            continue
        if k not in pick or tr.stats.npts > pick[k].stats.npts:
            pick[k] = tr
    if len(pick) < 3:
        return None
    data = []
    for k in ("Z", "N", "E"):
        tr = pick[k].copy()
        tr.detrend("demean")
        tr.detrend("linear")
        tr.data = tr.data.astype(np.float64)
        data.append(tr)
    # 统一长度后再重采样，避免各道长度不一致
    if not data:
        return None
    n = min(t.stats.npts for t in data)
    if n < int((PRE + POST) * 20 * 0.9):
        return None
    arr = []
    import scipy.signal as ss
    for tr in data:
        d = tr.data[:n]
        d = ss.resample(d, NPTS + 1)
        pk = np.max(np.abs(d))
        if pk > 0:
            d = d / pk
        arr.append(d)
    from obspy import Trace, Stream
    st_out = Stream()
    for comp, d in zip(("Z", "N", "E"), arr):
        tr = Trace(data=d.astype(np.float32))
        tr.stats.sampling_rate = SR
        tr.stats.channel = "BH" + comp
        tr.stats.network = "XB"
        tr.stats.station = "ELYSE"
        tr.stats.starttime = UTCDateTime(float(t0))
        st_out.append(tr)
    return st_out


def main():
    from seisbench.models import PhaseNet

    print("=== L4: catalogue Pg vs model probability peak ===")
    model = PhaseNet.from_pretrained("instance")

    pg = load_pg()
    sp = spans()
    cand = []
    for eid, t in sorted(pg.items()):
        for p, s, e in sp:
            if s <= t - PRE and t + POST <= e:
                cand.append((eid, t, p))
                break
    print("candidates:", len(cand))

    rows = []
    n_none = 0
    n_err = 0
    for eid, t, path in cand[:NMAX]:
        X = load_window(path, t - PRE)
        if X is None:
            n_none += 1
            continue
        try:
            ann = model.annotate(X)
            tr_p = ann.select(channel="PhaseNet_P")
            if len(tr_p) == 0:
                n_err += 1
                continue
            pP = np.asarray(tr_p[0].data, dtype=float)
            a0 = tr_p[0].stats.starttime
            sr_p = float(tr_p[0].stats.sampling_rate)
        except Exception as ex:
            n_err += 1
            if n_err <= 3:
                print("  annotate failed:", eid, type(ex).__name__, str(ex)[:80])
            continue
        # 用真实时间轴定位，自动吸收 annotate 的裁边偏移
        tt = a0.timestamp + np.arange(len(pP)) / sr_p
        m = (tt >= t.timestamp - SEARCH) & (tt <= t.timestamp + SEARCH)
        if int(np.sum(m)) < 10:
            n_none += 1
            continue
        seg = pP[m]
        idx = int(np.argmax(seg))
        offset = float(tt[m][idx] - t.timestamp)
        peak = float(seg[idx])
        # 目录时刻处的概率
        i_cat = int(np.argmin(np.abs(tt - t.timestamp)))
        rows.append(dict(eid=eid, peak=peak, offset=offset,
                         p_at_cat=float(pP[i_cat])))
        if len(rows) % 20 == 0:
            print("  ok", len(rows))

    print("window None:", n_none, " classify errors:", n_err)
    if not rows:
        print("no results")
        return 1

    off = np.array([r["offset"] for r in rows])
    pk = np.array([r["peak"] for r in rows])
    print("\nn = %d" % len(rows))
    print("peak probability: median %.4f  p90 %.4f  max %.4f"
          % (np.median(pk), np.percentile(pk, 90), np.max(pk)))
    print("offset (s): median %+.3f  IQR [%.3f, %.3f]"
          % (np.median(off), np.percentile(off, 25), np.percentile(off, 75)))

    # 分层：按峰值概率
    for name, mask in [("top 25% confident", pk >= np.percentile(pk, 75)),
                       ("bottom 25%", pk <= np.percentile(pk, 25))]:
        o = off[mask]
        if len(o) >= 5:
            print("  %-18s n=%2d  median %+.3f  |median| %.3f"
                  % (name, len(o), np.median(o), abs(np.median(o))))

    # 只用最可信的一批检验系统性偏移
    sel = pk >= np.percentile(pk, 75)
    o = off[sel]
    if len(o) >= 8 and np.any(o != 0):
        stat, pval = wilcoxon(o)
        print("\nWilcoxon (top-25%% confident, n=%d): p = %.4f" % (len(o), pval))
    else:
        pval = float("nan")
        print("\nnot enough confident picks for Wilcoxon")

    med = float(np.median(off))
    med_pk = float(np.median(pk))
    if med_pk < 0.05:
        # 模型基本不响应时，argmax 落在噪声上，偏移量没有解释意义
        verdict = ("MODEL DOES NOT FIRE (median peak prob %.4f < 0.05); "
                   "offset is NOT interpretable -- use the model-free "
                   "onset test (l4_onset_test.py) instead" % med_pk)
    elif abs(med) < 0.5 and (not np.isfinite(pval) or pval > 0.05):
        verdict = "labels consistent (|median offset| < 0.5 s, n.s.)"
    elif abs(med) >= 0.5 and np.isfinite(pval) and pval <= 0.05:
        verdict = "SYSTEMATIC OFFSET PRESENT -> label semantics differ"
    else:
        verdict = "INCONCLUSIVE (median offset not supported by test)"
    print("verdict:", verdict)

    with open(os.path.join(PROC, "e17_l4.csv"), "w", encoding="utf-8",
              newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["eid", "peak", "offset",
                                          "p_at_cat"])
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax[0].hist(off, bins=21, color="0.6", edgecolor="k", lw=0.4)
    ax[0].axvline(0, color="k", lw=1.0)
    ax[0].axvline(med, color="C3", lw=1.0, ls="--")
    ax[0].set_xlabel("model peak minus catalogue Pg (s)")
    ax[0].set_ylabel("events")
    ax[0].set_title("(a)  offset distribution (n=%d)" % len(rows),
                    fontsize=8, loc="left")
    ax[1].scatter(pk, off, s=12, facecolors="none", edgecolors="C0",
                  linewidths=0.7)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("P probability at peak")
    ax[1].set_ylabel("offset (s)")
    ax[1].set_title("(b)  does confidence explain the offset?",
                    fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_l4_offset.png"), dpi=200)
    print("saved figs/fig_l4_offset.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

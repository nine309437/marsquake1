# -*- coding: utf-8 -*-
"""E9b：LMST 匹配的静窗对照 —— 修正此前所有对照的系统性缺陷。

问题（2026-11-16 实测发现）：
  事件有 86% 落在 LMST 14–24 h（噪声较低），而此前的静窗是从全天随机抽的，
  混入了高噪声时段。于是出现「静窗能量反而高于事件窗」的不合理结果
  （1.5–4 Hz：静窗 1.27e-01 > 事件 9.47e-02；0.5–2 Hz：静窗 7.73e-02 > 事件 5.34e-02）。

  这不是信号问题，是**对照没匹配协变量**（LMST 就是混杂因子）。

做法：
  用拒绝采样，让静窗的 LMST 分布与事件一致（每个 1 h 箱按事件权重配比），
  然后重新比较各频带包络强度。若匹配后事件窗仍不高于静窗，才是真的「事件不可辨」。
"""

import sys
import os
import glob
from collections import defaultdict

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from obspy import read

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e8_mars2"))
import picking_lib as L  # noqa: E402
from nests_diurnal import load_events, lmst_hours  # noqa: E402

BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
NPTS = int((BEFORE + AFTER) * SR)
PG = int(BEFORE * SR)
HALF = 250
BANDS = [(0.5, 2.0), (1.5, 4.0), (2.2, 2.6)]


def bandpass(x, lo, hi):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def env_mean(x):
    e = np.abs(hilbert(x))
    k = int(0.5 * SR)
    if k > 1:
        e = np.convolve(e, np.ones(k) / k, mode="same")
    return float(np.mean(e[PG - HALF: PG + HALF]))


def event_envelopes(events, bands):
    out = {b: [] for b in bands}
    lmst = []
    for eid, t, path in events:
        try:
            st = L.prep(read(path).slice(t - BEFORE, t + AFTER))
        except Exception:
            continue
        if len(st) == 0 or st[0].stats.npts < NPTS - 5:
            continue
        z = st.select(component="Z")[0].data.astype(float)[:NPTS]
        if len(z) < NPTS - 5:
            continue
        for b in bands:
            out[b].append(env_mean(bandpass(z, *b)))
        lmst.append(lmst_hours(t))
    return out, np.array(lmst)


def quiet_matched(events, lmst_target, bands, n_target=200, seed=7):
    """按事件 LMST 分布配比抽静窗。"""
    rng = np.random.RandomState(seed)
    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    evt_t = np.array([t.timestamp for _, t, _ in events])
    # 目标：每小时箱按事件数配权重
    hist = np.histogram(lmst_target, bins=np.arange(0, 25, 1))[0].astype(float)
    w = hist / hist.sum()
    out = {b: [] for b in bands}
    got = 0
    tries = 0
    while got < n_target and tries < 20000:
        tries += 1
        p = files[rng.randint(len(files))]
        try:
            h = read(p, headonly=True)
        except Exception:
            continue
        t0, t1 = min(x.stats.starttime for x in h), max(x.stats.endtime for x in h)
        t = t0 + rng.uniform(300, max(400, (t1 - t0) - 300))
        if np.min(np.abs(evt_t - t.timestamp)) < 300:
            continue
        hr = lmst_hours(t)
        b = int(hr) % 24
        if rng.rand() > w[b] * 24:      # 按目标权重配比
            continue
        try:
            st = L.prep(read(p).slice(t, t + (BEFORE + AFTER)))
        except Exception:
            continue
        if len(st) == 0 or st[0].stats.npts < NPTS - 5:
            continue
        z = st.select(component="Z")[0].data.astype(float)[:NPTS]
        if len(z) < NPTS - 5:
            continue
        # 静窗没有 Pg，用窗中心作为统计中点
        for bb in bands:
            out[bb].append(env_mean(bandpass(z, *bb)))
        got += 1
    return out, got


def main():
    events = load_events()
    print(f"事件 {len(events)}")
    E, lmst_e = event_envelopes(events, BANDS)
    print(f"成功事件 {len(lmst_e)}")
    print("事件 LMST 中位 %.1f h" % np.median(lmst_e))

    print("\n抽取 LMST 匹配的静窗…")
    Q, nq = quiet_matched(events, lmst_e, BANDS, n_target=200)
    print(f"静窗 {nq} 个（LMST 已按事件分布配比）")

    print("\n%-14s %14s %14s %10s" % ("频带", "事件包络中位", "静窗包络中位", "事件/静窗"))
    for b in BANDS:
        e = np.array(E[b]); q = np.array(Q[b])
        if len(e) == 0 or len(q) == 0:
            print("%-14s 数据不足" % ("%g-%g" % b))
            continue
        me, mq = np.median(e), np.median(q)
        print("%-14s %14.4e %14.4e %10.2f"
              % ("%g-%g Hz" % b, me, mq, me / max(mq, 1e-30)))

    print("\n判读：比值 > 2 才算事件窗明显更强；")
    print("      若接近 1，说明按 LMST 匹配后事件与噪声在包络强度上不可分。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

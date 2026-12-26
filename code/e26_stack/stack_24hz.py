# -*- coding: utf-8 -*-
"""E26（路径三变体）：按 2.4 Hz 选事件，再用 0.5–2 Hz 波形叠加，看是否相干。

规则（避免循环论证）：
  - 选择用 2.2–2.6 Hz 包络比 r24（与 E25 同标准）；
  - 检验用 0.5–2 Hz 波形（不同频带），以 Pg 为中心 ±2.5 s，避开 E7 记录的窗口边缘伪影；
  - 零假设：从全部 608 事件中随机抽同数量（150）叠加 1000 次；
  - 对照：按 r24 选最低的 150 个、以及随机 150 个。
统计量：叠加大小的窗内最大值；z = (观测 − 随机均值) / 随机标准差。
另做二等分相干：前 75 与后 75 的叠加波形在 lag 0 的相关系数。
"""

import os
import sys
import csv
import glob
import numpy as np
from obspy import read, UTCDateTime
from scipy.signal import butter, filtfilt, hilbert

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
V14 = os.path.join(BASE, "data", "processed", "v14")
OUT = os.path.join(BASE, "data", "processed", "e26_stack.txt")
LOG = OUT
SR = 20.0
BEFORE, AFTER = 20.0, 40.0
HALF = 2.5          # 以 Pg 为中心 ±2.5 s
K = 150
NNULL = 1000


def band(x, lo, hi):
    ny = SR / 2
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def main():
    pg = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h),
                      max(t.stats.endtime for t in h)))

    def pick(t):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                return p
        return None

    half = int(HALF * SR)
    segs, r24s, ids = [], [], []
    for eid, t in sorted(pg.items()):
        p = pick(t)
        if p is None:
            continue
        st = read(p).slice(t - BEFORE, t + AFTER).copy()
        st.merge(method=1, fill_value=0)
        z = st.select(component="U")
        if not z:
            continue
        x = np.asarray(z[0].data, dtype=float)
        if len(x) < int(60 * SR) - 5:
            continue
        y = band(x, 0.5, 2.0)
        n = band(x, 2.2, 2.6)
        e24 = np.abs(hilbert(n))
        pre = np.mean(e24[:int(15 * SR)])
        post = np.mean(e24[int(20 * SR):])
        r24s.append(float(post / max(pre, 1e-12)))
        i = int(BEFORE * SR)
        seg = y[i - half:i + half]
        if len(seg) < 2 * half:
            continue
        prestd = np.std(y[int(15 * SR):i])
        segs.append(seg / max(prestd, 1e-9))
        ids.append(eid)
    X = np.stack(segs)
    r = np.array(r24s)
    print("events", X.shape, "r24 range %.2f..%.2f" % (r.min(), r.max()))

    def stat(idx):
        s = X[idx].mean(0)
        return float(np.max(np.abs(s)))

    order = np.argsort(-r)
    top = order[:K]
    bot = order[-K:]
    obs = stat(top)
    rng = np.random.RandomState(11)
    null = np.array([stat(rng.choice(len(X), K, replace=False))
                     for _ in range(NNULL)])
    ztop = (obs - null.mean()) / max(null.std(), 1e-12)
    obs_b = stat(bot)
    zbot = (obs_b - null.mean()) / max(null.std(), 1e-12)
    obs_r = stat(rng.choice(len(X), K, replace=False))
    # 二等分
    a, b = top[:K // 2], top[K // 2:]
    sa, sb = X[a].mean(0), X[b].mean(0)
    cc = float(np.corrcoef(sa, sb)[0, 1])
    lines = [
        "events=%d  K=%d  band 0.5-2 Hz  half=%.1fs" % (len(X), K, HALF),
        "top-r24  stack max=%.3f  null mean=%.3f sd=%.3f  z=%+.2f"
        % (obs, null.mean(), null.std(), ztop),
        "bottom-r24 stack max=%.3f  z=%+.2f" % (obs_b, zbot),
        "random-150 stack max=%.3f" % obs_r,
        "split-half corr(top-r24)=%.3f" % cc,
        "r24 分位: 50%%=%.2f 90%%=%.2f" % (np.percentile(r, 50), np.percentile(r, 90)),
    ]
    txt = "\n".join(lines)
    open(OUT, "w", encoding="utf-8", newline="\n").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

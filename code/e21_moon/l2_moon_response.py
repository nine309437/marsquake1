# -*- coding: utf-8 -*-
"""E21 之二：在公开的阿波罗连续波形上量 PhaseNet 的响应（L2 只做“响应统计”）。

预处理（必须做，否则测的是掉点而不是地震）：
  1. -1 视为缺失，线性插值；
  2. 单点掉点：|x - 中值滤波| > 30 counts 的孤立样本用中值替换；
  3. 去中值、0.5–3 Hz 带通、重采样到 100 Hz、逐道归一化。

统计量：每个 60 s 窗的 P/S 最大概率、P 峰时刻；用于回答“公开产品上模型是否有响应”，
不能替代有标注的 L2/L3 定级（本批数据无事件目录、无到时标注）。
"""

import os
import sys
import csv
import glob
import numpy as np
from obspy import Stream, read
from scipy.signal import medfilt

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "moon", "pds")
OUT = os.path.join(HERE, "data", "processed", "e21_l2_moon_response.csv")
LOG = os.path.join(HERE, "data", "processed", "e21_l2.log")
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def load3c(day_tag):
    """day_tag 形如 1971.035；返回按 Z/N/E 排列的 Stream。"""
    out = []
    for ch, tag in (("MHZ", "Z"), ("MH1", "N"), ("MH2", "E")):
        fs = glob.glob(os.path.join(RAW, "xa.s12.00.%s.%s.0.mseed"
                                    % (ch.lower(), day_tag)))
        if not fs:
            return None
        tr = read(fs[0])[0].copy()
        d = np.asarray(tr.data, dtype=float)
        bad = d == -1
        if bad.all():
            return None
        if bad.any():
            d[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), d[~bad])
        # 单点掉点：与 5 点中值差异过大者替换
        med = medfilt(d, 5)
        spike = np.abs(d - med) > 30
        if spike.any():
            d[spike] = med[spike]
        d = d - np.median(d)
        tr.data = d
        tr.stats.channel = "HH" + tag
        tr.detrend("demean")
        out.append(tr)
    st = Stream(out)
    st.merge(method=1, fill_value=0)
    return st


def prep(st):
    out = st.copy()
    for tr in out:
        tr.detrend("demean")
        if abs(tr.stats.sampling_rate - 100.0) > 1e-9:
            tr.resample(100.0)
        tr.filter("bandpass", freqmin=0.5, freqmax=3.0, corners=4,
                  zerophase=True)
        peak = float(np.max(np.abs(tr.data)))
        if peak > 0:
            tr.data = (tr.data / peak).astype(tr.data.dtype)
    return out


def main():
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("original")
    days = sys.argv[1:] or ["1971.152", "1971.210", "1972.121"]
    rows = []
    for tag in days:
        st = load3c(tag)
        if st is None:
            log("%s: 3C 缺失" % tag)
            continue
        st = prep(st)
        fs = st[0].stats.sampling_rate
        n = min(tr.stats.npts for tr in st)
        w = int(60 * fs)
        nw = n // w
        # 均匀抽 20 个窗（全天铺开），避开文件首尾
        idxs = np.linspace(0, nw - 1, min(20, nw)).astype(int)
        for k in idxs:
            cut = st.copy().trim(st[0].stats.starttime + k * w / fs,
                                 st[0].stats.starttime + (k + 1) * w / fs)
            ann = model.annotate(cut)
            probs = ann.select(channel="*_P")[0].data
            sprobs = ann.select(channel="*_S")[0].data
            pmax = float(np.max(probs))
            smax = float(np.max(sprobs))
            rows.append(dict(day=tag, win=k, t=float(k * w / fs),
                             pmax=pmax, smax=smax))
        arr = np.array([r["pmax"] for r in rows if r["day"] == tag])
        log("%s: n=%d  median pmax=%.4f  p90=%.4f  max=%.4f  #>0.1=%d"
            % (tag, len(arr), float(np.median(arr)),
               float(np.percentile(arr, 90)), float(arr.max()),
               int((arr > 0.1).sum())))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["day", "win", "t", "pmax", "smax"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v)
                        for k, v in r.items()})
    log("rows=%d -> %s" % (len(rows), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

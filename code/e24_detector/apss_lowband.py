# -*- coding: utf-8 -*-
"""管线一（换指标）：0.02–0.3 Hz 宽带地震 vs 气压的相干，作为"风致倾斜"标志。

与上一版的区别：不再用 2.4 Hz 包络（那与倾斜隔 1–2 个数量级），
直接比较低频地震道（倾斜通道）与气压的相干。

输入：data/processed/apss_coherence.csv 中已有气压结果的窗（47 个）
输出：data/processed/apss_lowband.csv、figs/apss_lowband.png|.pdf
"""

import os
import sys
import csv
import numpy as np
from obspy import read, UTCDateTime
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from apss_range import fetch_rows, sol_of

BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
RAW = os.path.join(BASE, "data", "raw", "insight")
IN_CSV = os.path.join(PROC, "apss_coherence.csv")
OUT = os.path.join(PROC, "apss_lowband.csv")
FS_S, FS_P = 20.0, 10.0


def lowband_coherence(t0, file, comp="U"):
    st = read(os.path.join(RAW, file)); st.merge(method=1, fill_value="interpolate")
    seg = st.slice(t0, t0 + 61, nearest_sample=True)
    tr = seg.select(component=comp)
    if not len(tr):
        return None
    x = np.asarray(tr[0].data, dtype=np.float64)
    sos = signal.butter(4, [0.02, 0.3], btype="bandpass", fs=FS_S, output="sos")
    xb = signal.sosfiltfilt(sos, x)
    ts = float(tr[0].stats.starttime.timestamp)

    sol = sol_of(ts)
    w = fetch_rows(sol, ts - 2, ts + 63) or fetch_rows(sol + 1, ts - 2, ts + 63)
    if w is None:
        return None, ts
    tp = np.array([a[0] for a in w]); pv = np.array([a[1] for a in w])

    lo = max(ts, tp[0]); hi = min(ts + len(xb) / FS_S, tp[-1])
    grid = np.arange(lo, hi, 1.0 / FS_P)
    if len(grid) < 40:
        return None, ts
    s = np.interp(grid, ts + np.arange(len(xb)) / FS_S, xb)
    p = np.interp(grid, tp, pv)
    p = signal.detrend(p)

    nper = int(min(256, len(grid) // 2))
    f, C = signal.coherence(s - s.mean(), p - p.mean(), fs=FS_P, nperseg=nper)
    m = (f >= 0.03) & (f <= 0.3)
    return (float(np.mean(C[m])) if m.any() else None), ts


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    rows = [r for r in csv.DictReader(open(IN_CSV, encoding="utf-8")) if r["coherence"].strip()]
    print("复用 %d 个已有气压结果的窗" % len(rows), flush=True)

    out = []
    for i, r in enumerate(rows):
        t0 = UTCDateTime(r["t0_iso"])
        coh, ts = lowband_coherence(t0, r["file"])
        out.append((r["kind"], r["p_event"], r["file"], r["t0_iso"],
                    "" if coh is None else "%.4f" % coh))
        if (i + 1) % 5 == 0:
            print("  %d/%d" % (i + 1, len(rows)), flush=True)

    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["kind", "p_event", "file", "t0_iso", "lowband_coherence"])
        w.writerows(out)

    pos = [float(o[4]) for o in out if o[0] == "pos" and o[4]]
    fa = [float(o[4]) for o in out if o[0] == "fa" and o[4]]
    print("事件 n=%d 中位 %.3f | 虚警 n=%d 中位 %.3f"
          % (len(pos), np.median(pos) if pos else -1, len(fa), np.median(fa) if fa else -1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()


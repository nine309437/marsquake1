# -*- coding: utf-8 -*-
"""气压相干的正对照：挑测试集里最强低频（风主导）的 10 个静窗，算同样的相干。

目的：如果"风窗"的相干也只有 0.3–0.4，说明指标本身不敏感，
      那么"虚警窗不相干"不能作为否决失败的理由；反之则说明指标有效。

输出：data/processed/apss_coherence_control.csv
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
from apss_coherence import env_from_file, coherence, RAW, PROC

IN_CSV = os.path.join(PROC, "e24_located_windows.csv")
OUT = os.path.join(PROC, "apss_coherence_control.csv")
DS = os.path.join(PROC, "e24_ds.npz")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    rows = [r for r in csv.DictReader(open(IN_CSV, encoding="utf-8")) if float(r["r"]) > 0.99]
    rows = [r for r in rows if r["kind"] == "fa"]
    print("虚警窗 %d 个，按低频能量挑最强的 10 个" % len(rows), flush=True)

    scored = []
    for r in rows:
        t0 = UTCDateTime(r["t0_iso"])
        st = read(os.path.join(RAW, r["file"])); st.merge(method=1, fill_value="interpolate")
        seg = st.slice(t0, t0 + 60, nearest_sample=True)
        tr = seg.select(component="U")[0]
        x = np.asarray(tr.data, dtype=np.float64)
        sos = signal.butter(4, [0.02, 0.2], btype="bandpass", fs=20.0, output="sos")
        lf = np.sqrt(np.mean(signal.sosfiltfilt(sos, x) ** 2))
        scored.append((lf, r))
    scored.sort(key=lambda z: -z[0])

    out = []
    for lf, r in scored[:10]:
        t0 = UTCDateTime(r["t0_iso"])
        env, st0 = env_from_file(r["file"], t0)
        ts = float(st0.timestamp)
        sol = sol_of(ts)
        w = fetch_rows(sol, ts - 2, ts + 63) or fetch_rows(sol + 1, ts - 2, ts + 63)
        if w is None:
            out.append((r["file"], r["t0_iso"], "%.3f" % lf, ""))
            print("  无气压 %s" % r["t0_iso"], flush=True)
            continue
        tp = np.array([x[0] for x in w]); pv = np.array([x[1] for x in w])
        coh = coherence(ts, env, tp, pv)
        out.append((r["file"], r["t0_iso"], "%.3f" % lf, "" if coh is None else "%.4f" % coh))
        print("  LF=%.3f 相干=%s" % (lf, out[-1][3]), flush=True)

    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["file", "t0_iso", "lf_rms", "coherence"])
        w.writerows(out)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

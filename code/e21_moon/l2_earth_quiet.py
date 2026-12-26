# -*- coding: utf-8 -*-
"""E21 之三：地球“静窗”在同一月球接口下的 PhaseNet 假阳性基线。

用途：月球静日的响应（中位 pmax ≈0.07）只有和同接口的地球静窗比，才知道
“0.07 算高还是低”。取 PASC 一段无事件的小时波形，按同样的 6.625 Hz + 0.3–3 Hz
接口处理后滑 60 s 窗，报 pmax 分布。
"""

import os
import sys
import csv
import numpy as np
from obspy import Stream, UTCDateTime

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, "code", "e1"))
import picking_lib as L          # noqa: E402

OUT = os.path.join(HERE, "data", "processed", "e21_l2_earth_quiet.csv")
LOG = os.path.join(HERE, "data", "processed", "e21_l2_earthquiet.log")
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def main():
    import seisbench.models as sbm
    from obspy.clients.fdsn import Client
    model = sbm.PhaseNet.from_pretrained("original")
    cli = Client("EARTHSCOPE", timeout=180)
    # 2020-02-01 00:00 起 1 小时，PASC 无 M>=4 事件（取 2020 年平静时段）
    t0 = UTCDateTime("2020-02-01T00:00:00")
    st = cli.get_waveforms("CI", "PASC", "*", "HH?", t0, t0 + 3600)
    st.merge(method=1, fill_value=0)
    st = L.rename_zne(st)
    rows = []
    for tr in st:
        tr.detrend("demean")
        tr.resample(6.625)
        tr.resample(100.0)
        tr.filter("bandpass", freqmin=0.3, freqmax=3.0, corners=4,
                  zerophase=True)
        peak = float(np.max(np.abs(tr.data)))
        if peak > 0:
            tr.data = (tr.data / peak).astype(tr.data.dtype)
    fs = 100.0
    n = min(tr.stats.npts for tr in st)
    w = int(60 * fs)
    nw = n // w
    idxs = np.linspace(0, nw - 1, min(20, nw)).astype(int)
    for k in idxs:
        a = st[0].stats.starttime + k * w / fs
        cut = st.copy().trim(a, a + 60)
        ann = model.annotate(cut)
        pmax = float(np.max(ann.select(channel="*_P")[0].data))
        rows.append((int(k), pmax))
    arr = np.array([r[1] for r in rows])
    log("earth quiet: n=%d median=%.4f p90=%.4f max=%.4f #>0.1=%d"
        % (len(arr), float(np.median(arr)), float(np.percentile(arr, 90)),
           float(arr.max()), int((arr > 0.1).sum())))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("win,pmax\n")
        for k, p in rows:
            f.write("%d,%.5f\n" % (k, p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

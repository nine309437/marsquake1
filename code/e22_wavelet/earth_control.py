# -*- coding: utf-8 -*-
"""E22 正对照：同一小波链作用在地球事件上，是否仍能拾取。

做法：PASC 事件 → 降采样到 20 Hz 再插值回 100 Hz（与火星同为 20 Hz 标准）
     → 三种处理（A noop / B 小波阈值 / C 0.5–2 Hz 带通）→ PhaseNet → 与 ak135 P 比。
若 B 在地球上仍能拾取、在火星上却把峰推到后段，则“小波去噪放大尾波”是火星特有的失败模式。
"""

import os
import sys
import csv
import numpy as np
from obspy import Stream

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
sys.path.insert(0, os.path.join(BASE, "code", "e2"))
sys.path.insert(0, os.path.join(BASE, "code", "e22_wavelet"))
import picking_lib as L          # noqa: E402
import e2_degradation as E2      # noqa: E402
import run_wavelet as RW         # noqa: E402

OUT = os.path.join(BASE, "data", "processed", "e22_earth_control.csv")
LOG = os.path.join(BASE, "data", "processed", "e22_earth_control.log")


def mars_rate(st):
    out = st.copy()
    for tr in out:
        tr.resample(20.0)
        tr.resample(100.0)
    return out


def main():
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("original")
    events, net, sta = E2.fetch_earth(40, os.path.join(BASE, "data", "processed", "e2_earth_events_scedc40.csv"))
    events = [e for e in events if e["mag"] >= 3.5][:8]
    rows = []
    for i, ev in enumerate(events):
        try:
            st = E2.fetch_waveform(net, sta, ev["time"])
        except Exception:
            continue
        st = L.rename_zne(st.select(component="Z") +
                          st.select(component="N") + st.select(component="E"))
        st.merge(method=1, fill_value=0)
        st.trim(ev["time"] - 20, ev["time"] + 40)
        st = mars_rate(st)
        rec = {"i": i}
        for name, fn in (("A", lambda s: s),
                         ("B", RW.wavelet_denoise),
                         ("C", lambda s: RW.bandpass(s, 0.5, 2.0))):
            s = L.prep(fn(st.copy()))
            p, d = RW.p_pick(s, model, ev["time"])
            rec["p_" + name] = p
            rec["d_" + name] = d
        rows.append(rec)
        print("ev%02d A %.2fs B %.2fs C %.2fs" % (i, rec["d_A"], rec["d_B"], rec["d_C"]),
              flush=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in r.items()})
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        for name in "ABC":
            d = np.array([r["d_" + name] for r in rows], dtype=float)
            f.write("%s: n=%d median|dP|=%.2fs ±0.5s %d ±2s %d  Pmax中位=%.3f\n"
                    % (name, len(d), float(np.median(np.abs(d))),
                       int((np.abs(d) <= 0.5).sum()), int((np.abs(d) <= 2).sum()),
                       float(np.median([r["p_" + name] for r in rows]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# -*- coding: utf-8 -*-
"""E21 之一：月球接口把地球事件“改造”后，PhaseNet 还能不能拾取（L1 正对照）。

接口定义（取自 PDS 的 Apollo 连续波形实测）：
  - 采样率 6.625 Hz（Nyquist 3.3 Hz），单台三通道；
  - 通道带宽取 0.3–3.0 Hz（MHZ 的有效带，保守取 3 Hz 上限）；
  - 计数器只有 ~10 bit，量化步长 1 count（此处不复刻量化，只复刻采样与带宽，
    量化影响单独在报告中说明）。

两条链：
  A 地球原生：100 Hz，无带通（正对照）
  B 月球接口：100 → 6.625 → 100 Hz，0.3–3.0 Hz 带通

判据沿用 E2：以 ak135 的 P 到时为准，±2 s 内命中算成功；同时报最大 P 概率。
"""

import os
import sys
import csv
import numpy as np
from obspy import Stream, Trace, UTCDateTime

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, "code", "e1"))
sys.path.insert(0, os.path.join(HERE, "code", "e2"))
import picking_lib as L          # noqa: E402
import e2_degradation as E2      # noqa: E402

OUT = os.path.join(HERE, "data", "processed", "e21_l1_earth_moonif.csv")
LOG = os.path.join(HERE, "data", "processed", "e21_l1.log")
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def resample_via(st, fs_mid=6.625, fs_out=100.0):
    out = st.copy()
    for tr in out:
        tr.resample(fs_mid)
        tr.resample(fs_out)
    return out


def moon_iface(st):
    out = resample_via(st)
    out.detrend("demean")
    out.filter("bandpass", freqmin=0.3, freqmax=3.0, corners=4,
               zerophase=True)
    return out


def p_probs(st, model, t_p, fs=100.0):
    """返回 (最大 P 概率, 距 t_p 最近的峰到时差绝对值)。"""
    st = st.copy()
    for tr in st:
        tr.stats.sampling_rate = fs
        tr.detrend("demean")
        peak = float(np.max(np.abs(tr.data))) if tr.stats.npts else 0.0
        if peak > 0:
            tr.data = (tr.data / peak).astype(tr.data.dtype)
    ann = model.annotate(st)
    p = ann.select(channel="*_P")[0]
    prob = np.asarray(p.data, dtype=float)
    t0 = p.stats.starttime
    pmax = float(prob.max())
    # 概率峰时刻（相对 t_p）
    ipk = int(np.argmax(prob))
    tpk = t0 + ipk / fs
    return pmax, abs(float(tpk - t_p))


def main():
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("original")
    events, net, sta = E2.fetch_earth(40, os.path.join(HERE, "data", "processed", "e2_earth_events_scedc40.csv"))
    events = [e for e in events if e["mag"] >= 3.5][:10]
    log("events=%d station=%s.%s" % (len(events), net, sta))
    rows = []
    for i, ev in enumerate(events):
        try:
            st = E2.fetch_waveform(net, sta, ev["time"])
        except Exception as e:
            log("ev%02d fetch fail %s" % (i, str(e)[:60]))
            continue
        st = L.rename_zne(st.select(component="Z") +
                          st.select(component="N") + st.select(component="E"))
        st.merge(method=1, fill_value=0)
        st.trim(ev["time"] - 20, ev["time"] + 60)
        # A 原生
        a = L.prep(st.copy())
        pa, da = p_probs(a, model, ev["time"])
        # B 月球接口
        b = L.prep(moon_iface(st.copy()))
        pb, db = p_probs(b, model, ev["time"])
        rows.append(dict(i=i, mag=ev["mag"], dist=ev["dist_km"],
                         pA=pa, dA=da, pB=pb, dB=db))
        log("ev%02d M%.1f d=%.0fkm  A p=%.3f |dt|=%.1fs  B p=%.3f |dt|=%.1fs"
            % (i, ev["mag"], ev["dist_km"], pa, da, pb, db))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["i", "mag", "dist", "pA", "dA", "pB", "dB"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items()})
    for tag, key, dk in (("A 原生", "pA", "dA"), ("B 月球接口", "pB", "dB")):
        p = np.array([r[key] for r in rows])
        d = np.array([r[dk] for r in rows])
        log("%s: n=%d hit(+-2s)=%d  median pmax=%.3f  median |dt|=%.1fs"
            % (tag, len(rows), int((d <= 2).sum()), float(np.median(p)),
               float(np.median(d))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


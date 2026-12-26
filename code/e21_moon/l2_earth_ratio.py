# -*- coding: utf-8 -*-
"""E21 之六：地球事件在同一月球接口下的 L2/L3 基线（后/前概率比与 dP）。

与月球事件用同一套标准：0.5–3 Hz 与 1–3 Hz 两条带，窗口 [P-50, P+100]，
post/pre 取 [P, P+30] / [P-40, P-10]，dP 取 P 概率峰相对 ak135 P。
"""

import os
import sys
import csv
import numpy as np

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, "code", "e1"))
sys.path.insert(0, os.path.join(HERE, "code", "e2"))
import picking_lib as L          # noqa: E402
import e2_degradation as E2      # noqa: E402

OUT = os.path.join(HERE, "data", "processed", "e21_l2_earth_ratio.csv")
LOG = os.path.join(HERE, "data", "processed", "e21_l2_earth_ratio.log")
BANDS = {"main": (0.5, 3.0), "robust": (1.0, 3.0)}
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def prep(st, band):
    out = st.copy()
    for tr in out:
        tr.detrend("demean")
        tr.resample(6.625)
        tr.resample(100.0)
        tr.filter("bandpass", freqmin=band[0], freqmax=band[1], corners=4,
                  zerophase=True)
        peak = float(np.max(np.abs(tr.data)))
        if peak > 0:
            tr.data = (tr.data / peak).astype(tr.data.dtype)
    return out


def main():
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("original")
    events, net, sta = E2.fetch_earth(40, os.path.join(HERE, "data", "processed", "e2_earth_events_scedc40.csv"))
    events = [e for e in events if e["mag"] >= 3.5][:8]
    rows = []
    for i, ev in enumerate(events):
        try:
            st = E2.fetch_waveform(net, sta, ev["time"])
        except Exception as e:
            log("ev%02d 取数失败 %s" % (i, str(e)[:50]))
            continue
        st = L.rename_zne(st.select(component="Z") +
                          st.select(component="N") + st.select(component="E"))
        st.merge(method=1, fill_value=0)
        rec = dict(i=i)
        for name, band in BANDS.items():
            cut = prep(st, band).trim(ev["time"] - 50, ev["time"] + 100)
            if any(tr.stats.npts < 30 * 100 for tr in cut):
                continue
            ann = model.annotate(cut)
            p = ann.select(channel="*_P")[0]
            pp = p.data
            rel = np.arange(len(pp)) / 100.0 + float(p.stats.starttime - ev["time"])
            post = pp[(rel >= 0) & (rel <= 30)]
            pre = pp[(rel >= -40) & (rel <= -10)]
            ipk = int(np.argmax(pp))
            rec[name + "_dp"] = float(rel[ipk])
            rec[name + "_ratio"] = float(np.mean(post) / max(np.mean(pre), 1e-6))
            rec[name + "_pmax"] = float(pp.max())
        rows.append(rec)
        log("ev%02d M%.1f  main dP=%+.1fs ratio=%.1f | robust dP=%+.1fs ratio=%.1f"
            % (i, ev["mag"], rec.get("main_dp", float("nan")),
               rec.get("main_ratio", float("nan")),
               rec.get("robust_dp", float("nan")),
               rec.get("robust_ratio", float("nan"))))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in r.items()})
    for name in ("main", "robust"):
        dp = np.array([r[name + "_dp"] for r in rows])
        rt = np.array([r[name + "_ratio"] for r in rows])
        log("%s: n=%d  median dP=%+.1fs  |dP|<=2s %d/%d   median ratio=%.1f"
            % (name, len(dp), float(np.median(dp)),
               int((np.abs(dp) <= 2).sum()), len(dp), float(np.median(rt))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


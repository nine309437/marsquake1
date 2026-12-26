# -*- coding: utf-8 -*-
"""E21 之五（v2）：有标注的月球事件上做 L2 检出 / L3 到时小样本对照。

数据：PDS 连续波形（S12 MHZ/MH1/MH2）+ Nakamura(1983) 浅月震目录（S12 的 P/S 到时）。
标准：
  L2  检出：事件后窗 [P, P+30 s] 的平均 P 概率 / 事件前窗 [P-40, P-10 s] 的平均 P 概率
  L3  到时：P 概率峰相对目录 P 的偏差；±2/±5/±10 s 命中数
同时给两条频带（0.5–3 Hz 主频带、1–3 Hz 稳健性），避免单频带结论。
"""

import os
import csv
import numpy as np
import urllib.request
from obspy import read, Stream, UTCDateTime
from scipy.signal import medfilt

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "moon", "pds")
CAT = os.path.join(HERE, "data", "processed", "e21_moon_sm_events.csv")
OUT = os.path.join(HERE, "data", "processed", "e21_moon_sm_picks.csv")
LOG = os.path.join(HERE, "data", "processed", "e21_moon_sm_picks.log")
BASE = ("https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-apollo_pse/"
        "data/xa/continuous_waveform/s%02d/%d/%03d/")
BANDS = {"main": (0.5, 3.0), "robust": (1.0, 3.0)}
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def load_day(sta, year, doy):
    st = Stream()
    for ch in ("mhz", "mh1", "mh2"):
        fn = "xa.s%02d.00.%s.%d.%03d.0.mseed" % (sta, ch, year, doy)
        p = os.path.join(RAW, fn)
        if not os.path.exists(p):
            urllib.request.urlretrieve(BASE % (sta, year, doy) + fn, p)
        tr = read(p)[0].copy()
        d = np.asarray(tr.data, dtype=float)
        bad = d == -1
        if bad.all():
            return None
        if bad.any():
            d[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), d[~bad])
        med = medfilt(d, 5)
        d[np.abs(d - med) > 40] = med[np.abs(d - med) > 40]
        tr.data = d - np.median(d)
        st += tr
    st.merge(method=1, fill_value=0)
    return st


def prep_cut(st, t_p, band):
    st = st.copy().trim(t_p - 50, t_p + 100)
    if any(tr.stats.npts < 30 * tr.stats.sampling_rate for tr in st):
        return None
    for tr in st:
        tr.detrend("demean")
        tr.resample(100.0)
        tr.filter("bandpass", freqmin=band[0], freqmax=band[1], corners=4,
                  zerophase=True)
        peak = float(np.max(np.abs(tr.data)))
        if peak > 0:
            tr.data = (tr.data / peak).astype(tr.data.dtype)
    return st


def run(model, ev):
    t_p = UTCDateTime(ev["t_p"])
    t_s = UTCDateTime(ev["t_s"]) if ev["t_s"] else None
    st0 = load_day(int(ev["station"]), t_p.year, t_p.julday)
    if st0 is None:
        return None
    out = {}
    for name, band in BANDS.items():
        cut = prep_cut(st0, t_p, band)
        if cut is None:
            return None
        ann = model.annotate(cut)
        p = ann.select(channel="*_P")[0]
        pp = p.data
        t0 = p.stats.starttime
        fs = 100.0
        rel = np.arange(len(pp)) / fs + float(t0 - t_p)   # 相对目录 P 的时间轴
        post = pp[(rel >= 0) & (rel <= 30)]
        pre = pp[(rel >= -40) & (rel <= -10)]
        ipk = int(np.argmax(pp))
        out[name] = dict(pmax=float(pp.max()),
                         dp=float(rel[ipk]),
                         ratio=float(np.mean(post) / max(np.mean(pre), 1e-6)),
                         post=float(np.mean(post)), pre=float(np.mean(pre)))
    return out


def main():
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("original")
    evs = list(csv.DictReader(open(CAT, encoding="utf-8")))
    rows = []
    for k, ev in enumerate(evs):
        try:
            r = run(model, ev)
        except Exception as e:
            log("ev%02d S%s %s 失败 %s" % (k, ev["station"], ev["t_p"], str(e)[:50]))
            continue
        if r is None:
            log("ev%02d S%s %s 数据不足/全缺" % (k, ev["station"], ev["t_p"]))
            continue
        rows.append(dict(k=k, station=ev["station"], t_p=ev["t_p"],
                         pmax=r["main"]["pmax"], dp=r["main"]["dp"],
                         ratio=r["main"]["ratio"],
                         pmax_r=r["robust"]["pmax"], dp_r=r["robust"]["dp"],
                         ratio_r=r["robust"]["ratio"]))
        log("ev%02d S%s %s  Pmax=%.3f dP=%+.1fs post/pre=%.2f | 1-3Hz Pmax=%.3f dP=%+.1fs ratio=%.2f"
            % (k, ev["station"], ev["t_p"], r["main"]["pmax"], r["main"]["dp"],
               r["main"]["ratio"], r["robust"]["pmax"], r["robust"]["dp"],
               r["robust"]["ratio"]))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                           ["k", "t_p", "pmax", "dp", "ratio"])
        w.writeheader()
        for r in rows:
            w.writerow({kk: (round(v, 3) if isinstance(v, float) else v)
                        for kk, v in r.items()})
    for key in ("dp", "dp_r"):
        for tol in (2, 5, 10):
            log("%s |dP|<=%ds: %d/%d" % (key, tol,
                                          sum(1 for r in rows if abs(r[key]) <= tol),
                                          len(rows)))
    log("median post/pre = %.2f (main), %.2f (robust)"
        % (np.median([r["ratio"] for r in rows]),
           np.median([r["ratio_r"] for r in rows])))
    log("rows=%d -> %s" % (len(rows), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

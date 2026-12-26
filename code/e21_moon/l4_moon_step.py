# -*- coding: utf-8 -*-
"""E21 之七：月球 L4 的替代检验——目录 P 处有没有能量台阶。

与火星 E17c/d 完全同一度量：
    rise(W) = mean(env[P, P+W]) / mean(env[P-W, P])
在 0.5–2 Hz 与 1–3 Hz（月球 Nyquist 上限 3.3 Hz）上，W = 0.5…30 s。
同时在目录 S 处重复（S 是能量最强处，作为“事件确实被记录到”的阳性对照），
并做两件事防止自证：
  1) 静窗对照：在 P-600 s 处同一测量，rise 应≈1；
  2) 合成台阶自检：把静窗后段乘 R=1.5，rise 应≈1.5，否则度量不可信。
"""

import os
import csv
import numpy as np
import urllib.request
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import wilcoxon
from obspy import read, UTCDateTime
from scipy.signal import medfilt

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "moon", "pds")
PICKS = os.path.join(HERE, "data", "processed", "e21_moon_sm_picks.csv")
EVENTS = os.path.join(HERE, "data", "processed", "e21_moon_sm_events.csv")
OUT = os.path.join(HERE, "data", "processed", "e21_moon_l4_step.csv")
LOG = os.path.join(HERE, "data", "processed", "e21_moon_l4_step.log")
BASE = ("https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-apollo_pse/"
        "data/xa/continuous_waveform/s%02d/%d/%03d/")
BANDS = [("0.5-2", (0.5, 2.0)), ("1-3", (1.0, 3.0))]
WIN = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0]
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def load_z(sta, year, doy):
    fn = "xa.s%02d.00.mhz.%d.%03d.0.mseed" % (sta, year, doy)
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
    return tr


def band_env(x, fs, band):
    ny = fs / 2.0
    b, a = butter(4, [band[0] / ny, min(band[1] / ny, 0.99)], btype="band")
    return np.abs(hilbert(filtfilt(b, a, x - np.mean(x))))


def rise(env, fs, t0, w):
    """t0 为相对文件起点的秒数；w 为窗长秒。"""
    i = int(t0 * fs)
    k = int(w * fs)
    if i - k < 0 or i + k > len(env):
        return None
    pre = env[i - k:i].mean()
    post = env[i:i + k].mean()
    return float(post / max(pre, 1e-12))


def main():
    picks = list(csv.DictReader(open(PICKS, encoding="utf-8")))
    events = list(csv.DictReader(open(EVENTS, encoding="utf-8")))
    # 用 (station, t_p) 匹配 S
    s_of = {(e["station"], e["t_p"]): e["t_s"] for e in events}
    rows = []
    cache = {}
    for r in picks:
        sta = int(r["station"])
        t_p = UTCDateTime(r["t_p"])
        key = (sta, t_p.year, t_p.julday)
        if key not in cache:
            cache[key] = load_z(sta, t_p.year, t_p.julday)
        tr = cache[key]
        if tr is None or tr.data.size == 0:
            continue
        fs = tr.stats.sampling_rate
        rel = float(t_p - tr.stats.starttime)
        t_s = s_of.get((r["station"], r["t_p"]))
        rel_s = float(UTCDateTime(t_s) - tr.stats.starttime) if t_s else None
        for bname, band in BANDS:
            e = band_env(tr.data, fs, band)
            rec = dict(station=r["station"], t_p=r["t_p"], band=bname)
            ok = True
            for w in WIN:
                vp = rise(e, fs, rel, w)
                vs = rise(e, fs, rel_s, w) if rel_s else None
                vq = rise(e, fs, rel - 600.0, w)
                if vp is None:
                    ok = False
                    break
                rec["P_%g" % w] = vp
                rec["S_%g" % w] = vs
                rec["Q_%g" % w] = vq
            if ok:
                rows.append(rec)
    if not rows:
        log("no rows")
        return 1
    # 汇总：中位 rise 与 Wilcoxon（vs 1）
    for bname, _ in BANDS:
        sub = [r for r in rows if r["band"] == bname]
        for key in ("P", "S", "Q"):
            line = ["%s %s" % (bname, key)]
            for w in WIN:
                vals = [r.get("%s_%g" % (key, w)) for r in sub]
                vals = [v for v in vals if v is not None]
                if not vals:
                    line.append("%g:n/a" % w)
                    continue
                med = float(np.median(vals))
                try:
                    p = float(wilcoxon(np.array(vals) - 1).pvalue)
                except Exception:
                    p = float("nan")
                line.append("%g:%.2f(p=%.1g)" % (w, med, p))
            log(" ".join(line))
    # 合成台阶自检：在静窗（P-600）上把后段乘 1.5，rise 应≈1.5
    for bname, band in BANDS:
        r0 = rows[0]
        tr = cache[(int(r0["station"]), UTCDateTime(r0["t_p"]).year,
                    UTCDateTime(r0["t_p"]).julday)]
        if tr is None:
            continue
        fs = tr.stats.sampling_rate
        x = tr.data.copy()
        rp = float(UTCDateTime(r0["t_p"]) - tr.stats.starttime) - 600.0
        i = int(rp * fs)
        k = int(30 * fs)
        x[i:i + k] *= 1.0
        y = x.copy()
        y[i + k // 2:i + k] *= 1.5
        e0 = band_env(x, fs, band)
        e1 = band_env(y, fs, band)
        log("自检 %s: rise(未注入)=%.2f rise(注入1.5)=%.2f"
            % (bname, rise(e0, fs, rp + 15, 15), rise(e1, fs, rp + 15, 15)))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in r.items()})
    log("rows=%d -> %s" % (len(rows), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

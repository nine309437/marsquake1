# -*- coding: utf-8 -*-
"""在活跃日里找三通道同时出现的瞬态，并切出候选事件窗口。

做法：0.5–3 Hz 包络；以 30 s 为窗，要求三个通道的最大包络都超过各自中位数的 5 倍，
      再按三通道包络和排序。输出候选表与前 3 个事件的 180 s 切片（60 s 前 + 120 s 后）。
"""

import os
import sys
import csv
import numpy as np
import urllib.request
from obspy import read

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "moon", "pds")
CUT = os.path.join(HERE, "data", "processed", "e21_moon_cut")
CSV = os.path.join(HERE, "data", "processed", "e21_moon_candidates.csv")
BASE = ("https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-apollo_pse/"
        "data/xa/continuous_waveform/s12/%d/%03d/")
os.makedirs(CUT, exist_ok=True)


def load_day(day):
    import datetime
    d = datetime.date.fromisoformat(day)
    doy = d.timetuple().tm_yday
    out = {}
    for ch in ("mhz", "mh1", "mh2"):
        fn = "xa.s12.00.%s.%d.%03d.0.mseed" % (ch, d.year, doy)
        p = os.path.join(RAW, fn)
        if not os.path.exists(p):
            urllib.request.urlretrieve(BASE % (d.year, doy) + fn, p)
        tr = read(p)[0]
        x = tr.data.astype(float)
        bad = x == -1
        if bad.any():
            x[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad])
        out[ch.upper()] = (x - np.median(x), tr.stats.sampling_rate,
                           tr.stats.starttime)
    return out


def envelope(x, fs, lo=0.5, hi=3.0):
    from scipy.signal import butter, filtfilt, hilbert
    b, a = butter(4, [lo / (fs / 2), min(hi / (fs / 2), 0.99)], btype="band")
    return np.abs(hilbert(filtfilt(b, a, x)))


def main():
    day = sys.argv[1] if len(sys.argv) > 1 else "1971-09-15"
    chans = load_day(day)
    fs = chans["MHZ"][1]
    envs = {}
    for k, (x, fs_, _) in chans.items():
        envs[k] = envelope(x, fs_)
    med = {k: float(np.median(v)) for k, v in envs.items()}
    n = len(envs["MHZ"])
    w = int(30 * fs)
    rows = []
    for i in range(0, n - w, w):
        mx = {k: float(envs[k][i:i + w].max()) for k in envs}
        if all(mx[k] > 5 * med[k] for k in envs):
            score = sum(mx[k] / max(med[k], 1e-9) for k in envs)
            rows.append((i / fs, score, mx))
    rows.sort(key=lambda r: -r[1])
    print("day", day, "candidates", len(rows))
    for r in rows[:8]:
        print("  t=%.0fs score=%.0f mhz=%.1f mh1=%.1f mh2=%.1f"
              % (r[0], r[1], r[2]["MHZ"], r[2]["MH1"], r[2]["MH2"]))
    with open(CSV, "w", encoding="utf-8", newline="\n") as f:
        f.write("day,t_s,score,mhz,mh1,mh2\n")
        for r in rows:
            f.write("%s,%.1f,%.0f,%.1f,%.1f,%.1f\n"
                    % (day, r[0], r[1], r[2]["MHZ"], r[2]["MH1"], r[2]["MH2"]))
    # 切出前三个事件（60 s 前 + 120 s 后）
    import datetime
    doy = datetime.date.fromisoformat(day).timetuple().tm_yday
    from obspy import Stream
    for j, r in enumerate(rows[:3]):
        t = r[0]
        st = Stream()
        for k in ("MHZ", "MH1", "MH2"):
            tr = read(os.path.join(RAW, "xa.s12.00.%s.%d.%03d.0.mseed"
                                   % (k.lower(), int(day[:4]), doy)))[0]
            i0 = max(0, int((t - 60) * tr.stats.sampling_rate))
            i1 = min(tr.stats.npts, int((t + 120) * tr.stats.sampling_rate))
            cut = tr.copy()
            cut.data = tr.data[i0:i1]
            cut.stats.starttime = tr.stats.starttime + i0 / tr.stats.sampling_rate
            st += cut
        fn = os.path.join(CUT, "%s_ev%d.mseed" % (day, j))
        st.write(fn, format="MSEED")
        print("  cut ->", os.path.basename(fn), "t=%.0fs" % r[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

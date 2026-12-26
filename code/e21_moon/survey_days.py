# -*- coding: utf-8 -*-
"""在若干日期上统计 S12 MHZ 的可用性与瞬态强度，挑出真正“有事件”的月球日。

判据（只用 MHZ，先粗筛）：
  valid%     非 -1 采样比例
  std        去基线后的标准差（counts）
  amp        5 s 窗内最大偏离（counts），>20 才算像事件
同时记录 5 s 窗里 amp>10 的窗数，避免把单点毛刺当成事件。
控制台只输出 ASCII；明细写 data/processed/e21_moon_days.csv。
"""

import os
import numpy as np
import urllib.request
import datetime
from obspy import read

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "data", "raw", "moon", "pds")
CSV = os.path.join(HERE, "data", "processed", "e21_moon_days.csv")
BASE = ("https://pds-geosciences.wustl.edu/lunar/urn-nasa-pds-apollo_pse/"
        "data/xa/continuous_waveform/s12/%d/%03d/")

DAYS = ["1971-03-01", "1971-04-15", "1971-05-15", "1971-06-15",
        "1971-08-15", "1971-09-15", "1971-10-15", "1971-11-15",
        "1971-12-15", "1972-01-15", "1972-02-15", "1972-03-15",
        "1972-05-01", "1972-06-15", "1973-01-15", "1974-01-15"]


def analyse(path):
    tr = read(path)[0]
    d = tr.data.astype(float)
    fs = tr.stats.sampling_rate
    ok = d != -1
    if ok.mean() < 0.5:
        return None
    dv = d[ok]
    base = np.median(dv)
    x = dv - base
    w = int(5 * fs)
    amps = []
    for i in range(0, len(d) - w, w):
        seg = d[i:i + w]
        seg = seg[seg != -1]
        if len(seg) > 0.5 * w:
            amps.append(np.abs(seg - base).max())
    return dict(n=len(d), valid=float(ok.mean()), std=float(x.std()),
                maxamp=float(np.abs(x).max()),
                n5s10=int(sum(a > 10 for a in amps)),
                n5s20=int(sum(a > 20 for a in amps)),
                base=float(base))


def main():
    rows = []
    for day in DAYS:
        d = datetime.date.fromisoformat(day)
        doy = d.timetuple().tm_yday
        fn = "xa.s12.00.mhz.%d.%03d.0.mseed" % (d.year, doy)
        p = os.path.join(OUT, fn)
        if not os.path.exists(p):
            try:
                urllib.request.urlretrieve(BASE % (d.year, doy) + fn, p)
            except Exception as e:
                print(day, "DLFAIL", type(e).__name__)
                continue
        try:
            r = analyse(p)
        except Exception as e:
            print(day, "READFAIL", type(e).__name__)
            continue
        if r is None:
            print(day, "mostly missing")
            continue
        rows.append((day, r))
        print("%s valid=%.3f std=%.2f max=%.0f n5s>10=%d n5s>20=%d"
              % (day, r["valid"], r["std"], r["maxamp"], r["n5s10"], r["n5s20"]),
              flush=True)
    with open(CSV, "w", encoding="utf-8", newline="\n") as f:
        f.write("day,n,valid,std,maxamp,n5s10,n5s20,base\n")
        for day, r in rows:
            f.write("%s,%d,%.4f,%.3f,%.1f,%d,%d,%.1f\n"
                    % (day, r["n"], r["valid"], r["std"], r["maxamp"],
                       r["n5s10"], r["n5s20"], r["base"]))
    print("rows=%d -> %s" % (len(rows), CSV))


if __name__ == "__main__":
    main()

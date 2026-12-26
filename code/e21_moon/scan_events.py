# -*- coding: utf-8 -*-
"""月震候选扫描：在整天数据上用 STA/LTA 找瞬态，给后续 PhaseNet 响应测试选窗。

输出：
  data/processed/e21_moon_scan.csv    每次触发（时间、通道、STA/LTA 峰值、绝对振幅）
  控制台/日志：每通道触发数、小时 RMS 概览、前 10 个最强触发
"""

import os
import numpy as np
from obspy import read, UTCDateTime
from obspy.signal.trigger import recursive_sta_lta, trigger_onset

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "moon")
OUT = os.path.join(HERE, "data", "processed", "e21_moon_scan.csv")
LOG = os.path.join(HERE, "data", "processed", "e21_moon_scan.txt")
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def sta_lta_triggers(tr, sta_s=1.0, lta_s=30.0, on=4.0, off=1.5):
    fs = tr.stats.sampling_rate
    x = tr.copy()
    x.detrend("demean")
    x.detrend("linear")
    cft = recursive_sta_lta(x.data.astype(np.float64), int(sta_s * fs),
                            int(lta_s * fs))
    trig = trigger_onset(cft, on, off)
    rows = []
    for a, b in trig:
        seg = cft[a:b]
        rows.append((a / fs, b / fs, float(seg.max()) if len(seg) else 0.0))
    return rows, cft


def main():
    files = sorted(f for f in os.listdir(RAW) if f.endswith(".mseed"))
    log("=== scan %s ===" % files)
    allrows = []
    for fn in files:
        st = read(os.path.join(RAW, fn))
        st.merge(method=1, fill_value=0)
        for tr in st:
            ch = tr.stats.channel
            if ch not in ("SHZ", "MHZ"):
                continue
            if ch == "SHZ":
                tr2 = tr.copy().filter("bandpass", freqmin=1.0, freqmax=20.0,
                                       corners=2, zerophase=True)
            else:
                tr2 = tr.copy().filter("bandpass", freqmin=0.5, freqmax=3.0,
                                       corners=2, zerophase=True)
            rows, cft = sta_lta_triggers(tr2)
            log("[%s] %s n=%d fs=%.2f triggers=%d maxCFT=%.1f"
                % (fn, ch, tr2.stats.npts, tr2.stats.sampling_rate,
                   len(rows), float(np.max(cft)) if len(cft) else 0))
            for a, b, pk in rows:
                allrows.append((fn, ch, str(tr.stats.starttime + a), a, b, pk,
                                float(np.max(np.abs(tr2.data[int(a * tr2.stats.sampling_rate):
                                                             max(int(a * tr2.stats.sampling_rate) + 1,
                                                                 int(b * tr2.stats.sampling_rate))])))))
    # 最强的 15 个
    allrows.sort(key=lambda r: -r[5])
    log("--- top 15 by CFT ---")
    for r in allrows[:15]:
        log("  %.1f  %s %s  %.1fs-%.1fs" % (r[5], r[0], r[1], r[3], r[4]))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("file,channel,utc,start_s,end_s,cft_peak,abs_peak\n")
        for r in allrows:
            f.write("%s,%s,%s,%.3f,%.3f,%.2f,%.3f\n" % r)
    log("rows=%d -> %s" % (len(allrows), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

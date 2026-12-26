# -*- coding: utf-8 -*-
"""下载一个整天的阿波罗月震波形（XA 台网 S12/S14）。

背景：1971-01-01 那天的“1 小时样本”实际只有 2 s 数据，属同一时段存档稀疏，
      换到 1971-06-01 起可拿到完整小时与整天。本脚本按天落盘，供 e21 使用。
控制台只输出 ASCII。
"""

import os
import sys
import time
from obspy import UTCDateTime

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "data", "raw", "moon")
LOG = os.path.join(HERE, "data", "processed", "moon_dl_days.txt")
os.makedirs(OUT, exist_ok=True)
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def main():
    from obspy.clients.fdsn import Client
    days = sys.argv[1:] or ["1971-06-01"]
    cli = Client("IRIS", timeout=300)
    log("=== moon day download %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    for day in days:
        t0 = UTCDateTime(day)
        t1 = t0 + 86400
        for sta in ["S12", "S14"]:
            fn = os.path.join(OUT, "XA.%s.%s.mseed" % (sta, day.replace("-", "")))
            if os.path.exists(fn) and os.path.getsize(fn) > 1e6:
                log("[%s %s] exists, skip" % (sta, day))
                continue
            try:
                st = cli.get_waveforms("XA", sta, "*", "*", t0, t1)
            except Exception as e:
                log("[%s %s] FAIL %s: %s"
                    % (sta, day, type(e).__name__, str(e)[:100]))
                continue
            st.merge(method=1, fill_value=0)
            st.write(fn, format="MSEED")
            log("[%s %s] OK tr=%d %.1f MB | %s"
                % (sta, day, len(st), os.path.getsize(fn) / 1e6,
                   " ; ".join("%s n=%d fs=%.2f"
                              % (tr.stats.channel, tr.stats.npts,
                                 tr.stats.sampling_rate) for tr in st)))
    log("=== done ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

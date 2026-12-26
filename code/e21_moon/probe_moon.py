# -*- coding: utf-8 -*-
"""月球域数据可用性复测：确认 1971-01-01 那份“1 小时”样本为何只有 14 个采样点。

对多个时间窗（1971/1972/1975）分别请求 S12 与 S14，打印返回的 trace 数、
采样率、npts 与时间跨度，判断是“存档稀疏”还是“请求/读取方式问题”。
控制台只输出 ASCII；明细写 data/processed/moon_probe3.txt。
"""

import os
import time
from obspy import UTCDateTime

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
LOG = os.path.join(HERE, "data", "processed", "moon_probe3.txt")
os.makedirs(os.path.dirname(LOG), exist_ok=True)
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def main():
    from obspy.clients.fdsn import Client
    cli = Client("IRIS", timeout=180)
    log("=== moon probe3 %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))

    windows = [
        ("1971-01-01T00:00:00", 3600),
        ("1971-06-01T00:00:00", 3600),
        ("1971-12-01T00:00:00", 3600),
        ("1972-06-01T00:00:00", 3600),
        ("1975-01-01T00:00:00", 3600),
        ("1971-06-01T00:00:00", 86400),
    ]
    for sta in ["S12", "S14"]:
        for t, dur in windows:
            t0 = UTCDateTime(t)
            t1 = t0 + dur
            try:
                st = cli.get_waveforms("XA", sta, "*", "*", t0, t1)
            except Exception as e:
                log("[%s %s +%ds] FAIL %s: %s"
                    % (sta, t, dur, type(e).__name__, str(e)[:100]))
                continue
            info = []
            for tr in st:
                info.append("%s %s n=%d fs=%.2f span=%.1fs"
                            % (tr.id, tr.stats.channel, tr.stats.npts,
                               tr.stats.sampling_rate, tr.stats.npts /
                               tr.stats.sampling_rate))
            log("[%s %s +%ds] tr=%d | %s"
                % (sta, t, dur, len(st), " ; ".join(info)))
    log("=== done ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

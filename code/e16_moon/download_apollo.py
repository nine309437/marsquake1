# -*- coding: utf-8 -*-
"""下载阿波罗月震数据（IRIS/EarthScope，network XA，站 S12/S14/S15/S16）。

流程：
  1. 先查 channel 级元数据，确认可用的通道与采样率；
  2. 按通道取一个测试窗口，落盘 mseed；
  3. 结果与失败原因都写入 data/processed/moon_dl.txt。

控制台只输出 ASCII。
"""

import os
import time
from obspy import UTCDateTime

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(HERE, "data", "raw", "moon")
LOG = os.path.join(HERE, "data", "processed", "moon_dl.txt")
os.makedirs(OUTDIR, exist_ok=True)

LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def main():
    from obspy.clients.fdsn import Client

    log("=== apollo download %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))
    cli = Client("IRIS", timeout=120)

    # 1) 元数据：查通道
    for sta in ["S12", "S14", "S15", "S16"]:
        try:
            inv = cli.get_stations(network="XA", station=sta,
                                   level="channel",
                                   starttime=UTCDateTime("1971-01-01"),
                                   endtime=UTCDateTime("1971-01-02"))
        except Exception as e:
            log("[%s] channel query failed: %s" % (sta, type(e).__name__))
            continue
        for n in inv:
            for s in n:
                for ch in s.channels:
                    log("[%s] %s.%s.%s.%s  %.1f Hz  %s -> %s  npts?%s"
                        % (sta, n.code, s.code, ch.location_code,
                           ch.code, ch.sample_rate,
                           str(ch.start_date)[:10],
                           str(ch.end_date)[:10] if ch.end_date else "open",
                           ch.number_of_samples if hasattr(ch, "number_of_samples") else "?"))

    # 2) 取一个测试窗口：1971-01-01 前后各一天
    ok = 0
    for sta in ["S12", "S14", "S15", "S16"]:
        t0 = UTCDateTime("1971-01-01T00:00:00")
        t1 = t0 + 3600  # 先取 1 小时，避免一次要太多
        try:
            st = cli.get_waveforms("XA", sta, "*", "*", t0, t1)
        except Exception as e:
            log("[%s] waveform failed: %s: %s"
                % (sta, type(e).__name__, str(e)[:120]))
            continue
        fn = os.path.join(OUTDIR, "XA.%s.19710101T00.mseed" % sta)
        st.write(fn, format="MSEED")
        mb = os.path.getsize(fn) / 1e6
        log("[%s] OK  tr=%d  ch=%s  fs=%s  -> %s (%.2f MB)"
            % (sta, len(st),
               ",".join(sorted({tr.stats.channel for tr in st})),
               ",".join(sorted({("%.1f" % tr.stats.sampling_rate) for tr in st})),
               os.path.basename(fn), mb))
        ok += 1

    log("=== done: %d stations downloaded ===" % ok)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

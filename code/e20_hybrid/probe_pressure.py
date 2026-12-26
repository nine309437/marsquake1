# -*- coding: utf-8 -*-
"""探测 APSS 气压通道的采样率与传感器数量（P1/P2）。

关键问题：
  1. VDO 的采样率是多少？（决定能否分辨 0.3 s 的平流时延）
  2. 是否存在第二个气压传感器（不同 location code 或不同通道）？
  3. 是否有更高采样的气压道？

控制台只输出 ASCII。
"""

import os
import glob
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
APSS = os.path.join(HERE, "data", "raw", "apss")


def main():
    files = sorted(glob.glob(os.path.join(APSS, "*.mseed")))
    print("files:", len(files))

    for f in files[:2]:
        st = read(f, headonly=True)
        print("\n%s  tracen=%d" % (os.path.basename(f), len(st)))
        for tr in st:
            s = tr.stats
            print("  %s.%s.%s.%s  fs=%.4f Hz  npts=%d  %.1f s  %s -> %s"
                  % (s.network, s.station, s.location, s.channel,
                     s.sampling_rate, s.npts, s.npts / s.sampling_rate,
                     str(s.starttime)[:19], str(s.endtime)[:19]))

    # 全量统计：所有出现过的 通道/location 组合与采样率
    combos = {}
    for f in files:
        st = read(f, headonly=True)
        for tr in st:
            k = (tr.stats.location, tr.stats.channel)
            combos.setdefault(k, set()).add(round(tr.stats.sampling_rate, 4))
    print("\n=== all (location, channel) combos in local apss files ===")
    for k in sorted(combos):
        print("  loc=%-3s ch=%-4s fs=%s" % (k[0] or "-", k[1],
                                            sorted(combos[k])))

    # 试着向 FDSN 查一下有没有别的气压道（含 1 Hz/20 Hz 的可能）
    print("\n=== query FDSN for all XB.ELYSE channels on 2019-04-01 ===")
    try:
        from obspy.clients.fdsn import Client
        cli = Client("IRIS", timeout=120)
        inv = cli.get_stations(network="XB", station="ELYSE",
                               level="channel",
                               starttime=UTCDateTime("2019-04-01"),
                               endtime=UTCDateTime("2019-04-02"))
        for n in inv:
            for s in n:
                for ch in s.channels:
                    print("  loc=%-4s ch=%-4s fs=%8.2f Hz  %s -> %s"
                          % (ch.location_code or "-", ch.code,
                             ch.sample_rate,
                             str(ch.start_date)[:10],
                             str(ch.end_date)[:10] if ch.end_date else "open"))
    except Exception as e:
        print("  FDSN query failed:", type(e).__name__, str(e)[:100])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

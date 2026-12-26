# -*- coding: utf-8 -*-
"""E20 诊断：查 BDO / VWS / VWD / BH? 的实际可用时段与连续数据段。

元数据给的 start/end 只是总跨度，实际数据可能有大段空缺。
用 get_availability 找出真正有数据的区间，再取一个连续窗做耦合测量。

控制台只输出 ASCII。
"""

import os
import numpy as np
from obspy import UTCDateTime

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))


def show(cli, cha, loc="*", n_max=6):
    print("\n=== availability XB.ELYSE.%s.%s ===" % (loc, cha))
    try:
        av = cli.get_availability(network="XB", station="ELYSE",
                                  location=loc, channel=cha)
    except Exception as e:
        print("  failed:", type(e).__name__, str(e)[:80])
        return
    if not av:
        print("  (empty)")
        return
    for net, sta, loc_c, cha_c, segs in av:
        print("  %s.%s.%s.%s  segments=%d" % (net, sta, loc_c or "-",
                                             cha_c, len(segs)))
        tot = 0.0
        for (s, e) in segs:
            tot += e - s
        print("    total %.2f h" % (tot / 3600))
        # 打印最长的几段
        segs_sorted = sorted(segs, key=lambda x: 0, reverse=True)
        best = sorted(segs, key=lambda x: (x[0] - x[1]))[:n_max]
        for (s, e) in best:
            print("      %s -> %s  (%.1f min)"
                  % (str(s)[:19], str(e)[:19], (e - s) / 60))


def main():
    from obspy.clients.fdsn import Client
    cli = Client("EARTHSCOPE", timeout=180)

    for cha, loc in [("BDO", "*"), ("VDO", "*"), ("VWS", "*"), ("VWD", "*"),
                     ("BH?", "02"), ("LWS", "*"), ("LWD", "*")]:
        show(cli, cha, loc, n_max=4)

    print("\n=== raw request test: 20 min of 02.BDO on 2019-04-10 ===")
    t0 = UTCDateTime("2019-04-10T00:00:00")
    for cha, loc in [("BDO", "02"), ("BDO", "12"), ("VWS", "10"),
                     ("VWD", "10"), ("BH?", "02")]:
        try:
            st = cli.get_waveforms("XB", "ELYSE", loc, cha, t0, t0 + 1200)
            tr = st[0]
            print("  ok %s.%s  tr=%d npts=%d fs=%.2f  %s -> %s"
                  % (loc, cha, len(st), tr.stats.npts, tr.stats.sampling_rate,
                     str(tr.stats.starttime)[:19], str(tr.stats.endtime)[:19]))
        except Exception as e:
            print("  -- %s.%s : %s" % (loc, cha, str(e)[:60].replace("\n", " ")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

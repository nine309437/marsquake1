# -*- coding: utf-8 -*-
"""批量下载 APSS 0.5 Hz 气压（XB.ELYSE.50.VDO），与本地地震日对齐。

背景：波形服务上 20 Hz 气压（BDO）与风（VWS/VWD）返回 204，
只有 50.VDO（0.5 Hz）可取（2026-11-25 实测，IRIS 与 EarthScope 一致）。
因此 S2 的气压支路只能用 0.5 Hz，其有效带宽上限 0.25 Hz。

用法：
    python fetch_pressure.py --n 60      # 取前 60 天
    python fetch_pressure.py --all       # 取全部可用地震日

控制台只输出 ASCII。
"""

import os
import sys
import argparse
import time

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW_SEIS = os.path.join(HERE, "data", "raw", "insight")
RAW_PRES = os.path.join(HERE, "data", "raw", "apss")
os.makedirs(RAW_PRES, exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--node", type=str, default="EARTHSCOPE")
    a = ap.parse_args()

    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client
    from preprocess import list_days

    days = list_days()
    print("seismic days:", len(days))
    todo = days if a.all else days[:a.n]

    cli = Client(a.node, timeout=120)
    ok = skip = fail = 0
    for i, d in enumerate(todo):
        out = os.path.join(RAW_PRES, "XB.ELYSE.50.VDO.%s.mseed" % d)
        if os.path.exists(out) and os.path.getsize(out) > 1000:
            skip += 1
            continue
        t0 = UTCDateTime(d + "T00:00:00")
        try:
            st = cli.get_waveforms("XB", "ELYSE", "50", "VDO", t0, t0 + 86400)
            st.write(out, format="MSEED")
            ok += 1
        except Exception as e:
            fail += 1
            if fail <= 3:
                print("  fail %s: %s" % (d, str(e)[:60].replace("\n", " ")))
            continue
        if (i + 1) % 20 == 0:
            print("  progress %d/%d  ok=%d skip=%d fail=%d"
                  % (i + 1, len(todo), ok, skip, fail), flush=True)
        time.sleep(0.2)

    print("done: ok=%d skip=%d fail=%d" % (ok, skip, fail))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

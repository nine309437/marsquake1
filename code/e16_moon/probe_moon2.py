# -*- coding: utf-8 -*-
"""探测月球地震公开数据（v2）。

修正 v1 的两个错误：
  1. 控制台只输出 ASCII（v1 在法文站名上 GBK 编码崩溃，并中断了后续搜索）；
  2. 台网代码 XA 在现代被法国临时台阵占用，不能只靠代码判定，改为按
     时间窗 1969–1978 + 站名/描述关键词交叉检索。

阿波罗被动地震实验的四个台站通称 S12 / S14 / S15 / S16。
"""

import os
import time

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "data", "processed", "moon_probe.txt")

LINES = []


def log(s):
    # 控制台只写 ASCII；完整（可能含非 ASCII）写文件
    print(s.encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(s)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def ascii_safe(x):
    return str(x).encode("ascii", "replace").decode("ascii")


def main():
    from obspy.clients.fdsn import Client
    from obspy import UTCDateTime

    t0 = UTCDateTime("1969-01-01")
    t1 = UTCDateTime("1978-01-01")
    log("=== moon seismic probe v2  %s ===" % time.strftime("%H:%M:%S"))

    hits = []
    for node in ["IRIS", "EARTHSCOPE", "RESIF", "ORFEUS", "USGS"]:
        try:
            cli = Client(node, timeout=45)
        except Exception as e:
            log("[%s] connect failed: %s" % (node, type(e).__name__))
            continue

        # (a) 按台站名 S12/S14/S15/S16
        for sta in ["S12", "S14", "S15", "S16"]:
            try:
                inv = cli.get_stations(network="*", station=sta,
                                       starttime=t0, endtime=t1,
                                       level="station")
            except Exception:
                continue
            for n in inv:
                for st in n:
                    hits.append((node, n.code, st.code, str(st.start_date),
                                 str(st.end_date), ascii_safe(st.site.name)))
                    log("[%s] STA %s.%s %s -> %s  %s"
                        % (node, n.code, st.code,
                           str(st.start_date)[:10],
                           str(st.end_date)[:10] if st.end_date else "open",
                           ascii_safe(st.site.name)))

        # (b) 描述里含 apollo / lunar / moon
        for kw in ["Apollo", "lunar", "moon"]:
            try:
                inv = cli.get_stations(match=kw, level="network")
            except Exception:
                continue
            for n in inv:
                sd = n.start_date
                if sd is not None and (sd < t0 or sd > t1):
                    continue
                hits.append((node, n.code, "*", str(n.start_date),
                             str(n.end_date), ascii_safe(n.description)))
                log("[%s] NAME  net=%s %s -> %s  %s"
                    % (node, n.code,
                       str(n.start_date)[:10],
                       str(n.end_date)[:10] if n.end_date else "open",
                       ascii_safe(n.description)))

    if not hits:
        log("no hit. Possible reasons: code unknown / node requires auth / "
            "dataset not served via FDSN.")
    else:
        log("total hits: %d" % len(hits))

    log("=== probe finished; see %s ===" % os.path.relpath(OUT, HERE))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

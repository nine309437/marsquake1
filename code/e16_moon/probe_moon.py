# -*- coding: utf-8 -*-
"""探测月球地震数据的公开来源（Apollo PSE / 后续任务）。

做法：逐个 FDSN 节点查询候选台网代码，落盘可用清单。
不假设一定能下载到，只报告查到什么。
"""

import os
import json
import time

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "data", "processed", "moon_probe.txt")

NODES = ["IRIS", "EARTHSCOPE", "USGS", "RESIF", "ORFEUS"]
# 候选台网代码：阿波罗被动地震实验在不同档案里用过不同代码
CAND_NET = ["XA", "XB", "AP", "APOLLO", "9A", "XL", "CE", "CLEP"]

LINES = []


def log(s):
    print(s, flush=True)
    LINES.append(s)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def main():
    try:
        from obspy.clients.fdsn import Client
        from obspy import UTCDateTime
    except Exception as e:
        log("obspy 不可用: %s" % e)
        return 1

    log("=== 探测开始 %s ===" % time.strftime("%Y-%m-%d %H:%M:%S"))

    found = []
    for node in NODES:
        try:
            cli = Client(node, timeout=40)
        except Exception as e:
            log("[%s] 连接失败: %s" % (node, e))
            continue
        for net in CAND_NET:
            try:
                inv = cli.get_stations(network=net, level="station")
            except Exception:
                continue
            if not len(inv):
                continue
            for n in inv:
                for st in n:
                    txt = ("[%s] net=%s sta=%s  %s -> %s  %s"
                           % (node, n.code, st.code,
                              str(st.start_date)[:10],
                              str(st.end_date)[:10] if st.end_date else "open",
                              (st.site.name or "")))
                    log(txt)
                    found.append(dict(node=node, net=n.code, sta=st.code,
                                      start=str(st.start_date),
                                      end=str(st.end_date) if st.end_date else None,
                                      name=st.site.name or ""))
    if not found:
        log("未查到候选台网。可能原因：代码不对 / 节点需鉴权 / 该节点无月球数据。")
    else:
        log("共查到 %d 个台站记录" % len(found))

    # 顺带看看 IRIS 上有哪些含 'Apollo' 的台网名
    log("\n--- 按台网名搜索 'Apollo' ---")
    for node in ["IRIS", "EARTHSCOPE"]:
        try:
            cli = Client(node, timeout=40)
            inv = cli.get_stations(match="Apollo", level="network")
            for n in inv:
                log("[%s] 命中 net=%s  %s -> %s  %s"
                    % (node, n.code, str(n.start_date)[:10],
                       str(n.end_date)[:10] if n.end_date else "open",
                       n.description or ""))
        except Exception as e:
            log("[%s] 名称搜索失败: %s" % (node, type(e).__name__))

    log("\n=== 探测结束 ===")
    log("结果写入: %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

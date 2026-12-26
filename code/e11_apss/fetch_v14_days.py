# -*- coding: utf-8 -*-
"""按 MQS v14 目录补齐缺的地震数据日。

v14 相比 v3 的差异（实测）：
  事件总数 1177 → 2715
  覆盖时段 2020-03-31 → 2022-11-19
  带震相事件 275 → 669（Pg 611）
  新增震相 ScS 32 / SS 21 / PP 17 / Pdiff 1，另有 8 个 meteorite

本地已有 166 天，覆盖 225 个 Pg 事件；还需 250 天才能覆盖全部 611 个。

用法：
  python code/e11_apss/fetch_v14_days.py --dry-run
  python code/e11_apss/fetch_v14_days.py --days 250
"""

import sys
import os
import csv
import glob
import argparse
import time
from collections import defaultdict

from obspy import UTCDateTime
from obspy.clients.fdsn import Client

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
V14 = os.path.join(BASE, "data", "processed", "v14")


def plan():
    pg = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])

    days = defaultdict(int)
    for eid, t in pg.items():
        days[t.strftime("%Y-%m-%d")] += 1

    have = set()
    for p in glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")):
        have.add(os.path.basename(p).split(".")[-2])

    todo = []
    for d, n in days.items():
        if d.replace("-", "") not in have:
            todo.append((n, d))
    # 事件多的天优先
    todo.sort(key=lambda x: (-x[0], x[1]))
    return pg, days, have, todo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pg, days, have, todo = plan()
    print(f"v14 Pg 事件 {len(pg)}   涉及 {len(days)} 天   已有 {len(have)} 天")
    print(f"待下载 {len(todo)} 天，约 {len(todo) * 9 / 1024:.1f} GB")

    by_year = defaultdict(int)
    for n, d in todo:
        by_year[d[:4]] += 1
    print("按年:", dict(sorted(by_year.items())))

    print("\n前 15 个优先日（按事件数）:")
    for n, d in todo[:15]:
        print(f"  {d}  {n} 个事件")

    if args.dry_run:
        return 0
    limit = args.days if args.days else len(todo)
    todo = todo[:limit]

    c = Client("EARTHSCOPE", timeout=300)
    ok = fail = 0
    t_start = time.time()
    for i, (n, d) in enumerate(todo, 1):
        out = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % d.replace("-", ""))
        got = False
        for attempt in range(2):
            try:
                st = c.get_waveforms("XB", "ELYSE", "02", "BH?",
                                     UTCDateTime(d), UTCDateTime(d) + 86400)
                st.write(out, format="MSEED")
                ok += 1
                got = True
                break
            except Exception as e:
                if attempt == 1:
                    print(f"  失败 {d}: {str(e).split(chr(10))[0][:60]}")
                time.sleep(2)
        if not got:
            fail += 1
        if i % 10 == 0:
            el = time.time() - t_start
            print(f"  {i}/{len(todo)}  成功 {ok} 失败 {fail}  "
                  f"用时 {el/60:.0f} 分  预计剩余 {el/i*(len(todo)-i)/60:.0f} 分")

    print(f"\n完成：成功 {ok}，失败 {fail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

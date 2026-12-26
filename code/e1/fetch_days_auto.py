# -*- coding: utf-8 -*-
"""按目录价值自动挑选并下载 InSight 20 Hz 连续流。

选日策略（先排序再下载，避免盲下）：
  1. 只考虑有 Pg 到时的日期
  2. 按「当天事件数」降序，同数量时按「当天最大震级」降序
  3. 跳过已下载的文件
  4. 每天约 9 MB，默认取 TOP_DAYS 天

用法：
  python code/e1/fetch_days_auto.py --days 20        # 下载前 20 天
  python code/e1/fetch_days_auto.py --dry-run        # 只打印选日清单
"""

import sys
import os
import csv
import argparse
import time
from collections import defaultdict

from obspy import UTCDateTime
from obspy.clients.fdsn import Client

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")


def plan(top_n):
    mag = {}
    with open(os.path.join(PROC, "mqs_events.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                mag[r["event_id"]] = float(r["mag"]) if r["mag"] else None
            except Exception:
                mag[r["event_id"]] = None

    days = defaultdict(lambda: {"ev": set(), "maxmag": -9.9, "phases": 0})
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            day = r["time"][:10]
            d = days[day]
            d["ev"].add(r["event_id"])
            d["phases"] += 1
            m = mag.get(r["event_id"])
            if m is not None and m > d["maxmag"]:
                d["maxmag"] = m

    ranked = sorted(days.items(),
                    key=lambda kv: (-len(kv[1]["ev"]), -kv[1]["maxmag"]))
    return ranked[:top_n]


def existing():
    s = set()
    for f in os.listdir(RAW):
        if f.startswith("XB.ELYSE.02.BH.") and f.endswith(".mseed"):
            s.add(f[len("XB.ELYSE.02.BH."):-len(".mseed")])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ranked = plan(args.days)
    have = existing()

    print(f"选日清单（按事件数、震级排序，共 {len(ranked)} 天）:")
    print("%-12s %6s %8s %8s %s" % ("日期", "事件", "最高M", "震相数", "状态"))
    todo = []
    for day, info in ranked:
        key = day.replace("-", "")
        got = key in have
        print("%-12s %6d %8.1f %8d %s" % (day, len(info["ev"]),
                                          info["maxmag"], info["phases"],
                                          "已有" if got else "待下"))
        if not got:
            todo.append(day)

    print(f"\n待下载 {len(todo)} 天，约 {len(todo) * 9} MB")
    if args.dry_run or not todo:
        return 0

    c = Client("EARTHSCOPE", timeout=300)
    ok = fail = 0
    for day in todo:
        out = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % day.replace("-", ""))
        got = False
        for attempt in range(2):
            try:
                st = c.get_waveforms("XB", "ELYSE", "02", "BH?",
                                     UTCDateTime(day), UTCDateTime(day) + 86400)
                st.write(out, format="MSEED")
                print("  OK   %s  %d 道  %.1f MB" % (day, len(st),
                                                     os.path.getsize(out) / 1e6))
                ok += 1
                got = True
                break
            except Exception as e:
                msg = str(e).split("\n")[0][:70]
                print("  失败 %s (第%d次): %s" % (day, attempt + 1, msg))
                time.sleep(3)
        if not got:
            fail += 1

    print(f"\n完成：成功 {ok}，失败 {fail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

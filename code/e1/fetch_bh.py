# -*- coding: utf-8 -*-
"""下载 InSight VBB 20 Hz 连续流，用于目录事件窗评估。

实测通道布局（2019 年）：
  location 00: HH? (100 Hz) 或 VM?  —— 高采样 / 原始
  location 02: BH? (20 Hz)          —— VBB 连续流，科学分析常用
  location 65: EH? (100 Hz)         —— 短周期
  location 67: SH?
所以请求 BH? 必须用 location=02，用 00 会返回 204 无数据。
"""

import os
import time

from obspy import UTCDateTime
from obspy.clients.fdsn import Client

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(BASE, "data", "raw", "insight")
os.makedirs(RAW, exist_ok=True)

DAYS = ["2019-08-04", "2019-11-24", "2019-11-19"]
LOC_CHA = [("02", "BH?"), ("00", "HH?"), ("00", "BH?")]

c = Client("EARTHSCOPE", timeout=300)

for day in DAYS:
    got = False
    for loc, cha in LOC_CHA:
        out = os.path.join(RAW, "XB.ELYSE.%s.%s.%s.mseed"
                           % (loc, cha.replace("?", ""), day.replace("-", "")))
        if os.path.exists(out) and os.path.getsize(out) > 100000:
            print("已有", day, loc, cha, round(os.path.getsize(out) / 1e6, 2), "MB")
            got = True
            break
        for attempt in range(2):
            try:
                st = c.get_waveforms("XB", "ELYSE", loc, cha,
                                     UTCDateTime(day), UTCDateTime(day) + 86400)
                st.write(out, format="MSEED")
                print("下载", day, "loc=%s ch=%s" % (loc, cha), len(st), "道",
                      round(os.path.getsize(out) / 1e6, 2), "MB",
                      "sr=", st[0].stats.sampling_rate)
                got = True
                break
            except Exception as e:
                msg = str(e).split("\n")[0][:70]
                print("  失败 %s %s/%s (第%d次): %s" % (day, loc, cha, attempt + 1, msg))
                time.sleep(2)
        if got:
            break
    if not got:
        print("放弃", day)

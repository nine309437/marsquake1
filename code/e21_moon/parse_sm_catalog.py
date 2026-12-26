# -*- coding: utf-8 -*-
"""把 Nakamura(1983) 浅月震到时表解析成按台站的 UTC 事件表。

表结构：Year,Day,Hour(UTC HHMM),Station,P_YN,P_NG,P_JK,P_PH,P_Mean,S_YN,...,S_Mean
同一事件跨多行（每台一行）。这里保留 S12/S14/S15/S16 中带 P_Mean 的行，
输出 station 列，供 e21 的 L2/L3 按“单台”标准逐条测。
"""

import os
import csv
import datetime
from obspy import UTCDateTime

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
CAT = os.path.join(HERE, "data", "raw", "moon", "catalog")
OUT = os.path.join(HERE, "data", "processed", "e21_moon_sm_events.csv")


def parse():
    rows = list(csv.reader(open(os.path.join(CAT, "nakamura_1983_sm_arrivals.csv"),
                                encoding="utf-8")))
    hdr = rows[0]
    idx = {k: i for i, k in enumerate(hdr)}
    events, cur = [], None
    for r in rows[1:]:
        if not r or len(r) < len(hdr):
            continue
        if r[idx["Year"]].strip():
            cur = {"year": int(r[idx["Year"]]), "day": int(r[idx["Day"]]),
                   "hour": r[idx["Hour"]].strip().zfill(4), "rows": []}
            events.append(cur)
        if cur is None or not r[idx["Station"]].strip():
            continue
        cur["rows"].append({k: v.strip() for k, v in zip(hdr, r)})
    out = []
    for e in events:
        t0 = UTCDateTime(datetime.datetime(e["year"], 1, 1) +
                         datetime.timedelta(days=e["day"] - 1,
                                            hours=int(e["hour"][:2]),
                                            minutes=int(e["hour"][2:])))
        for row in e["rows"]:
            p = row["P_Mean"] or row["P_YN"]
            s = row["S_Mean"]
            if not p:
                continue
            out.append(dict(station=row["Station"], t0=str(t0),
                            p_s=float(p), s_s=float(s) if s else "",
                            t_p=str(t0 + float(p)),
                            t_s=str(t0 + float(s)) if s else ""))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["station", "t0", "p_s", "s_s", "t_p", "t_s"])
        w.writeheader()
        w.writerows(out)
    print("rows:", len(out), "events:", len(events), "->", OUT)
    from collections import Counter
    print("by station:", dict(Counter(r["station"] for r in out)))


if __name__ == "__main__":
    parse()

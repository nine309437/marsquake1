# -*- coding: utf-8 -*-
"""E2 事件表比对：USGS 重新查询 vs 现行缓存 e2_earth_events.csv。

目的：确认缓存里的 40 个事件是否就是 fetch_earth 的查询应得的事件；
若不同，看看差在哪里（事件集、距离、时间）。

输出：data/processed/e2_event_compare.txt
"""

import os
import sys
import csv
import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.taup import TauPyModel
from obspy.geodetics import gps2dist_azimuth

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
CACHE = os.path.join(PROC, "e2_earth_events.csv")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    out = []
    rows = list(csv.DictReader(open(CACHE, encoding="utf-8-sig")))
    dists = np.array([float(r["dist_km"]) for r in rows])
    out.append("缓存 %d 事件：距离 %.0f–%.0f km；60–165 km 内 %d 个"
               % (len(rows), dists.min(), dists.max(),
                  int(((dists >= 60) & (dists <= 165)).sum())))
    out.append("缓存 mag %.2f–%.2f；时间 %s → %s"
               % (min(float(r["mag"]) for r in rows), max(float(r["mag"]) for r in rows),
                  rows[0]["time"][:10], rows[-1]["time"][:10]))

    ev_client = Client("USGS", timeout=120)
    model = TauPyModel(model="ak135")
    lat, lon = 34.171, -118.171
    fresh = []
    for k in range(2):
        t0 = UTCDateTime("2019-%02d-01" % (1 + k * 6))
        t1 = t0 + 182 * 86400
        try:
            cat = ev_client.get_events(starttime=t0, endtime=t1,
                                       minmagnitude=2.0, latitude=lat, longitude=lon,
                                       maxradius=1.5)
        except Exception as e:
            out.append("查询失败 %s" % str(e)[:100])
            continue
        for ev in cat:
            try:
                o = ev.preferred_origin() or ev.origins[0]
                m, _, _ = gps2dist_azimuth(o.latitude, o.longitude, lat, lon)
                dist_km = m / 1000.0
                depth_km = (o.depth or 0.0) / 1000.0
                arr = model.get_travel_times(source_depth_in_km=max(depth_km, 0.1),
                                             distance_in_degree=dist_km / 111.19,
                                             phase_list=["Pg", "Pn", "P"])
                if not arr:
                    continue
                t_p = o.time + min(a.time for a in arr)
                fresh.append({"time": t_p, "dist_km": dist_km,
                              "mag": float(ev.magnitudes[0].mag) if ev.magnitudes else float("nan")})
            except Exception:
                continue
    fresh.sort(key=lambda r: r["time"])
    out.append("USGS 重新查询：%d 个候选事件（≤1.5°、M≥2.0，2019 全年两段）" % len(fresh))
    if fresh:
        fd = np.array([r["dist_km"] for r in fresh])
        out.append("新查询距离 %.0f–%.0f km；60–165 km 内 %d 个"
                   % (fd.min(), fd.max(), int(((fd >= 60) & (fd <= 165)).sum())))
        first40 = fresh[:40]
        out.append("前 40 个（按 P 到时排序）：距离 %.0f–%.0f km，mag %.2f–%.2f，时间 %s → %s"
                   % (min(r["dist_km"] for r in first40), max(r["dist_km"] for r in first40),
                      min(r["mag"] for r in first40), max(r["mag"] for r in first40),
                      str(first40[0]["time"])[:10], str(first40[-1]["time"])[:10]))

    # 比对：缓存时间与新查询时间是否匹配（±2 s）
    ft = np.array([r["time"].timestamp for r in fresh])
    hit = 0
    for r in rows:
        ts = UTCDateTime(r["time"]).timestamp
        if len(ft) and np.min(np.abs(ft - ts)) <= 2.0:
            hit += 1
    out.append("缓存 40 个事件中，能在新查询里找到（±2 s）的：%d" % hit)
    ft40 = np.array([r["time"].timestamp for r in fresh[:40]])
    hit40 = 0
    for r in rows:
        ts = UTCDateTime(r["time"]).timestamp
        if len(ft40) and np.min(np.abs(ft40 - ts)) <= 2.0:
            hit40 += 1
    out.append("缓存 40 个事件中，在“新查询前 40 个”里能找到（±2 s）的：%d" % hit40)

    txt = "\n".join(out)
    open(os.path.join(PROC, "e2_event_compare.txt"), "w", encoding="utf-8", newline="\n").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""解析 MQS QuakeML 目录，导出事件表与震相到时表。

MQS 目录（Marsquake Service）以 QuakeML 发布，内含：
  - event: 事件编号、时间、位置、震级、类型
  - origin: 发震时刻
  - pick/arrival: 各震相（Pg/Sg/P/S/PP/SS...）的到时 —— 这就是 E1 的评价基准

用法：
  python code/e1/mqs_catalog.py <catalog.xml> [输出目录]
"""

import sys
import os
import csv
from collections import Counter
from xml.etree import ElementTree as ET


NS = {"q": "http://quakeml.org/xmlns/bed/1.2",
      "q1": "http://quakeml.org/xmlns/quakeml/1.2"}


def strip_ns(tag):
    return tag.split("}")[-1]


def find_all(root, name):
    return [e for e in root.iter() if strip_ns(e.tag) == name]


def text_of(el, name, default=""):
    if el is None:
        return default
    for c in el:
        if strip_ns(c.tag) == name:
            return (c.text or "").strip()
    return default


def value_of(el, name, default=""):
    """QuakeML 里 time/latitude/longitude/depth/mag 都是 <name><value>…</value></name>。"""
    if el is None:
        return default
    for c in el:
        if strip_ns(c.tag) != name:
            continue
        v = text_of(c, "value")
        if v:
            return v
        return (c.text or "").strip()
    return default


# MQS 的 pick 里混着质量控制标签（noise_start/end、Peak_M…、*_spectral_*），
# 只有这些才是真正的震相到时
SEISMIC_PHASES = ("Pg", "Sg", "P", "S", "PP", "SS", "PcP", "ScS",
                  "Pdiff", "Sdiff", "PKP", "SKS", "Pn", "Sn", "PmP", "SmS")


def phase_class(phase):
    """把 MQS 震相统一成 P / S 两大类，便于和模型输出对比。"""
    if not phase:
        return ""
    if phase in ("Pg", "P", "Pn", "PmP", "PcP", "PP") or phase.startswith("P"):
        return "P"
    if phase in ("Sg", "S", "Sn", "SmS", "ScS", "SS") or phase.startswith("S"):
        return "S"
    return ""


def parse(path):
    tree = ET.parse(path)
    root = tree.getroot()

    events = []
    for ev in find_all(root, "event"):
        eid = ev.get("publicID", "").rsplit("/", 1)[-1]
        etype = text_of(ev, "type")
        desc = text_of(ev, "description") or text_of(ev, "eventType")

        origins = [o for o in ev if strip_ns(o.tag) == "origin"]
        pref_origin_id = text_of(ev, "preferredOriginID", "").rsplit("/", 1)[-1]
        mags = [m for m in ev if strip_ns(m.tag) == "magnitude"]
        pref_mag_id = text_of(ev, "preferredMagnitudeID", "").rsplit("/", 1)[-1]

        # 选优先 origin，没有就取第一个
        origin = None
        for o in origins:
            if o.get("publicID", "").rsplit("/", 1)[-1] == pref_origin_id:
                origin = o
                break
        if origin is None and origins:
            origin = origins[0]

        otime = value_of(origin, "time")
        lat = value_of(origin, "latitude")
        lon = value_of(origin, "longitude")
        depth = value_of(origin, "depth")

        mag = ""
        for m in mags:
            if m.get("publicID", "").rsplit("/", 1)[-1] == pref_mag_id:
                mag = value_of(m, "mag")
                break
        if not mag and mags:
            mag = value_of(mags[0], "mag")

        # 震相到时：只保留真正的震相，丢掉质量控制标签
        arrivals = []
        for p in ev:
            if strip_ns(p.tag) != "pick":
                continue
            pid = p.get("publicID", "").rsplit("/", 1)[-1]
            ptime = value_of(p, "time")
            raw = ""
            for c in p:
                if strip_ns(c.tag) == "phaseHint":
                    raw = value_of(p, "phaseHint") or (c.text or "").strip()
            if raw not in SEISMIC_PHASES:
                continue
            arrivals.append({"pick_id": pid, "time": ptime,
                             "phase": raw, "pclass": phase_class(raw)})

        events.append({
            "event_id": eid, "type": etype, "desc": desc,
            "time": otime, "lat": lat, "lon": lon, "depth": depth, "mag": mag,
            "n_arrivals": len(arrivals),
            "arrivals": arrivals,
        })

    return events


def main():
    path = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "data", "processed")
    os.makedirs(outdir, exist_ok=True)

    print(f"解析: {os.path.basename(path)}  ({os.path.getsize(path)/1e6:.1f} MB)")
    events = parse(path)
    print(f"事件数: {len(events)}")

    times = sorted(e["time"] for e in events if e["time"])
    if times:
        print(f"时间范围: {times[0]}  →  {times[-1]}")

    with_arr = [e for e in events if e["n_arrivals"] > 0]
    print(f"带震相拾取的事件: {len(with_arr)}")

    phases = Counter()
    for e in events:
        for a in e["arrivals"]:
            phases[a["phase"] or "(空)"] += 1
    print("震相分布（前 12）:")
    for ph, c in phases.most_common(12):
        print(f"    {ph:<6} {c}")

    types = Counter(e["type"] or "(空)" for e in events)
    print("事件类型:", dict(types.most_common(8)))

    # 导出事件表
    ev_csv = os.path.join(outdir, "mqs_events.csv")
    with open(ev_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "type", "time", "lat", "lon", "depth_m", "mag", "n_arrivals"])
        for e in events:
            w.writerow([e["event_id"], e["type"], e["time"], e["lat"], e["lon"],
                        e["depth"], e["mag"], e["n_arrivals"]])

    # 导出到时表
    arr_csv = os.path.join(outdir, "mqs_arrivals.csv")
    with open(arr_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "time", "phase"])
        for e in events:
            for a in e["arrivals"]:
                w.writerow([e["event_id"], a["time"], a["phase"]])

    print(f"\n已导出:\n  {ev_csv}\n  {arr_csv}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""E2c：补上 E2 的两个缺口 —— 人工 picks 真值 + 真正变化的震中距。

E2 原版问题：
  1. 真值来自 ak135 走时模型（误差 0.1–0.5 s），±0.1 s 一列无意义
  2. 40 个事件全在 60–165 km，无近震对照

关键做法（绕开 SCEDC 大查询反复 IncompleteRead）：
  - 先用 SCEDC **不带 arrivals** 按月查事件（快、稳定）
  - 选中事件后再按 **eventid 单独**查 arrivals（载荷小得多）
  - 拿不到人工 picks 的，用 ak135 补并标注来源

最后按震中距分箱统计退化曲线。

用法：
  python code/e2/e2c_analyst.py --target 30
"""

import sys
import os
import csv
import argparse

import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics.base import gps2dist_azimuth

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import picking_lib as L  # noqa: E402
from e2_degradation import (degrade_sampling, add_mars_noise, degrade_response,  # noqa: E402
                            mars_noise_template, fetch_waveform, TOLS)

PROC = os.path.join(BASE, "data", "processed")
CACHE = os.path.join(PROC, "e2c_catalog.csv")
NET, STA, SLAT, SLON = "CI", "PASC", 34.171, -118.171
DIST_BINS = [(0, 10), (10, 30), (30, 60), (60, 100), (100, 200)]


def step1_catalog():
    """不带 arrivals 按月查事件：速度快，且能列出 eventid。"""
    rows = []
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        print(f"  从缓存读取 {len(rows)} 个事件")
        return rows

    c = Client("SCEDC", timeout=180)
    for m in range(1, 7):
        t0 = UTCDateTime("2019-%02d-01" % m)
        t1 = t0 + 31 * 86400
        try:
            cat = c.get_events(starttime=t0, endtime=t1, minmagnitude=1.5,
                               latitude=SLAT, longitude=SLON, maxradius=0.9)
        except Exception as e:
            print(f"  {m:>2} 月失败: {str(e).split(chr(10))[0][:50]}")
            continue
        n0 = len(rows)
        for ev in cat:
            try:
                o = ev.preferred_origin() or ev.origins[0]
                if o.latitude is None or o.longitude is None or o.time is None:
                    continue
                mm, _, _ = gps2dist_azimuth(o.latitude, o.longitude, SLAT, SLON)
                rows.append({"eventid": str(ev.resource_id.id).split("/")[-1],
                             "time": str(o.time),
                             "dist_km": round(mm / 1000.0, 2),
                             "mag": ev.magnitudes[0].mag if ev.magnitudes else ""})
            except Exception:
                continue
        print(f"  {m:>2} 月: +{len(rows)-n0}，累计 {len(rows)}")
        with open(CACHE, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["eventid", "time", "dist_km", "mag"])
            w.writeheader(); w.writerows(rows)
    os.makedirs(PROC, exist_ok=True)
    with open(CACHE, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["eventid", "time", "dist_km", "mag"])
        w.writeheader(); w.writerows(rows)
    print(f"  目录已缓存 {len(rows)} 条")
    return rows


def step2_picks(rows, target=30):
    """按距离分箱挑事件，再逐个按 eventid 查 arrivals 取人工 P 到时。"""
    sel = []
    for lo, hi in DIST_BINS:
        cand = [r for r in rows if lo <= float(r["dist_km"]) < hi]
        cand.sort(key=lambda r: -(float(r["mag"]) if r["mag"] not in ("", None) else -9))
        sel.extend(cand[:max(4, target // len(DIST_BINS))])
    print(f"  选中 {len(sel)} 个事件（跨距离分箱）")

    c = Client("SCEDC", timeout=180)
    got = 0
    for i, r in enumerate(sel, 1):
        try:
            ev = c.get_events(eventid=r["eventid"], includearrivals=True)
        except Exception:
            r["p_time"] = ""; r["source"] = "none"
            continue
        if len(ev) == 0:
            r["p_time"] = ""; r["source"] = "none"
            continue
        e0 = ev[0]
        found = ""
        for p in e0.picks:
            if p.waveform_id.station_code != STA or p.time is None:
                continue
            if not (p.phase_hint or "").upper().startswith("P"):
                continue
            found = str(p.time)
            break
        r["p_time"] = found
        r["source"] = "analyst" if found else "none"
        if found:
            got += 1
        if i % 5 == 0:
            print(f"    {i}/{len(sel)}  人工 picks {got}")

    # 无人工 picks 的用 ak135 补
    from obspy.taup import TauPyModel
    model = TauPyModel(model="ak135")
    for r in sel:
        if r.get("p_time"):
            continue
        try:
            o_t = UTCDateTime(r["time"])
            arr = model.get_travel_times(source_depth_in_km=10.0,
                                         distance_in_degree=float(r["dist_km"]) / 111.19,
                                         phase_list=["Pg", "Pn", "P"])
            if arr:
                r["p_time"] = str(o_t + min(a.time for a in arr))
                r["source"] = "model"
        except Exception:
            pass
    print(f"  人工 picks {got} 个，其余用 ak135")
    return [r for r in sel if r.get("p_time")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=30)
    args = ap.parse_args()

    print("【1】SCEDC 事件目录（不带 arrivals）")
    rows = step1_catalog()

    print("\n【2】挑事件并逐个取人工 P 到时")
    sel = step2_picks(rows, target=args.target)
    if len(sel) < 5:
        print("事件太少"); return 1

    print("\n【3】火星噪声模板")
    nz = mars_noise_template()
    if nz is None:
        print("  失败"); return 1
    print("  OK")

    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("instance")

    COND = ["C0 基线", "C1 +采样率", "C2 +火星噪声", "C3 +仪器响应"]
    stats = {c: {t: 0 for t in TOLS} for c in COND}
    tot = {c: 0 for c in COND}
    by_bin = {b: {"n": 0, "hit": 0} for b in DIST_BINS}

    done = 0
    for i, r in enumerate(sel, 1):
        t_true = UTCDateTime(r["p_time"])
        dk = float(r["dist_km"])
        try:
            st = fetch_waveform(NET, STA, t_true)
        except Exception:
            continue
        if len(st) < 3:
            continue
        st = L.prep(st).slice(t_true - 10, t_true + 50)
        if len(st) == 0 or st[0].stats.npts < 3001:
            continue
        c1 = degrade_sampling(st)
        c2 = add_mars_noise(c1, nz, target_snr=2.0)
        c3 = degrade_response(c2)
        for name, s in zip(COND, [st, c1, c2, c3]):
            d = L.picks_detail(s, model, 0.05, 0.05)
            t0 = min(tr.stats.starttime for tr in s)
            ps = [t0 + x for x, _ in d.get("P", [])]
            tot[name] += 1
            if not ps:
                continue
            e = min(abs(p - t_true) for p in ps)
            for t in TOLS:
                if e <= t:
                    stats[name][t] += 1
            if name == "C3 +仪器响应":
                for b in DIST_BINS:
                    if b[0] <= dk < b[1]:
                        by_bin[b]["n"] += 1
                        if e <= 2.0:
                            by_bin[b]["hit"] += 1
                        break
        done += 1
        if i % 5 == 0:
            print(f"  {i}/{len(sel)}  完成 {done}")

    print(f"\n【4】成功 {done}")
    print("%-16s %10s %10s %10s" % ("条件", "±0.1 s", "±0.5 s", "±2.0 s"))
    for c in COND:
        m = max(tot[c], 1)
        print("%-16s %10s %10s %10s" % (c, f"{stats[c][0.1]}/{m}",
                                        f"{stats[c][0.5]}/{m}", f"{stats[c][2.0]}/{m}"))

    print("\n震中距分层（C3 条件，±2 s）：")
    for b in DIST_BINS:
        n, h = by_bin[b]["n"], by_bin[b]["hit"]
        print(f"  {b[0]:>3}-{b[1]:<3} km : {h}/{n}" + (f" ({100*h/n:.0f}%)" if n else " 无样本"))

    n_an = sum(1 for r in sel if r.get("source") == "analyst")
    print(f"\n真值来源：人工 picks {n_an}，ak135 {len(sel)-n_an}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

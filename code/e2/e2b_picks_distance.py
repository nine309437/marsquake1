# -*- coding: utf-8 -*-
"""E2b：补上 E2 的两个缺口 —— 人工 picks 真值 + 真正变化的震中距。

E2 原版的两个问题：
  1. 真值来自 ak135 走时模型（模型误差 0.1–0.5 s），导致 ±0.1 s 一列无意义
  2. 40 个事件全部落在 60–165 km，**没有近震对照**，震中距因素未真正变化

本脚本：
  - 按月分块查 SCEDC（带 includearrivals），拿 CI.PASC 的**分析员 P 拾取**作真值
  - 结果增量缓存到 CSV，某月失败不影响已得
  - 按震中距分箱挑事件，覆盖近震到远震
  - 对每个事件跑 C0–C3 退化链，按距离分箱统计

真值优先顺序：人工 picks > ak135 模型。若某事件没有人工 picks，用 ak135 并在输出中标注。

用法：
  python code/e2/e2b_picks_distance.py --picks-only     # 只抓 picks
  python code/e2/e2b_picks_distance.py                  # 完整跑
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
PICKS_CSV = os.path.join(PROC, "e2b_analyst_picks.csv")
NET, STA, SLAT, SLON = "CI", "PASC", 34.171, -118.171
# 距离分箱（km）：近震到远震
DIST_BINS = [(0, 10), (10, 30), (30, 60), (60, 100), (100, 200)]
PER_BIN = 8


def load_picks():
    rows = []
    if os.path.exists(PICKS_CSV):
        with open(PICKS_CSV, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    return rows


def save_picks(rows):
    os.makedirs(PROC, exist_ok=True)
    with open(PICKS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["time", "dist_km", "mag", "phase", "source"])
        w.writeheader()
        w.writerows(rows)


def fetch_picks_monthly():
    """按月查 SCEDC 的 PASC 拾取，增量落盘。"""
    rows = load_picks()
    seen = {r["time"] for r in rows}
    c = Client("SCEDC", timeout=240)
    got_new = 0
    for m in range(1, 13):
        t0 = UTCDateTime("2019-%02d-01" % m)
        t1 = t0 + 31 * 86400
        try:
            cat = c.get_events(starttime=t0, endtime=t1, minmagnitude=1.5,
                               latitude=SLAT, longitude=SLON, maxradius=0.9,
                               includearrivals=True)
        except Exception as e:
            print(f"  {m:>2} 月失败: {str(e).split(chr(10))[0][:50]}")
            continue
        n0 = got_new
        for ev in cat:
            for p in ev.picks:
                if p.waveform_id.station_code != STA or p.time is None:
                    continue
                ph = (p.phase_hint or "").upper()
                if not ph.startswith("P"):
                    continue
                key = str(p.time)
                if key in seen:
                    continue
                try:
                    o = ev.preferred_origin() or ev.origins[0]
                    if o.latitude is None or o.longitude is None:
                        continue
                    mm, _, _ = gps2dist_azimuth(o.latitude, o.longitude, SLAT, SLON)
                except Exception:
                    continue
                rows.append({"time": key, "dist_km": round(mm / 1000.0, 2),
                             "mag": ev.magnitudes[0].mag if ev.magnitudes else "",
                             "phase": ph, "source": "analyst"})
                seen.add(key)
                got_new += 1
                break
        print(f"  {m:>2} 月: +{got_new - n0}，累计 {len(rows)}")
        save_picks(rows)          # 每月落盘，防止后面失败丢结果
    return rows


def fill_with_model(rows, want=60):
    """若人工 picks 不足，用 USGS 目录 + ak135 补，并标注 source=model。"""
    if len(rows) >= want:
        return rows
    from obspy.taup import TauPyModel
    model = TauPyModel(model="ak135")
    c = Client("USGS", timeout=120)
    seen = {round(UTCDateTime(r["time"]).timestamp, 2) for r in rows}
    for k in range(2):
        t0 = UTCDateTime("2019-%02d-01" % (1 + k * 6))
        t1 = t0 + 182 * 86400
        try:
            cat = c.get_events(starttime=t0, endtime=t1, minmagnitude=2.0,
                               latitude=SLAT, longitude=SLON, maxradius=1.5)
        except Exception as e:
            print(f"  模型补充半年 {k+1} 失败: {str(e)[:50]}")
            continue
        for ev in cat:
            try:
                o = ev.preferred_origin() or ev.origins[0]
                if o.latitude is None or o.longitude is None or o.time is None:
                    continue
                mm, _, _ = gps2dist_azimuth(o.latitude, o.longitude, SLAT, SLON)
                arr = model.get_travel_times(source_depth_in_km=max((o.depth or 0) / 1000.0, 0.1),
                                             distance_in_degree=mm / 1000.0 / 111.19,
                                             phase_list=["Pg", "Pn", "P"])
                if not arr:
                    continue
                tp = o.time + min(a.time for a in arr)
            except Exception:
                continue
            if round(tp.timestamp, 2) in seen:
                continue
            rows.append({"time": str(tp), "dist_km": round(mm / 1000.0, 2),
                         "mag": ev.magnitudes[0].mag if ev.magnitudes else "",
                         "phase": "P", "source": "model"})
            seen.add(round(tp.timestamp, 2))
            if len(rows) >= want:
                break
        if len(rows) >= want:
            break
    save_picks(rows)
    return rows


def select_by_distance(rows, per_bin=PER_BIN):
    """按距离分箱各取若干，覆盖近震到远震。"""
    picked = []
    for lo, hi in DIST_BINS:
        cand = [r for r in rows if lo <= float(r["dist_km"]) < hi]
        # 人工 picks 优先；同来源内按震级降序（高信噪比更容易测出真实退化）
        cand.sort(key=lambda r: (r["source"] != "analyst",
                                 -(float(r["mag"]) if r["mag"] not in ("", None) else -9)))
        picked.extend(cand[:per_bin])
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks-only", action="store_true")
    ap.add_argument("--per-bin", type=int, default=PER_BIN)
    args = ap.parse_args()

    print("【1】抓 SCEDC 人工 picks（按月分块）")
    rows = fetch_picks_monthly()
    n_an = sum(1 for r in rows if r["source"] == "analyst")
    print(f"  人工 picks 共 {n_an} 条")
    if n_an < 30:
        print("  人工 picks 偏少，用 ak135 补充")
        rows = fill_with_model(rows, want=80)
        n_an = sum(1 for r in rows if r["source"] == "analyst")
        print(f"  补充后共 {len(rows)} 条（人工 {n_an}）")
    if args.picks_only:
        return 0

    sel = select_by_distance(rows, per_bin=args.per_bin)
    print(f"\n【2】按距离分箱选事件 {len(sel)} 个")
    for lo, hi in DIST_BINS:
        n = sum(1 for r in sel if lo <= float(r["dist_km"]) < hi)
        print(f"  {lo:>3}-{hi:<3} km : {n}")

    print("\n【3】取火星噪声模板")
    nz = mars_noise_template()
    if nz is None:
        print("  失败"); return 1
    print("  OK")

    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("instance")

    COND = ["C0 基线", "C1 +采样率", "C2 +火星噪声", "C3 +仪器响应"]
    stats = {c: {t: 0 for t in TOLS} for c in COND}
    tot = {c: 0 for c in COND}
    by_bin = {b: {"n": 0, "hit": 0} for b in DIST_BINS}   # C3 条件下 ±2 s

    done = 0
    for i, r in enumerate(sel, 1):
        t_true = UTCDateTime(r["time"])
        dk = float(r["dist_km"])
        try:
            st = fetch_waveform(NET, STA, t_true)
        except Exception:
            continue
        if len(st) < 3:
            continue
        st = L.prep(st)
        st = st.slice(t_true - 10, t_true + 50)
        if len(st) == 0 or st[0].stats.npts < 3001:
            continue

        c1 = degrade_sampling(st)
        c2 = add_mars_noise(c1, nz, target_snr=2.0)
        c3 = degrade_response(c2)
        chain = list(zip(COND, [st, c1, c2, c3]))

        for name, s in chain:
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

    print(f"\n【4】结果（成功 {done} 个）")
    print("%-16s %10s %10s %10s" % ("条件", "±0.1 s", "±0.5 s", "±2.0 s"))
    for c in COND:
        m = max(tot[c], 1)
        print("%-16s %10s %10s %10s" % (c, f"{stats[c][0.1]}/{m}",
                                        f"{stats[c][0.5]}/{m}", f"{stats[c][2.0]}/{m}"))

    print("\n震中距分层（C3 条件，±2 s）：")
    for b in DIST_BINS:
        n, h = by_bin[b]["n"], by_bin[b]["hit"]
        if n:
            print(f"  {b[0]:>3}-{b[1]:<3} km : {h}/{n} ({100*h/n:.0f}%)")
        else:
            print(f"  {b[0]:>3}-{b[1]:<3} km : 无样本")

    n_an_used = sum(1 for r in sel if r["source"] == "analyst")
    print(f"\n真值来源：人工 picks {n_an_used} 个，ak135 模型 {len(sel)-n_an_used} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())

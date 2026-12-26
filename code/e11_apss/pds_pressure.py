# -*- coding: utf-8 -*-
"""E11b：从 NASA PDS(APSS ps_bundle) 按 HTTP Range 取事件时刻的气压。

前提（已实测）：
  - 服务器支持 Range（返回 206，Accept-Ranges: bytes）
  - 单个 sol 文件约 90 MB（10 Hz、PRESSURE 单位 Pa、含 UTC 与 LMST 列）
  - 产品索引 insight_ps_data_calibrated_del_1-14.csv 给出每个产品的 UTC 起止
  - 目录名不规整（sol_0123_0210 是 88 个 sol），必须从目录列表建立映射

流程：
  1. 抓 data_calibrated/ 下的 sol_* 目录名 → 每个目录的 sol 范围
  2. 抓索引 CSV → sol → (UTC start, stop)
  3. 对每个事件，找到覆盖它的产品，按「事件在文件时段内的比例」估算字节偏移
  4. Range 取 4 MB 连续块，按 UTC 截取 ±1 h，算气压统计
  5. 落盘 data/processed/e11b_pressure.csv

用法：
  python code/e11_apss/pds_pressure.py --limit 6
  python code/e11_apss/pds_pressure.py --limit 200
"""

import sys
import os
import csv
import re
import argparse

import numpy as np
from obspy import UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
V14 = os.path.join(BASE, "data", "processed", "v14")
OUT = os.path.join(BASE, "data", "processed", "e11b_pressure.csv")

PS = "https://atmos.nmsu.edu/PDS/data/PDS4/InSight/ps_bundle/data_calibrated"
INDEX = ("https://pds-atmospheres.nmsu.edu/data_and_services/atmospheres_data/"
         "INSIGHT/logs/insight_ps_data_calibrated_del_1-14.csv")
UA = {"User-Agent": "Mozilla/5.0"}
CHUNK = 1024 * 1024


def http(url, headers=None, method="GET"):
    import urllib.request
    h = dict(UA)
    if headers:
        h.update(headers)
    return urllib.request.urlopen(urllib.request.Request(url, headers=h, method=method),
                                  timeout=180)


def list_dirs():
    """返回 [(lo, hi, dirname)]。"""
    out = []
    with http(PS + "/") as r:
        body = r.read().decode("utf-8", "replace")
    for h in re.findall(r'href=["\']([^"\']+)["\']', body, flags=re.I):
        m = re.search(r"sol_(\d{4})_(\d{4})/?$", h)
        if m:
            out.append((int(m.group(1)), int(m.group(2)), h.rstrip("/")))
    return sorted(set(out))


def load_index():
    """sol -> (start, stop) UTCDateTime。"""
    with http(INDEX) as r:
        body = r.read().decode("utf-8", "replace")
    rows = list(csv.reader(body.splitlines()))
    if not rows:
        return {}
    hdr = rows[0]
    try:
        i_urn = hdr.index("URN")
        i_s = hdr.index("Start Time")
        i_e = hdr.index("Stop Time")
        i_sol = hdr.index("sol_number")
    except ValueError:
        return {}
    m = {}
    for r in rows[1:]:
        if len(r) <= max(i_urn, i_s, i_e, i_sol):
            continue
        if "ps_calib" not in r[i_urn] or "event" in r[i_urn]:
            continue
        try:
            m[int(r[i_sol])] = (UTCDateTime(r[i_s]), UTCDateTime(r[i_e]))
        except Exception:
            continue
    return m


def sol_url(sol, dirs):
    for lo, hi, name in dirs:
        if lo <= sol <= hi:
            return f"{PS}/{name}/ps_calib_{sol:04d}_01.csv"
    return None


def head_size(url):
    try:
        with http(url, method="HEAD") as r:
            return int(r.headers.get("Content-Length") or 0)
    except Exception:
        return 0


def fetch_pressure(url, size, t_event, start, stop, span_s=3600.0):
    """按比例估算偏移取一块，返回落在 t_event±span_s 内的 (ts, ps)。"""
    total = float(stop - start)
    if total <= 0:
        return None, None
    frac = float((t_event - start) / total)
    frac = min(max(frac, 0.0), 1.0)
    a = max(0, int(size * frac) - CHUNK // 2)
    b = min(size - 1, a + CHUNK - 1)
    try:
        with http(url, {"Range": f"bytes={a}-{b}"}) as r:
            body = r.read().decode("utf-8", "replace")
    except Exception:
        return None, None

    ts, ps = [], []
    for line in body.splitlines():
        parts = line.split(",")
        if len(parts) < 6:
            continue
        utc = parts[4].strip()
        if not utc.endswith("Z"):
            continue
        try:
            ts.append(UTCDateTime(utc.replace("T", " ")).timestamp)
            ps.append(float(parts[5]))
        except Exception:
            continue
    if not ts:
        return None, None
    ts = np.array(ts); ps = np.array(ps)
    m = np.abs(ts - t_event.timestamp) <= span_s
    if int(m.sum()) < 10:
        return None, None
    return ts[m], ps[m]


def _dump(rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def fetch_range_with_retry(url, a, b, tries=4):
    """Range 取 [a,b]，返回 (body, total_size)。失败按指数退避重试。"""
    import time as _t
    last = None
    for k in range(tries):
        try:
            with http(url, {"Range": f"bytes={a}-{b}"}) as r:
                body = r.read().decode("utf-8", "replace")
                cr = r.headers.get("Content-Range") or ""
                total = 0
                m = cr.split("/")
                if len(m) == 2 and m[1].strip().isdigit():
                    total = int(m[1].strip())
                return body, total
        except Exception as e:
            last = e
            _t.sleep(3 * (2 ** k))
    return None, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--span", type=float, default=300.0)
    args = ap.parse_args()

    print("【1】目录表")
    dirs = list_dirs()
    print(f"  sol 目录 {len(dirs)} 个: {dirs[0][2]} … {dirs[-1][2]}")

    print("【2】产品索引")
    cache_idx = os.path.join(BASE, "data", "processed", "e11b_index.csv")
    idx = load_index()
    print(f"  可用产品 {len(idx)} 个，sol 范围 {min(idx)}–{max(idx)}")

    print("【3】事件")
    evs = []
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                try:
                    evs.append((r["event_id"], UTCDateTime(r["time"])))
                except Exception:
                    pass
    evs.sort(key=lambda x: x[1])
    # 只留有气压产品覆盖的
    keep = []
    for eid, t in evs:
        for sol, (s0, s1) in idx.items():
            if s0 <= t <= s1:
                keep.append((eid, t, sol))
                break
    print(f"  Pg 事件 {len(evs)}，其中有气压覆盖 {len(keep)}")
    sel = keep[:args.limit] if args.limit else keep

    rows = []
    ok = bad = 0
    size_cache = {}
    for i, (eid, t, sol) in enumerate(sel, 1):
        u = sol_url(sol, dirs)
        if not u:
            bad += 1
            continue
        s0, s1 = idx[sol]
        size = size_cache.get(u, 0)
        frac = float((t - s0) / (s1 - s0)) if s1 > s0 else 0.0
        frac = min(max(frac, 0.0), 1.0)
        # 先用一次 Range 探到总长度；拿不到就用经验值 90 MB 兜底再取窗
        probe_a = max(0, int(90e6 * frac) - 2000)
        body0, total = fetch_range_with_retry(u, probe_a, probe_a + 3999)
        if total > 0:
            size_cache[u] = total
            size = total
        elif size <= 0:
            bad += 1
            continue
        size = size_cache.get(u, 90 * 1024 * 1024)
        ts, ps = fetch_pressure(u, size, t, s0, s1, span_s=args.span)
        if ts is None:
            bad += 1
            continue
        ok += 1
        rows.append({"event_id": eid, "time": str(t), "sol": sol,
                     "p_mean": round(float(np.mean(ps)), 2),
                     "p_std": round(float(np.std(ps)), 3),
                     "p_min": round(float(np.min(ps)), 2),
                     "p_max": round(float(np.max(ps)), 2),
                     "n": int(len(ps))})
        if i % 5 == 0:
            _dump(rows)
            print(f"  {i}/{len(sel)}  成功 {ok} 失败 {bad}")

    print(f"\n【4】成功 {ok}，失败 {bad}")
    if rows:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"产物: {OUT}")
        for r in rows[:3]:
            print("  ", r)
        p = np.array([r["p_std"] for r in rows])
        print(f"\n气压标准差（±{args.span/3600:.0f} h 内）：中位 {np.median(p):.2f} Pa，"
              f"范围 {p.min():.2f}–{p.max():.2f} Pa")
    return 0


if __name__ == "__main__":
    sys.exit(main())

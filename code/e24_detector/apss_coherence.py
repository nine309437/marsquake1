# -*- coding: utf-8 -*-
"""管线一：气压相干性否决 —— 2.4 Hz 包络 vs 气压变化率。

输入：data/processed/e24_located_windows.csv（事件 + 虚警窗的原始定位，r>0.99）
数据：PDS APSS PS calibrated，10 Hz，含 UTC 列（每 sol 一个 CSV）
输出：data/processed/apss_coherence.csv

流程：按 sol 分组 → 每个 sol 只流式下载一次（只保留目标窗 ±2 s 的行）→
      2.2–2.6 Hz 包络 与 dP/dt 的 Welch 相干（fs=10, nperseg=128），取 0.02–0.5 Hz 均值。
"""

import os
import sys
import csv
import ssl
import urllib.request
import numpy as np
from obspy import read, UTCDateTime
from scipy import signal
from datetime import datetime, timezone
sys.path.insert(0, HERE := os.path.dirname(os.path.abspath(__file__)))
from apss_range import fetch_rows, sol_of as _sol_of

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
RAW = os.path.join(BASE, "data", "raw", "insight")
IN_CSV = os.path.join(PROC, "e24_located_windows.csv")
OUT_CSV = os.path.join(PROC, "apss_coherence.csv")

BASE_URL = ("https://pds-atmospheres.nmsu.edu/PDS/data/PDS4/InSight/ps_bundle/"
            "data_calibrated/")
SOL_DIRS = [(0, 122, "sol_0000_0122"), (123, 210, "sol_0123_0210"),
            (211, 300, "sol_0211_0300"), (301, 389, "sol_0301_0389"),
            (390, 477, "sol_0390_0477"), (478, 566, "sol_0478_0566"),
            (567, 668, "sol_0567_0668"), (669, 745, "sol_0669_0745")]
T235 = datetime(2019, 7, 25, 16, 13, 52, 687000, tzinfo=timezone.utc).timestamp()
SOL_LEN = 88775.244
CTX = ssl._create_unverified_context()
FS_S, FS_P = 20.0, 10.0


def sol_of(ts):
    return int(235 + np.floor((ts - T235) / SOL_LEN))


def sol_dir(sol):
    for a, b, name in SOL_DIRS:
        if a <= sol <= b:
            return name
    return None


def fetch_window(sol, t_lo, t_hi):
    d = sol_dir(sol)
    if d is None:
        return None
    url = BASE_URL + "%s/ps_calib_%04d_01.csv" % (d, sol)
    ts, ps = [], []
    try:
        with urllib.request.urlopen(url, timeout=300, context=CTX) as r:
            for raw in r:
                line = raw.decode("ascii", "replace")
                if line.startswith("AOBT"):
                    continue
                p = line.split(",")
                if len(p) < 6:
                    continue
                try:
                    t = datetime.strptime(p[4][:24].rstrip("Z"), "%Y-%jT%H:%M:%S.%f") \
                        .replace(tzinfo=timezone.utc).timestamp()
                except Exception:
                    continue
                if t < t_lo:
                    continue
                if t > t_hi:
                    break
                try:
                    v = float(p[5])
                except Exception:
                    continue
                ts.append(t); ps.append(v)
    except Exception as e:
        print("    sol %d 下载失败：%s" % (sol, str(e)[:60]), flush=True)
        return None
    if len(ts) < 200:
        return None
    return np.array(ts), np.array(ps)


def env_from_file(fn, t0):
    st = read(os.path.join(RAW, fn)); st.merge(method=1, fill_value="interpolate")
    seg = st.slice(t0, t0 + 61, nearest_sample=True)
    tr = seg.select(component="U")[0]
    x = np.asarray(tr.data, dtype=np.float64)
    sos = signal.butter(4, [2.2, 2.6], btype="bandpass", fs=FS_S, output="sos")
    b = signal.sosfiltfilt(sos, x)
    env = np.abs(signal.hilbert(b))
    n = len(env) // 2 * 2
    return env[:n].reshape(-1, 2).mean(1), tr.stats.starttime


def coherence(t_seis, env, t_press, pres):
    t0 = max(t_seis, t_press[0])
    t1 = min(t_seis + len(env) / FS_S, t_press[-1])
    grid = np.arange(t0, t1, 1.0 / FS_P)
    if len(grid) < 40:
        return None
    e = np.interp(grid, t_seis + np.arange(len(env)) / FS_S, env)
    pv = np.interp(grid, t_press, pres)
    dp = np.gradient(pv, 1.0 / FS_P)
    nper = int(min(128, len(grid) // 2))
    f, C = signal.coherence(e - e.mean(), dp - dp.mean(), fs=FS_P, nperseg=nper)
    m = (f >= 0.02) & (f <= 0.5)
    return float(np.mean(C[m])) if m.any() else None


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    rows = [r for r in csv.DictReader(open(IN_CSV, encoding="utf-8")) if float(r["r"]) > 0.99]
    done_map = {}
    if os.path.exists(OUT_CSV):
        for r in csv.DictReader(open(OUT_CSV, encoding="utf-8")):
            if r["coherence"].strip():
                done_map[(r["file"], r["t0_iso"])] = r["coherence"]
    n_all = len(rows)
    rows = [r for r in rows if (r["file"], r["t0_iso"]) not in done_map]
    print("已有 %d 条，待补 %d 条（总 %d）" % (len(done_map), len(rows), n_all), flush=True)
    print("可用窗 %d" % len(rows), flush=True)

    items = []
    for r in rows:
        t0 = UTCDateTime(r["t0_iso"])
        env, st0 = env_from_file(r["file"], t0)
        ts = float(st0.timestamp)
        items.append(dict(kind=r["kind"], p=float(r["p_event"]), file=r["file"],
                          t0=r["t0_iso"], ts=ts, env=env, sol=sol_of(ts)))
    by_sol = {}
    for it in items:
        by_sol.setdefault(it["sol"], []).append(it)
    print("涉及 %d 个 sol" % len(by_sol), flush=True)

    out, done = [], 0
    for sol, group in sorted(by_sol.items()):
        lo = min(g["ts"] for g in group) - 2
        hi = max(g["ts"] for g in group) + 63
        w = fetch_rows(sol, lo, hi)
        if w is None:
            w = fetch_rows(sol + 1, lo, hi)
        for g in group:
            if w is None:
                coh = ""
            else:
                tp = np.array([x[0] for x in w])
                pv = np.array([x[1] for x in w])
                coh = coherence(g["ts"], g["env"], tp, pv)
            out.append((g["kind"], g["p"], g["file"], g["t0"], sol,
                        "" if coh in (None, "") else "%.4f" % coh))
        done += 1
        merged = {}
        if os.path.exists(OUT_CSV):
            for r in csv.DictReader(open(OUT_CSV, encoding="utf-8")):
                merged[(r["file"], r["t0_iso"])] = r
        for r in out:
            merged[(r[2], r[3])] = dict(kind=r[0], p_event=r[1], file=r[2],
                                        t0_iso=r[3], sol=str(r[4]), coherence=r[5])
        with open(OUT_CSV, "w", encoding="utf-8", newline="\n") as _f:
            _w = csv.writer(_f)
            _w.writerow(["kind", "p_event", "file", "t0_iso", "sol", "coherence"])
            for k, v in merged.items():
                _w.writerow([v["kind"], v["p_event"], v["file"], v["t0_iso"],
                             v["sol"], v["coherence"]])
        print("  sol %d (%d 窗) %s  %d/%d" %
              (sol, len(group), "无气压" if w is None else "ok", done, len(by_sol)), flush=True)

    print("done, merged ->", OUT_CSV)


if __name__ == "__main__":
    main()




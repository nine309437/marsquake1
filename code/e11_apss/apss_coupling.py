# -*- coding: utf-8 -*-
"""E11：APSS 气压与地震能量的耦合（小样本演示）。

背景：
  APSS 气压通道 XB.ELYSE.50.VDO 只在 2019-01-12 ~ 2019-05-10 有数据
  （风速 VWS 完全没有）。而 MQS v3 目录在这段窗口里只有 6 个 Pg 事件。
  所以无法做文献里那种「大气回归 + 减法」，但可以做**耦合关系的直接验证**：
  气压波动与低频地震能量的时变是否同步。

流程：
  1. 找出 APSS 覆盖期内的事件日
  2. 补齐缺失的地震数据（02.BH?）
  3. 下载同日气压 XB.ELYSE.50.VDO
  4. 在 0.4–1 Hz 与 2.2–2.6 Hz 两个频带，比较「事件时刻」与「同日静窗」的
     地震包络强度，并给出与气压的相关性
"""

import sys
import os
import csv
import glob

import numpy as np
from scipy.signal import butter, filtfilt
from obspy import UTCDateTime, read
from obspy.clients.fdsn import Client

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
import picking_lib as L  # noqa: E402

BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
PRES = os.path.join(BASE, "data", "raw", "apss")
PROC = os.path.join(BASE, "data", "processed")
os.makedirs(PRES, exist_ok=True)

SR = 100.0
BANDS = [(0.4, 1.0), (2.2, 2.6)]
APSS_LO = UTCDateTime("2019-01-12")
APSS_HI = UTCDateTime("2019-05-11")


def bandpass(x, lo, hi, sr=SR):
    ny = sr / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def events_in_apss():
    pg = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])
    return {k: v for k, v in pg.items() if APSS_LO <= v <= APSS_HI}


def ensure_seismic(days):
    c = Client("EARTHSCOPE", timeout=300)
    for d in days:
        out = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % d.replace("-", ""))
        if os.path.exists(out) and os.path.getsize(out) > 100000:
            print(f"  地震 {d} 已有")
            continue
        try:
            st = c.get_waveforms("XB", "ELYSE", "02", "BH?",
                                 UTCDateTime(d), UTCDateTime(d) + 86400)
            st.write(out, format="MSEED")
            print(f"  地震 {d} 下载 {len(st)} 道 {os.path.getsize(out)/1e6:.1f} MB")
        except Exception as e:
            print(f"  地震 {d} 失败 {str(e).split(chr(10))[0][:60]}")


def ensure_pressure(days):
    c = Client("EARTHSCOPE", timeout=300)
    for d in days:
        out = os.path.join(PRES, "XB.ELYSE.50.VDO.%s.mseed" % d.replace("-", ""))
        if os.path.exists(out) and os.path.getsize(out) > 10000:
            print(f"  气压 {d} 已有")
            continue
        try:
            st = c.get_waveforms("XB", "ELYSE", "50", "VDO",
                                 UTCDateTime(d), UTCDateTime(d) + 86400)
            st.write(out, format="MSEED")
            tr = st[0]
            print(f"  气压 {d} 下载 {len(st)} 道 sr={tr.stats.sampling_rate:g} "
                  f"范围 {float(np.min(tr.data)):.3g}~{float(np.max(tr.data)):.3g}")
        except Exception as e:
            print(f"  气压 {d} 失败 {str(e).split(chr(10))[0][:60]}")


def main():
    ev = events_in_apss()
    print(f"APSS 覆盖期内的 Pg 事件: {len(ev)}")
    for k, v in sorted(ev.items(), key=lambda x: x[1]):
        print(f"  {k}  {v}")

    days = sorted({t.strftime("%Y-%m-%d") for t in ev.values()})
    print(f"\n涉及 {len(days)} 天: {', '.join(days)}")

    print("\n补齐数据:")
    ensure_seismic(days)
    ensure_pressure(days)

    # 读取气压，建立插值函数
    pres = {}
    for d in days:
        f = os.path.join(PRES, "XB.ELYSE.50.VDO.%s.mseed" % d.replace("-", ""))
        if os.path.exists(f):
            st = read(f)
            tr = st[0]
            pres[d] = tr
    print(f"\n可用气压日: {len(pres)}")

    print("\n事件 vs 同日静窗（地震包络）：")
    print("%-14s %-10s %-12s %12s %12s %8s" % ("事件", "日期", "频带", "事件包络", "静窗包络", "比值"))
    for eid, t in sorted(ev.items(), key=lambda x: x[1]):
        d = t.strftime("%Y-%m-%d")
        f = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % d.replace("-", ""))
        if not os.path.exists(f):
            continue
        win = read(f).slice(t - 20, t + 40)
        if len(win) == 0:
            continue
        st = L.prep(win)
        z = st.select(component="Z")[0].data.astype(float)
        if len(z) < 5000:
            continue
        pgidx = int(20 * SR)
        for lo, hi in BANDS:
            xb = bandpass(z, lo, hi)
            ev_env = float(np.mean(np.abs(xb[pgidx - 100: pgidx + 300])))
            # 同日静窗（远离事件）
            try:
                q = read(f).slice(t - 7200, t - 7200 + 60)
                qs = L.prep(q)
                qz = qs.select(component="Z")[0].data.astype(float)
                qb = bandpass(qz[:len(z)], lo, hi)
                q_env = float(np.mean(np.abs(qb[5000: 5400])))
            except Exception:
                q_env = np.nan
            ratio = ev_env / q_env if q_env and q_env > 0 else np.nan
            print("%-14s %-10s %-12s %12.3e %12.3e %8.2f"
                  % (eid, d, "%g-%g Hz" % (lo, hi), ev_env, q_env, ratio))

    # 气压与地震能量的整体相关（用所有可用气压日的连续段）
    if pres:
        print("\n气压与 0.4–1 Hz 地震能量的相关（逐日，每小时一个样本）：")
        xs, ys = [], []
        for d, ptr in pres.items():
            f = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % d.replace("-", ""))
            if not os.path.exists(f):
                continue
            try:
                st = L.prep(read(f))
                z = st.select(component="Z")[0]
            except Exception:
                continue
            xb = bandpass(z.data.astype(float), 0.4, 1.0)
            n_h = int(3600 * SR)
            m = min(len(xb) // n_h, int(ptr.stats.npts / ptr.stats.sampling_rate / 3600))
            for h in range(m):
                seg = xb[h * n_h:(h + 1) * n_h]
                e = float(np.mean(np.abs(seg)))
                p0 = int(h * 3600 * ptr.stats.sampling_rate)
                p1 = int((h + 1) * 3600 * ptr.stats.sampling_rate)
                pseg = ptr.data[p0:p1]
                xs.append(float(np.std(pseg)))
                ys.append(e)
        if len(xs) > 10:
            r = float(np.corrcoef(xs, ys)[0, 1])
            print(f"  样本 {len(xs)} 小时，相关系数 r = {r:+.3f}")
        else:
            print(f"  样本不足（{len(xs)}）")

    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""C 步骤：去仪器响应 + 0.5 Hz 高通，检查掉拾取是不是「未校正长周期」造成的。

对比四种预处理（同一事件、同一模型、同一阈值），一次只改一个变量：
  P0  基线：只去趋势 + 归一化（当前 eval_e1 用的标准）
  P1  + 0.5 Hz 高通（不下载响应，只滤长周期）
  P2  + 去仪器响应（模拟成速度）+ 0.5 Hz 高通
  P3  + 去响应 + 2 Hz 高通（看更狠的高通能否救回）

输出：每事件的 max P 概率与拾取数，最后给汇总。

用法：python code/e1/step_c_response.py
"""

import sys
import os
import csv
import glob

import numpy as np
from obspy import read, UTCDateTime
from obspy.clients.fdsn import Client

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import picking_lib as L

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")
INV_PATH = os.path.join(RAW, "XB_ELYSE_inventory.xml")

WIN_BEFORE, WIN_AFTER = 10.0, 20.01


def get_inventory():
    """下载并缓存 StationXML（含响应）。"""
    if os.path.exists(INV_PATH) and os.path.getsize(INV_PATH) > 5000:
        print(f"  使用缓存响应文件: {os.path.basename(INV_PATH)}")
        return read_inv()
    print("  下载 StationXML（含仪器响应）…")
    c = Client("EARTHSCOPE", timeout=300)
    inv = c.get_stations(network="XB", station="ELYSE", location="02",
                         channel="BH?", level="response")
    inv.write(INV_PATH, format="STATIONXML")
    print(f"  已保存 {os.path.getsize(INV_PATH)/1024:.0f} KB")
    return inv


def read_inv():
    from obspy import read_inventory
    return read_inventory(INV_PATH)


def prep_basic(st):
    """P0 基线标准。"""
    s = L.rename_zne(st.copy())
    for tr in s:
        tr.detrend("demean")
        tr.detrend("linear")
    s.resample(100.0)
    for tr in s:
        p = float(np.max(np.abs(tr.data))) if tr.stats.npts else 0.0
        if p > 0:
            tr.data = (tr.data / p).astype(tr.data.dtype)
    return s


def hl(st, freq):
    s = st.copy()
    for tr in s:
        tr.filter("highpass", freq=freq, corners=4, zerophase=True)
    return s


def norm(st):
    s = st.copy()
    for tr in s:
        p = float(np.max(np.abs(tr.data))) if tr.stats.npts else 0.0
        if p > 0:
            tr.data = (tr.data / p).astype(tr.data.dtype)
    return s


def remove_resp(st, inv):
    """去仪器响应（模拟成速度）。

    实测参数：output=VEL、pre_filt=(0.02, 0.05, 8.0, 9.5)、water_level=60。
    注意：不能用 zero_mean/taper 这类参数，也不要把 pre_filt 上沿贴到
    10 Hz（20 Hz 数据的 Nyquist），否则 raise 之后整条会被静默跳过、
    表里显示成 nan（实测踩过）。
    """
    s = st.copy()
    try:
        s.detrend("linear")
        s.remove_response(inventory=inv, output="VEL", water_level=60,
                          pre_filt=(0.02, 0.05, 8.0, 9.5))
        if not all(np.all(np.isfinite(tr.data)) for tr in s):
            return st, False
        return s, True
    except Exception as e:
        print("    去响应失败:", str(e)[:80])
        return st, False


def main():
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("instance")
    inv = get_inventory()

    catalog = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                catalog[r["event_id"]] = UTCDateTime(r["time"])

    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))

    stages = ["P0 基线", "P1 +0.5Hz高通", "P2 去响应+0.5Hz", "P3 去响应+2Hz"]
    stats = {s: {"pmax": [], "npick": 0, "n": 0} for s in stages}

    print("\n%-12s %10s %10s %10s %10s" % ("event", "P0", "P1", "P2", "P3"))
    for eid, pg in sorted(catalog.items()):
        f = None
        for p, t0, t1 in spans:
            if t0 <= pg <= t1:
                f = p
                break
        if f is None:
            continue

        raw = read(f).slice(pg - WIN_BEFORE, pg + WIN_AFTER)
        if len(raw) == 0:
            continue

        cases = []
        # P0
        cases.append(("P0 基线", prep_basic(raw)))
        # P1：先高通过再归一化（在 100 Hz 上做）
        s1 = L.rename_zne(raw.copy())
        for tr in s1:
            tr.detrend("demean"); tr.detrend("linear")
        s1.resample(100.0)
        cases.append(("P1 +0.5Hz高通", norm(hl(s1, 0.5))))
        # P2：去响应 + 0.5 Hz
        # 关键：去响应必须在「原始通道名（U/V/W）」下做，
        # 因为响应文件里的元件就是 BHU/BHV/BHW；先改名会报
        # "No matching response information found"（实测踩过）。
        s2, ok2 = remove_resp(raw.copy(), inv)
        if ok2:
            s2 = L.rename_zne(s2)
            if s2[0].stats.sampling_rate != 100.0:
                s2.resample(100.0)
            cases.append(("P2 去响应+0.5Hz", norm(hl(s2, 0.5))))
        # P3：去响应 + 2 Hz
        if ok2:
            s3 = s2.copy()
            cases.append(("P3 去响应+2Hz", norm(hl(s3, 2.0))))

        line = {}
        for tag, st in cases:
            st = st.copy()
            if st[0].stats.sampling_rate != 100.0:
                st.resample(100.0)
            if st[0].stats.npts < 3001:
                continue
            detail = L.picks_detail(st, model, 0.0, 0.0)   # 阈值 0：拿全部原始拾取
            ann = model.annotate(st)
            p_trace = [tr for tr in ann if tr.id.endswith("PhaseNet_P")]
            pmax = float(np.max(p_trace[0].data)) if p_trace else 0.0
            line[tag] = pmax
            stats[tag]["pmax"].append(pmax)
            stats[tag]["npick"] += len(detail.get("P", []))
            stats[tag]["n"] += 1

        print("%-12s %10s %10s %10s %10s" % (
            eid,
            "%.4f" % line.get("P0 基线", np.nan),
            "%.4f" % line.get("P1 +0.5Hz高通", np.nan),
            "%.4f" % line.get("P2 去响应+0.5Hz", np.nan),
            "%.4f" % line.get("P3 去响应+2Hz", np.nan),
        ))

    print("\n" + "=" * 60)
    print("%-20s %10s %12s %10s" % ("预处理", "P概率中位", "P概率最大", "总拾取数"))
    for s in stages:
        v = stats[s]["pmax"]
        if v:
            print("%-20s %10.4f %12.4f %10d" % (s, np.median(v), np.max(v), stats[s]["npick"]))
        else:
            print("%-20s %10s %12s %10d" % (s, "无数据", "无数据", 0))

    print("\n判定：若 P1/P2 的 P 概率显著高于 P0，说明衰减主要来自未校正的长周期成分。")


if __name__ == "__main__":
    main()

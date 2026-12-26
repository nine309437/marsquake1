# -*- coding: utf-8 -*-
"""S2 阶段数据预处理：SEIS 三分量 + APSS 气压的对齐与频带拆分。

设计要点（与实测事实对应）：
  1. SEIS 连续流是 20 Hz（02.BH?），气压只有 0.5 Hz（50.VDO）。
     把气压插值到 20 Hz **不会增加信息**：其有效带宽上限是 0.25 Hz。
     所以插值前先低通到 0.2 Hz，避免引入插值锯齿。
  2. 甲板气压与地面地震的耦合是**准静态**（零延迟）。因此气压与其时间导数
     都进网络：导数是风阵/快速载荷变化，零延迟约束作用在低通分量上。
  3. 频带拆分按物理意义，不按数学习惯：
        low  : 0.02 - 0.30 Hz   （大气耦合主导，要剥离的部分）
        high : 1.00 - 8.00 Hz   （极化差异大，作指导信号）
        mid  : 0.30 - 1.00 Hz   （过渡带，不参与监督，仅作上下文）

输出张量（每个窗口）：
    x_low  : (3, T)   低频三分量
    x_high : (3, T)   高频三分量
    p_low  : (1, T)   气压（低通后插值）
    p_dp   : (1, T)   气压时间导数
    meta   : dict     事件号、开始时刻、类型、是否静窗

控制台只输出 ASCII。
"""

import os
import csv
import glob
import numpy as np

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW_SEIS = os.path.join(HERE, "data", "raw", "insight")
RAW_PRES = os.path.join(HERE, "data", "raw", "apss")
V14 = os.path.join(HERE, "data", "processed", "v14")

FS = 20.0                 # 统一到 20 Hz
WIN_S = 60.0              # 窗口长度 60 s
WIN = int(WIN_S * FS)     # 1200 点

BAND_LOW = (0.02, 0.30)
BAND_HIGH = (1.00, 8.00)
BAND_PRES = (0.005, 0.20)  # 气压有效带宽（Nyquist 0.25）

COMP_MAP = {"U": "Z", "Z": "Z", "V": "N", "N": "N", "W": "E", "E": "E"}


# ---------------------------------------------------------------- 滤波
def bandpass(d, fs, lo, hi, order=4):
    from scipy.signal import butter, filtfilt
    ny = fs / 2.0
    hi = min(hi, ny * 0.99)
    if lo >= hi:
        raise ValueError("bad band %s-%s at fs=%s" % (lo, hi, fs))
    b, a = butter(order, [lo / ny, hi / ny], btype="band")
    return filtfilt(b, a, d - np.mean(d))


def detrend(d):
    n = len(d)
    return d - np.polyval(np.polyfit(np.arange(n), d, 1), np.arange(n))


# ---------------------------------------------------------------- 读数据
def read_seis(day):
    """读某天的三分量，返回 (3, n) 的 Z/N/E 数组与起始时刻。"""
    from obspy import read
    p = os.path.join(RAW_SEIS, "XB.ELYSE.02.BH.%s.mseed" % day)
    if not os.path.exists(p):
        return None, None
    st = read(p)
    pick = {}
    for tr in st:
        k = COMP_MAP.get(tr.stats.channel[-1])
        if k is None:
            continue
        if k not in pick or tr.stats.npts > pick[k].stats.npts:
            pick[k] = tr
    if len(pick) < 3:
        return None, None
    n = min(t.stats.npts for t in pick.values())
    arr = np.vstack([pick[k].data[:n].astype(np.float64)
                     for k in ("Z", "N", "E")])
    return arr, pick["Z"].stats.starttime


def read_pressure(day):
    """读某天的气压，返回 (n,)、采样率与起始时刻。"""
    from obspy import read
    p = os.path.join(RAW_PRES, "XB.ELYSE.50.VDO.%s.mseed" % day)
    if not os.path.exists(p):
        return None, None, None
    st = read(p)
    tr = st[0]
    return tr.data.astype(np.float64), float(tr.stats.sampling_rate), \
        tr.stats.starttime


# ---------------------------------------------------------------- 对齐
def align_pressure(pres, fs_p, n_target, up_to=FS):
    """把气压低通后插值到目标栅格（不引入 0.25 Hz 以上的假信息）。"""
    low = bandpass(pres, fs_p, BAND_PRES[0], BAND_PRES[1])
    t_src = np.arange(len(low)) / fs_p
    t_dst = np.arange(n_target) / up_to
    return np.interp(t_dst, t_src, low, left=low[0], right=low[-1])


# ---------------------------------------------------------------- 单窗构建
def build_window(seis, pres_up, start, win=WIN):
    """从一个长数组里切出 (low, high, p, dp) 四个张量。"""
    seg = seis[:, start:start + win]
    if seg.shape[1] < win:
        return None
    lo = np.vstack([bandpass(seg[i], FS, *BAND_LOW) for i in range(3)])
    hi = np.vstack([bandpass(seg[i], FS, *BAND_HIGH) for i in range(3)])
    p = pres_up[start:start + win][None, :]
    dp = np.gradient(p[0]) * FS
    dp = bandpass(dp, FS, BAND_PRES[0], BAND_PRES[1])[None, :]
    # 逐道稳健归一化（用中位绝对偏差，避免被事件拉偏）
    lo = lo / (np.median(np.abs(lo)) * 1.4826 + 1e-12)
    hi = hi / (np.median(np.abs(hi)) * 1.4826 + 1e-12)
    p = p / (np.std(p) + 1e-12)
    dp = dp / (np.std(dp) + 1e-12)
    return lo.astype(np.float32), hi.astype(np.float32), \
        p.astype(np.float32), dp.astype(np.float32)


# ---------------------------------------------------------------- 标签
def load_arrivals():
    """返回 {event_id: {'Pg': t, 'Sg': t, 'type': str}}。"""
    out = {}
    p = os.path.join(V14, "mqs_arrivals.csv")
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            eid = r["event_id"]
            out.setdefault(eid, {})
            ph = r["phase"]
            if ph in ("Pg", "Sg") and ph not in out[eid]:
                out[eid][ph] = r["time"]
    return out


def load_event_types():
    out = {}
    p = os.path.join(V14, "mqs_events.csv")
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out[r["event_id"]] = r.get("type", "")
    return out


def list_days():
    """只收录形如 XB.ELYSE.02.BH.YYYYMMDD.mseed 的文件，其余忽略。"""
    import re
    pat = re.compile(r"^XB\.ELYSE\.02\.BH\.(\d{8})\.mseed$")
    days = []
    for p in sorted(glob.glob(os.path.join(RAW_SEIS, "*.mseed"))):
        m = pat.match(os.path.basename(p))
        if m:
            days.append(m.group(1))
    return days


if __name__ == "__main__":
    # 自检：能否读一天并构建一个窗口
    days = list_days()
    print("seismic days:", len(days))
    for d in days[:40]:
        seis, t0 = read_seis(d)
        pres, fs_p, tp0 = read_pressure(d)
        if seis is None or pres is None:
            continue
        print("  usable day:", d, "seis", seis.shape, "pres", pres.shape,
              "fs_p", fs_p)
        pres_up = align_pressure(pres, fs_p, seis.shape[1])
        w = build_window(seis, pres_up, 1000)
        if w is None:
            print("    window build failed")
            continue
        lo, hi, pp, dp = w
        print("    low", lo.shape, "high", hi.shape, "p", pp.shape,
              "dp", dp.shape)
        print("    low std per comp: %.2f %.2f %.2f"
              % tuple(float(np.std(lo[i])) for i in range(3)))
        print("    high std per comp: %.2f %.2f %.2f"
              % tuple(float(np.std(hi[i])) for i in range(3)))
        break

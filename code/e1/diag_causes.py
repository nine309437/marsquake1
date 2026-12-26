# -*- coding: utf-8 -*-
"""E1 零拾取的成因排查：逐个排除三类假象。

被测假设：
  A 时间对齐 —— MQS 的 Pg 是否真的对应能量突增？
  B 阶跃污染 —— 窗口里是否有 glitch 式的阶跃/离群？
  C 低频主导 —— 能量是否集中在 0.1 Hz 以下，导致地震频带信噪比极低？
  D 流程正确性（正对照）—— 往真实噪声里注入已知到时的小波，模型能不能捡到？

D 是关键：若注入能被检出，则「真实数据零拾取」不是代码问题而是数据问题。

用法：python code/e1/diag_causes.py
"""

import sys
import os
import glob

import numpy as np
from obspy import read, UTCDateTime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import picking_lib as L

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")

WIN_BEFORE, WIN_AFTER = 10.0, 20.01


def ricker(f, t):
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def sta_lta(x, sr, sta_s=0.5, lta_s=5.0):
    sta = max(1, int(sta_s * sr))
    lta = max(sta + 1, int(lta_s * sr))
    env = np.abs(x)
    cs = np.cumsum(np.insert(env, 0, 0.0))
    n = len(env)
    out = np.full(n, np.nan)
    for i in range(lta, n):
        s = (cs[i] - cs[i - sta]) / sta
        l = (cs[i] - cs[i - lta]) / lta
        if l > 0:
            out[i] = s / l
    return out


def load_catalog():
    import csv
    from collections import defaultdict
    ev = defaultdict(dict)
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                ev[r["event_id"]]["Pg"] = UTCDateTime(r["time"])
    return ev


def main():
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("instance")

    catalog = load_catalog()
    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    spans = []
    for p in files:
        st = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in st), max(t.stats.endtime for t in st)))

    # ---------- A/B/C：逐事件检查 ----------
    print("=" * 68)
    print("A/B/C 逐事件检查（15 个目录事件）")
    print("=" * 68)
    print("%-12s %8s %8s %8s %8s" % ("event", "Pg/LTA峰", "STA/LTA@Pg", "阶跃比", "低频占比"))
    rows = []
    for eid, ph in sorted(catalog.items()):
        pg = ph.get("Pg")
        if pg is None:
            continue
        hit_file = None
        for p, t0, t1 in spans:
            if t0 <= pg <= t1:
                hit_file = p
                break
        if hit_file is None:
            continue

        st = read(hit_file).slice(pg - WIN_BEFORE, pg + WIN_AFTER)
        st = L.prep(st)
        z = st.select(component="Z")[0]
        x = z.data.astype(float)
        sr = z.stats.sampling_rate

        r = sta_lta(x, sr)
        valid = r[~np.isnan(r)]
        if len(valid) == 0:
            continue
        peak = float(np.nanmax(valid))
        idx_pg = int(WIN_BEFORE * sr)
        at_pg = float(r[min(idx_pg, len(r) - 1)]) if not np.isnan(r[min(idx_pg, len(r) - 1)]) else 0.0

        # 阶跃指标：相邻差分最大值 / 标准差
        dx = np.abs(np.diff(x))
        step_ratio = float(dx.max() / (np.std(x) + 1e-12))

        # 低频占比：必须在去除均值与线性趋势之后再算，
        # 否则测到的是直流偏置与仪器漂移，会把「地震频带占比」压成 0（实测踩过）
        st2 = L.rename_zne(read(hit_file).slice(pg - WIN_BEFORE, pg + WIN_AFTER))
        z2 = st2.select(component="Z")[0]
        z2.detrend("demean")
        z2.detrend("linear")
        x2 = z2.data.astype(float)
        sp = np.abs(np.fft.rfft(x2)) ** 2
        freq = np.fft.rfftfreq(len(x2), 1.0 / z2.stats.sampling_rate)
        low = sp[freq < 0.1].sum() / (sp.sum() + 1e-12)

        rows.append((eid, at_pg / peak if peak else 0.0, at_pg, step_ratio, low))
        print("%-12s %8.2f %8.2f %8.1f %8.1f%%"
              % (eid, at_pg / peak if peak else 0.0, at_pg, step_ratio, low * 100))

    if rows:
        arr = np.array([r[1] for r in rows])
        print("\n  小结：Pg 处 STA/LTA 占窗口峰值比例  中位 %.2f  最大 %.2f"
              % (np.median(arr), arr.max()))
        print("        若中位数远小于 1，说明 Pg 时刻并非能量突增点")

    # ---------- D：正对照，注入已知到时的小波 ----------
    print()
    print("=" * 68)
    print("D 正对照：在真实噪声中注入已知 Ricker 小波，看能否检出")
    print("=" * 68)

    # 选一天，取一个安静窗口（远离目录事件）
    p0, t0, t1 = spans[-1]
    st_all = read(p0)
    pg_times = [ph["Pg"] for ph in catalog.values() if ph.get("Pg")]
    # 找一个离所有事件都超过 200 s 的起点
    probe = t0 + 3600
    for _ in range(200):
        if all(abs((probe + 20) - g) > 200 for g in pg_times):
            break
        probe = probe + 600

    base = st_all.slice(probe, probe + 60.0)
    base = L.prep(base)
    z = base.select(component="Z")[0]
    x0 = z.data.astype(float).copy()
    sr = z.stats.sampling_rate
    s = float(np.std(x0))
    print("  安静窗起点 %s  采样率 %g Hz  std=%.4f" % (base[0].stats.starttime, sr, s))

    print("\n  %-10s %-12s %-12s" % ("振幅倍数", "SNR", "是否检出(±0.5s)"))
    for k in (1, 2, 4, 8, 16, 32):
        w = base.copy()
        t_axis = np.arange(w[0].stats.npts) / sr
        wave = ricker(2.0, t_axis - 20.0) * k * s
        for tr in w:
            d_ = tr.data.astype(float) + wave
            # 注入后必须重新归一化：模型期望约 [-1,1] 的输入，
            # 直接叠加会让振幅到 10 量级、模型饱和（实测踩过）
            peak = np.max(np.abs(d_))
            if peak > 0:
                d_ = d_ / peak
            tr.data = d_.astype(tr.data.dtype)

        detail = L.picks_detail(w, model, 0.05, 0.05)
        t_start = min(tr.stats.starttime for tr in w)
        p_abs = [t_start + t for t, _ in detail.get("P", [])]
        found = any(abs((t - t_start) - 20.0) <= 0.5 for t in p_abs)
        snr = k  # 简化：注入幅度 / 噪声 std
        print("  %-10s %-12s %-12s  P拾取=%s"
              % ("%dx" % k, "%.1f" % snr, "是" if found else "否",
                 [round(t - t_start, 2) for t in p_abs]))

    print("\n  判定：若高振幅也检不出 → 流程有问题；若只有足够强才检出 → 是信噪比问题")


if __name__ == "__main__":
    main()

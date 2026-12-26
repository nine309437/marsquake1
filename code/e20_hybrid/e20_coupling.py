# -*- coding: utf-8 -*-
"""E20：混合传感器耦合检验 —— 能否用「气压 + 地震 + 风」造出台站/定方位角？

三个层次：
  A. 气压–气压（两台传感器，位置已知）：测传播时延。这是用户机制的**最干净检验**
     ——同一个物理量、两个位置、20 Hz 采样。
  B. 气压–地震（甲板 -> 地面）：测耦合时延，并看水平分量的方向性。
  C. 与 TWINS 风速/风向对照：时延是否 ≈ Δx/U？

关键判据（事先定好）：
  A1 若 P1–P2 时延随风速反比变化 -> 平流机制成立，可做风速计
  B1 若 SEIS 水平分量对气压的响应方向与 TWINS 风向相符（±30 度）-> 方位角可从 3C 得到
  两者都不成立 -> 这条路关闭

控制台只输出 ASCII。
"""

import os
import csv
import numpy as np
from obspy import UTCDateTime
from scipy.signal import butter, filtfilt

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "data", "raw", "e20")
PROC = os.path.join(HERE, "data", "processed")
os.makedirs(OUT, exist_ok=True)

T0 = UTCDateTime("2019-04-01T00:00:00")
DUR = 86400.0 * 2          # 两天
BANDS = [("slow", 0.02, 0.5), ("mid", 0.5, 2.0), ("fast", 2.0, 8.0)]


def get(cli, sta, loc, cha, t0, dur, label):
    """取数据，返回 Stream 或 None。"""
    try:
        st = cli.get_waveforms("XB", sta, loc, cha, t0, t0 + dur)
        nm = "%s.%s.%s" % (loc, cha, label)
        print("  [ok] %s  tr=%d  npts=%s  fs=%s"
              % (nm, len(st),
                 sorted({tr.stats.npts for tr in st}),
                 sorted({round(tr.stats.sampling_rate, 2) for tr in st})))
        return st
    except Exception as e:
        print("  [--] %s.%s.%s : %s" % (loc, cha, label,
                                        str(e)[:70].replace("\n", " ")))
        return None


def one_tr(st, comp=None):
    for tr in st:
        if comp is None or tr.stats.channel[-1] == comp:
            return tr.copy()
    return None


def prep(tr, lo, hi, sr=None):
    d = tr.data.astype(np.float64)
    d = d - np.polyval(np.polyfit(np.arange(len(d)), d, 1),
                       np.arange(len(d)))
    fs = float(tr.stats.sampling_rate)
    ny = fs / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    d = filtfilt(b, a, d)
    return d, fs


def lag_parabolic(x, y, maxlag_s, fs):
    """互相关求时延（抛物线插值到亚采样）。lag>0 表示 y 滞后 x。"""
    n = len(x)
    x = x - x.mean()
    y = y - y.mean()
    sx = np.sqrt(np.sum(x * x)) + 1e-30
    sy = np.sqrt(np.sum(y * y)) + 1e-30
    m = int(maxlag_s * fs)
    full = np.correlate(y, x, mode="full") / (sx * sy)
    mid = n - 1
    lo, hi = max(0, mid - m), min(len(full), mid + m + 1)
    seg = full[lo:hi]
    k = int(np.argmax(np.abs(seg)))
    peak = seg[k]
    # 抛物线插值
    off = 0.0
    if 1 <= k < len(seg) - 1:
        y0, y1, y2 = seg[k - 1], seg[k], seg[k + 1]
        den = (y0 - 2 * y1 + y2)
        if abs(den) > 1e-12:
            off = 0.5 * (y0 - y2) / den
    lag = (lo + k + off - mid) / fs
    return float(lag), float(peak)


def self_test():
    """构造已知时延的信号，确认 lag_parabolic 能测准。"""
    rng = np.random.default_rng(0)
    fs = 20.0
    n = int(600 * fs)
    x = rng.normal(0, 1, n)
    b, a = butter(4, [0.02 / (fs / 2), 0.5 / (fs / 2)], btype="band")
    x = filtfilt(b, a, x)
    ok = True
    for true_lag in (0.0, 0.15, 0.30, -0.25):
        sh = int(round(true_lag * fs))
        y = np.roll(x, sh) + rng.normal(0, 0.1, n)
        est, pk = lag_parabolic(x, y, 2.0, fs)
        err = abs(est - true_lag)
        flag = "ok" if err < 0.06 else "BAD"
        if err >= 0.06:
            ok = False
        print("  true %+0.2f s -> est %+0.3f s  peak %.3f  %s"
              % (true_lag, est, pk, flag))
    return ok


def main():
    from obspy.clients.fdsn import Client

    print("=== self-test: lag estimator ===")
    st_ok = self_test()
    print("SELF-TEST", "PASSED" if st_ok else "FAILED")
    if not st_ok:
        return 1

    print("\n=== download (%s, %.0f h) ===" % (T0, DUR / 3600))
    cli = Client("EARTHSCOPE", timeout=180)

    p2 = get(cli, "ELYSE", "02", "BDO", T0, DUR, "pressure loc02 20Hz")
    p12 = get(cli, "ELYSE", "12", "BDO", T0, DUR, "pressure loc12 20Hz")
    p10 = get(cli, "ELYSE", "10", "VDO", T0, DUR, "pressure loc10 0.5Hz")
    seis = get(cli, "ELYSE", "02", "BH?", T0, DUR, "seis loc02 20Hz")
    wsp = get(cli, "ELYSE", "10", "VWS", T0, DUR, "wind speed 0.5Hz")
    wdir = get(cli, "ELYSE", "10", "VWD", T0, DUR, "wind dir 0.5Hz")

    if p2 is None:
        print("no 20 Hz pressure -> cannot proceed")
        return 2
    if p2 is not None:
        p2.write(os.path.join(OUT, "p_loc02_BDO.mseed"), format="MSEED")
    if p12 is not None:
        p12.write(os.path.join(OUT, "p_loc12_BDO.mseed"), format="MSEED")
    if seis is not None:
        seis.write(os.path.join(OUT, "seis_loc02_BH.mseed"), format="MSEED")
    if wsp is not None:
        wsp.write(os.path.join(OUT, "wind_VWS.mseed"), format="MSEED")
    if wdir is not None:
        wdir.write(os.path.join(OUT, "wind_VWD.mseed"), format="MSEED")

    # 风速概况
    if wsp is not None:
        w = one_tr(wsp).data.astype(float)
        print("\nwind speed: median %.2f  p90 %.2f  max %.2f (units of record)"
              % (np.median(w), np.percentile(w, 90), np.max(w)))

    print("\n=== A: pressure-pressure (two sensors) ===")
    if p12 is not None:
        t1 = one_tr(p2)
        t2 = one_tr(p12)
        # 统一长度
        n = min(t1.stats.npts, t2.stats.npts)
        for name, lo, hi in BANDS:
            d1, fs1 = prep(t1, lo, hi)
            d2, fs2 = prep(t2, lo, hi)
            fs = min(fs1, fs2)
            d1, d2 = d1[:n], d2[:n]
            if abs(fs1 - fs2) > 1e-6:
                print("  fs mismatch, skip")
                break
            lag, pk = lag_parabolic(d1, d2, 3.0, fs)
            print("  band %-5s lag %+0.3f s  peak %.3f  (1 sample = %.3f s)"
                  % (name, lag, pk, 1.0 / fs))
    else:
        print("  loc12 BDO not available -> pressure-pressure test skipped")

    print("\n=== B: pressure vs seismic (deck -> ground) ===")
    if seis is not None:
        pt = one_tr(p2)
        for comp in ("Z", "N", "E"):
            stc = one_tr(seis, comp)
            if stc is None:
                continue
            n = min(pt.stats.npts, stc.stats.npts)
            for name, lo, hi in BANDS:
                dp, fs = prep(pt, lo, hi)
                ds, _ = prep(stc, lo, hi)
                lag, pk = lag_parabolic(dp[:n], ds[:n], 3.0, fs)
                print("  %s band %-5s lag %+0.3f s  peak %.3f"
                      % (comp, name, lag, pk))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

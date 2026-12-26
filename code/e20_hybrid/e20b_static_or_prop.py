# -*- coding: utf-8 -*-
"""E20b：气压-地震耦合是「静力加载」还是「传播延迟」？

背景：
  E20 发现 20 Hz 气压（BDO）与风速/风向（VWS/VWD）在 IRIS/EarthScope 波形服务
  上全部返回 204，只有 0.5 Hz 的 50.VDO 可取。因此「P1-P2 时延」与「风速对照」
  这两项检验都无法执行。

  但还有一个能用现有数据回答、且更根本的问题：
  气压与地震之间的相位差，是零（静力加载）还是非零（传播延迟）？

  如果是零，说明地面响应是准静态弹性加载——不存在可测的传播时延，
  那么无论用哪种传感器组合都测不出「大气跑多快」。

做法：
  1. 用本地已下载的 50.VDO（0.5 Hz）与 02.BH?（20 Hz）
  2. 带通到 0.01-0.20 Hz（低于气压 Nyquist 0.25 Hz）
  3. 互相关测时延与峰值相关
  4. 自检：注入已知时延确认估计器有效

判据：
  - 若 |lag| < 1 个分辨单元且相关中等 -> 静力加载，无传播时延
  - 若 lag 显著非零且随日期稳定 -> 存在真实的耦合相位

控制台只输出 ASCII。
"""

import os
import glob
import numpy as np
from obspy import read, UTCDateTime
from scipy.signal import butter, filtfilt

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
APSS = os.path.join(HERE, "data", "raw", "apss")
INS = os.path.join(HERE, "data", "raw", "insight")
PROC = os.path.join(HERE, "data", "processed")

BANDS = [("0.01-0.10", 0.01, 0.10), ("0.05-0.20", 0.05, 0.20)]


def bp(d, fs, lo, hi):
    d = d - np.polyval(np.polyfit(np.arange(len(d)), d, 1), np.arange(len(d)))
    ny = fs / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, d)


def lag_parabolic(x, y, maxlag_s, fs):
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
    off = 0.0
    if 1 <= k < len(seg) - 1:
        y0, y1, y2 = seg[k - 1], seg[k], seg[k + 1]
        den = (y0 - 2 * y1 + y2)
        if abs(den) > 1e-12:
            off = 0.5 * (y0 - y2) / den
    return float((lo + k + off - mid) / fs), float(seg[k])


def self_test():
    rng = np.random.default_rng(0)
    fs = 20.0
    n = int(3600 * fs)
    x = rng.normal(0, 1, n)
    x = bp(x, fs, 0.01, 0.10)
    ok = True
    for true_lag in (0.0, 5.0, 20.0):
        sh = int(round(true_lag * fs))
        y = np.roll(x, sh) + rng.normal(0, 0.5, n)
        est, pk = lag_parabolic(x, y, 120.0, fs)
        err = abs(est - true_lag)
        good = err < 6.0
        ok = ok and good
        print("  true %+6.1f s -> est %+6.2f s  peak %.3f  %s"
              % (true_lag, est, pk, "ok" if good else "BAD"))
    return ok


def pair_for_date(d):
    """找同一天的气压与地震文件。"""
    p = os.path.join(APSS, "XB.ELYSE.50.VDO.%s.mseed" % d)
    s = os.path.join(INS, "XB.ELYSE.02.BH.%s.mseed" % d)
    if os.path.exists(p) and os.path.exists(s):
        return p, s
    return None, None


def main():
    print("=== self-test ===")
    ok = self_test()
    print("SELF-TEST", "PASSED" if ok else "FAILED")
    if not ok:
        return 1

    print("\n=== pairs ===")
    dates = []
    for p in sorted(glob.glob(os.path.join(APSS, "*.mseed"))):
        d = os.path.basename(p).split(".")[4]
        pp, ss = pair_for_date(d)
        if pp:
            dates.append(d)
            print("  %s  has pressure + seismic" % d)
    if not dates:
        print("  no co-located date pairs")
        return 2

    print("\n=== pressure vs seismic-Z ===")
    print("  %-10s %-11s %10s %8s %8s" % ("date", "band", "lag(s)", "peak", "npts"))
    rows = []
    for d in dates:
        pp, ss = pair_for_date(d)
        stp = read(pp)
        sts = read(ss, headonly=False)
        trp = stp[0]
        trz = None
        for tr in sts:
            if tr.stats.channel[-1] in ("Z", "U"):
                if trz is None or tr.stats.npts > trz.stats.npts:
                    trz = tr
        if trz is None:
            continue
        # 对齐到共同时间区间
        t0 = max(trp.stats.starttime, trz.stats.starttime)
        t1 = min(trp.stats.endtime, trz.stats.endtime)
        if t1 - t0 < 3600:
            print("  %s overlap too short (%.0f s)" % (d, t1 - t0))
            continue
        dp = trp.slice(t0, t1).data.astype(np.float64)
        ds = trz.slice(t0, t1).data.astype(np.float64)
        fsp = float(trp.stats.sampling_rate)
        fss = float(trz.stats.sampling_rate)
        # 重采样地震到气压的时间栅格（稀疏化），保证两个序列等长同采样
        n_out = len(dp)
        idx = np.linspace(0, len(ds) - 1, n_out).astype(int)
        ds_d = ds[idx]
        for name, lo, hi in BANDS:
            if hi >= fsp / 2.0:
                continue
            a = bp(dp, fsp, lo, hi)
            b = bp(ds_d, fsp, lo, hi)
            lag, pk = lag_parabolic(a, b, 120.0, fsp)
            print("  %-10s %-11s %+10.1f %8.3f %8d"
                  % (d, name, lag, pk, n_out))
            rows.append(dict(date=d, band=name, lag_s=lag, peak=pk, npts=n_out))

    if rows:
        import csv as _csv
        with open(os.path.join(PROC, "e20b_coupling.csv"), "w",
                  encoding="utf-8", newline="\n") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\nnote: lag resolution ~ %.1f s (signal bandwidth 0.1-0.19 Hz)"
              % (1.0 / 0.19))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""E5：粗定位 → 互相关精修 → 物理校验门。

流程：
  1) 粗定位：模型（PhaseNet）给出大致到时，或用 STA/LTA 峰作粗定位
  2) 亚采样：可选把波形 FFT 升采样 4 倍，在更细的网格上取峰
  3) 精修：用训练折内对齐叠加出的「P 波模板」做归一化互相关（NCC），
     在粗定位附近 ±2 s 内找 NCC 峰；峰顶再用抛物线插值到亚采样精度
  4) 物理校验门：SNR、三分量极化、频带能量比三项，任一不达标则拒收

关于 SEC-C：本文件实现的是「叠后归一化互相关模板匹配」（matched filter），
属同一方法族；SEC-C 的确切定义需另行核对文献后对齐，此处不冒充。

用法：
  python code/e5_refine/refine.py --smoke
  python code/e5_refine/refine.py
"""

import sys
import os
import csv
import glob
import argparse

import numpy as np
from scipy.signal import correlate
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
import picking_lib as L  # noqa: E402

BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
NPTS = int((BEFORE + AFTER) * SR)
TPS = 200                     # 模板半长（采样点）= ±2 s
SEARCH = 2.0                  # 精修搜索半径（秒）
UPSAMPLE = 4                  # 升采样倍数（1 表示不升）
BAND = (0.5, 8.0)             # 模板与匹配的共用频带


# --------------------------------------------------------------- 基础算子
def prep_trace(x, sr=SR):
    """去均值 + 带通（模板与匹配必须同标准）。"""
    from scipy.signal import butter, filtfilt
    x = x.astype(float)
    x = x - np.mean(x)
    ny = sr / 2.0
    lo, hi = BAND[0] / ny, BAND[1] / ny
    if hi >= 1.0:
        hi = 0.99
    b, a = butter(4, [lo, hi], btype="band")
    return filtfilt(b, a, x)


def upsample(x, factor=UPSAMPLE):
    """FFT 升采样（spline 也可，但 FFT 不引入相位漂移）。"""
    if factor <= 1:
        return x, 1.0
    n = len(x)
    X = np.fft.rfft(x)
    Xp = np.zeros(n * factor // 2 + 1, dtype=complex)
    m = len(X)
    Xp[:m] = X
    y = np.fft.irfft(Xp, n=n * factor) * factor
    return y, float(factor)


def parabolic_peak(y, i):
    """在峰 i 处做抛物线插值，返回亚采样偏移（以采样点为单位）。"""
    if i <= 0 or i >= len(y) - 1:
        return 0.0
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    denom = (y0 - 2 * y1 + y2)
    if abs(denom) < 1e-12:
        return 0.0
    return 0.5 * (y0 - y2) / denom


def ncc_search(x, template, center_idx, sr, search=SEARCH, factor=UPSAMPLE):
    """在 center_idx 附近做归一化互相关，返回精修后的到时刻（秒，相对 x 起点）。"""
    half = len(template) // 2
    lo = max(0, int(center_idx - search * sr) - half)
    hi = min(len(x), int(center_idx + search * sr) + half)
    seg = x[lo:hi]
    if len(seg) < len(template) + 10:
        return None

    seg_u, f = upsample(seg, factor)
    t_u, _ = upsample(template, factor)
    if f > 1:
        t_u = t_u[(len(t_u) - len(template) * factor) // 2:
                  (len(t_u) - len(template) * factor) // 2 + len(template) * factor]
    t_u = t_u - np.mean(t_u)
    seg_u = seg_u - np.mean(seg_u)

    cc = correlate(seg_u, t_u, mode="valid")
    # 归一化：按滑窗能量
    e = np.sqrt(np.convolve(seg_u ** 2, np.ones(len(t_u)), mode="valid")) + 1e-12
    ncc = cc / (e * np.sqrt(np.sum(t_u ** 2)) + 1e-12)

    j = int(np.argmax(ncc))
    off = parabolic_peak(ncc, j)
    pos_u = (lo * f) + j + off          # 峰在升采样网格上的位置
    return pos_u / (sr * f)


# --------------------------------------------------------------- 模板
def build_template(windows, pg_idxs):
    """把训练折内以 Pg 对齐的波形叠成模板（Z 分量，带通）。"""
    stack = []
    for x, pg in zip(windows, pg_idxs):
        a, b = pg - TPS, pg + TPS
        if a < 0 or b > len(x):
            continue
        seg = prep_trace(x[a:b])
        n = np.sqrt(np.sum(seg ** 2)) + 1e-12
        stack.append(seg / n)
    if len(stack) < 3:
        return None
    t = np.mean(stack, axis=0)
    return t / (np.sqrt(np.sum(t ** 2)) + 1e-12)


# --------------------------------------------------------------- 物理校验
def physical_gate(xz, xh, idx, sr, snr_min=2.0):
    """三项物理校验，任一不过则拒收。

    1) SNR：Pg 后 1 s 的包络中位数 / 前 2 s 的包络中位数
    2) 极化：垂向在信号窗内应主导（P 波近垂直入射）
    3) 频带：2-8 Hz 能量应高于 0.5-1 Hz（火星震主频带）
    """
    n1, n2 = int(1.0 * sr), int(2.0 * sr)
    post = np.abs(xz[idx:idx + n1]) + 1e-12
    pre = np.abs(xz[max(0, idx - n2):idx]) + 1e-12
    snr = float(np.median(post) / np.median(pre))

    vv = float(np.mean(xz[max(0, idx - n1):idx + n1] ** 2) + 1e-30)
    hh = float(np.mean(xh[max(0, idx - n1):idx + n1] ** 2) + 1e-30)
    pol_ok = vv >= hh          # 垂向不弱于水平

    from scipy.signal import butter, filtfilt, welch
    def bandpow(lo, hi):
        ny = sr / 2.0
        hi = min(hi / ny, 0.99)
        b, a = butter(3, [lo / ny, hi], btype="band")
        y = filtfilt(b, a, xz[max(0, idx - n1):idx + n1])
        return float(np.mean(y ** 2) + 1e-30)
    band_ok = bandpow(2.0, 8.0) > bandpow(0.5, 1.0)

    return bool(snr >= snr_min and pol_ok and band_ok), dict(
        snr=round(snr, 2), pol_ok=pol_ok, band_ok=band_ok)


# --------------------------------------------------------------- 数据
def load_events(insight_dir=None):
    d = insight_dir or RAW
    pg = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])
    spans = []
    for p in sorted(glob.glob(os.path.join(d, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))
    out = []
    for eid, t in sorted(pg.items()):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                out.append((eid, t, p))
                break
    return out


def load_window(path, pg):
    st = L.prep(read(path).slice(pg - BEFORE, pg + AFTER))
    if st[0].stats.npts < NPTS - 5:
        return None
    z = st.select(component="Z")[0]
    n_ = st.select(component="N")
    e_ = st.select(component="E")
    xz = z.data.astype(float)[:NPTS]
    xh = (0.5 * (n_[0].data.astype(float) + e_[0].data.astype(float))[:NPTS]
          if (n_ and e_) else np.zeros(NPTS))
    return xz, xh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    events = load_events()
    if args.smoke:
        args.limit = 40
    if args.limit:
        events = events[:args.limit]
    print(f"事件 {len(events)}  升采样 ×{UPSAMPLE}  搜索半径 ±{SEARCH} s")

    data = []
    for eid, pg, path in events:
        w = load_window(path, pg)
        if w is None:
            continue
        xz, xh = w
        data.append({"eid": eid, "xz": xz, "xh": xh, "pg_idx": int(BEFORE * SR)})
    print(f"成功切窗 {len(data)}")

    rng = np.random.RandomState(0)
    split = np.array_split(rng.permutation(len(data)), args.folds)

    res = {"粗定位": {0.1: 0, 0.5: 0, 2.0: 0},
           "精修": {0.1: 0, 0.5: 0, 2.0: 0},
           "精修+校验": {0.1: 0, 0.5: 0, 2.0: 0}}
    n_gate_reject = 0
    n_ev = 0

    for k in range(args.folds):
        test_i = split[k]
        train_i = np.concatenate([split[j] for j in range(args.folds) if j != k])
        templ = build_template([data[i]["xz"] for i in train_i],
                               [data[i]["pg_idx"] for i in train_i])
        if templ is None:
            print(f"  折{k+1}: 模板样本不足，跳过")
            continue

        for i in test_i:
            d = data[i]
            xz, xh, pg_idx = d["xz"], d["xh"], d["pg_idx"]
            xp = prep_trace(xz)

            # 粗定位：用 STA/LTA 峰（也可换成模型输出）
            from picking_lib import picks_detail  # noqa
            env = np.abs(xp)
            k_sta, k_lta = int(0.5 * SR), int(5.0 * SR)
            cs = np.cumsum(np.insert(env, 0, 0.0))
            sl = np.ones(len(env))
            for t in range(k_lta, len(env)):
                s = (cs[t] - cs[t - k_sta]) / k_sta
                l = (cs[t] - cs[t - k_lta]) / k_lta
                if l > 0:
                    sl[t] = s / l
            coarse_idx = int(np.argmax(sl))

            refined = ncc_search(xp, templ, coarse_idx, SR)
            n_ev += 1

            for name, idx in (("粗定位", coarse_idx),):
                dt = abs(idx - pg_idx) / SR
                for tol in res[name]:
                    if dt <= tol:
                        res[name][tol] += 1

            if refined is None:
                continue
            dt_r = abs(refined * SR - pg_idx) / SR
            for tol in res["精修"]:
                if dt_r <= tol:
                    res["精修"][tol] += 1

            ok, info = physical_gate(xz, xh, int(refined * SR), SR)
            if not ok:
                n_gate_reject += 1
            else:
                for tol in res["精修+校验"]:
                    if dt_r <= tol:
                        res["精修+校验"][tol] += 1

    print("\n" + "=" * 60)
    print("%-14s %10s %10s %10s" % ("阶段", "±0.1 s", "±0.5 s", "±2.0 s"))
    for name, h in res.items():
        print("%-14s %10s %10s %10s" % (
            name,
            f"{h[0.1]}/{n_ev}", f"{h[0.5]}/{n_ev}", f"{h[2.0]}/{n_ev}"))
    print(f"\n物理校验门拒收: {n_gate_reject}/{n_ev}")
    print("\n说明：SEC-C 未实现（定义待核实）；本文件为叠后归一化互相关模板匹配。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

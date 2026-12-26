# -*- coding: utf-8 -*-
"""E10：低频偏振判别（物理维度校验，不需要额外数据）。

背景：
  大气注入的噪声在低频段偏振椭圆主要在**水平面内**；
  而来自深部的体波（P/S）偏振更接近**垂直平面**。
  因此偏振可以作为一个与能量、SNR 独立的物理判别维度。

  这一条特别适合当前处境：事件与噪声在能量上不可分（E9），
  但也许在偏振结构上可分。

做法：
  1. 取三分量窗口，分频带（<0.3 Hz、0.3–1 Hz、1–3 Hz）
  2. 用滑动窗算 3×3 协方差矩阵，求特征值 λ1≥λ2≥λ3
  3. 导出三个无量纲量：
       直线度   R = 1 − (λ2+λ3)/(2λ1)      越接近 1 越接近线偏振
       平面度   P = 1 − 2λ3/(λ1+λ2)        越接近 1 越接近平面
       入射角   Θ = acos(|v1_z|)            主轴偏离垂直方向的角度
     以及水平/垂向能量比 log10(H/V)
  4. 事件窗 vs **LMST 匹配**的静窗，比较这四量的分布

对照要求（本项目教训）：静窗必须按事件 LMST 分布配比，否则结论会反号。
"""

import sys
import os
import glob

import numpy as np
from scipy.signal import butter, filtfilt
from obspy import read

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e8_mars2"))
import picking_lib as L  # noqa: E402
from nests_diurnal import load_events, lmst_hours  # noqa: E402

BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
NPTS = int((BEFORE + AFTER) * SR)
PG = int(BEFORE * SR)
STAT_WIN = 2.0          # 滑动统计窗（秒）
BANDS = [(0.1, 0.3), (0.3, 1.0), (1.0, 3.0)]


def bandpass(x, lo, hi):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def polarization(zne, lo, hi, center=PG):
    """在 center 附近 ±2 s 上做偏振分析，返回四量。"""
    x = np.vstack([bandpass(tr, lo, hi)[center - 100: center + 100] for tr in zne])
    if x.shape[1] < 50:
        return None
    C = np.cov(x)
    w, v = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w = w[order]; v = v[:, order]
    w = np.clip(w, 0, None)
    l1, l2, l3 = w
    if l1 <= 0:
        return None
    rect = 1.0 - (l2 + l3) / (2.0 * l1 + 1e-30)
    plan = 1.0 - 2.0 * l3 / (l1 + l2 + 1e-30)
    vz = abs(v[0, 0])                      # 主轴在第 0 道（Z）上的分量
    inc = np.degrees(np.arccos(np.clip(vz, 0, 1)))
    hv = np.log10((np.mean(x[1] ** 2) + np.mean(x[2] ** 2) + 1e-30) /
                  (np.mean(x[0] ** 2) + 1e-30))
    return rect, plan, inc, hv


def gather(ev_list, bands, need3c=True):
    out = {b: [] for b in bands}
    lm = []
    for eid, t, path in ev_list:
        try:
            st = L.prep(read(path).slice(t - BEFORE, t + AFTER))
        except Exception:
            continue
        if len(st) == 0 or st[0].stats.npts < NPTS - 5:
            continue
        zne = [st.select(component=c)[0].data.astype(float)[:NPTS] for c in ("Z", "N", "E")]
        if any(len(a) < NPTS - 5 for a in zne):
            continue
        ok = False
        for b in bands:
            r = polarization(zne, *b)
            if r is not None:
                out[b].append(r)
                ok = True
        if ok:
            lm.append(lmst_hours(t))
    return out, np.array(lm)


def quiet_matched(events, lmst_target, bands, n_target=150, seed=11):
    rng = np.random.RandomState(seed)
    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    evt_t = np.array([t.timestamp for _, t, _ in events])
    hist = np.histogram(lmst_target, bins=np.arange(0, 25, 1))[0].astype(float)
    w = hist / max(hist.sum(), 1e-9)
    out = {b: [] for b in bands}
    got, tries = 0, 0
    while got < n_target and tries < 30000:
        tries += 1
        p = files[rng.randint(len(files))]
        try:
            h = read(p, headonly=True)
        except Exception:
            continue
        t0, t1 = min(x.stats.starttime for x in h), max(x.stats.endtime for x in h)
        t = t0 + rng.uniform(300, max(400, (t1 - t0) - 300))
        if np.min(np.abs(evt_t - t.timestamp)) < 300:
            continue
        b = int(lmst_hours(t)) % 24
        if rng.rand() > w[b] * 24:
            continue
        try:
            st = L.prep(read(p).slice(t, t + (BEFORE + AFTER)))
        except Exception:
            continue
        if len(st) == 0 or st[0].stats.npts < NPTS - 5:
            continue
        zne = [st.select(component=c)[0].data.astype(float)[:NPTS] for c in ("Z", "N", "E")]
        if any(len(a) < NPTS - 5 for a in zne):
            continue
        ok = False
        for b in bands:
            r = polarization(zne, *b, center=NPTS // 2)   # 静窗用窗中心
            if r is not None:
                out[b].append(r)
                ok = True
        if ok:
            got += 1
    return out, got


def main():
    events = load_events()
    print(f"事件 {len(events)}")
    E, lm = gather(events, BANDS)
    print(f"成功 {len(E[BANDS[0]])} 个事件，LMST 中位 {np.median(lm) if len(lm) else -1:.1f} h")

    print("\n抽取 LMST 匹配静窗…")
    Q, nq = quiet_matched(events, lm, BANDS)
    print(f"静窗 {nq}")

    names = ("直线度", "平面度", "主轴入射角(度)", "log10(H/V)")
    for b in BANDS:
        e = np.array([r for r in E[b] if r is not None])
        q = np.array([r for r in Q[b] if r is not None])
        print(f"\n==== 频带 {b[0]}-{b[1]} Hz   事件 {len(e)}  静窗 {len(q)} ====")
        if len(e) < 10 or len(q) < 10:
            print("  样本不足")
            continue
        print("%-16s %14s %14s %10s" % ("量", "事件中位", "静窗中位", "差异(σ)"))
        for i, nm in enumerate(names):
            me, mq = np.median(e[:, i]), np.median(q[:, i])
            se = np.std(e[:, i]) + 1e-9
            print("%-16s %14.3f %14.3f %10.2f" % (nm, me, mq, (me - mq) / se))

    print("\n判读：差异(σ) 的绝对值 > 1 才算有区分度；")
    print("      若入射角与 log10(H/V) 有明显差异，说明偏振是独立于能量的可用判别量。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""E2：退化归因 —— 把地球数据逐项改造成火星条件，测退化曲线。

设计（对应开题的「四组控制实验」）：

  处理类因素（可累加）：
    C0  基线：地球 100 Hz 原始
    C1  +采样率损失：100 Hz → 20 Hz → 插值回 100 Hz
        （模拟火星 Nyquist 10 Hz，10–50 Hz 内容永久丢失）
    C2  +火星噪声谱：叠加**真实火星静窗**噪声，按目标 SNR 缩放
    C3  +仪器响应：施加低通（地球宽频带 → 火星 VBB 的窄带响应）

  事件属性因素（分层，不累加）：
    D   震中距分箱，看拾取率随距离的变化
        （远震 → 初至 emergent、尾波长，这是火星事件的另一个特征）

自变量逐个加入，因变量是 P 到时残差与多容差命中率。
这样能回答「迁移失效主要由哪一项造成」。

数据：
  地球事件与到时来自 SCEDC 目录（含 picks），单台三分量。
  火星噪声取自本地 data/raw/insight 的静窗。

用法：
  python code/e2/e2_degradation.py                           # 默认 USGS 40 主表
  python code/e2/e2_degradation.py --events data/processed/e2_earth_events_scedc40.csv  # 敏感性对照
"""

import sys
import os
import argparse
import csv

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly
from obspy import UTCDateTime, read
from obspy.geodetics.base import gps2dist_azimuth
from obspy.clients.fdsn import Client

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import picking_lib as L  # noqa: E402

MARS = os.path.join(BASE, "data", "raw", "insight")
TOLS = (0.1, 0.5, 2.0)


# ---------------------------------------------------------------- 数据准备
def fetch_earth(n_events=40, cache_path=None):
    """USGS 取事件目录 + IRIS 取波形；P 到时由 ak135 走时模型给出。

    改用 USGS/IRIS：SCEDC 在本次运行中反复 IncompleteRead / RemoteDisconnected /
    超时，属服务端不稳定。代价是没有分析员人工 picks，到时来自 ak135 模型，
    模型误差约 0.1-0.5 s，因此以 +/-0.5 s 与 +/-2 s 为主要判据，+/-0.1 s 仅作参考。
    """
    from obspy.taup import TauPyModel
    net, sta, slat, slon = "CI", "PASC", 34.171, -118.171

    out = []
    cache = cache_path or os.path.join(BASE, "data", "processed", "e2_earth_events_usgs40.csv")
    if os.path.exists(cache):
        try:
            with open(cache, encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    out.append({"time": UTCDateTime(r["time"]),
                                "dist_km": float(r["dist_km"]),
                                "mag": float(r["mag"]), "loc": r.get("loc", "")})
            print("  从缓存读取 %d 个事件" % len(out))
            return out[:n_events], net, sta
        except Exception:
            out = []

    ev_client = Client("USGS", timeout=120)
    model = TauPyModel(model="ak135")

    # 分半年查，USGS 相对稳定
    for k in range(2):
        t0 = UTCDateTime("2019-%02d-01" % (1 + k * 6))
        t1 = t0 + 182 * 86400
        try:
            cat = ev_client.get_events(starttime=t0, endtime=t1,
                                       minmagnitude=2.0, latitude=slat, longitude=slon,
                                       maxradius=1.5)
        except Exception as e:
            print("  半年 %d 查询失败: %s" % (k + 1, str(e).split(chr(10))[0][:60]))
            continue
        for ev in cat:
            try:
                o = ev.preferred_origin() or ev.origins[0]
                if o.latitude is None or o.longitude is None or o.time is None:
                    continue
                m, _, _ = gps2dist_azimuth(o.latitude, o.longitude, slat, slon)
                dist_km = m / 1000.0
                depth_km = (o.depth or 0.0) / 1000.0
                arr = model.get_travel_times(source_depth_in_km=max(depth_km, 0.1),
                                             distance_in_degree=dist_km / 111.19,
                                             phase_list=["Pg", "Pn", "P"])
                if not arr:
                    continue
                t_p = o.time + min(a.time for a in arr)
            except Exception:
                continue
            out.append({"time": t_p, "dist_km": float(dist_km),
                        "mag": float(ev.magnitudes[0].mag) if ev.magnitudes else float("nan"),
                        "loc": ""})
        print("  半年 %d 累计 %d" % (k + 1, len(out)))

    out.sort(key=lambda r: r["time"])
    out = out[:n_events]
    try:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["time", "dist_km", "mag", "loc"])
            w.writeheader()
            for r in out:
                w.writerow({"time": str(r["time"]), "dist_km": round(r["dist_km"], 1),
                            "mag": r["mag"], "loc": ""})
        print("  事件表已缓存")
    except Exception as e:
        print("  缓存失败: " + str(e)[:50])
    return out, net, sta


def fetch_waveform(net, sta, t0):
    """取 3C 波形；EarthScope 优先，失败再试 SCEDC。"""
    last = None
    for svc in ("EARTHSCOPE", "SCEDC"):
        try:
            c = Client(svc, timeout=120)
            st = c.get_waveforms(net, sta, "*", "HH?", t0 - 20, t0 + 60)
            st.merge(method=1, fill_value=0)
            st.detrend("linear")
            if len(st) >= 3:
                return st
            last = "%s 只有 %d 道" % (svc, len(st))
        except Exception as e:
            last = "%s: %s" % (svc, str(e).split(chr(10))[0][:50])
    raise RuntimeError(last or "无数据")


def degrade_sampling(st):
    """100 Hz → 20 Hz → 插值回 100 Hz，模拟 Nyquist 信息丢失。"""
    out = st.copy()
    for tr in out:
        d = np.asarray(tr.data, dtype=float)
        down = resample_poly(d, 1, 5)                 # 100 -> 20
        up = resample_poly(down, 5, 1)                # 20 -> 100
        up = up[:len(d)]
        if len(up) < len(d):
            up = np.pad(up, (0, len(d) - len(up)), mode="edge")
        tr.data = up.astype(tr.data.dtype)
    return out


def mars_noise_template(n=6000):
    """取一段真实火星静窗噪声（3C，100 Hz）。"""
    import glob
    files = sorted(glob.glob(os.path.join(MARS, "XB.ELYSE.02.BH.*.mseed")))
    for p in files:
        try:
            st = read(p)
            if len(st) < 3 or st[0].stats.npts < n + 1000:
                continue
            st = L.prep(st.slice(st[0].stats.starttime, st[0].stats.starttime + 70))
            trs = [st.select(component=c) for c in ("Z", "N", "E")]
            if any(len(t) == 0 for t in trs):
                continue
            return [np.asarray(t[0].data, dtype=float)[:n] for t in trs]
        except Exception:
            continue
    return None


def add_mars_noise(st, noise3c, target_snr):
    """按目标 SNR 叠加火星噪声。SNR 定义为 信号峰值 / 噪声 RMS。"""
    out = st.copy()
    comps = {"Z": 0, "N": 1, "E": 2}
    for ci, comp in enumerate(("Z", "N", "E")):
        sel = out.select(component=comp)
        if len(sel) == 0:
            continue
        tr = sel[0]
        d = np.asarray(tr.data, dtype=float)
        nz = noise3c[ci]
        # 对齐长度
        reps = int(np.ceil(len(d) / len(nz)))
        nz = np.tile(nz, reps)[:len(d)]
        sig = float(np.max(np.abs(d))) + 1e-30
        nz = nz / (np.sqrt(np.mean(nz ** 2)) + 1e-30)
        amp = sig / max(target_snr, 1e-6)
        tr.data = (d + amp * np.random.RandomState(0).randn(len(d)) * np.std(nz) * 0 + amp * nz).astype(tr.data.dtype)
    return out


def degrade_response(st):
    """模拟火星 VBB 较窄的响应：6 Hz 以上衰减 + 0.5 Hz 以下衰减。"""
    out = st.copy()
    for tr in out:
        d = np.asarray(tr.data, dtype=float)
        sr = tr.stats.sampling_rate
        ny = sr / 2.0
        b, a = butter(4, [0.5 / ny, min(6.0 / ny, 0.99)], btype="band")
        tr.data = filtfilt(b, a, d).astype(tr.data.dtype)
    return out


# ---------------------------------------------------------------- 评估
def pick_and_score(st, model, t_true, pre=10.0, post=50.0):
    """切窗推理，返回离真值最近的 P 拾取残差（秒）；无拾取返回 None。"""
    win = st.slice(t_true - pre, t_true + post)
    if len(win) == 0 or win[0].stats.npts < 3001:
        return None
    d = L.picks_detail(win, model, 0.05, 0.05)
    t0 = min(tr.stats.starttime for tr in win)
    ps = [t0 + x for x, _ in d.get("P", [])]
    if not ps:
        return None
    return float(min(abs(p - t_true) for p in ps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=str,
                    default=os.path.join(BASE, "data", "processed", "e2_earth_events_usgs40.csv"),
                    help="事件表 CSV；默认 USGS 40 主表")
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    print("取地球事件与 P 到时…")
    rows, net, sta = fetch_earth(args.n, args.events)
    print(f"  台站 {net}.{sta}   事件 {len(rows)}")
    if len(rows) < 5:
        print("事件太少，停止")
        return 1

    print("取火星噪声模板…")
    nz = mars_noise_template()
    if nz is None:
        print("  火星噪声模板获取失败")
        return 1
    print("  OK")

    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("instance")

    CONDITIONS = ["C0 基线", "C1 +采样率", "C2 +火星噪声", "C3 +仪器响应"]
    stats = {c: {t: 0 for t in TOLS} for c in CONDITIONS}
    stats_n = {c: 0 for c in CONDITIONS}
    dist_bins = [(0, 30), (30, 60), (60, 100), (100, 999)]
    dist_stat = {b: [0, 0] for b in dist_bins}   # [命中±2s, 总数]

    done = 0
    for i, r in enumerate(rows, 1):
        try:
            st = fetch_waveform(net, sta, r["time"])
        except Exception:
            continue
        if len(st) < 3 or st[0].stats.npts < 3001:
            continue
        st = L.prep(st)
        st = st.slice(r["time"] - 10, r["time"] + 50)
        if len(st) == 0 or st[0].stats.npts < 3001:
            continue

        chain = [("C0 基线", st),
                 ("C1 +采样率", degrade_sampling(st)),
                 ("C2 +火星噪声", None),
                 ("C3 +仪器响应", None)]
        chain[2] = ("C2 +火星噪声", add_mars_noise(chain[1][1], nz, target_snr=2.0))
        chain[3] = ("C3 +仪器响应", degrade_response(chain[2][1]))

        for name, s in chain:
            e = pick_and_score(s, model, r["time"])
            stats_n[name] += 1
            if e is None:
                continue
            for t in TOLS:
                if e <= t:
                    stats[name][t] += 1
            if name == "C3 +仪器响应":
                for lo, hi in dist_bins:
                    if lo <= r["dist_km"] < hi:
                        dist_stat[(lo, hi)][1] += 1
                        if e <= 2.0:
                            dist_stat[(lo, hi)][0] += 1
                        break
        done += 1
        if i % 5 == 0:
            print(f"  {i}/{len(rows)}  完成 {done}")

    n = done
    print(f"\n成功处理 {n} 个事件")
    print("\n%-16s %10s %10s %10s" % ("条件", "±0.1 s", "±0.5 s", "±2.0 s"))
    for c in CONDITIONS:
        m = max(stats_n[c], 1)
        print("%-16s %10s %10s %10s" % (
            c,
            f"{stats[c][0.1]}/{m}",
            f"{stats[c][0.5]}/{m}",
            f"{stats[c][2.0]}/{m}"))

    print("\n震中距分层（C3 条件下 ±2 s）：")
    for b in dist_bins:
        hit, tot = dist_stat[b]
        if tot:
            print(f"  {b[0]:>3}-{b[1]:<3} km : {hit}/{tot} ({100*hit/tot:.0f}%)")
    print("\n判读：逐项看哪一步的降幅最大，即为迁移失效的主因。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

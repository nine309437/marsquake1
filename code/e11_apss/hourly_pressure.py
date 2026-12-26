# -*- coding: utf-8 -*-
"""E11e：小时级真实气压的大气减法（配对样本 + 置换对照）。

为什么这样做：
  E11c 用 ±5 分钟气压，尺度太短（起伏 0.2 Pa），R² 为负。
  E11d 用 LMST 谐波代理，608 事件上 p=0.282（0.4–1 Hz），也是伪影。
  唯一没试的是**真实气压的小时级窗口**。

预算（实测吞吐 0.03 MB/s）：
  ±2 h（4 h 跨度 ≈ 13.4 MB）单事件约 7.5 分钟。
  取 20 个事件 ≈ 2.5 小时，可接受。

关键设计（提高统计力）：
  不为每个事件只取 1 个背景值，而是在同一 4 h 段内取 **8 个静窗**，
  每个静窗配它自己时段的气压统计 -> 20 × 8 ≈ 160 个配对样本。
  这样回归的样本量够了，不必再为每个事件单独下载。

流程：
  1. 从已有的小窗气压结果里，按 LMST 均匀挑 20 个事件
  2. 对每个事件取 ±2 h 气压（一次 Range，约 13.4 MB）
  3. 段内取 8 个静窗（避开事件 ±10 min）：
       地震端：本地 mseed 的 0.4–1 Hz 与 2.2–2.6 Hz 包络
       气压端：该静窗 ±30 min 内的气压标准差 / 均值 / 趋势
  4. 回归 E_q ~ (p_std, p_mean, p_trend)，报 R²
  5. 用回归预测事件时刻背景，算 E_ev/E_q_pred，与原始比值比 CV
  6. **置换对照**：打乱配对，重做 2000 次，看 CV 下降是否可复现

产出：
  data/processed/e11e_pairs.csv     配对样本
  data/processed/e11e_pressure.npz  每个事件的气压序列（可复用）

用法：
  python code/e11_apss/hourly_pressure.py --events 20
"""

import sys
import os
import csv
import glob
import time
import argparse

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import picking_lib as L  # noqa: E402
import pds_pressure as P  # noqa: E402

RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")
PAIRS = os.path.join(PROC, "e11e_pairs.csv")
NPZ = os.path.join(PROC, "e11e_pressure.npz")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
NPTS = int((BEFORE + AFTER) * SR)
HALF = 250
BANDS = [(0.4, 1.0), (2.2, 2.6)]
SOL = 88775.244
EPOCH = UTCDateTime("2018-11-26T05:00:00")
SPAN_H = 2.0          # 事件前后各 2 小时
N_QUIET = 8
P_LOCAL = 1800.0      # 静窗气压统计的局部半宽（秒）


def lmst_hours(t):
    return ((t - EPOCH) / SOL % 1.0) * 24.0


def bandpass(x, lo, hi):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def env_mean(x, center):
    e = np.abs(hilbert(x))
    k = int(0.5 * SR)
    if k > 1:
        e = np.convolve(e, np.ones(k) / k, mode="same")
    a, b = max(0, center - HALF), min(len(e), center + HALF)
    if b - a < 10:
        return np.nan
    return float(np.mean(e[a:b]))


def fetch_big(url, size, t_event, start, stop, span_s, tries=4):
    """取事件 ±span_s 的气压序列；Range + 退避重试。"""
    import time as _t
    total = float(stop - start)
    if total <= 0:
        return None, None
    n_bytes = int(min(size, span_s * 2 * 10 * 95 * 1.15))
    mid = int(size * float((t_event - start) / total))
    a = max(0, mid - n_bytes // 2)
    b = min(size - 1, a + n_bytes - 1)
    body = None
    for k in range(tries):
        t0 = _t.time()
        try:
            with P.http(url, {"Range": f"bytes={a}-{b}"}) as r:
                body = r.read().decode("utf-8", "replace")
            break
        except Exception as e:
            print("    取窗失败(%d/%d): %s" % (k + 1, tries, str(e)[:60]))
            _t.sleep(5 * (2 ** k))
    if body is None:
        return None, None
    ts, ps = [], []
    for line in body.splitlines():
        parts = line.split(",")
        if len(parts) < 6:
            continue
        utc = parts[4].strip()
        if not utc.endswith("Z"):
            continue
        try:
            ts.append(UTCDateTime(utc.replace("T", " ")).timestamp)
            ps.append(float(parts[5]))
        except Exception:
            continue
    if len(ts) < 100:
        return None, None
    ts = np.array(ts); ps = np.array(ps)
    m = np.abs(ts - t_event.timestamp) <= span_s
    if m.sum() < 100:
        return None, None
    print(f"    气压 {m.sum()} 点 ({_t.time()-t0:.0f}s)")
    return ts[m], ps[m]


def p_feats(ts, ps, tc):
    """在 tc ±P_LOCAL 内算气压特征。"""
    m = np.abs(ts - tc) <= P_LOCAL
    if m.sum() < 30:
        return None
    x = ps[m]; tt = ts[m]
    std = float(np.std(x))
    mean = float(np.mean(x))
    # 线性趋势（Pa/小时）
    if tt.max() > tt.min():
        k = np.polyfit((tt - tt.min()) / 3600.0, x, 1)[0]
    else:
        k = 0.0
    return std, mean, float(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=20)
    args = ap.parse_args()

    press = list(csv.DictReader(open(os.path.join(PROC, "e11b_pressure.csv"),
                                    encoding="utf-8-sig")))
    # 按 LMST 均匀挑，保证日周期相位覆盖
    press.sort(key=lambda r: lmst_hours(UTCDateTime(r["time"])))
    idx = np.linspace(0, len(press) - 1, min(args.events, len(press))).astype(int)
    sel = [press[i] for i in idx]
    print(f"从 {len(press)} 个有气压的事件中按 LMST 均匀取 {len(sel)} 个")

    dirs = P.list_dirs()
    ix = P.load_index()
    print(f"sol 目录 {len(dirs)}，产品 {len(ix)}")

    store = {}
    if os.path.exists(NPZ):
        try:
            z = np.load(NPZ, allow_pickle=True)
            store = {k: (z[k + "_ts"], z[k + "_ps"]) for k in z.files if k.endswith("_ts")}
            store = {k[:-3]: v for k, v in store.items()}
            print(f"已有缓存 {len(store)} 个事件")
        except Exception:
            store = {}

    rows = []
    for i, r in enumerate(sel, 1):
        eid = r["event_id"]
        t = UTCDateTime(r["time"])
        print(f"\n[{i}/{len(sel)}] {eid}  {t}")
        time.sleep(3)
        if eid in store:
            ts, ps = store[eid]
            print(f"    用缓存 {len(ts)} 点")
        else:
            sol = int(r["sol"])
            u = P.sol_url(sol, dirs)
            if not u or sol not in ix:
                print("    无产品，跳过")
                continue
            s0, s1 = ix[sol]
            size = 90 * 1024 * 1024          # 经验值，Range 探窗时按比例估算偏移
            ts, ps = fetch_big(u, size, t, s0, s1, SPAN_H * 3600.0)
            if ts is None:
                print("    气压取窗失败，跳过")
                continue
            store[eid] = (ts, ps)
            np.savez_compressed(NPZ, **{k + "_ts": v[0] for k, v in store.items()},
                                **{k + "_ps": v[1] for k, v in store.items()})

        f = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % t.strftime("%Y%m%d"))
        if not os.path.exists(f):
            print("    无地震数据，跳过")
            continue

        # 事件窗能量
        try:
            st = L.prep(read(f).slice(t - BEFORE, t + AFTER))
            z = st.select(component="Z")[0].data.astype(float)[:NPTS]
        except Exception:
            continue
        if len(z) < NPTS - 5:
            continue
        evE = {}
        for lo, hi in BANDS:
            v = env_mean(bandpass(z, lo, hi), HALF)
            if np.isfinite(v):
                evE["%g-%g" % (lo, hi)] = v

        # 段内 8 个静窗，配对当地气压
        span = SPAN_H * 3600.0
        got = 0
        for k in range(N_QUIET):
            frac = (k + 0.5) / N_QUIET
            tq = t + (frac - 0.5) * 2 * span * 0.9
            if abs(tq - t) < 900:
                continue
            pf = p_feats(ts, ps, tq.timestamp)
            if pf is None:
                continue
            try:
                qst = L.prep(read(f).slice(tq - BEFORE, tq + AFTER))
                qz = qst.select(component="Z")[0].data.astype(float)[:NPTS]
            except Exception:
                continue
            if len(qz) < NPTS - 5:
                continue
            for lo, hi in BANDS:
                band = "%g-%g" % (lo, hi)
                if band not in evE:
                    continue
                qv = env_mean(bandpass(qz, lo, hi), NPTS // 2)
                if not np.isfinite(qv) or qv <= 0:
                    continue
                rows.append({"event_id": eid, "band": band,
                             "lmst": round(lmst_hours(t), 2),
                             "p_std": round(pf[0], 3), "p_mean": round(pf[1], 2),
                             "p_trend": round(pf[2], 4),
                             "E_ev": evE[band], "E_q": qv})
                got += 1
        print(f"    配对 +{got}")
        if rows:
            with open(PAIRS, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)

    if len(rows) < 20:
        print(f"\n配对太少（{len(rows)}）")
        return 1

    print(f"\n共 {len(rows)} 条配对样本")
    rng = np.random.RandomState(0)
    for band in sorted({r["band"] for r in rows}):
        sub = [r for r in rows if r["band"] == band]
        if len(sub) < 20:
            continue
        ps_ = np.array([r["p_std"] for r in sub])
        pm_ = np.array([r["p_mean"] for r in sub])
        pt_ = np.array([r["p_trend"] for r in sub])
        eq = np.array([r["E_q"] for r in sub])
        ee = np.array([r["E_ev"] for r in sub])

        X = np.column_stack([np.ones_like(ps_), ps_, pm_, pt_])
        coef, *_ = np.linalg.lstsq(X, eq, rcond=None)
        pred = X @ coef
        ss_res = float(np.sum((eq - pred) ** 2))
        ss_tot = float(np.sum((eq - eq.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        print(f"\n==== 频带 {band} Hz   配对 {len(sub)} ====")
        print(f"  回归 E_q ~ (p_std, p_mean, p_trend):  R^2 = {r2:.3f}")
        print(f"  气压标准差范围 {ps_.min():.2f}–{ps_.max():.2f} Pa（中位 {np.median(ps_):.2f}）")

        # 事件时刻的背景预测（用该事件所有静窗的均值做代理，避免同 sol 多份）
        ev_ids = np.array([r["event_id"] for r in sub])
        q_pred, ratio0, ratio1 = [], [], []
        for e in dict.fromkeys(ev_ids):
            m = ev_ids == e
            q_pred.append(float(np.mean(pred[m])))
            ratio0.append(float(ee[m][0] / np.mean(eq[m])))
            ratio1.append(float(ee[m][0] / max(np.mean(pred[m]), 1e-12)))
        ratio0 = np.array(ratio0); ratio1 = np.array(ratio1)

        def cv(x):
            return float(np.std(x) / (np.mean(x) + 1e-30))

        print(f"  未去大气: 中位 {np.median(ratio0):.3f}  CV {cv(ratio0):.3f}")
        print(f"  去小时级气压: 中位 {np.median(ratio1):.3f}  CV {cv(ratio1):.3f}")

        cvs = []
        for _ in range(2000):
            perm = rng.permutation(len(sub))
            c2, *_ = np.linalg.lstsq(X, eq[perm], rcond=None)
            p2 = X @ c2
            r2v = []
            for e in dict.fromkeys(ev_ids):
                m = ev_ids == e
                r2v.append(float(ee[m][0] / max(np.mean(p2[m]), 1e-12)))
            cvs.append(cv(np.array(r2v)))
        cvs = np.array(cvs)
        pv = float(np.mean(cvs <= cv(ratio1)))
        print(f"  置换 CV 中位 {np.median(cvs):.3f} (P5 {np.percentile(cvs,5):.3f} "
              f"P95 {np.percentile(cvs,95):.3f})   p = {pv:.3f}")
        print("  判定:", "减法有效" if pv < 0.05 else
              ("与置换无法区分（伪影）" if pv > 0.2 else "边缘"))

    print(f"\n配对: {PAIRS}\n气压序列: {NPZ}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""E23：任务降级小样本验证——「检测 + 包络到时」能不能替代「相位拾取」。

任务定义（降级后）：
  1) 检测：这段 60 s 里有没有事件？
  2) 到时：不要求起跳，只要求给出“能量包络的上升/峰值时刻”，允许有稳定的系统偏移。

样本：608 个 Pg 事件中均匀抽 120 个作正样本；每个事件取同文件、事件前 2 h 的 60 s 静窗
作负样本（先检查 ±10 min 内无目录事件，避免把别的震当静窗）。

检测器（同一批窗，直接可比）：
  P     PhaseNet 最大 P 概率
  E     包络能量比 = 后 30 s 平均包络 / 前 20 s 平均包络（0.5–2 Hz）
  S     STA/LTA 最大值（2–6 Hz，1 s / 30 s）

到时（只在正样本上评）：
  peak  平滑包络在 [Pg, Pg+40] s 内的峰值时刻
  onset 平滑包络首次超过“前段中位数 + 3×MAD”并保持 0.5 s 的时刻
  报告相对目录 Pg 的中位偏移、IQR、±5/±10/±20 s 命中率。
"""

import os
import sys
import csv
import glob
import argparse
import numpy as np
from obspy import read, UTCDateTime
from scipy.signal import butter, filtfilt, hilbert

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import picking_lib as L          # noqa: E402

RAW = os.path.join(BASE, "data", "raw", "insight")
V14 = os.path.join(BASE, "data", "processed", "v14")
OUT = os.path.join(BASE, "data", "processed", "e23_downgrade.csv")
LOG = os.path.join(BASE, "data", "processed", "e23_downgrade.log")
BEFORE, AFTER = 20.0, 40.0
SR = 100.0


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(str(s) + "\n")


def load_events():
    """返回 (Pg 事件表, 全部事件时刻集合)。"""
    pg = {}
    allt = set()
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            t = UTCDateTime(r["time"])
            allt.add(round(float(t), 1))
            if r["phase"] == "Pg":
                pg[r["event_id"]] = t
    return pg, allt


def spans():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        out.append((p, min(t.stats.starttime for t in h),
                    max(t.stats.endtime for t in h)))
    return out


def pick_file(t, sp):
    for p, t0, t1 in sp:
        if t0 <= t - BEFORE and t + AFTER <= t1:
            return p
    return None


def env_of(tr, band=(0.5, 2.0), smooth_s=0.5):
    fs = tr.stats.sampling_rate
    ny = fs / 2
    b, a = butter(4, [band[0] / ny, min(band[1] / ny, 0.99)], btype="band")
    e = np.abs(hilbert(filtfilt(b, a, tr.data.astype(float) - np.mean(tr.data))))
    k = max(1, int(smooth_s * fs))
    return np.convolve(e, np.ones(k) / k, mode="same")


def sta_lta_max(tr, band=(2.0, 6.0), sta_s=1.0, lta_s=30.0):
    from obspy.signal.trigger import recursive_sta_lta
    fs = tr.stats.sampling_rate
    ny = fs / 2
    b, a = butter(4, [band[0] / ny, min(band[1] / ny, 0.99)], btype="band")
    x = filtfilt(b, a, tr.data.astype(float) - np.mean(tr.data))
    cft = recursive_sta_lta(x, int(sta_s * fs), int(lta_s * fs))
    return float(np.max(cft))


def onset_time(env, fs, t_start, t_ref, pre_s=15.0):
    """前 pre_s 秒的中位+MAD 作阈，首次持续 0.3 s 超过 2.5×MAD 的位置。"""
    i0 = 0
    i1 = int(pre_s * fs)
    pre = env[i0:i1]
    med = float(np.median(pre))
    mad = float(np.median(np.abs(pre - med))) or float(np.std(pre)) or 1e-9
    thr = med + 2.5 * 1.4826 * mad
    hold = int(0.3 * fs)
    above = env > thr
    for i in range(i1, len(env) - hold):
        if above[i:i + hold].all():
            t = t_start + i / fs
            return float(t) - float(t_ref)
    return float("nan")


def peak_time(env, fs, t_start, t_ref, from_s):
    i0 = int(from_s * fs)
    i = i0 + int(np.argmax(env[i0:]))
    return float(t_start + i / fs) - float(t_ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    args = ap.parse_args()
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("original")
    open(LOG, "w", encoding="utf-8").close()

    pg, allt = load_events()
    sp = spans()
    evs = []
    for eid, t in sorted(pg.items()):
        p = pick_file(t, sp)
        if p:
            evs.append((eid, t, p))
    step = max(1, len(evs) // args.n)
    evs = evs[::step][:args.n]
    log("正样本 %d 个（从 %d 个有波形的 Pg 事件均匀抽）" % (len(evs), len(pg)))

    rows = []
    for k, (eid, t, path) in enumerate(evs):
        # 正样本
        try:
            st = read(path).slice(t - BEFORE, t + AFTER).copy()
            st.merge(method=1, fill_value=0)
            st = L.prep(st)
        except Exception:
            continue
        if len(st) < 3 or st[0].stats.npts < 5900:
            continue
        z = st.select(component="Z")[0]
        e = env_of(z)
        rec = dict(kind="event", event=eid, t=str(t))
        rec["pmax"] = float(np.max(model.annotate(st.copy())
                                  .select(channel="*_P")[0].data))
        rec["eratio"] = float(np.mean(e[int(20 * SR):int(50 * SR)]) /
                              max(np.mean(e[:int(15 * SR)]), 1e-12))
        rec["slmax"] = sta_lta_max(z)
        rec["peak_dt"] = peak_time(e, SR, float(z.stats.starttime), t, BEFORE)
        rec["onset_dt"] = onset_time(e, SR, float(z.stats.starttime), t)
    # 静窗
        tq = t - 2 * 3600
        near = any(abs(float(UTCDateTime(x)) - float(tq)) < 600 for x in allt)
        if near:
            continue
        try:
            q = read(path).slice(tq - BEFORE, tq + AFTER).copy()
            q.merge(method=1, fill_value=0)
            q = L.prep(q)
        except Exception:
            continue
        if len(q) < 3 or q[0].stats.npts < 5900:
            continue
        qz = q.select(component="Z")[0]
        qe = env_of(qz)
        rec2 = dict(kind="quiet", event=eid, t=str(tq))
        rec2["pmax"] = float(np.max(model.annotate(q.copy())
                                   .select(channel="*_P")[0].data))
        rec2["eratio"] = float(np.mean(qe[int(20 * SR):int(50 * SR)]) /
                               max(np.mean(qe[:int(15 * SR)]), 1e-12))
        rec2["slmax"] = sta_lta_max(qz)
        rows.extend([rec, rec2])
        if (k + 1) % 20 == 0:
            log("  %d/%d" % (k + 1, len(evs)))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "event", "t", "pmax", "eratio",
                                          "slmax", "peak_dt", "onset_dt"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in r.items()})
    log("rows=%d -> %s" % (len(rows), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

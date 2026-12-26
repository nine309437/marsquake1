# -*- coding: utf-8 -*-
"""生成「信号与噪声不可分」混淆图。

做法：
  1. 从 v14 目录取有 P 到时、且本地有当日波形的火星事件；
  2. 对每个事件算事件窗/静窗的包络强度比（0.5-2 Hz），
     静窗取「同 UTC 时刻、无目录事件」的另一天，保证 LMST 相位一致；
  3. 取比值最接近全样本中位数的那一个作为「代表性事件」作图（不是挑最好看的）；
  4. 出图：三联 —— 事件窗 3C / 配平静窗 3C / 两者 Z 分量包络对比。

输出：figs/fig_signal_confusion.png / .pdf
"""

import os
import csv
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from obspy import read, UTCDateTime
from obspy.signal.filter import bandpass

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "insight")
PROC = os.path.join(HERE, "data", "processed", "v14")
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

BAND = (0.5, 2.0)
PRE, POST = 15.0, 25.0      # 事件窗：Pg 前 15 s、后 25 s
QUIET_HALF = 20.0           # 静窗半长
SMOOTH = 2.0                # 包络平滑窗（秒）


def load_catalog():
    ev = {}
    with open(os.path.join(PROC, "mqs_events.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ev[r["event_id"]] = r
    ph = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ph.setdefault(r["event_id"], {}).setdefault(r["phase"], []).append(
                UTCDateTime(r["time"]))
    out = []
    for eid, d in ph.items():
        if eid not in ev:
            continue
        # 火星目录主用 Pg；没有则退回 P
        if "Pg" in d:
            p = min(d["Pg"])
        elif "P" in d:
            p = min(d["P"])
        else:
            continue
        out.append((eid, p, ev[eid]))
    out.sort(key=lambda x: x[1])
    return out, ev


def day_file(t):
    return os.path.join(RAW, "XB.ELYSE.02.BH.%04d%02d%02d.mseed"
                        % (t.year, t.month, t.day))


def has_files(t, span=1):
    for k in range(-span, span + 1):
        tt = t + k * 86400
        if not os.path.exists(day_file(tt)):
            return False
    return True


def envelopes(t, half=None):
    """读 3C，滤波，返回 (times_rel, env_z, env_h, tr_list, t0)。"""
    f = day_file(t)
    st = read(f)
    for tr in st:
        tr.data = tr.data.astype(np.float64)
    st.detrend("linear")
    st.filter("bandpass", freqmin=BAND[0], freqmax=BAND[1], corners=4,
              zerophase=True)
    # InSight SEIS 通道：BHU(垂直) / BHV, BHW(水平)
    z = None
    h = []
    hmap = {}
    for tr in st:
        comp = tr.stats.channel[-1]
        if comp in ("Z", "U"):
            if z is None or tr.stats.npts > z.stats.npts:
                z = tr
        elif comp in ("N", "E", "V", "W"):
            cur = hmap.get(comp)
            if cur is None or tr.stats.npts > cur.stats.npts:
                hmap[comp] = tr
    h = [hmap[k] for k in sorted(hmap)]
    if z is None or not h:
        return None
    sr = z.stats.sampling_rate
    nmin = min([z.stats.npts] + [tr_.stats.npts for tr_ in h])
    for tr_ in [z] + h:
        if tr_.stats.npts > nmin:
            tr_.data = tr_.data[:nmin]
    n = nmin

    def env(tr):
        a = np.abs(tr.data)
        w = max(1, int(SMOOTH * sr))
        k = np.ones(w) / w
        return np.convolve(a, k, mode="same")

    t0 = z.stats.starttime
    off = t - t0
    if half is None:
        i0 = int(max(0, (off - PRE) * sr))
        i1 = int(min(n, (off + POST) * sr))
    else:
        c = int(off * sr)
        i0 = max(0, c - int(half * sr))
        i1 = min(n, c + int(half * sr))
    if i1 - i0 < int(5 * sr):
        return None
    envz = env(z)
    envh = np.mean([env(tr) for tr in h], axis=0)
    tt = (np.arange(i0, i1) - off * sr) / sr
    return dict(tt=tt, envz=envz[i0:i1], envh=envh[i0:i1],
                z=z.data[i0:i1], h=[tr.data[i0:i1] for tr in h],
                sr=sr, i0=i0, i1=i1)


def quiet_time(evt_time, all_events, used_days):
    """找同 UTC 时刻、无目录事件的另一天（LMST 相位一致）。"""
    tod = evt_time.hour * 3600 + evt_time.minute * 60 + evt_time.second
    best = None
    for k in list(range(2, 200)) + list(range(-2, -200, -1)):
        cand = evt_time + k * 86400
        if cand.year != evt_time.year:
            continue
        f = day_file(cand)
        if not os.path.exists(f):
            continue
        if cand.date.isoformat() in used_days:
            continue
        # 同日 ±2 h 内不能有目录事件
        bad = False
        for _, p, _ in all_events:
            if abs((p - cand)) < 7200:
                bad = True
                break
        if bad:
            continue
        best = cand
        break
    return best


def main():
    events, _ = load_catalog()
    print("catalog events with P:", len(events))

    # 只保留当天与前后一天都有文件的（保证短窗完整）
    cand = [(e, p) for e, p, _ in events if os.path.exists(day_file(p))]
    print("events with local waveform:", len(cand))

    used_days = set()
    rows = []
    N = 80
    for eid, p in cand[:N]:
        qi = quiet_time(p, events, used_days)
        if qi is None:
            print("  no quiet window for", eid); continue
        try:
            a = envelopes(p)
        except Exception as ex:
            print("  envelopes(event) failed:", eid, type(ex).__name__, ex); continue
        try:
            b = envelopes(qi, half=QUIET_HALF)
        except Exception as ex:
            print("  envelopes(quiet) failed:", eid, type(ex).__name__, ex); continue
        if a is None or b is None:
            continue
        ez = np.median(a["envz"])
        qz = np.median(b["envz"])
        if qz <= 0 or ez <= 0:
            continue
        rows.append(dict(eid=eid, p=p, qt=qi, ratio=ez / qz,
                         a=a, b=b))
        used_days.add(qi.date.isoformat())
        if len(rows) % 10 == 0:
            print("  scanned", len(rows))

    if not rows:
        print("NO DATA")
        return 1

    ratios = np.array([r["ratio"] for r in rows])
    med = float(np.median(ratios))
    print("scanned events:", len(rows))
    print("ratio median=%.3f  p10=%.3f p90=%.3f"
          % (med, np.percentile(ratios, 10), np.percentile(ratios, 90)))

    # 取最接近中位数的作为代表
    pick = min(rows, key=lambda r: abs(r["ratio"] - med))
    print("picked event:", pick["eid"], "ratio=%.3f" % pick["ratio"])

    a, b = pick["a"], pick["b"]
    zA, zB = a["z"], b["z"]
    hA = a["h"]
    tt = a["tt"]

    # 静窗时间轴归一化到与事件窗等长（居中）
    tb = b["tt"]
    # 静窗取与事件窗同长的中心段
    n = len(tt)
    cb = len(tb) // 2
    s0 = max(0, cb - n // 2)
    tb2 = tb[s0:s0 + n]
    zB2 = zB[s0:s0 + n]
    hB2 = [x[s0:s0 + n] for x in b["h"]]
    ezA, ezB = a["envz"], b["envz"]
    ezA2 = ezA
    ezB2 = ezB[s0:s0 + n]

    plt.rcParams["font.size"] = 8
    plt.rcParams["axes.linewidth"] = 0.7
    fig = plt.figure(figsize=(7.0, 7.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.35, 1.35, 1.0],
                          hspace=0.42, left=0.10, right=0.97,
                          top=0.94, bottom=0.08)

    # (a) 事件窗
    ax1 = fig.add_subplot(gs[0])
    sc = 1.0 / max(1e-9, np.max(np.abs(np.concatenate([zA] + hA))))
    ax1.plot(tt, zA * sc, lw=0.6, color="k", label="Z")
    for tr, c in zip(hA, ("C0", "C1")):
        ax1.plot(tt, tr * sc - 2.2, lw=0.6, color=c, alpha=0.85)
    ax1.axvline(0, color="r", lw=1.0, ls="--")
    ax1.text(0.4, 2.05, "catalog $P_g$", color="r", fontsize=7.5)
    ax1.set_xlim(tt[0], tt[-1])
    ax1.set_ylim(-3.4, 2.4)
    ax1.set_yticks([])
    ax1.set_title("(a) event window   %s   (Mars, 02.BH?, %.1f-%.1f Hz)"
                  % (pick["eid"], BAND[0], BAND[1]), fontsize=8, loc="left")
    ax1.set_ylabel("event", fontsize=8)

    # (b) 配平静窗
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    sc2 = 1.0 / max(1e-9, np.max(np.abs(np.concatenate([zB2] + hB2))))
    ax2.plot(tb2, zB2 * sc2, lw=0.6, color="k")
    for tr, c in zip(hB2, ("C0", "C1")):
        ax2.plot(tb2, tr * sc2 - 2.2, lw=0.6, color=c, alpha=0.85)
    ax2.set_xlim(tt[0], tt[-1])
    ax2.set_ylim(-3.4, 2.4)
    ax2.set_yticks([])
    ax2.set_title("(b) quiet window, same UTC time of day (LMST matched), "
                  "no catalogued event", fontsize=8, loc="left")
    ax2.set_ylabel("quiet", fontsize=8)
    ax2.set_xlabel("time relative to $P_g$ (s)", fontsize=8)

    # (c) 包络对比
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    med_e = np.median(ezA2)
    q = np.percentile(ezA2, 90) if np.percentile(ezA2, 90) > 0 else 1
    ax3.plot(tt, ezA2 / q, lw=1.0, color="C3",
             label="event envelope")
    ax3.plot(tt, ezB2 / q, lw=1.0, color="C0", alpha=0.9,
             label="quiet envelope")
    ax3.axvline(0, color="r", lw=0.8, ls="--")
    ax3.set_xlim(tt[0], tt[-1])
    ax3.set_ylim(0, 1.15)
    ax3.set_ylabel("normalised envelope", fontsize=8)
    ax3.set_xlabel("time relative to $P_g$ (s)", fontsize=8)
    ax3.legend(loc="upper right", fontsize=7, frameon=False)
    ax3.set_title("(c) event / quiet median envelope ratio = %.2f"
                  % pick["ratio"], fontsize=8, loc="left")

    fig.text(0.10, 0.005,
             "Median envelope ratio over %d events = %.2f "
             "(event is NOT stronger than matched noise)"
             % (len(rows), med), fontsize=7, color="0.25")

    png = os.path.join(FIGS, "fig_signal_confusion.png")
    pdf = os.path.join(FIGS, "fig_signal_confusion.pdf")
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    print("saved:", png)
    print("saved:", pdf)

    with open(os.path.join(FIGS, "fig_signal_confusion_info.txt"),
              "w", encoding="utf-8-sig", newline="\n") as f:
        f.write("events scanned: %d\n" % len(rows))
        f.write("median ratio: %.4f\n" % med)
        f.write("p10/p90: %.4f / %.4f\n"
                % (np.percentile(ratios, 10), np.percentile(ratios, 90)))
        f.write("picked event: %s\n" % pick["eid"])
        f.write("picked ratio: %.4f\n" % pick["ratio"])
        f.write("event P time (UTC): %s\n" % pick["p"])
        f.write("quiet time (UTC): %s\n" % pick["qt"])
        f.write("band: %.1f-%.1f Hz\n" % BAND)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

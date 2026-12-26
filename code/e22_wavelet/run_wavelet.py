# -*- coding: utf-8 -*-
"""E22：小波去散射/去噪后再拾取——配对检验（教授建议的那一条）。

设计（同事件、同模型、同容差，只改“去噪开/关”）：
  A noop      ：picking_lib.prep（去均值/去趋势、20→100 Hz、逐道归一化）
  B wavelet   ：A 之前加小波阈值去噪（sym8，level 6，通用阈值，软阈值）
  C bandpass  ：A 之前加 0.5–2 Hz 带通（作为“窄带”对照，区分“去噪”与“只留低频”）

判据：以目录 Pg 为准，P 概率峰相对 Pg 的偏差；±0.5 s / ±2 s 命中数、中位 |dP|、最大 P 概率。
配对差 = B（或 C）− A，逐事件；差≤0 即如实报“劣于不做”。

另做正对照：静窗注入已知时刻的高斯脉冲（3×噪声 std），确认小波链本身不破坏到时。
"""

import os
import sys
import csv
import glob
import argparse
import numpy as np
import pywt
from obspy import read, UTCDateTime
from scipy.signal import butter, filtfilt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
sys.path.insert(0, os.path.join(BASE, "code", "e12_v14"))
import picking_lib as L          # noqa: E402

RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")
OUT = os.path.join(PROC, "e22_wavelet_picks.csv")
LOG = os.path.join(PROC, "e22_wavelet.log")

BEFORE, AFTER = 20.0, 40.0
SR = 100.0


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(str(s) + "\n")


def load_pairs(limit=0):
    """复用 E12 的设置：Pg 事件 + 覆盖窗口的 mseed（优先 v14 目录，与 608 事件标准一致）。"""
    arr = os.path.join(PROC, "v14", "mqs_arrivals.csv")
    if not os.path.exists(arr):
        arr = os.path.join(PROC, "mqs_arrivals.csv")
    pg = {}
    with open(arr, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h),
                      max(t.stats.endtime for t in h)))
    out = []
    for eid, t in sorted(pg.items()):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                out.append((eid, t, p))
                break
    return out[:limit] if limit else out


def prep_window(path, t, before=BEFORE, after=AFTER):
    st = read(path).slice(t - before, t + after).copy()
    st.merge(method=1, fill_value=0)
    st = L.prep(st)                      # rename U/V/W->Z/N/E, 100 Hz, 归一化
    return st


def bandpass(st, lo, hi):
    out = st.copy()
    for tr in out:
        ny = 0.5 * tr.stats.sampling_rate
        b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
        tr.data = filtfilt(b, a, tr.data.astype(float))
        peak = np.max(np.abs(tr.data))
        if peak > 0:
            tr.data = (tr.data / peak).astype(tr.data.dtype)
    return out


def wavelet_denoise(st, wavelet="sym8", level=6, ref_s=15.0, k=1.0):
    """小波阈值去噪：阈值取自事件前 15 s（同文件静段）的分层噪声系数。

    通用阈值在“噪声集中在低频”的数据上会失效（最细细节几乎无能量，阈值≈0，等于没做）；
    这里逐层用参考段的 median(|c|)/0.6745 估噪声，再乘 √(2 ln N)，软阈值。
    """
    out = st.copy()
    for tr in out:
        x = tr.data.astype(float)
        nref = max(256, int(ref_s * tr.stats.sampling_rate))
        coeffs = pywt.wavedec(x, wavelet, level=level)
        ref = pywt.wavedec(x[:nref], wavelet, level=level)
        new = [coeffs[0]]
        for c, r in zip(coeffs[1:], ref[1:]):
            sigma = np.median(np.abs(r)) / 0.6745 if len(r) else 0.0
            thr = k * sigma * np.sqrt(2 * np.log(max(len(c), 2))) if sigma > 0 else 0.0
            new.append(pywt.threshold(c, thr, mode="soft"))
        y = pywt.waverec(new, wavelet)[:len(x)]
        peak = np.max(np.abs(y))
        if peak > 0:
            y = y / peak
        tr.data = y.astype(tr.data.dtype)
    return out


def p_pick(st, model, t_pg):
    ann = model.annotate(st)
    p = ann.select(channel="*_P")[0]
    pp = p.data
    i = int(np.argmax(pp))
    t = p.stats.starttime + i / p.stats.sampling_rate
    return float(pp.max()), float(t - t_pg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("original")
    open(LOG, "w", encoding="utf-8").close()

    if args.selfcheck:
        log("=== 正对照：静窗注入高斯脉冲 ===")
        pairs = load_pairs(3)
        rng = np.random.RandomState(0)
        for eid, t, path in pairs:
            st = prep_window(path, t - 600)          # 事件前 10 分钟
            if len(st) < 3:
                continue
            # 注入到 30 s 处，幅度 3×噪声 std
            ic = int(30 * SR)
            for tr in st:
                x = tr.data.astype(float)
                sd = np.std(x)
                g = np.exp(-0.5 * ((np.arange(len(x)) - ic) / (0.1 * SR)) ** 2)
                tr.data = (x + 3 * sd * g).astype(tr.data.dtype)
            t_inj = st[0].stats.starttime + 30
            for name, fn in (("A", lambda s: s),
                             ("B", wavelet_denoise),
                             ("C", lambda s: bandpass(s, 0.5, 2.0))):
                p, d = p_pick(fn(st.copy()), model, t_inj)
                log("  %s %s pmax=%.3f dP=%+.2fs" % (eid, name, p, d))
        return 0

    pairs = load_pairs(args.limit)
    log("events=%d" % len(pairs))
    rows = []
    for k, (eid, t, path) in enumerate(pairs):
        try:
            st = prep_window(path, t)
        except Exception as e:
            continue
        if len(st) < 3 or st[0].stats.npts < (BEFORE + AFTER) * SR - 5:
            continue
        rec = {"event": eid}
        for name, fn in (("A", lambda s: s),
                         ("B", wavelet_denoise),
                         ("C", lambda s: bandpass(s, 0.5, 2.0))):
            try:
                p, d = p_pick(fn(st.copy()), model, t)
            except Exception:
                p, d = float("nan"), float("nan")
            rec["p_" + name] = p
            rec["d_" + name] = d
        rows.append(rec)
        if (k + 1) % 25 == 0:
            log("  %d/%d" % (k + 1, len(pairs)))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["event"] + [x for c in "ABC"
                                                      for x in ("p_" + c, "d_" + c)])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in r.items()})
    for name in "ABC":
        d = np.array([r["d_" + name] for r in rows], dtype=float)
        p = np.array([r["p_" + name] for r in rows], dtype=float)
        d = d[np.isfinite(d)]
        log("%s: n=%d  |dP|中位=%.2fs  ±0.5s %d  ±2s %d  Pmax中位=%.3f"
            % (name, len(d), float(np.median(np.abs(d))),
               int((np.abs(d) <= 0.5).sum()), int((np.abs(d) <= 2).sum()),
               float(np.nanmedian(p))))
    for a, b in (("A", "B"), ("A", "C")):
        da = np.array([r["d_" + a] for r in rows], dtype=float)
        db = np.array([r["d_" + b] for r in rows], dtype=float)
        ok = np.isfinite(da) & np.isfinite(db)
        win = int((np.abs(db[ok]) < np.abs(da[ok])).sum())
        loss = int((np.abs(db[ok]) > np.abs(da[ok])).sum())
        log("配对 %s->%s: |dP| 变小 %d / 变大 %d / 持平 %d"
            % (a, b, win, loss, int(ok.sum()) - win - loss))
    log("rows=%d -> %s" % (len(rows), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""E25：特征筛选——瞬时频率 / 谱比值 / 2.4 Hz 窄带，能不能把事件与静窗分开。

样本与 E23 完全一致（98 事件 / 98 静窗，60 s，20 Hz，Z 分量），保证 AUC 可直接对比
（E23 的基线：PhaseNet P 0.45、包络比 0.61、STA/LTA 0.65）。

特征：
  1. 谱比值：11 个频带的功率占 0.05–10 Hz 总功率的比例（含 0.15–0.25 与 2.2–2.6 Hz）；
  2. 瞬时频率：0.5–2 Hz 解析信号的 IF，事件后段 vs 前段的中位差（按前段 IQR 归一）；
  3. 2.4 Hz 窄带包络比（后 30 s / 前 15 s）；
  4. 形态：原始与 0.5–2 Hz 的偏度、峰度、谱熵。
输出：data/processed/e25_features.csv 与逐特征 AUC、分组交叉验证的逻辑回归 AUC。
"""

import os
import sys
import csv
import glob
import numpy as np
from obspy import read, UTCDateTime
from scipy.signal import butter, filtfilt, hilbert, welch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from scipy.stats import kurtosis, skew

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
V14 = os.path.join(BASE, "data", "processed", "v14")
E23 = os.path.join(BASE, "data", "processed", "e23_downgrade.csv")
OUT = os.path.join(BASE, "data", "processed", "e25_features.csv")
LOG = os.path.join(BASE, "data", "processed", "e25_features.txt")

SR = 20.0
BEFORE, AFTER = 20.0, 40.0
BANDS = [(0.05, 0.1), (0.1, 0.15), (0.15, 0.25), (0.25, 0.5), (0.5, 1.0),
         (1.0, 2.0), (2.0, 2.2), (2.2, 2.6), (2.6, 3.0), (3.0, 6.0), (6.0, 10.0)]


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    with open(LOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(str(s) + "\n")


def band(x, lo, hi):
    ny = SR / 2
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def feats(x):
    f = {}
    fr, p = welch(x, fs=SR, nperseg=256, noverlap=128)
    tot = np.trapezoid(p, fr) + 1e-12
    for lo, hi in BANDS:
        m = (fr >= lo) & (fr < hi)
        f["r_%g_%g" % (lo, hi)] = float(np.trapezoid(p[m], fr[m]) / tot)
    # 瞬时频率
    y = band(x, 0.5, 2.0)
    ph = np.unwrap(np.angle(hilbert(y)))
    iff = np.diff(ph) * SR / (2 * np.pi)
    i1, i2 = int(15 * SR), int(50 * SR)
    pre, post = iff[:i1], iff[i2:]
    iqr = np.percentile(pre, 75) - np.percentile(pre, 25)
    f["if_shift"] = float((np.median(post) - np.median(pre)) / max(iqr, 1e-6))
    f["if_ratio"] = float(np.median(post) / max(abs(np.median(pre)), 1e-6))
    # 2.4 Hz 窄带包络比
    e = np.abs(hilbert(band(x, 2.2, 2.6)))
    f["r24"] = float(np.mean(e[int(20 * SR):]) / max(np.mean(e[:int(15 * SR)]), 1e-12))
    # 形态
    f["kurt"] = float(kurtosis(x))
    f["skew"] = float(skew(x))
    pn = p / (p.sum() + 1e-12)
    f["spec_ent"] = float(-(pn * np.log(pn + 1e-12)).sum() / np.log(len(pn)))
    return f


def main():
    open(LOG, "w", encoding="utf-8").close()
    rows = list(csv.DictReader(open(E23, encoding="utf-8")))
    pg = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h),
                      max(t.stats.endtime for t in h)))

    def pick_file(t):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                return p
        return None

    out = []
    for r in rows:
        t = UTCDateTime(r["t"])
        p = pick_file(t)
        if p is None:
            continue
        st = read(p).slice(t - BEFORE, t + AFTER).copy()
        st.merge(method=1, fill_value=0)
        z = st.select(component="U")
        if not z:
            continue
        x = np.asarray(z[0].data, dtype=float)
        if len(x) < 1100:
            continue
        f = feats(x)
        f.update(kind=r["kind"], event=r["event"])
        out.append(f)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        for f in out:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v)
                        for k, v in f.items()})
    y = np.array([1 if f["kind"] == "event" else 0 for f in out])
    keys = [k for k in out[0] if k not in ("kind", "event")]
    log("n=%d (事件 %d / 静窗 %d)" % (len(y), int(y.sum()), int(len(y) - y.sum())))
    scored = []
    for k in keys:
        s = np.array([f[k] for f in out], dtype=float)
        if not np.isfinite(s).all():
            continue
        auc = roc_auc_score(y, s)
        scored.append((max(auc, 1 - auc), auc, k))
    scored.sort(reverse=True)
    log("单特征 AUC（排序按 |AUC-0.5|）:")
    for _, auc, k in scored:
        log("  %-14s AUC=%.3f" % (k, auc))
    # 逻辑回归（分组交叉验证，按事件分折，防同窗泄漏）
    top = [k for _, _, k in scored[:6]]
    X = np.array([[f[k] for k in top] for f in out], dtype=float)
    groups = np.array([f["event"] for f in out])
    gkf = GroupKFold(n_splits=5)
    aucs = []
    for tr, te in gkf.split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    log("逻辑回归（top6 特征, 分组 5 折）AUC=%.3f ± %.3f" % (np.mean(aucs), np.std(aucs)))
    log("top6: " + ", ".join(top))
    log("-> %s" % OUT)


if __name__ == "__main__":
    main()

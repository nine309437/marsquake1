# -*- coding: utf-8 -*-
"""E27：2.4 Hz 频带消融——检测器到底依赖哪一段物理。

三种破坏方式（都在测试集 n=504 与 E23 98/98 上评）：
  base     原样
  zero24   把 2.2–2.6 Hz 的频带能量置零（FFT 带阻，余弦过渡）
  phase24  保留 2.2–2.6 Hz 的幅度谱、随机化相位（破坏时间相干，能量不变）
  shuf24   把 2.2–2.6 Hz 的带通时间序列随机置换后加回残差（字面意义的“打乱时间”）
另做 two controls:
  zero_ne  把 N/E 两通道置零（看是否只用垂直分量）
  shift5   整体时移 5 s（看是否依赖事件在窗内的位置）
"""

import os
import sys
import csv
import glob
import numpy as np
import torch
from obspy import read, UTCDateTime
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
E23 = os.path.join(BASE, "data", "processed", "e23_downgrade.csv")
MODEL = os.path.join(BASE, "data", "processed", "e24_detector.pt")
OUT = os.path.join(BASE, "data", "processed", "e27_ablation.txt")
FS = 20.0
NS = 1200
BEFORE, AFTER = 20.0, 40.0
sys.path.insert(0, os.path.join(BASE, "code", "e24_detector"))
from train_cnn import Net, predict   # noqa: E402


def norm(x):
    m = np.median(x, axis=-1, keepdims=True)
    s = np.median(np.abs(x - m), axis=-1, keepdims=True) * 1.4826
    s[s < 1e-9] = 1e-9
    return ((x - m) / s).astype(np.float32)


def zero_band(x, lo=2.2, hi=2.6, fs=FS):
    n = x.shape[-1]
    fr = np.fft.rfftfreq(n, 1 / fs)
    w = np.ones_like(fr)
    edge = 0.1
    w[(fr >= lo) & (fr <= hi)] = 0.0
    # 余弦过渡
    for f0 in (lo, hi):
        m = (fr > f0 - edge) & (fr < f0)
        w[m] = 0.5 * (1 + np.cos(np.pi * (fr[m] - (f0 - edge)) / edge))
        m = (fr > f0) & (fr < f0 + edge)
        w[m] = 0.5 * (1 + np.cos(np.pi * (f0 + edge - fr[m]) / edge))
    y = np.fft.irfft(np.fft.rfft(x, axis=-1) * w, n=n, axis=-1)
    return norm(y)


def phase_band(x, lo=2.2, hi=2.6, fs=FS, rng=None):
    n = x.shape[-1]
    fr = np.fft.rfftfreq(n, 1 / fs)
    m = (fr >= lo) & (fr <= hi)
    X = np.fft.rfft(x, axis=-1)
    ph = np.exp(2j * np.pi * rng.random(m.sum()))
    X[..., m] = np.abs(X[..., m]) * ph
    y = np.fft.irfft(X, n=n, axis=-1)
    return norm(y)


def shuf_band(x, lo=2.2, hi=2.6, fs=FS, rng=None):
    sos = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band", output="sos")
    y = np.empty_like(x)
    for i in range(x.shape[0]):
        b = sosfiltfilt(sos, x[i], axis=-1)
        perm = rng.permutation(b.shape[-1])
        y[i] = (x[i] - b) + b[:, perm]
    return norm(y)


def load_e23():
    pg = {}
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h),
                      max(t.stats.endtime for t in h)))
    X, y = [], []
    for r in csv.DictReader(open(E23, encoding="utf-8")):
        t = UTCDateTime(r["t"])
        path = None
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                path = p
                break
        if path is None:
            continue
        st = read(path).slice(t - BEFORE, t + AFTER).copy()
        st.merge(method=1, fill_value=0)
        st = st.select(component="U") + st.select(component="V") + st.select(component="W")
        if len(st) < 3:
            continue
        arr = []
        for tr in st:
            d = np.asarray(tr.data, dtype=np.float32)
            if len(d) < NS:
                d = np.pad(d, (0, NS - len(d)), mode="edge")
            arr.append(d[:NS])
        X.append(norm(np.stack(arr, 0)))
        y.append(1 if r["kind"] == "event" else 0)
    return np.stack(X), np.array(y)


def report(name, y, p):
    auc = roc_auc_score(y, p)
    order = np.argsort(-p)
    yy = y[order]
    npos, nneg = int(yy.sum()), int(len(yy) - yy.sum())
    fp = tp = 0
    tpr5 = 0.0
    for v in yy:
        tp += int(v)
        fp += int(1 - v)
        if fp / max(nneg, 1) <= 0.05:
            tpr5 = max(tpr5, tp / max(npos, 1))
    return "%s: AUC=%.4f  TPR@FPR5%%=%.3f" % (name, auc, tpr5)


def main():
    m = Net()
    m.load_state_dict(torch.load(MODEL))
    m.eval()
    d = np.load(os.path.join(BASE, "data", "processed", "e24_ds.npz"), allow_pickle=True)
    Xte, yte = d["Xte"], d["yte"]
    Xe, ye = load_e23()
    rng = np.random.RandomState(0)
    lines = []
    for tag, X, y in (("test", Xte, yte), ("E23", Xe, ye)):
        lines.append("[%s] n=%d" % (tag, len(y)))
        lines.append("  " + report("base", y, predict(m, X)))
        lines.append("  " + report("zero24", y, predict(m, zero_band(X))))
        lines.append("  " + report("phase24", y, predict(m, phase_band(X, rng=rng))))
        lines.append("  " + report("shuf24", y, predict(m, shuf_band(X, rng=rng))))
        lines.append("  " + report("zero_ne", y, predict(m, norm(np.concatenate(
            [X[:, :1], np.zeros_like(X[:, 1:])], 1)))))
        lines.append("  " + report("shift5", y, predict(m, np.roll(X, 100, axis=-1))))
    txt = "\n".join(lines)
    open(OUT, "w", encoding="utf-8", newline="\n").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

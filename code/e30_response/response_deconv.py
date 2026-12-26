# -*- coding: utf-8 -*-
"""E30（工作项 #2）：SEIS 仪器响应去卷积对 L1 接口的影响。

做法：取 E24 已定位的 97 个窗口（75 事件 + 22 虚警），对原始 XB.ELYSE.02 BH
三分量波形用官方 StationXML（elyse_bh_inv.xml）做 remove_response
（output=VEL，pre_filt=0.02/0.05/8.0/9.5，water_level=60），再与未去响应的结果比：
  1) PhaseNet 的 P 概率峰值与相对目录 Pg 的偏差、±2 s 命中率；
  2) E24 检测器在同样两个版本上的 p 与 97 窗 AUC。

用法：
    python response_deconv.py
"""

import os
import csv
import sys
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata
from obspy import read, UTCDateTime, read_inventory

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
RAW = os.path.join(BASE, "data", "raw", "insight")
LOC = os.path.join(PROC, "e24_located_windows.csv")
ARR = os.path.join(PROC, "v14", "mqs_arrivals.csv")
INV_XML = os.path.join(BASE, "code", "s2_denoise", "elyse_bh_inv.xml")
CKPT = os.path.join(PROC, "e24_detector.pt")
OUT = os.path.join(PROC, "e30_response_deconv.csv")
LOG = os.path.join(PROC, "e30_response.log")

sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import picking_lib as L  # noqa: E402

FS = 20.0
N = 1200
PRE_FILT = (0.02, 0.05, 8.0, 9.5)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fe = nn.Sequential(
            nn.Conv1d(3, 24, 9, stride=2, padding=4), nn.BatchNorm1d(24), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(24, 48, 7, stride=2, padding=3), nn.BatchNorm1d(48), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(48, 96, 5, stride=2, padding=2), nn.BatchNorm1d(96), nn.ReLU(),
            nn.Conv1d(96, 128, 3, stride=2, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x):
        h = self.fe(x)
        h = torch.cat([h.mean(-1), h.max(-1).values], 1)
        return self.head(h).squeeze(1)


def zs(x):
    m = np.median(x, axis=-1, keepdims=True)
    s = np.median(np.abs(x - m), axis=-1, keepdims=True) * 14826 / 10000.0
    s[s < 1e-9] = 1e-9
    return (x - m) / s


def auc(s, y):
    y = np.asarray(y).astype(int)
    r = rankdata(s)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def p_peak(st, model):
    """返回 (pmax, 相对窗起点的峰时秒)。"""
    ann = model.annotate(st)
    p = ann.select(channel="*_P")[0]
    prob = np.asarray(p.data, dtype=float)
    t0 = p.stats.starttime
    fs = p.stats.sampling_rate
    ipk = int(np.argmax(prob))
    return float(prob.max()), float((t0 - min(tr.stats.starttime for tr in st)) + ipk / fs)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("original")
    inv = read_inventory(INV_XML)
    m24 = Net()
    m24.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False))
    m24.eval()

    rows = list(csv.DictReader(open(LOC, encoding="utf-8-sig")))
    arr = {}
    for r in csv.DictReader(open(ARR, encoding="utf-8-sig")):
        if r["phase"] == "Pg" and r["event_id"] not in arr:
            arr[r["event_id"]] = r["time"]

    by_file = {}
    for r in rows:
        by_file.setdefault(r["file"], []).append(r)

    out = []
    logs = []
    nfail = 0
    for fn, rs in by_file.items():
        st_all = read(os.path.join(RAW, fn))
        st_all.merge(method=1, fill_value=0)
        for r in rs:
            t0 = UTCDateTime(r["t0_iso"])
            try:
                # 原始
                raw_st = st_all.slice(t0, t0 + 60.0, nearest_sample=True)
                # 去响应（取长段避免边缘）
                seg = st_all.slice(t0 - 20.0, t0 + 80.0, nearest_sample=True)
                seg = seg.copy()
                seg.detrend("demean")
                seg.remove_response(inventory=inv, output="VEL",
                                    pre_filt=PRE_FILT, water_level=60)
                dec_st = seg.slice(t0, t0 + 60.0, nearest_sample=True)
            except Exception as e:
                nfail += 1
                logs.append("fail %s %s: %s" % (r["idx_in_Xte"], r["file"], str(e)[:80]))
                continue

            try:
                raw_prep = L.prep(raw_st)
                dec_prep = L.prep(dec_st)
                pmax_r, dt_r = p_peak(raw_prep, model)
                pmax_d, dt_d = p_peak(dec_prep, model)
            except Exception as e:
                nfail += 1
                logs.append("ann fail %s: %s" % (r["idx_in_Xte"], str(e)[:80]))
                continue
            # 相对目录 Pg 的偏差（Pg 在窗内 20 s 处）
            if r["kind"] == "pos" and r["event_id"] in arr:
                pg = float(UTCDateTime(arr[r["event_id"]]) - t0)
                dp_r = dt_r - pg
                dp_d = dt_d - pg
            else:
                dp_r = dp_d = float("nan")

            # E24 检测器 p
            def win3(st):
                arr3 = []
                for comp in ("U", "V", "W"):
                    tr = st.select(component=comp)[0]
                    d = np.asarray(tr.data, dtype=np.float64)[:N]
                    if len(d) < N:
                        d = np.pad(d, (0, N - len(d)), mode="edge")
                    arr3.append(d)
                return np.stack(arr3, 0).astype(np.float32)

            xr = win3(raw_st); xd = win3(dec_st)
            with torch.no_grad():
                p24_r = float(torch.sigmoid(m24(torch.from_numpy(zs(xr))[None])).item())
                p24_d = float(torch.sigmoid(m24(torch.from_numpy(zs(xd))[None])).item())

            out.append(dict(idx=r["idx_in_Xte"], kind=r["kind"], event_id=r["event_id"],
                            pmax_raw=pmax_r, dP_raw=dp_r, pmax_dec=pmax_d, dP_dec=dp_d,
                            p24_raw=p24_r, p24_dec=p24_d))
            logs.append("  #%s %s  Pmax %.3f->%.3f  dP %.2f->%.2f  p24 %.3f->%.3f"
                        % (r["idx_in_Xte"], r["kind"], pmax_r, pmax_d, dp_r, dp_d, p24_r, p24_d))

    for ln in logs:
        print(ln.encode("ascii", "replace").decode("ascii"))
    print("failures:", nfail)

    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "kind", "event_id", "pmax_raw", "dP_raw",
                                          "pmax_dec", "dP_dec", "p24_raw", "p24_dec"])
        w.writeheader()
        for r in out:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    pos = [r for r in out if r["kind"] == "pos" and not np.isnan(r["dP_raw"])]
    n = len(pos)
    if n:
        hit_r = sum(1 for r in pos if abs(r["dP_raw"]) <= 2.0)
        hit_d = sum(1 for r in pos if abs(r["dP_dec"]) <= 2.0)
        y = [1 if r["kind"] == "pos" else 0 for r in out]
        summary = [
            "E30 / 工作项 #2：SEIS 响应去卷积后与未去响应比较（n=%d 事件 + %d 虚警）"
            % (n, sum(1 for r in out if r["kind"] == "fa")),
            "PhaseNet（original）：事件 P 概率中位 %.3f -> %.3f；|dP|<=2 s 命中 %d/%d -> %d/%d"
            % (np.median([r["pmax_raw"] for r in pos]), np.median([r["pmax_dec"] for r in pos]),
               hit_r, n, hit_d, n),
            "E24 检测器：97 窗 AUC %.4f -> %.4f；事件 p 中位 %.3f -> %.3f"
            % (auc([r["p24_raw"] for r in out], y), auc([r["p24_dec"] for r in out], y),
               np.median([r["p24_raw"] for r in pos]),
               np.median([r["p24_dec"] for r in pos])),
        ]
    else:
        summary = ["no pos"]
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(summary + logs) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()

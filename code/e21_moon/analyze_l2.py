# -*- coding: utf-8 -*-
"""E21 之四：月球记录的响应是不是被伪迹驱动（选择性检验）。

对每个 60 s 窗，统计三类伪迹：
  dropout  单点偏离中值 > 30 counts 的样本数（掉点/毛刺）
  step     前后 10 s 中值差 > 10 counts 的台阶数
  nan      -1 缺失样本数
再与同一窗的 pmax 对齐，看高响应窗是否几乎都含伪迹。
"""

import os
import glob
import csv
import numpy as np
from obspy import read

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "moon", "pds")
RESP = os.path.join(HERE, "data", "processed", "e21_l2_moon_response.csv")
OUT = os.path.join(HERE, "data", "processed", "e21_l2_artifacts.csv")
LOG = os.path.join(HERE, "data", "processed", "e21_l2_artifacts.txt")
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))
    with open(LOG, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(LINES))


def day_artifacts(tag, nwin):
    """返回每个 60 s 窗的 (dropout, step, nan) 计数，按 MHZ。"""
    f = glob.glob(os.path.join(RAW, "xa.s12.00.mhz.%s.0.mseed" % tag))
    if not f:
        return None
    tr = read(f[0])[0]
    d = np.asarray(tr.data, dtype=float)
    fs = tr.stats.sampling_rate
    w = int(60 * fs)
    out = []
    for k in range(nwin):
        seg = d[k * w:(k + 1) * w]
        if len(seg) < w // 2:
            break
        nan = int((seg == -1).sum())
        s = seg.copy()
        med = np.median(s[s != -1]) if (s != -1).any() else 0.0
        drop = int((np.abs(s - med) > 30).sum())
        # 台阶：相邻 10 s 段中值差
        q = w // 6
        step = 0
        for j in range(1, 6):
            a = s[(j - 1) * q:j * q]
            b = s[j * q:(j + 1) * q]
            a = a[a != -1]
            b = b[b != -1]
            if len(a) and len(b) and abs(np.median(b) - np.median(a)) > 10:
                step += 1
        out.append((drop, step, nan))
    return out


def main():
    rows = list(csv.DictReader(open(RESP, encoding="utf-8")))
    days = sorted({r["day"] for r in rows})
    out = []
    for tag in days:
        art = day_artifacts(tag, max(int(r["win"]) for r in rows if r["day"] == tag) + 1)
        for r in rows:
            if r["day"] != tag:
                continue
            k = int(r["win"])
            if art is None or k >= len(art):
                continue
            drop, step, nan = art[k]
            out.append((tag, k, float(r["pmax"]), drop, step, nan))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("day,win,pmax,dropout,step,nan\n")
        for r in out:
            f.write("%s,%d,%.5f,%d,%d,%d\n" % r)
    # 汇总
    for tag in days:
        sub = [r for r in out if r[0] == tag]
        hi = [r for r in sub if r[2] > 0.1]
        lo = [r for r in sub if r[2] <= 0.1]
        def frac_art(rs):
            return (sum(1 for r in rs if r[3] + r[4] > 0) / len(rs)) if rs else float("nan")
        log("%s: n=%d | P>0.1 的窗 %d 个，其中含伪迹 %.0f%% | P<=0.1 的窗 %d 个，含伪迹 %.0f%%"
            % (tag, len(sub), len(hi), 100 * frac_art(hi), len(lo), 100 * frac_art(lo)))
    log("rows=%d -> %s" % (len(out), OUT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

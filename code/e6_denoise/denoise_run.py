# -*- coding: utf-8 -*-
"""E6：先用 DeepDenoiser 去噪，再跑拾取，量化去噪的作用。

对比四档（同一批事件、同一阈值 0.05）：
    A 不去噪            PhaseNet / EQTransformer
    B DeepDenoiser 去噪  PhaseNet / EQTransformer

指标：有拾取数、±0.1 / ±0.5 / ±2.0 s 命中数。

注意：
  - DeepDenoiser 的 annotate 返回去噪后的波形（与输入等长、同通道名）
  - 去噪前后都必须走同一 prep（去趋势 + 归一化 + 重采样到 100 Hz）
  - 60 s 窗，满足 EQTransformer 的 6000 点下限

用法：
  python code/e6_denoise/denoise_run.py --smoke
  python code/e6_denoise/denoise_run.py --all
"""

import sys
import os
import csv
import glob
import argparse

import numpy as np
from obspy import read, UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
import picking_lib as L  # noqa: E402

BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")

BEFORE, AFTER = 20.0, 40.01     # 60 s
TH = 0.05
TOLS = (0.1, 0.5, 2.0)


def load_events(limit=0):
    pg = {}
    with open(os.path.join(PROC, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                pg[r["event_id"]] = UTCDateTime(r["time"])
    spans = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        spans.append((p, min(t.stats.starttime for t in h), max(t.stats.endtime for t in h)))
    out = []
    for eid, t in sorted(pg.items()):
        for p, t0, t1 in spans:
            if t0 <= t - BEFORE and t + AFTER <= t1:
                out.append((eid, t, p))
                break
    return out[:limit] if limit else out


def denoise(st, den):
    """用 DeepDenoiser 去噪；失败则原样返回并标记。"""
    try:
        out = den.annotate(st)
        if len(out) >= 1:
            return out, True
    except Exception as e:
        print("    去噪失败:", str(e)[:80])
    return st, False


def pick_and_score(st, model, pg):
    """返回 (是否有拾取, 最近残差秒)。"""
    d = L.picks_detail(st, model, TH, TH)
    t0 = min(tr.stats.starttime for tr in st)
    pks = [t0 + x for x, _ in d.get("P", [])]
    if not pks:
        return False, None
    dt = min(abs(t - pg) for t in pks)
    return True, float(dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    import seisbench.models as sbm
    print("加载模型…")
    pn = sbm.PhaseNet.from_pretrained("instance")
    et = sbm.EQTransformer.from_pretrained("instance")
    print("加载 DeepDenoiser (original)…")
    den = sbm.DeepDenoiser.from_pretrained("original")

    limit = 20 if args.smoke else 0
    events = load_events(limit=limit)
    print(f"事件 {len(events)}，阈值 {TH}，窗长 {BEFORE+AFTER:.0f} s")

    stats = {}
    for key in ("A-PN", "A-ET", "B-PN", "B-ET"):
        stats[key] = {"pick": 0, **{t: 0 for t in TOLS}}

    n_den_ok = 0
    for i, (eid, pg, path) in enumerate(events, 1):
        st = L.prep(read(path).slice(pg - BEFORE, pg + AFTER))
        if st[0].stats.npts < 6001:
            continue

        # A 组：不去噪
        for key, m in (("A-PN", pn), ("A-ET", et)):
            has, dt = pick_and_score(st, m, pg)
            if has:
                stats[key]["pick"] += 1
                for t in TOLS:
                    if dt <= t:
                        stats[key][t] += 1

        # B 组：先去噪
        st_d, ok = denoise(st.copy(), den)
        if ok:
            n_den_ok += 1
            # 去噪后重新归一化
            for tr in st_d:
                p = float(np.max(np.abs(tr.data))) if tr.stats.npts else 0.0
                if p > 0:
                    tr.data = (tr.data / p).astype(tr.data.dtype)
            # 去噪会裁边，取共同时间段
            t_start = max(tr.stats.starttime for tr in st_d)
            t_end = min(tr.stats.endtime for tr in st_d)
            sd = st_d.slice(t_start, t_end)
            if sd[0].stats.npts >= 6001:
                for key, m in (("B-PN", pn), ("B-ET", et)):
                    has, dt = pick_and_score(sd, m, pg)
                    if has:
                        stats[key]["pick"] += 1
                        for t in TOLS:
                            if dt <= t:
                                stats[key][t] += 1

        if i % 5 == 0:
            print(f"  {i}/{len(events)}  去噪成功 {n_den_ok}")

    n = len(events)
    print("\n" + "=" * 66)
    print("%-8s %10s %10s %10s %10s" % ("配置", "有拾取", "±0.1 s", "±0.5 s", "±2.0 s"))
    for key, s in stats.items():
        print("%-8s %10s %10s %10s %10s" % (
            key, f"{s['pick']}/{n}",
            f"{s[0.1]}/{n}", f"{s[0.5]}/{n}", f"{s[2.0]}/{n}"))
    print(f"\nDeepDenoiser 成功去噪 {n_den_ok}/{n}")
    print("判据：若 B 组相对 A 组在任何一档上有实质提升，说明去噪有效；否则去噪不是瓶颈。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

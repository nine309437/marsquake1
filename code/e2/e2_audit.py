# -*- coding: utf-8 -*-
"""E2 审计：两套事件表上的逐事件结果、距离分层、配对检验与误差分布。

输入：
  data/processed/e2_earth_events_usgs40.csv   （README 那套：USGS 2019 H1 首 40 个，65–156 km）
  data/processed/e2_earth_events_scedc40.csv  （现行缓存那套：e2c 的 SCEDC 40 个，26–345 km）

每个 event 跑 6 个条件：
  C0 基线
  C1 仅采样率（= 链上的 C1）
  C2s 仅噪声
  C3s 仅响应
  C2c 链上 C2（采样率 + 噪声）
  C3c 链上 C3（采样率 + 噪声 + 响应）
记录每个条件相对目录 P 到时的最近拾取误差（带符号）。

输出：data/processed/e2_audit_per_event.csv、e2_audit_summary.txt
"""

import os
import sys
import csv
import numpy as np
from obspy import UTCDateTime
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import e2_degradation as E2  # noqa: E402
import picking_lib as L     # noqa: E402

LISTS = [("usgs40", os.path.join(PROC, "e2_earth_events_usgs40.csv")),
         ("scedc40", os.path.join(PROC, "e2_earth_events_scedc40.csv"))]
TOLS = (0.1, 0.5, 2.0)
CONDS = ["C0", "C1", "C2s", "C3s", "C2c", "C3c"]


def signed_err(st, model, t_true):
    pre, post = 10.0, 50.0
    win = st.slice(t_true - pre, t_true + post)
    if len(win) == 0 or win[0].stats.npts < 3001:
        return None
    try:
        d = L.picks_detail(win, model, 0.05, 0.05)
    except Exception:
        return None
    t0 = min(tr.stats.starttime for tr in win)
    ps = [t0 + x for x, _ in d.get("P", [])]
    if not ps:
        return None
    p = min(ps, key=lambda q: abs(q - t_true))
    return float(p - t_true)


def run_list(tag, path, model, nz):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        rows.append({"time": UTCDateTime(r["time"]),
                     "dist_km": float(r["dist_km"]),
                     "mag": float(r["mag"])})
    out = []
    for i, r in enumerate(rows, 1):
        try:
            st = E2.fetch_waveform("CI", "PASC", r["time"])
        except Exception:
            continue
        if len(st) < 3 or st[0].stats.npts < 3001:
            continue
        st = L.prep(st)
        st = st.slice(r["time"] - 10, r["time"] + 50)
        if len(st) == 0 or st[0].stats.npts < 3001:
            continue
        c1 = E2.degrade_sampling(st)
        c2s = E2.add_mars_noise(st, nz, target_snr=2.0)
        c3s = E2.degrade_response(st)
        c2c = E2.add_mars_noise(c1, nz, target_snr=2.0)
        c3c = E2.degrade_response(c2c)
        conds = {"C0": st, "C1": c1, "C2s": c2s, "C3s": c3s,
                 "C2c": c2c, "C3c": c3c}
        for cname, s in conds.items():
            e = signed_err(s, model, r["time"])
            out.append(dict(list=tag, i=i, time=str(r["time"]), dist_km=r["dist_km"],
                            mag=r["mag"], cond=cname,
                            err="" if e is None else "%.4f" % e))
        if i % 5 == 0:
            print("  %s %d/%d" % (tag, i, len(rows)))
    return out


def hits(rows, tol):
    res = {}
    for c in CONDS:
        v = [r for r in rows if r["cond"] == c]
        k = sum(1 for r in v if r["err"] != "" and abs(float(r["err"])) <= tol)
        res[c] = (k, len(v))
    return res


def mcnemar(rows, tol, c_a, c_b):
    da = {r["i"]: r["err"] for r in rows if r["cond"] == c_a}
    db = {r["i"]: r["err"] for r in rows if r["cond"] == c_b}
    keys = sorted(set(da) & set(db))
    b = c = 0
    for k in keys:
        ha = da[k] != "" and abs(float(da[k])) <= tol
        hb = db[k] != "" and abs(float(db[k])) <= tol
        if ha and not hb:
            b += 1
        if hb and not ha:
            c += 1
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return b, c, p


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("instance")
    nz = E2.mars_noise_template()
    if nz is None:
        print("no noise template")
        return 1
    allrows = []
    for tag, path in LISTS:
        print("== %s ==" % tag)
        allrows.extend(run_list(tag, path, model, nz))

    with open(os.path.join(PROC, "e2_audit_per_event.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=["list", "i", "time", "dist_km", "mag", "cond", "err"])
        w.writeheader()
        w.writerows(allrows)

    out = []
    for tag, path in LISTS:
        rows = [r for r in allrows if r["list"] == tag]
        d = np.array([float(r["dist_km"]) for r in rows if r["cond"] == "C0"])
        out.append("=== %s（%d 事件，距离 %.0f–%.0f km）===" % (tag, len(d), d.min(), d.max()))
        for tol in TOLS:
            h = hits(rows, tol)
            out.append("  tol ±%.1f s: " % tol +
                       "  ".join("%s %d/%d" % (c, h[c][0], h[c][1]) for c in CONDS))
        # distance strata (only points with enough)
        if tag == "scedc40":
            for lo, hi in ((0, 60), (60, 165), (165, 999)):
                sub = [r for r in rows if lo <= float(r["dist_km"]) < hi]
                if not sub:
                    continue
                ids = sorted(set(r["i"] for r in sub))
                dvals = sorted(set((r["dist_km"], r["i"]) for r in sub))
                out.append("  距离箱 %d–%d km（%d 事件）:" % (lo, min(hi, 999), len(ids)))
                for tol in (0.1, 2.0):
                    s = []
                    for c in CONDS:
                        v = [r for r in sub if r["cond"] == c]
                        k = sum(1 for r in v if r["err"] != "" and abs(float(r["err"])) <= tol)
                        s.append("%s %d/%d" % (c, k, len(v)))
                    out.append("    ±%.1f s: " % tol + "  ".join(s))
        # McNemar
        for tol in TOLS:
            for pair in (("C0", "C3c"), ("C0", "C3s")):
                b, c, p = mcnemar(rows, tol, pair[0], pair[1])
                out.append("  McNemar %s vs %s @±%.1f s: b=%d c=%d p=%.4f"
                           % (pair[0], pair[1], tol, b, c, p))
        # signed error stats
        for c in ("C0", "C3s", "C3c"):
            e = np.array([float(r["err"]) for r in rows if r["cond"] == c and r["err"] != ""])
            out.append("  %s signed err: n=%d median=%+.3f mean=%+.3f sd=%.3f |err|<=0.1: %d"
                       % (c, len(e), np.median(e) if len(e) else float("nan"),
                          e.mean() if len(e) else float("nan"),
                          e.std() if len(e) else float("nan"),
                          int((np.abs(e) <= 0.1).sum()) if len(e) else 0))
    txt = "\n".join(out)
    open(os.path.join(PROC, "e2_audit_summary.txt"), "w", encoding="utf-8", newline="\n").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

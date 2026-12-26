# -*- coding: utf-8 -*-
"""E2 单条件归因（leave-one-condition-in）：逐项单独施加三项火星接口差异。

E2 原本是 C0 → C1 → C2 → C3 的顺序累加，只能给"累计落差异"。
本脚本从基线出发，分别只施加三项条件，衡量各自的单独贡献：
  C0 基线（地球，100 Hz）
  C1 仅采样率损失（100→20→100 Hz）
  C2 仅火星噪声（SNR=2.0）
  C3 仅仪器响应（0.5–6 Hz 带通近似）
用同一批 40 个地球事件、同一模型（PhaseNet instance）、同一容差（±0.1/0.5/2 s）。

输出：data/processed/e2_single_condition.csv、e2_single_condition.txt
"""

import os
import sys
import csv
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
PROC = os.path.join(BASE, "data", "processed")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import e2_degradation as E2  # noqa: E402
import picking_lib as L     # noqa: E402


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=str,
                    default=os.path.join(PROC, "e2_earth_events_usgs40.csv"),
                    help="事件表 CSV；默认 USGS 40 主表")
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    rows, net, sta = E2.fetch_earth(args.n, args.events)
    print("events=%d station=%s.%s" % (len(rows), net, sta))
    nz = E2.mars_noise_template()
    if nz is None:
        print("火星噪声模板获取失败")
        return 1

    import seisbench.models as sbm
    model = sbm.PhaseNet.from_pretrained("instance")

    COND = ["C0 基线", "C1 仅采样率", "C2 仅噪声", "C3 仅响应"]
    stats = {c: {t: 0 for t in E2.TOLS} for c in COND}
    n_done = {c: 0 for c in COND}
    errs = []

    for i, r in enumerate(rows, 1):
        try:
            st = E2.fetch_waveform(net, sta, r["time"])
        except Exception:
            continue
        if len(st) < 3 or st[0].stats.npts < 3001:
            continue
        st = L.prep(st)
        st = st.slice(r["time"] - 10, r["time"] + 50)
        if len(st) == 0 or st[0].stats.npts < 3001:
            continue
        chain = [
            ("C0 基线", st),
            ("C1 仅采样率", E2.degrade_sampling(st)),
            ("C2 仅噪声", E2.add_mars_noise(st, nz, target_snr=2.0)),
            ("C3 仅响应", E2.degrade_response(st)),
        ]
        for name, s in chain:
            e = E2.pick_and_score(s, model, r["time"])
            n_done[name] += 1
            if e is None:
                continue
            for t in E2.TOLS:
                if e <= t:
                    stats[name][t] += 1
        if i % 5 == 0:
            print("  %d/%d" % (i, len(rows)))

    out = []
    for c in COND:
        n = max(n_done[c], 1)
        out.append("%-12s n=%2d  ±0.1s=%2d  ±0.5s=%2d  ±2.0s=%2d" %
                   (c, n_done[c], stats[c][0.1], stats[c][0.5], stats[c][2.0]))
    print("\n".join(out))

    with open(os.path.join(PROC, "e2_single_condition.csv"), "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["condition", "n", "hit_0.1", "hit_0.5", "hit_2.0"])
        for c in COND:
            w.writerow([c, n_done[c], stats[c][0.1], stats[c][0.5], stats[c][2.0]])
    with open(os.path.join(PROC, "e2_single_condition.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

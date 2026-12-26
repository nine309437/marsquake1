# -*- coding: utf-8 -*-
"""诊断：不做投票，直接打印每个成员（频带 / 模型 / 阈值）各自拾取到什么，附置信度。

用途：集成结果为空时，判断是「成员都没拾到」「置信度太低」还是「票数/容差太严」。

用法：python code/e1/diagnose_members.py <mseed>
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from obspy import read
import seisbench.models as sbm

import picking_lib as L


def show(tag, detail):
    def fmt(lst):
        return "[" + ", ".join(f"{t:.2f}@{v:.2f}" for t, v in lst) + "]" if lst else "[]"
    p = fmt(detail.get("P", []))
    s = fmt(detail.get("S", []))
    flag = "   <-- 空" if not detail.get("P") and not detail.get("S") else ""
    print(f"  {tag:<20} P={p}  S={s}{flag}")


def main():
    path = sys.argv[1]
    st = L.prep(read(path))
    print(f"文件: {os.path.basename(path)}")
    print(f"通道(改名后): {[tr.id for tr in st]}")
    print(f"采样率: {st[0].stats.sampling_rate} Hz   时长: {st[0].stats.endtime - st[0].stats.starttime:.0f} s")
    print("格式: 到时@置信度")

    pn = sbm.PhaseNet.from_pretrained("instance")
    et = sbm.EQTransformer.from_pretrained("instance")

    print("\n== 1. 地球标准 threshold=0.3 ==")
    show("PhaseNet", L.picks_detail(st, pn, 0.3, 0.3))
    show("EQTransformer", L.picks_detail(st, et, 0.3, 0.3))

    print("\n== 2. 火星标准 threshold=0.05 ==")
    show("PhaseNet", L.picks_detail(st, pn, L.MARS_THRESHOLD, L.MARS_THRESHOLD))
    show("EQTransformer", L.picks_detail(st, et, L.MARS_THRESHOLD, L.MARS_THRESHOLD))

    print("\n== 3. 多频带（PhaseNet, 0.05）==")
    banded = []
    for lo, hi in L.BANDS:
        s = st.copy()
        for tr in s:
            tr.detrend("demean")
            tr.detrend("linear")
            tr.filter("bandpass", freqmin=lo, freqmax=hi, corners=4, zerophase=True)
        d = L.picks_detail(s, pn, L.MARS_THRESHOLD, L.MARS_THRESHOLD)
        show(f"{lo}-{hi} Hz", d)
        banded.append({k: [t for t, _ in v] for k, v in d.items()})

    print("\n== 4. 投票结果 ==")
    r = L.combine(banded, L.TOL_S, L.MIN_VOTES)
    print(f"  多频带集成 P={[round(t,2) for t in r['P']]} 票={r['P_votes']}  "
          f"S={[round(t,2) for t in r['S']]} 票={r['S_votes']}")

    pn_d = {k: [t for t, _ in v] for k, v in
            L.picks_detail(st, pn, L.MARS_THRESHOLD, L.MARS_THRESHOLD).items()}
    et_d = {k: [t for t, _ in v] for k, v in
            L.picks_detail(st, et, L.MARS_THRESHOLD, L.MARS_THRESHOLD).items()}
    r2 = L.combine([pn_d, et_d], L.TOL_S, 2)
    print(f"  双模型集成 P={[round(t,2) for t in r2['P']]} 票={r2['P_votes']}  "
          f"S={[round(t,2) for t in r2['S']]} 票={r2['S_votes']}")


if __name__ == "__main__":
    main()

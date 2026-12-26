# -*- coding: utf-8 -*-
"""E1 免训练适配：多频带集成 / 双模型集成 / 测试时增强。

设计原则：
  1. 全部在**拾取结果层面**做集成，不到概率层面。
     原因：不同频带滤波会轻微移动到时，概率曲线无法直接对齐；而到时是同一个物理量，可以直接聚类。
  2. 每个成员（一个频带 / 一个模型 / 一种扰动）各出一次拾取，
     同一震相在容差内聚成一簇，票数够就取中位数。
  3. 不训练、不改权重，只改推理方式。

用法：
  python code/e1/picking_lib.py --self-test          # 只测合并逻辑（不需要 torch）
  python code/e1/picking_lib.py --demo <mseed>       # 跑真实数据（需要 seisbench）

注意：InSight 的通道是 HHU/HHV/HHW（U/V/W 旋转分量），
      SeisBench 期望 Z/N/E，所以进模型前必须先 rename_zne()。
"""

import argparse
import glob
import os
import sys

import numpy as np

# 三类适配的默认参数（可按数据调整，但改了就记录在实验日志里）
BANDS = [(1.0, 5.0), (2.0, 10.0), (5.0, 20.0)]   # Hz，覆盖火星震主频带
TOL_S = 0.30          # 同一震相的聚类容差（秒）。
                      # 实测依据：不同带通会把到时移动 0.1~0.2 s，
                      # 0.08 s 会把同一震相切成两簇导致票数不足。
MIN_VOTES = 2         # 至少几个成员同意才保留
P_THRESHOLD = 0.3     # 地球标准，与 PhaseNet 原文一致
S_THRESHOLD = 0.3
MARS_THRESHOLD = 0.05  # 火星实测：唯一拾取的置信度只有 0.09，
                       # 用 0.3 会全空；0.05 才看得到东西，但要记住这是低置信区


# ---------------------------------------------------------------- 通道处理
def rename_zne(st):
    """把 InSight 的 U/V/W 重命名为 Z/N/E，SeisBench 才认。

    返回新的 Stream（不改原对象）。
    """
    out = st.copy()
    mapping = {"U": "Z", "V": "N", "W": "E"}
    for tr in out:
        comp = tr.stats.channel[-1].upper()
        if comp in mapping:
            tr.stats.channel = tr.stats.channel[:-1] + mapping[comp]
    return out


def prep(st):
    """统一预处理：去均值、去线性趋势、重采样到 100 Hz、逐道归一化。

    归一化是必需的：InSight 原始数据是 counts，量级可到 1e5 以上，
    直接喂给网络会饱和、几乎不输出拾取（实测踩过：归一化前全零）。
    """
    out = rename_zne(st)
    for tr in out:
        tr.detrend("demean")
        tr.detrend("linear")
    if any(abs(tr.stats.sampling_rate - 100.0) > 1e-6 for tr in out):
        out.resample(100.0)
    for tr in out:
        peak = float(np.max(np.abs(tr.data))) if tr.stats.npts else 0.0
        if peak > 0:
            tr.data = (tr.data / peak).astype(tr.data.dtype)
    return out


# ---------------------------------------------------------------- 成员拾取
def picks_detail(st, model, p_th=P_THRESHOLD, s_th=S_THRESHOLD):
    """同 picks_of，但保留置信度：(到时秒, peak_value)。

    置信度是 E1 的核心观测量之一——火星上「有拾取」和「可信拾取」不是一回事。
    """
    t0 = min(tr.stats.starttime for tr in st)
    out = {}

    try:
        res = model.classify(st)
        raw = getattr(res, "picks", res)
    except Exception:
        raw = None

    if raw is None:
        ann = model.annotate(st)
        d = model.get_picks(ann, P_threshold=p_th, S_threshold=s_th)
        for phase in ("P", "S"):
            for t in d.get(phase, []):
                out.setdefault(phase, []).append((float(t - t0), float("nan")))
        return out

    for p in raw:
        phase = getattr(p, "phase", None)
        peak = getattr(p, "peak_time", None)
        if phase not in ("P", "S") or peak is None:
            continue
        val = float(getattr(p, "peak_value", float("nan")))
        th = p_th if phase == "P" else s_th
        if th is not None and val == val and val < th:
            continue
        out.setdefault(phase, []).append((float(peak - t0), val))
    return out


def picks_of(st, model, p_th=P_THRESHOLD, s_th=S_THRESHOLD):
    """只取到时（秒），供集成使用。"""
    detail = picks_detail(st, model, p_th, s_th)
    return {k: [t for t, _ in v] for k, v in detail.items()}


def band_ensemble(st, model, bands=BANDS, p_th=P_THRESHOLD, s_th=S_THRESHOLD):
    """多频带集成：同一模型，不同带通，各拾取一次再合并。"""
    members = []
    for lo, hi in bands:
        s = st.copy()
        for tr in s:
            tr.detrend("demean")
            tr.detrend("linear")
            tr.filter("bandpass", freqmin=lo, freqmax=hi, corners=4, zerophase=True)
        members.append(picks_of(s, model, p_th, s_th))
    return combine(members, TOL_S, MIN_VOTES)


def model_ensemble(st, models, p_th=P_THRESHOLD, s_th=S_THRESHOLD):
    """双模型集成：不同网络，同一波形，各拾取一次再合并。"""
    members = [picks_of(st, m, p_th, s_th) for m in models]
    return combine(members, TOL_S, min(MIN_VOTES, len(models)))


def tta_picks(st, model, p_th=P_THRESHOLD, s_th=S_THRESHOLD):
    """测试时增强：对波形做多种无害扰动，各拾取一次再合并。

    扰动只做「不改变物理到时」的操作：
      - 整体时移（拾取后平移回来）
      - 幅度缩放
      - 叠加极低幅度白噪
    """
    variants = [
        (0.00, 1.0, 0.0),
        (0.05, 1.0, 0.0),
        (-0.05, 1.0, 0.0),
        (0.00, 1.05, 0.0),
        (0.00, 1.0, 0.01),
    ]
    members = []
    for shift, scale, noise in variants:
        s = st.copy()
        for tr in s:
            d = tr.data.astype(float) * scale
            if noise > 0:
                d = d + np.random.normal(0, noise * np.std(d), size=d.shape)
            tr.data = d.astype(tr.data.dtype)
        # 时移用 padding 实现，避免改变采样率
        n = int(round(abs(shift) * 100))
        if n:
            for tr in s:
                d = tr.data
                pad = np.zeros(n, dtype=d.dtype)
                tr.data = np.concatenate([pad, d]) if shift > 0 else np.concatenate([d, pad])
                tr.stats.starttime = tr.stats.starttime - shift
        got = picks_of(s, model, p_th, s_th)
        # 平移回来
        for phase in ("P", "S"):
            got[phase] = [t + shift for t in got.get(phase, [])]
        members.append(got)
    return combine(members, TOL_S, MIN_VOTES)


# ---------------------------------------------------------------- 合并逻辑
def combine(pick_lists, tol_s=TOL_S, min_votes=MIN_VOTES):
    """把多个成员的拾取合并成一组。

    pick_lists: [ {“P”: [秒...], “S”: [秒...]}, ... ]，每个成员一份
    返回: {“P”: [秒...], “S”: [秒...], “P_votes”: [票数...], “S_votes”: [...]}

    规则：
      1. 把所有成员的到时按时间排序，相邻间隔 ≤ tol_s 归为一簇；
      2. 一簇里**不同成员**的数目 ≥ min_votes 才保留；
      3. 保留簇的到时取中位数（中位数比均值抗单个离群）。
    """
    result = {}
    for phase in ("P", "S"):
        tagged = []
        for mi, d in enumerate(pick_lists):
            for t in d.get(phase, []):
                tagged.append((float(t), mi))
        tagged.sort()

        clusters = []       # 每簇：[(t, member), ...]
        for t, mi in tagged:
            if clusters and t - clusters[-1][-1][0] <= tol_s:
                clusters[-1].append((t, mi))
            else:
                clusters.append([(t, mi)])

        times, votes = [], []
        for c in clusters:
            members = {mi for _, mi in c}
            if len(members) >= min_votes:
                times.append(float(np.median([t for t, _ in c])))
                votes.append(len(members))

        result[phase] = times
        result[f"{phase}_votes"] = votes
    return result


# ---------------------------------------------------------------- 自检
def _self_test():
    """只验证合并逻辑，不需要 torch / seisbench。"""
    print("== combine() 自检 ==")

    # 场景 1：三个成员对 P 一致（0.3~0.32），对 S 只有两个一致
    members = [
        {"P": [10.00], "S": [20.00]},
        {"P": [10.01], "S": [20.02]},
        {"P": [10.02], "S": []},
    ]
    r = combine(members, tol_s=0.08, min_votes=2)
    ok1 = len(r["P"]) == 1 and abs(r["P"][0] - 10.01) < 1e-6 and r["P_votes"][0] == 3
    ok2 = len(r["S"]) == 1 and r["S_votes"][0] == 2
    print(f"  场景1 三成员一致 P: {r['P']} 票 {r['P_votes']}  -> {'PASS' if ok1 else 'FAIL'}")
    print(f"  场景1 S 只有两人: {r['S']} 票 {r['S_votes']}  -> {'PASS' if ok2 else 'FAIL'}")

    # 场景 2：离群值不应拉偏中位数
    members = [
        {"P": [5.00], "S": [8.00]},
        {"P": [5.01], "S": [8.02]},
        {"P": [5.02], "S": [9.90]},   # S 是离群
    ]
    r = combine(members, tol_s=0.08, min_votes=2)
    ok3 = len(r["S"]) == 1 and abs(r["S"][0] - 8.01) < 0.02
    print(f"  场景2 S 抗离群: {r['S']}  -> {'PASS' if ok3 else 'FAIL'}")

    # 场景 3：票数不足应被丢弃
    members = [
        {"P": [3.00], "S": []},
        {"P": [7.00], "S": []},
        {"P": [11.0], "S": []},
    ]
    r = combine(members, tol_s=0.08, min_votes=2)
    ok4 = len(r["P"]) == 0
    print(f"  场景3 无共识应全丢: {r['P']}  -> {'PASS' if ok4 else 'FAIL'}")

    # 场景 4：同一成员多拾取不应刷票
    members = [
        {"P": [1.00, 1.02, 1.01], "S": []},
        {"P": [1.03], "S": []},
    ]
    r = combine(members, tol_s=0.08, min_votes=2)
    ok5 = len(r["P"]) == 1 and r["P_votes"][0] == 2
    print(f"  场景4 同成员多拾取: 票数 {r['P_votes']}  -> {'PASS' if ok5 else 'FAIL'}")

    allok = all([ok1, ok2, ok3, ok4, ok5])
    print(f"\n结果: {'全部通过' if allok else '有失败项'}")
    return 0 if allok else 1


# ---------------------------------------------------------------- 演示
def _demo(path):
    try:
        import seisbench.models as sbm
        from obspy import read
    except ImportError as e:
        print(f"缺依赖: {e}")
        print("先在 mars 环境里: conda run -n mars pip install obspy seisbench")
        return 1

    files = sorted(glob.glob(path)) if any(c in path for c in "*?") else [path]
    if not files:
        print("没找到输入文件")
        return 1

    print("加载 PhaseNet (instance 权重)")
    pn = sbm.PhaseNet.from_pretrained("instance")
    print("加载 EQTransformer (instance 权重)")
    et = sbm.EQTransformer.from_pretrained("instance")

    for f in files:
        print(f"\n=== {os.path.basename(f)} ===")
        st = prep(read(f))
        print(f"  通道: {[tr.id for tr in st]}  采样率: {st[0].stats.sampling_rate} Hz")
        print(f"  时长: {st[0].stats.endtime - st[0].stats.starttime:.1f} s")

        # 两种阈值都打：0.3 是地球标准，0.05 是火星实测能出东西的标准
        for tag, th in (("地球标准 0.3", P_THRESHOLD), ("火星标准 0.05", MARS_THRESHOLD)):
            base = picks_detail(st, pn, th, th)
            print(f"  [基线 {tag}]  "
                  + "  ".join(f"{k}=" + str([(round(t, 2), round(v, 2)) for t, v in base.get(k, [])])
                              for k in ("P", "S")))

        band = band_ensemble(st, pn, p_th=MARS_THRESHOLD, s_th=MARS_THRESHOLD)
        print(f"  [多频带 0.05] P={[round(t,2) for t in band['P']]} 票={band['P_votes']}  "
              f"S={[round(t,2) for t in band['S']]} 票={band['S_votes']}")

        both = model_ensemble(st, [pn, et], p_th=MARS_THRESHOLD, s_th=MARS_THRESHOLD)
        print(f"  [双模型 0.05] P={[round(t,2) for t in both['P']]} 票={both['P_votes']}  "
              f"S={[round(t,2) for t in both['S']]} 票={both['S_votes']}")

        tta = tta_picks(st, pn, p_th=MARS_THRESHOLD, s_th=MARS_THRESHOLD)
        print(f"  [测试时增强 0.05] P={[round(t,2) for t in tta['P']]} 票={tta['P_votes']}  "
              f"S={[round(t,2) for t in tta['S']]} 票={tta['S_votes']}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="只测合并逻辑")
    ap.add_argument("--demo", default=None, help="对 mseed 跑全部策略")
    args = ap.parse_args()

    if args.self_test:
        return _self_test()
    if args.demo:
        return _demo(args.demo)

    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())

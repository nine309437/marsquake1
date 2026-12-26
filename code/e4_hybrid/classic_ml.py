# -*- coding: utf-8 -*-
"""经典特征 + 传统机器学习的混合拾取流水线（E4）。

设计动机：
  E1/E3 的失败根源是「从地球迁移来的深度模型对火星输入近乎失明」。
  本流水线换一条完全不同的路：**不依赖地球训练分布**。

  第 1 层 生成候选（无领域依赖）
      多频带包络 → STA/LTA → 在低阈值处取局部极大值，宁多勿漏
  第 2 层 特征（经典 + 时频）
      STA/LTA 值、AIC 局部跌深、前后能量比、小波尺度能量、
      三分量极化度（水平/垂向能量比）、候选在窗内的位置
  第 3 层 分类（树模型 / 向量机两条道路）
      XGBoost、随机森林、SVM（RBF），逐折交叉验证
  第 4 层 定位
      对入选候选做 AIC 精修

说明（重要）：
  - 原需求里的「多道视速度滤波」在 InSight 上做不了——单台三分量，没有道距。
    这里改用三分量极化度作为替代特征，它能区分相位类型但给不出视速度。
  - 「剪切波变换」所需的 shearlet 包不在 PyPI，用小波（pywt）替代，会在结果里注明。

用法：
  python code/e4_hybrid/classic_ml.py --smoke         # 30 事件快速验证
  python code/e4_hybrid/classic_ml.py                 # 全量
"""

import sys
import os
import csv
import glob
import time
import argparse
import warnings

import numpy as np
from scipy.signal import find_peaks
from obspy import read, UTCDateTime

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
import picking_lib as L  # noqa: E402

BASE = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(BASE, "data", "raw", "insight")
PROC = os.path.join(BASE, "data", "processed")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0        # 60 s 窗，Pg 在窗内 20 s 处
NPTS = int((BEFORE + AFTER) * SR)
BANDS = [(0.5, 2.0), (2.0, 5.0), (5.0, 10.0)]
TOL_POS = 0.5                      # 判为正样本的容差（秒）
# 依据：候选召回实测 —— 多频带 STA/LTA 峰在 ±0.1 s 只覆盖 12%，
# ±0.5 s 覆盖 72%，±1.0 s 覆盖 98%。所以正样本必须用 ±0.5 s，
# 否则每窗几乎没有正样本，分类器无法训练（实测踩过：30 窗只有 3 个正样本）。
TOP_PEAKS = 40                     # 每窗最多保留的候选数


# ------------------------------------------------------------------ 基础算子
def sta_lta(x, sr, sta=0.5, lta=5.0):
    n_sta, n_lta = max(1, int(sta * sr)), max(2, int(lta * sr))
    env = np.abs(x)
    cs = np.cumsum(np.insert(env, 0, 0.0))
    n = len(env)
    out = np.ones(n)
    for i in range(n_lta, n):
        s = (cs[i] - cs[i - n_sta]) / n_sta
        l = (cs[i] - cs[i - n_lta]) / n_lta
        if l > 0:
            out[i] = s / l
    return out


def aic_curve(seg):
    """短窗 AIC 曲线；值越小越像起跳点。"""
    n = len(seg)
    if n < 20:
        return np.zeros(n)
    out = np.full(n, np.nan)
    for k in range(5, n - 5):
        v1 = np.var(seg[:k])
        v2 = np.var(seg[k:])
        if v1 <= 0 or v2 <= 0:
            continue
        out[k] = k * np.log(v1) + (n - k - 1) * np.log(v2)
    return out


# ------------------------------------------------------------------ 特征
def window_features(st):
    """把一个 60 s 窗拆成候选 + 特征矩阵。"""
    z = st.select(component="Z")[0]
    n_ = st.select(component="N")
    e_ = st.select(component="E")
    xz = z.data.astype(float)
    sr = z.stats.sampling_rate

    # 三分量水平/垂向能量（极化替代指标）
    if n_ and e_:
        xh = 0.5 * (n_[0].data.astype(float) + e_[0].data.astype(float))
    else:
        xh = np.zeros_like(xz)

    # 每频带 STA/LTA
    sl = {}
    for lo, hi in BANDS:
        s = st.copy()
        for tr in s:
            tr.filter("bandpass", freqmin=lo, freqmax=hi, corners=4, zerophase=True)
        sl[(lo, hi)] = sta_lta(s.select(component="Z")[0].data.astype(float), sr)

    # 候选：取最宽频带 STA/LTA 的前 TOP_PEAKS 个峰
    main = sl[(2.0, 5.0)]
    thr = np.percentile(main[int(2 * sr):int(-2 * sr) or None], 60)
    peaks, props = find_peaks(main, height=thr, distance=int(0.5 * sr))
    if len(peaks) == 0:
        return np.zeros((0, 10), dtype=np.float32), np.zeros((0,), dtype=int)
    order = np.argsort(-props["peak_heights"])[:TOP_PEAKS]
    peaks = peaks[np.sort(order)]

    rows, idxs = [], []
    half = int(1.0 * sr)          # ±1 s 统计窗
    for p in peaks:
        lo_i, hi_i = max(0, p - half), min(len(xz), p + half)
        seg = xz[lo_i:hi_i]
        aic = aic_curve(seg)
        k = p - lo_i
        aic_local = np.nanmin(aic[max(0, k - int(0.5 * sr)):k + int(0.5 * sr) + 1]) \
            if np.any(np.isfinite(aic)) else np.nan
        aic_global = np.nanmin(aic) if np.any(np.isfinite(aic)) else np.nan

        feats = []
        for lo, hi in BANDS:
            feats.append(float(sl[(lo, hi)][p]))
        # 前后能量比（垂向）
        pre = np.mean(xz[max(0, p - int(2 * sr)):p] ** 2) + 1e-30
        post = np.mean(xz[p:p + int(2 * sr)] ** 2) + 1e-30
        feats.append(float(np.log10(post / pre)))
        # 水平/垂向能量比（极化）
        hh = np.mean(xh[max(0, p - half):p + half] ** 2) + 1e-30
        vv = np.mean(xz[max(0, p - half):p + half] ** 2) + 1e-30
        feats.append(float(np.log10(hh / vv)))
        # AIC
        feats.append(float(aic_local) if np.isfinite(aic_local) else -999.0)
        feats.append(float(aic_global - aic_local) if np.isfinite(aic_local) else -999.0)
        # 小波尺度能量对数（替代 shearlet）
        try:
            import pywt
            w = pywt.wavedec(xz[max(0, p - half):p + half], "db4", level=3)
            for c in w[:3]:
                feats.append(float(np.log10(np.mean(c ** 2) + 1e-30)))
        except Exception:
            feats.extend([0.0, 0.0, 0.0])
        # 只保留「峰高」这一形态特征。
        # 绝对不能把候选在窗内的位置 p/sr 放进特征：
        # 窗口是按 Pg 固定切的，Pg 永远落在 20 s 处，
        # 于是「位置接近 20 s」就等价于标签本身 —— 实测中这一条
        # 直接把准确率刷到 23/23，属于典型标签泄漏。
        feats.append(float(props["peak_heights"][list(peaks).index(p)]))

        rows.append(feats)
        idxs.append(p)

    X = np.asarray(rows, dtype=np.float32)
    return X, np.asarray(idxs)


# ------------------------------------------------------------------ 数据
def load_events():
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
    return out


def build_dataset(events, limit=0):
    data = []
    t0 = time.time()
    for i, (eid, pg, path) in enumerate(events, 1):
        if limit and i > limit:
            break
        st = L.prep(read(path).slice(pg - BEFORE, pg + AFTER))
        if st[0].stats.npts < NPTS - 5:
            continue
        X, idxs = window_features(st)
        if len(idxs) == 0:
            continue
        t_pg_idx = int(BEFORE * SR)
        y = (np.abs(idxs - t_pg_idx) <= TOL_POS * SR).astype(int)
        data.append({"eid": eid, "X": X, "y": y, "idxs": idxs})
        if i % 20 == 0:
            print(f"  已处理 {i}/{len(events)}  用时 {time.time()-t0:.0f}s")
    return data


# ------------------------------------------------------------------ 两条道路
def run_models(data, folds=5):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    import xgboost as xgb

    rng = np.random.RandomState(0)
    idx = rng.permutation(len(data))
    split = np.array_split(idx, folds)

    # 基线 1：每窗随机挑一个候选
    # 基线 2：每窗挑 STA/LTA 峰最高的候选
    rnd_hits = {0.1: 0, 0.5: 0}
    top_hits = {0.1: 0, 0.5: 0}
    n_base = 0
    rng2 = np.random.RandomState(42)
    for i in range(len(data)):
        d_ = data[i]
        if len(d_["y"]) == 0:
            continue
        n_base += 1
        j = rng2.randint(len(d_["idxs"]))
        dt = abs(d_["idxs"][j] - int(BEFORE * SR)) / SR
        for tol in rnd_hits:
            if dt <= tol:
                rnd_hits[tol] += 1
        j2 = int(np.argmax(d_["X"][:, -1]))     # 最后一列是峰高
        dt2 = abs(d_["idxs"][j2] - int(BEFORE * SR)) / SR
        for tol in top_hits:
            if dt2 <= tol:
                top_hits[tol] += 1

    results = {}
    for name in ("XGBoost", "随机森林", "SVM"):
        hits = {0.1: 0, 0.5: 0}
        n_ev = 0
        for k in range(folds):
            test_i = split[k]
            train_i = np.concatenate([split[j] for j in range(folds) if j != k])
            Xtr = np.vstack([data[i]["X"] for i in train_i])
            ytr = np.concatenate([data[i]["y"] for i in train_i])
            if ytr.sum() == 0:
                continue
            pos_w = max(1.0, (len(ytr) - ytr.sum()) / max(1, ytr.sum()))
            if name == "XGBoost":
                clf = xgb.XGBClassifier(n_estimators=200, max_depth=4,
                                        learning_rate=0.1, subsample=0.9,
                                        scale_pos_weight=pos_w, eval_metric="logloss",
                                        verbosity=0, n_jobs=4)
            elif name == "随机森林":
                clf = RandomForestClassifier(n_estimators=300, max_depth=8,
                                             class_weight="balanced",
                                             random_state=0, n_jobs=4)
            else:
                clf = make_pipeline(StandardScaler(),
                                    SVC(kernel="rbf", C=2.0, gamma="scale",
                                        class_weight="balanced", probability=True))
            clf.fit(Xtr, ytr)

            for i in test_i:
                d = data[i]
                if len(d["X"]) == 0 or d["y"].sum() == 0:
                    continue
                n_ev += 1
                prob = clf.predict_proba(d["X"])[:, 1]
                j = int(np.argmax(prob))          # top-1 候选
                dt = abs(d["idxs"][j] - int(BEFORE * SR)) / SR
                for tol in hits:
                    if dt <= tol:
                        hits[tol] += 1
        results[name] = (hits, n_ev)
    return results, rnd_hits, top_hits, n_base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    events = load_events()
    limit = 30 if args.smoke else args.limit
    print(f"可用事件 {len(events)}，本次取 {limit if limit else '全部'}")

    data = build_dataset(events, limit=limit)
    n_pos = sum(int(d["y"].sum()) for d in data)
    n_cand = sum(len(d["y"]) for d in data)
    print(f"事件 {len(data)}  候选 {n_cand}  正样本 {n_pos}  "
          f"平均每窗 {n_cand/max(1,len(data)):.1f} 个候选")

    if len(data) < 5 or n_pos == 0:
        print("样本不足，无法训练")
        return 1

    res, rnd_hits, top_hits, n_base = run_models(data)
    print("\n" + "=" * 56)
    print("%-10s %12s %12s %10s" % ("模型", "±0.1 s", "±0.5 s", "评估事件"))
    for name, (hits, n) in res.items():
        print("%-10s %12s %12s %10d"
              % (name, f"{hits[0.1]}/{n}", f"{hits[0.5]}/{n}", n))
    print("%-10s %12s %12s" % ("随机候选", f"{rnd_hits[0.1]}/{n_base}", f"{rnd_hits[0.5]}/{n_base}"))
    print("%-10s %12s %12s" % ("最高峰", f"{top_hits[0.1]}/{n_base}", f"{top_hits[0.5]}/{n_base}"))
    print("\n说明：每窗取预测概率最高的候选作为该事件的拾取（top-1）。")
    print("      前两行是无学习基线，用于判断模型是否真的优于盲选。")
    print("      多道视速度滤波在单台不可行，已用三分量极化度替代。")
    print("      剪切波变换不可得，已用小波 db4 三层能量替代。")
    return 0


if __name__ == "__main__":
    sys.exit(main())




# -*- coding: utf-8 -*-
"""E4b：特征树与支持向量机（无标签泄漏版，608 事件规模）。

与 E4 原版的差别
----------------
1. 目录换成 MQS v14，可评估事件从 23 个测试事件扩到数百个
2. 特征扩充但仍严格与标签无关（见下）
3. 用 **按事件分组** 的 5 折交叉验证，同一事件不会同时出现在训练与测试
4. 加 **标签打乱对照**：把训练集标签随机置换后重训，性能应塌回基线
5. 报告「候选召回上限」——即真值落在某候选 ±0.5 s 内的比例，
   它决定了任何分类器在此特征集下的最好成绩

绝对不能进入特征的两类量
------------------------
(a) 候选在窗内的位置（p/sr）。窗口按 Pg 固定切，Pg 恒在 20 s 处，
    位置即标签本身。E4 原版就是被这一条把准确率刷到 23/23。
(b) 任何由真值时刻派生的量（如"距最近目录拾取的距离"）。

特征清单（全部只用波形，且对整窗平移不变或与标签无关）
  · 4 个频带的 STA/LTA 值
  · 峰高本身
  · 前后能量比（log）
  · 三分量极化：直线度、平面度、主轴入射角、log(H/V)
  · AIC 局部极小值与"全局-局部"差
  · 小波 3 个尺度的能量（log）
  · 谱质心与谱带宽
  · 候选处峰度
  · 候选后 3 s 内 STA/LTA 高于阈值的持续时间占比

用法：
  python code/e4_hybrid/classic_ml_v2.py --events 200
  python code/e4_hybrid/classic_ml_v2.py            # 全部可用事件
"""

import sys
import os
import csv
import glob
import time
import argparse
import warnings

import numpy as np
from scipy.signal import find_peaks, butter, filtfilt
from obspy import read, UTCDateTime

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE, "code", "e1"))
import picking_lib as L  # noqa: E402

RAW = os.path.join(BASE, "data", "raw", "insight")
V14 = os.path.join(BASE, "data", "processed", "v14")
OUT = os.path.join(BASE, "data", "processed", "e4b_candidates.csv")

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
NPTS = int((BEFORE + AFTER) * SR)
PG_IDX = int(BEFORE * SR)
BANDS = [(0.5, 2.0), (2.0, 5.0), (5.0, 10.0), (0.5, 10.0)]
TOL_POS = 0.5
TOP_PEAKS = 40
FEAT_NAMES = None


def bp(x, lo, hi):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def sta_lta(x, sta=0.5, lta=5.0):
    n_sta, n_lta = max(1, int(sta * SR)), max(2, int(lta * SR))
    env = np.abs(x)
    n = len(env)
    cs = np.cumsum(np.insert(env, 0, 0.0))
    out = np.ones(n)
    if n <= n_lta:
        return out
    i = np.arange(n_lta, n)
    s = (cs[i] - cs[i - n_sta]) / n_sta
    l = (cs[i] - cs[i - n_lta]) / n_lta
    r = np.ones(len(i))
    ok = l > 0
    r[ok] = s[ok] / l[ok]
    out[n_lta:] = r
    return out


def aic_curve(seg):
    n = len(seg)
    if n < 20:
        return np.full(n, np.nan)
    out = np.full(n, np.nan)
    for k in range(5, n - 5):
        v1 = np.var(seg[:k])
        v2 = np.var(seg[k:])
        if v1 <= 0 or v2 <= 0:
            continue
        out[k] = k * np.log(v1) + (n - k - 1) * np.log(v2)
    return out


def polarization(zc, nc, ec, p, half):
    a, b = max(0, p - half), min(len(zc), p + half)
    if b - a < 30:
        return 0.0, 0.0, 0.0, 0.0
    M = np.vstack([zc[a:b], nc[a:b], ec[a:b]])
    C = np.cov(M)
    w, v = np.linalg.eigh(C)
    o = np.argsort(w)[::-1]
    w = np.clip(w[o], 0, None)
    v = v[:, o]
    l1, l2, l3 = w
    if l1 <= 0:
        return 0.0, 0.0, 0.0, 0.0
    rect = 1.0 - (l2 + l3) / (2 * l1)
    plan = 1.0 - 2 * l3 / (max(l1 + l2, 1e-30))
    inc = float(np.degrees(np.arccos(np.clip(abs(v[0, 0]), 0, 1))))
    hv = float(np.log10((np.mean(M[1] ** 2) + np.mean(M[2] ** 2) + 1e-30) /
                        (np.mean(M[0] ** 2) + 1e-30)))
    return float(rect), float(plan), inc, hv


def cand_features(zc, nc, ec, xb, sls, peaks, props):
    """为一个窗生成候选特征矩阵。索引 p 仅用于取窗，绝不作为特征。"""
    half = int(1.0 * SR)
    main = sls[(2.0, 5.0)]
    rows = []
    for j, p in enumerate(peaks):
        f = []
        # 1) 4 个频带的 STA/LTA
        for lo, hi in BANDS:
            f.append(float(sls[(lo, hi)][p]))
        # 2) 峰高
        f.append(float(props["peak_heights"][j]))
        # 3) 前后能量比
        pre = np.mean(zc[max(0, p - int(2 * SR)):p] ** 2) + 1e-30
        post = np.mean(zc[p:p + int(2 * SR)] ** 2) + 1e-30
        f.append(float(np.log10(post / pre)))
        # 4) 三分量极化
        rect, plan, inc, hv = polarization(zc, nc, ec, p, half)
        f.extend([rect, plan, inc / 90.0, hv])
        # 5) AIC
        lo_i, hi_i = max(0, p - half), min(len(zc), p + half)
        seg = zc[lo_i:hi_i]
        aic = aic_curve(seg)
        if np.any(np.isfinite(aic)):
            k = p - lo_i
            w0 = aic[max(0, k - int(0.5 * SR)):k + int(0.5 * SR) + 1]
            aic_local = float(np.nanmin(w0)) if np.any(np.isfinite(w0)) else float(np.nanmin(aic))
            aic_glob = float(np.nanmin(aic))
            f.extend([aic_local, aic_glob - aic_local])
        else:
            f.extend([0.0, 0.0])
        # 6) 小波 3 尺度能量
        try:
            import pywt
            w = pywt.wavedec(seg, "db4", level=3)
            for c in w[:3]:
                f.append(float(np.log10(np.mean(c ** 2) + 1e-30)))
        except Exception:
            f.extend([0.0, 0.0, 0.0])
        # 7) 谱质心与带宽（在候选 ±1 s 的频带内）
        if len(seg) > 8:
            P = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
            fr = np.fft.rfftfreq(len(seg), 1.0 / SR)
            tot = P.sum() + 1e-30
            cen = float((fr * P).sum() / tot)
            bw = float(np.sqrt(((fr - cen) ** 2 * P).sum() / tot))
            f.extend([cen / 50.0, bw / 50.0])
        else:
            f.extend([0.0, 0.0])
        # 8) 峰度
        if len(seg) > 10:
            s = np.std(seg) + 1e-30
            f.append(float(np.mean(((seg - seg.mean()) / s) ** 4)))
        else:
            f.append(0.0)
        # 9) 候选后 3 s 内 STA/LTA 高于全局 75 分位的时长占比
        thr = np.percentile(main[int(2 * SR):-int(2 * SR)] if len(main) > 4 * SR else main, 75)
        tail = main[p:min(len(main), p + int(3 * SR))]
        f.append(float(np.mean(tail > thr)) if len(tail) else 0.0)
        rows.append(f)
    return np.asarray(rows, dtype=np.float64)


def load_events(limit=0):
    pg = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                try:
                    pg[r["event_id"]] = UTCDateTime(r["time"])
                except Exception:
                    pass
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


def build(events):
    rows_all, meta = [], []
    t0 = time.time()
    for i, (eid, pg, path) in enumerate(events, 1):
        try:
            st = L.prep(read(path).slice(pg - BEFORE, pg + AFTER))
        except Exception:
            continue
        if len(st) < 3 or st[0].stats.npts < NPTS - 5:
            continue
        zc = st.select(component="Z")[0].data.astype(float)[:NPTS]
        nc = st.select(component="N")[0].data.astype(float)[:NPTS]
        ec = st.select(component="E")[0].data.astype(float)[:NPTS]
        if min(len(zc), len(nc), len(ec)) < NPTS - 5:
            continue
        sls = {}
        for lo, hi in BANDS:
            sls[(lo, hi)] = sta_lta(bp(zc, lo, hi))
        main = sls[(2.0, 5.0)]
        inner = main[int(2 * SR):-int(2 * SR)] if len(main) > 4 * SR else main
        thr = np.percentile(inner, 60)
        peaks, props = find_peaks(main, height=thr, distance=int(0.5 * SR))
        if len(peaks) == 0:
            continue
        order = np.argsort(-props["peak_heights"])[:TOP_PEAKS]
        peaks = peaks[np.sort(order)]
        props = {"peak_heights": main[peaks]}

        X = cand_features(zc, nc, ec, None, sls, peaks, props)
        if len(X) == 0:
            continue
        dt = (peaks - PG_IDX) / SR                     # 仅用于打标签与评估
        y = (np.abs(dt) <= TOL_POS).astype(int)
        for j in range(len(X)):
            rows_all.append(np.append(X[j], [y[j]]))
            meta.append((eid, float(dt[j]), int(y[j])))
        if i % 50 == 0:
            print(f"  {i}/{len(events)}  候选 {len(rows_all)}  ({(time.time()-t0)/i:.2f}s/事件)")
    return np.asarray(rows_all), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    evs = load_events(limit=args.events)
    print(f"可评估事件 {len(evs)}")

    Xy, meta = build(evs)
    if len(Xy) < 200:
        print("样本太少"); return 1
    X, y = Xy[:, :-1], Xy[:, -1].astype(int)
    eid = np.array([m[0] for m in meta])
    dts = np.array([m[1] for m in meta])
    n_feat = X.shape[1]
    print(f"\n候选样本 {len(X)}  特征 {n_feat}  正样本 {y.sum()} ({100*y.mean():.2f}%)")
    print(f"事件数 {len(set(eid))}")

    # 候选召回上限：真值是否至少被某个候选覆盖
    cap = {}
    for tol in (0.1, 0.5, 1.0, 2.0):
        hit = 0
        for e in dict.fromkeys(eid):
            m = eid == e
            if np.any(np.abs(dts[m]) <= tol):
                hit += 1
        cap[tol] = hit / len(set(eid))
    print("\n候选召回上限（任一候选落在真值 ±tol 内的事件占比）：")
    for tol, v in cap.items():
        print(f"  ±{tol} s : {100*v:.1f}%")

    from sklearn.model_selection import GroupKFold
    import xgboost as xgb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler

    uniq = list(dict.fromkeys(eid))
    gkf = GroupKFold(n_splits=args.folds)
    groups = np.array([uniq.index(e) for e in eid])

    def run(make_model, name, use_scaler=False, shuffle_labels=False):
        hits = {t: 0 for t in (0.1, 0.5, 1.0, 2.0)}
        n_eval = 0
        rng = np.random.RandomState(0)
        for tr, te in gkf.split(X, y, groups):
            Xtr, ytr = X[tr], y[tr]
            if shuffle_labels:
                ytr = rng.permutation(ytr)
            sc = StandardScaler().fit(Xtr) if use_scaler else None
            Xtr_ = sc.transform(Xtr) if sc else Xtr
            Xte_ = sc.transform(X[te]) if sc else X[te]
            mdl = make_model()
            mdl.fit(Xtr_, ytr)
            if hasattr(mdl, "predict_proba"):
                pr = mdl.predict_proba(Xte_)[:, 1]
            else:
                pr = mdl.decision_function(Xte_)
            for e in dict.fromkeys(eid[te]):
                m = (eid[te] == e)
                j = np.argmax(pr[m])
                dt = dts[te][m][j]
                n_eval += 1
                for t in hits:
                    if abs(dt) <= t:
                        hits[t] += 1
        return name, n_eval, hits

    models = [
        (lambda: xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                   subsample=0.9, colsample_bytree=0.9,
                                   eval_metric="logloss", n_jobs=4, verbosity=0),
         "XGBoost", False, False),
        (lambda: RandomForestClassifier(n_estimators=300, max_depth=12,
                                        n_jobs=4, random_state=0),
         "RandomForest", False, False),
        (lambda: SVC(kernel="rbf", C=2.0, gamma="scale", probability=False),
         "SVM(RBF)", True, False),
        (lambda: xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                   eval_metric="logloss", n_jobs=4, verbosity=0),
         "XGBoost(标签打乱)", False, True),
    ]

    results = []
    for mk, nm, sc, sh in models:
        print(f"\n训练 {nm} …")
        results.append(run(mk, nm, use_scaler=sc, shuffle_labels=sh))

    # 基线：随机候选 / 最高 STA/LTA 候选
    rng = np.random.RandomState(1)
    base = {}
    for nm in ("随机候选", "最高 STA/LTA"):
        hits = {t: 0 for t in (0.1, 0.5, 1.0, 2.0)}
        n = 0
        for e in uniq:
            m = eid == e
            if not np.any(m):
                continue
            if nm == "随机候选":
                j = rng.randint(m.sum())
            else:
                # 特征第 4 列是 2–5 Hz 的 STA/LTA
                j = int(np.argmax(X[m][:, 4]))
            dt = dts[m][j]
            n += 1
            for t in hits:
                if abs(dt) <= t:
                    hits[t] += 1
        base[nm] = (n, hits)

    print("\n" + "=" * 74)
    print("%-20s %8s %10s %10s %10s %10s" % ("方法", "事件数", "±0.1 s", "±0.5 s", "±1.0 s", "±2.0 s"))
    print("-" * 74)
    for nm, n, hits in results:
        print("%-20s %8d %9.1f%% %9.1f%% %9.1f%% %9.1f%%" % (
            nm, n, *[100 * hits[t] / max(n, 1) for t in (0.1, 0.5, 1.0, 2.0)]))
    for nm, (n, hits) in base.items():
        print("%-20s %8d %9.1f%% %9.1f%% %9.1f%% %9.1f%%" % (
            nm, n, *[100 * hits[t] / max(n, 1) for t in (0.1, 0.5, 1.0, 2.0)]))
    print("-" * 74)
    print("%-20s %8s %9.1f%% %9.1f%% %9.1f%% %9.1f%%" % (
        "（候选召回上限）", "-", *[100 * cap[t] for t in (0.1, 0.5, 1.0, 2.0)]))
    print("=" * 74)

    print("\n判读：")
    print("  · 分类器若不超过『最高 STA/LTA』基线，说明这些特征没有判别力")
    print("  · 『标签打乱』应与随机候选相当；若它也偏高，说明流程有泄漏")
    print("  · 任何方法都不可能超过『候选召回上限』")

    # 落盘候选明细（可选，体积较小）
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "dt_s", "is_pos"] + [f"f{i}" for i in range(n_feat)])
        for (e, dt, lab), xr in zip(meta, X):
            w.writerow([e, round(dt, 3), lab] + [round(float(v), 6) for v in xr])
    print(f"\n候选明细: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

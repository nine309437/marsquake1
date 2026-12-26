# -*- coding: utf-8 -*-
"""E13b：S-P 相对到时的全量测试 + 置换零假设。

两件事：

一、全量跑
  对 v14 全部可评估事件（同时有 Pg 与 Sg、数据覆盖、S-P ≤ 660 s）跑
  「最高概率 P → 其后最高概率 S」的纯波形规则，得到 S-P 预测。

二、置换零假设（关键）
  事件误差      e_true(i) = |S-P_pred(i) - S-P_cat(i)|
  置换误差      e_null(i) = |S-P_pred(i) - S-P_cat(perm(i))|
  若两者的分布统计上无法区分，说明「预测的 S-P」与「任何一个事件的 S-P」
  一样接近 -- 即预测**不携带该事件的信息**，等同随机。
  这正是本项目反复要求的「对照」。

  报告：中位误差的真值 vs 置换分布、以及置换分布的 p 值。

用法：
  python code/e13_dt/full_test.py --thr 0.001
"""

import sys
import os
import csv
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import relative_dt as R  # noqa: E402


def _dump(rows):
    import os as _os
    if not rows:
        return
    p = _os.path.join(R.BASE, "data", "processed", "e13_sdp_full.csv")
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.001)
    ap.add_argument("--model", default="PhaseNet")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import seisbench.models as sbm
    model = (sbm.PhaseNet.from_pretrained("instance") if args.model == "PhaseNet"
             else sbm.EQTransformer.from_pretrained("instance"))

    pairs = R.load_pairs(limit=args.limit)
    print(f"可评估事件（同时有 Pg 与 Sg）: {len(pairs)}   阈值 {args.thr}")

    rows = []
    for i, (eid, pg, sdp, path) in enumerate(pairs, 1):
        try:
            st = R.L.prep(R.read(path).slice(pg - R.PRE, pg + sdp + R.POST))
        except Exception:
            continue
        if len(st) == 0 or st[0].stats.npts < 3001:
            continue
        r = R.pick_pair(st, model, thr=args.thr)
        if r is None:
            continue
        dt_pred = r[0]
        rows.append({"event_id": eid, "sdp_catalog": round(sdp, 2),
                     "sdp_pred": round(dt_pred, 2),
                     "err": round(dt_pred - sdp, 2)})
        if i % 50 == 0:
            _dump(rows)
            print(f"  {i}/{len(pairs)}  已得配对 {len(rows)}")

    if len(rows) < 10:
        print(f"配对太少（{len(rows)}），无法做统计")
        return 1

    pred = np.array([r["sdp_pred"] for r in rows])
    cat = np.array([r["sdp_catalog"] for r in rows])
    err_true = np.abs(pred - cat)

    print(f"\n得到 S-P 的事件: {len(rows)}")
    print(f"真配对误差 |Δ|：中位 {np.median(err_true):.1f} s  "
          f"均值 {err_true.mean():.1f} s")
    for tol in (2, 5, 10, 20, 50):
        print(f"  ±{tol:>2} s : {int((err_true <= tol).sum())}/{len(rows)} "
              f"({100*np.mean(err_true <= tol):.1f}%)")

    # 置换零假设
    rng = np.random.RandomState(0)
    med_true = float(np.median(err_true))
    n_perm = 2000
    null_med = []
    for _ in range(n_perm):
        p = rng.permutation(len(cat))
        # 只取真正不同的配对（排除固定点）
        mask = p != np.arange(len(cat))
        if mask.sum() < 5:
            continue
        null_med.append(float(np.median(np.abs(pred[mask] - cat[p][mask]))))
    null_med = np.array(null_med)

    # p 值：置换误差中位 ≤ 真实误差中位 的比例（越小说明真实配对越好）
    pval = float(np.mean(null_med <= med_true))

    print("\n=== 置换零假设（2000 次）===")
    print(f"  真配对误差中位     : {med_true:.1f} s")
    print(f"  置换误差中位       : {np.median(null_med):.1f} s "
          f"(P5 {np.percentile(null_med,5):.1f}, P95 {np.percentile(null_med,95):.1f})")
    print(f"  p 值               : {pval:.3f}")
    if pval > 0.05:
        print("  -> 不能拒绝零假设：预测的 S-P 与「随便一个事件的 S-P」不可区分，")
        print("     即该流程对这一批事件的 S-P **不携带可用信息**。")
    else:
        print("  -> 真配对显著优于置换，说明含有一部分可用信息。")

    out = os.path.join(R.BASE, "data", "processed", "e13_sdp_full.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n明细: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

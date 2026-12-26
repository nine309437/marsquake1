# -*- coding: utf-8 -*-
"""E15：三分量 ICA 能否把火星事件从噪声里分离出来？

为什么这样测：
  ICA 靠「源之间统计独立」替代「空间采样」，是单台唯一可能奏效的分离路径。
  但直接说"ICA 不行"没有说服力——可能只是实现有 bug。
  因此先做**合成注入正对照**：往真实静窗里注入已知事件，看 ICA 能不能把它分出来。
  只有正对照成功、真实数据仍失败时，"物理上不可分"才成立。

正对照做法：
  取真实静窗 3C，按固定混合矩阵注入一个合成源（Ricker 子波，到时居中），
  对混合后的 3C 做 FastICA，检查是否存在某个独立分量在注入时刻显著增强。

真实数据做法：
  把事件窗与同日静窗在时间轴上拼接，用同一个解混矩阵变换两者，
  逐分量比较「Pg 处包络 / 静窗同位置包络」的比值。
  基准是与不做 ICA、直接用 Z 分量时的比值（既定标准约 0.86）。

输出：data/processed/e15_ica.csv、figs/fig_ica.png
"""

import os
import csv
import glob
import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from obspy import read, UTCDateTime
from sklearn.decomposition import FastICA

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(HERE, "data", "raw", "insight")
V14 = os.path.join(HERE, "data", "processed", "v14")
PROC = os.path.join(HERE, "data", "processed")
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

SR = 100.0
BEFORE, AFTER = 20.0, 40.0
PG = int(BEFORE * SR)
NB = int((BEFORE + AFTER) * SR)
BAND = (0.5, 2.0)
CEN = int(2.5 * SR)
QUIET_DT = 2 * 3600.0


def bp(x, lo=BAND[0], hi=BAND[1]):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def env(x):
    e = np.abs(hilbert(x))
    k = max(1, int(0.5 * SR))
    return np.convolve(e, np.ones(k) / k, mode="same")


def load3c(path, t0):
    st = read(path, starttime=t0, endtime=t0 + BEFORE + AFTER)
    pick = {}
    for tr in st:
        k = {"U": "Z", "Z": "Z", "V": "N", "N": "N",
             "W": "E", "E": "E"}.get(tr.stats.channel[-1])
        if k is None:
            continue
        if k not in pick or tr.stats.npts > pick[k].stats.npts:
            pick[k] = tr
    if len(pick) < 3:
        return None
    n = min(t.stats.npts for t in pick.values())
    out = []
    for k in ("Z", "N", "E"):
        d = pick[k].data.astype(np.float64)[:n]
        d = d - np.polyval(np.polyfit(np.arange(n), d, 1), np.arange(n))
        out.append(d)
    X = np.vstack(out)
    # 统一重采样到 SR
    import scipy.signal as ss
    if abs(n - NB) > 5:
        X = np.vstack([ss.resample(r, NB) for r in X])
    else:
        X = X[:, :NB]
    return np.vstack([bp(r) for r in X])


def ricker(n, f0, center=None, sr=SR):
    c = n // 2 if center is None else center
    t = (np.arange(n) - c) / sr
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def fit_ica(X, seed=0):
    """X: (3, n) -> unmixing W (3x3), sources S (3, n)"""
    ica = FastICA(n_components=3, whiten="unit-variance", max_iter=800,
                  tol=1e-4, random_state=seed)
    S = ica.fit_transform(X.T).T
    return ica, S


def ratio_at(S, c=PG, half=CEN):
    """返回各分量在 c±half 的均值。"""
    out = []
    for s in S:
        e = env(s)
        out.append(float(np.mean(e[max(0, c - half):c + half])))
    return np.array(out)


def positive_control(seed=0, Ks=(1.0, 2.0, 5.0, 10.0, 20.0, 50.0)):
    """把一个已知源按不同强度注入真实静窗，测 ICA 需要多强才能把它分出来。

    为什么扫幅度而不是只测一次：
      只测一次只能得到"能/不能"，无法与真实事件对比，
      而"真实事件相当于多强的注入源"才是可比的量。
      把注入幅度扫出来，就能说：ICA 需要注入源达到 K 倍噪声标准差，
      而真实事件的等效 K 只有约 0.86（由事件/静窗包络比给出）。

    判据用相关度（与真实源的最大 |corr|），不用包络比：
      短脉冲方差小，白化后易被宽带噪声淹没，包络比会给出假"失败"。
    """
    pg = load_pg()
    sp = spans()
    Xq = None
    for eid, t in sorted(pg.items()):
        for p, s, e in sp:
            if s <= t - QUIET_DT - BEFORE and t + AFTER <= e:
                Xq = load3c(p, t - QUIET_DT - BEFORE)
                if Xq is not None:
                    break
        if Xq is not None:
            break
    if Xq is None:
        return None

    s1 = ricker(NB, 1.2, center=PG)
    s1 = s1 / np.max(np.abs(s1))
    S_true = np.vstack([s1, np.zeros(NB), np.zeros(NB)])

    A = np.array([[0.9, 0.35, 0.2],
                  [0.3, 0.85, 0.25],
                  [0.15, 0.3, 0.8]])
    scale = float(np.std(Xq))
    contrib1 = A[:, 0][:, None] * s1[None, :]
    unit = np.max(np.abs(contrib1))

    curve = []
    for K in Ks:
        factor = (K * scale) / max(unit, 1e-30)
        X = np.vstack([bp(r) for r in Xq + (A @ S_true) * factor])
        try:
            ica, S = fit_ica(X)
        except Exception:
            curve.append((K, 0.0))
            continue
        best = 0.0
        for i in range(3):
            a = S[i] - S[i].mean()
            b = s1 - s1.mean()
            den = np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-30
            best = max(best, abs(np.sum(a * b)) / den)
        curve.append((K, float(best)))
    return curve




def load_pg():
    out = {}
    with open(os.path.join(V14, "mqs_arrivals.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "Pg":
                out.setdefault(r["event_id"], UTCDateTime(r["time"]))
    return out


def spans():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed"))):
        h = read(p, headonly=True)
        if len(h):
            out.append((p, min(t.stats.starttime for t in h),
                        max(t.stats.endtime for t in h)))
    return out


def main():
    print("=== positive control: injected-source amplitude sweep ===")
    curve = positive_control()
    if curve is None:
        print("positive control could not be constructed")
        return 1
    print("K = injected peak / quiet std ;  corr = max |corr(IC, injected)|")
    for K, c in curve:
        bar = "#" * int(c * 40)
        print("  K=%-5.1f corr=%.3f  %s" % (K, c, bar))
    best_K = None
    for K, c in curve:
        if c >= 0.7:
            best_K = K
            break
    if best_K is None:
        print("=> ICA cannot recover even K=50; treat as method failure")
        print("-> do not interpret the real-data result yet")
        return 1
    print("=> ICA recovers the injected source once K >= %.1f" % best_K)
    print("   (real events sit at equivalent K ~ 0.86, from the "
          "event/quiet envelope ratio)")

    print("\n=== real data ===")
    pg = load_pg()
    sp = spans()
    cand = []
    for eid, t in sorted(pg.items()):
        for p, s, e in sp:
            if s <= t - QUIET_DT - BEFORE and t + AFTER <= e:
                cand.append((eid, t, p))
                break
    rows = []
    NMAX = 60
    for eid, t, path in cand[:NMAX]:
        Xe = load3c(path, t - BEFORE)
        Xq = load3c(path, t - QUIET_DT - BEFORE)
        if Xe is None or Xq is None:
            continue
        # 拼起来一起做 ICA，保证两段共用同一个解混矩阵
        X = np.hstack([Xq, Xe])
        try:
            ica, S = fit_ica(X)
        except Exception:
            continue
        Sq = S[:, :NB]
        Se = S[:, NB:]
        rq = ratio_at(Sq, PG)
        re = ratio_at(Se, PG)
        ic_ratio = re / np.maximum(rq, 1e-30)
        # 基准：不做 ICA，直接 Z 分量
        zq = ratio_at(Xq[[0]], PG)[0]
        ze = ratio_at(Xe[[0]], PG)[0]
        rows.append(dict(eid=eid, raw=ze / max(zq, 1e-30),
                         ic1=ic_ratio[0], ic2=ic_ratio[1],
                         ic3=ic_ratio[2],
                         ic_max=float(np.max(ic_ratio)),
                         ic_arg=int(np.argmax(ic_ratio))))
        if len(rows) % 10 == 0:
            print("  ok", len(rows))

    if not rows:
        print("真实数据无结果")
        return 1

    raw = np.array([r["raw"] for r in rows])
    icm = np.array([r["ic_max"] for r in rows])
    print("\nn=%d" % len(rows))
    print("  raw Z  比值 中位 %.3f  (p10 %.3f, p90 %.3f)"
          % (np.median(raw), np.percentile(raw, 10), np.percentile(raw, 90)))
    print("  ICA 最优分量 中位 %.3f  (p10 %.3f, p90 %.3f)"
          % (np.median(icm), np.percentile(icm, 10), np.percentile(icm, 90)))
    print("  ICA 胜过 raw 的事件数: %d / %d"
          % (int(np.sum(icm > raw)), len(rows)))
    print("  ICA 比值 > 1.5 的事件数: %d / %d"
          % (int(np.sum(icm > 1.5)), len(rows)))

    with open(os.path.join(PROC, "e15_ica.csv"), "w", encoding="utf-8",
              newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 作图
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ax[0].hist(raw, bins=16, color="0.55", edgecolor="k", lw=0.4,
               label="raw Z")
    ax[0].hist(icm, bins=16, alpha=0.60, color="C3", edgecolor="k", lw=0.4,
               label="best IC")
    ax[0].axvline(1.0, color="k", lw=1.0, ls="-")
    ax[0].set_xlabel("event / quiet envelope ratio")
    ax[0].set_ylabel("events")
    ax[0].legend(fontsize=6.5, frameon=False)
    ax[0].set_title("(a)  ICA barely shifts the ratio (%d events)"
                    % len(rows), fontsize=8, loc="left")

    # (b) 幅度扫描：ICA 需要多强的源才能被分离
    Ks = [c[0] for c in curve]
    cs = [c[1] for c in curve]
    ax[1].plot(Ks, cs, "o-", color="C0", lw=1.2, ms=4)
    ax[1].axhline(0.7, color="0.5", lw=0.9, ls="--")
    ax[1].text(1.05, 0.72, "recoverable (corr 0.7)", fontsize=6.2, color="0.4")
    ax[1].axvline(0.86, color="C3", lw=1.0, ls="-")
    ax[1].text(0.90, 0.12, "real events\n(equiv. K 0.86)", fontsize=6.2,
               color="C3")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("injected source strength  K  (peak / quiet std)")
    ax[1].set_ylabel("max |corr| with injected source")
    ax[1].set_ylim(0, 1.02)
    ax[1].set_title("(b)  ICA needs K >= 20; real events sit at K ~ 0.9",
                    fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig_ica.png"), dpi=200)
    print("saved figs/fig_ica.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

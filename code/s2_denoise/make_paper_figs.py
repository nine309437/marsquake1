# -*- coding: utf-8 -*-
"""S2 论文的图表与数据固化。

数据来源
--------
本脚本 **不再内联任何数字**。它读取
    results/run_<tag>/paper_numbers.json
该文件由 code/build_results_from_logs.py 从 logs/bench/*.log 解析得到，
每个值都记录了来源日志；缺少必需项时脚本直接报错退出。

用法
----
    python make_paper_figs.py                 # 用最新的 run_*
    python make_paper_figs.py --run=20261129  # 指定 run
    python make_paper_figs.py --out=<dir>     # 指定输出目录

输出（默认写到 results/run_<tag>/exports/，**不写 paper/**）
    data_main.csv      六方法主对照
    data_sweep.csv     截止频率扫描
    data_psd.csv       静窗功率谱
    fig_methods.png    六方法选择性
    fig_sweep.png      截止频率扫描
    fig_psd.png        静窗功率谱

为什么默认不写 paper/
----------------------
paper/ 里放的是投稿 PDF 所依据的产物，而那次运行的数字当初是硬编码字面量，
没有机器记录可复现。若重跑默认覆盖 paper/，重建 PDF 会得到「图与正文数字矛盾」
的论文。因此默认路由到结果导出目录，指向 paper/ 会被显式拒绝（退出码 2）。
"""

import os
import csv
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
# OUT 在定位到结果文件之后再决定：默认写到 results/run_<tag>/exports，
# 绝不默认覆盖 paper/（那里是投稿 PDF 所依据的产物，且那次运行没有机器记录）。
OUT = None

# ---- 数据来源 --------------------------------------------------------------
# 所有数字都不再写死在本脚本里。它们由 code/build_results_from_logs.py 从
# logs/bench/*.log 解析得到，每个值都记录了来源日志，见
#   results/run_<tag>/paper_numbers.json
# 找不到结果文件或缺少必需项时直接报错退出，绝不静默回退到旧值。
import glob
import json
import sys

STFT_N, STFT_FS, STFT_HOP = 512, 20.0, 448
BAND_BINS = range(1, 8)                       # 0.02-0.30 Hz 内的 7 个频点
FREQ = [round(k * STFT_FS / STFT_N, 6) for k in BAND_BINS]


def _run_arg():
    for a in sys.argv[1:]:
        if a.startswith("--run="):
            return a.split("=", 1)[1]
    return os.environ.get("PAPER_RUN") or None


def _find_results(run):
    base = os.path.join(HERE, "results")
    if run:
        d = os.path.join(base, "run_%s" % run)
    else:
        cands = sorted(glob.glob(os.path.join(base, "run_*")))
        if not cands:
            raise SystemExit(
                "no results/run_*/ found. Run code/build_results_from_logs.py "
                "against the run logs first; this script refuses to invent data.")
        d = cands[-1]
    p = os.path.join(d, "paper_numbers.json")
    if not os.path.exists(p):
        raise SystemExit("missing results file: %s" % p)
    return p


RES_PATH = _find_results(_run_arg())
with open(RES_PATH, encoding="utf-8") as _fh:
    RES = json.load(_fh)


def _out_arg():
    for a in sys.argv[1:]:
        if a.startswith("--out="):
            return a.split("=", 1)[1]
    return None


_out = _out_arg()
OUT = _out if _out else os.path.join(os.path.dirname(RES_PATH), "exports")
if os.path.abspath(OUT) == os.path.abspath(os.path.join(HERE, "paper")):
    sys.stderr.write(
        "REFUSING to overwrite paper/: that directory holds the artifacts the "
        "submitted PDF was built from, and the run behind them was never "
        "machine-recorded. Pass a different --out, or rebuild the paper's "
        "numbers first.\n")
    raise SystemExit(2)
os.makedirs(OUT, exist_ok=True)
print("results:", os.path.relpath(RES_PATH, HERE))
print("output :", os.path.relpath(OUT, HERE))


def _pairs(d):
    """{'0.6': [a, b]} -> {0.6: (a, b)}"""
    return {float(k): (float(v[0]), float(v[1])) for k, v in d.items()}


MAIN = {n: _pairs(d) for n, d in RES.get("main", {}).items()}
MAIN = {("hp0.10" if k == "hp0.1" else k): v for k, v in MAIN.items()}
BP = {n: _pairs(d) for n, d in RES.get("bp", {}).items()}
SWEEP = {float(c): _pairs(d) for c, d in RES.get("sweep", {}).items()}

# 主对照那次注入只跑了 hp0.1；hp0.08 取自同一次运行的截止扫描（同为 4 阶）
if "hp0.08" not in MAIN and 0.08 in SWEEP:
    MAIN["hp0.08"] = dict(SWEEP[0.08])

_psd = RES.get("psd", {})
PWR = [float(v) for v in _psd.get("power", [])]
RATIO_NORM = [float(v) for v in _psd.get("ratio_norm_to_mean", [])]

_REQUIRED = ["noop", "median15", "specsub", "net", "hp0.10", "hp0.08"]
_missing = [m for m in _REQUIRED if m not in MAIN]
if _missing:
    raise SystemExit("results file lacks methods %s  (%s)"
                     % (", ".join(_missing), RES_PATH))
if len(PWR) != len(FREQ) or len(RATIO_NORM) != len(FREQ):
    raise SystemExit("PSD arrays are %d / %d long, expected %d  (%s)"
                     % (len(PWR), len(RATIO_NORM), len(FREQ), RES_PATH))


def _prov(w):
    """Stamp every CSV with where its numbers came from."""
    w.writerow(["# source", os.path.relpath(RES_PATH, HERE),
                "run", RES.get("run", "?")])


def save_csv():
    p = os.path.join(OUT, "data_main.csv")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        _prov(w)
        w.writerow(["method", "K", "amp_ret", "bg_ret", "sel"])
        for name, d in list(MAIN.items()) + list(BP.items()):
            for K, (am, bg) in d.items():
                w.writerow([name, K, "%.3f" % am, "%.3f" % bg,
                            "%.3f" % (am - bg)])
    print("saved", p)

    p = os.path.join(OUT, "data_sweep.csv")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        _prov(w)
        w.writerow(["cutoff_hz", "K", "amp_ret", "bg_ret", "sel"])
        for c, d in SWEEP.items():
            for K, (am, bg) in d.items():
                w.writerow([c, K, "%.3f" % am, "%.3f" % bg, "%.3f" % (am - bg)])
    print("saved", p)

    p = os.path.join(OUT, "data_psd.csv")
    cum = np.cumsum(PWR) / np.sum(PWR)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        # 事件窗/静窗功率比已归一到自身均值：两窗各自按中位绝对偏差归一化，
        # 绝对水平不可直接比较，归一的量才对归一化不变。
        _prov(w)
        w.writerow(["freq_hz", "quiet_power", "ratio_norm_to_mean", "cum_frac"])
        for a, b, r_, d in zip(FREQ, PWR, RATIO_NORM, cum):
            w.writerow([a, "%.4f" % b, "%.3f" % r_, "%.3f" % d])
    print("saved", p)


def fig_methods():
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})
    order = ["noop", "median15", "specsub", "net", "hp0.10", "hp0.08"]
    labels = {"noop": "no-op", "median15": "median sub.",
              "specsub": "spectral sub.", "net": "deep net",
              "hp0.10": "HP 0.10 Hz", "hp0.08": "HP 0.08 Hz"}
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), sharex=True)
    x = np.arange(len(order))
    for ax_i, K in enumerate([0.6, 1.0]):
        sels = [MAIN[m][K][0] - MAIN[m][K][1] for m in order]
        cols = ["0.6" if v <= 0.0 else "C0" for v in sels]
        cols = ["C3" if m in ("net", "specsub") else c
                for m, c in zip(order, cols)]
        ax[ax_i].barh(x, sels, color=cols, edgecolor="k", lw=0.4, height=0.62)
        ax[ax_i].axvline(0, color="k", lw=0.9)
        ax[ax_i].set_yticks(x)
        ax[ax_i].set_yticklabels([labels[m] for m in order], fontsize=7)
        ax[ax_i].set_xlabel(r"selectivity  $s = a_{\rm ret} - b_{\rm ret}$")
        ax[ax_i].set_title("(a)  K = 0.6" if K == 0.6 else "(b)  K = 1.0",
                           fontsize=8, loc="left")
        for i, v in enumerate(sels):
            ax[ax_i].text(v + (0.008 if v >= 0 else -0.008), i,
                          "%+.3f" % v, va="center",
                          ha="left" if v >= 0 else "right", fontsize=6.2)
        ax[ax_i].set_xlim(-0.10, 0.24)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_methods.png")
    fig.savefig(p, dpi=220)
    print("saved", p)


def fig_sweep():
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    cuts = sorted(SWEEP)
    for K, c, lab in [(0.6, "C0", "K = 0.6"), (1.0, "C3", "K = 1.0")]:
        s = [SWEEP[x][K][0] - SWEEP[x][K][1] for x in cuts]
        ax.plot(cuts, s, "o-", color=c, ms=3.5, lw=1.2,
                label=lab)
    ax.axvline(0.08, color="0.5", lw=0.9, ls="--")
    ax.text(0.083, 0.03, "optimum 0.08 Hz", fontsize=6.5, color="0.35")
    ax.set_xlabel("high-pass cutoff (Hz)")
    ax.set_ylabel(r"selectivity $s$")
    ax.legend(fontsize=6.5, frameon=False)
    ax.set_title("4th-order Butterworth high-pass", fontsize=8, loc="left")
    fig.tight_layout()
    p = os.path.join(OUT, "fig_sweep.png")
    fig.savefig(p, dpi=220)
    print("saved", p)


def fig_psd():
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7})
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.semilogy(FREQ, PWR, "o-", color="C0", ms=3.5, lw=1.2,
                label="quiet-window power")
    ax.axvspan(0.02, 0.10, color="C1", alpha=0.12)
    tot = np.sum(PWR)
    below = np.sum([p for f_, p in zip(FREQ, PWR) if f_ < 0.10])
    ax.text(0.035, 0.6, "%.0f%% of power\nbelow 0.1 Hz"
            % (100 * below / tot), fontsize=6.8, color="C1")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power (arb. unit, log)")
    ax.set_title("quiet-window spectrum, 512-pt STFT", fontsize=8, loc="left")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout()
    p = os.path.join(OUT, "fig_psd.png")
    fig.savefig(p, dpi=220)
    print("saved", p)


if __name__ == "__main__":
    save_csv()
    fig_methods()
    fig_sweep()
    fig_psd()
    below = sum(p for f_, p in zip(FREQ, PWR) if f_ < 0.10)
    print("power fraction below 0.1 Hz: %.1f%%" % (100 * below / np.sum(PWR)))

# -*- coding: utf-8 -*-
"""五层框架图的三版学术风格候选（v8）。

A. 黑白矩阵：保留五层 × 三域的内容，去掉彩色、进度条与图例；
B. 纵向流程图：把五层写成模块链（输入 → 5 个模块 → 结论），三域只作旁注；
C. 横向流程条：五个模块横向排列，每块给出判据与定级。
输出：framework/fig_framework_v8A.png|.pdf, _v8B, _v8C
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "framework")
os.makedirs(OUT, exist_ok=True)

# 内容（与论文表 3 / 图 1 一致）
ROWS = [
    ("L1", "接口层", "数据接口转换",
     "基准", "同域，无需适配",
     "直接可用", "接口差异 25.0 pp\n占落差 30.3%\n去响应后无提升（E30）",
     "需适配器，可接", "地球正对照经月球接口\n5/8（±2 s）"),
    ("L2", "判别层", "事件判别",
     "基准", "PhaseNet 峰值 > 0.9",
     "需专用判据", "2.4 Hz 线/1–9.9 Hz 比 0.927\nE24 留出日 0.918±0.006\nE23 外部 0.821±0.016",
     "无后向抬升（负）", "22 条浅月震\npost/pre 中位 0.60"),
    ("L3", "定位层", "起跳定位",
     "基准", "正常拾取",
     "必须重训", "候选覆盖 67.4%\n挑选 4.1%\n（随机 2.5%）",
     "失败（负）", "±2 s 2/22\n中位 dP −10.0 s"),
    ("L4", "输出层", "标签语义",
     "基准", "陡起台阶存在",
     "无相位级签名", "事件级 +12%\n30 s，p=1.5e−11",
     "仅间接证据", "0.5–2 Hz P 处 rise 1.60\n1–3 Hz 0.91；无独立标签"),
    ("L5", "结构层", "站下结构",
     "基准", "速度模型已知",
     "可定级（借文献）", "9.5/21 km 引 Schimmel\n本数据 0.02–0.30 与 1.2–8.9 Hz\n未复现",
     "不可定级", "无站点模型"),
]


def box(ax, x, y, w, h, text, fs=10, weight="normal", fill="white", lw=0.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.4,rounding_size=1.0",
                                linewidth=lw, edgecolor="#333333", facecolor=fill))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            fontweight=weight, linespacing=1.35)


def arrow(ax, p1, p2):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11,
                                 linewidth=0.9, color="#333333"))


# ---------------------------------------------------------------- A: 黑白矩阵
def make_A():
    fig, ax = plt.subplots(figsize=(11.5, 8.8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    x_lab0, x_lab1 = 1, 17
    col_w = (100 - x_lab1) / 3.0
    y_top = 96.0
    head_h = 5.0
    row_h = 15.0
    y_head = y_top - head_h

    # 表头
    for i, name in enumerate(["地球（源域基准）", "火星（目标域）", "月球（第三域）"]):
        x = x_lab1 + i * col_w + col_w / 2
        ax.text(x, y_top - head_h / 2, name, ha="center", va="center",
                fontsize=11, fontweight="bold")
    ax.text((x_lab0 + x_lab1) / 2, y_top - head_h / 2, "", ha="center")

    # 行
    for r, row in enumerate(ROWS):
        y0 = y_head - r * row_h
        tag, layer, sub = row[0], row[1], row[2]
        ax.text(1.5, y0 - row_h * 0.35, f"{tag}  {layer}", ha="left", va="center",
                fontsize=11, fontweight="bold")
        ax.text(1.5, y0 - row_h * 0.72, sub, ha="left", va="center",
                fontsize=8, color="#555555")
        for c, (grade, detail) in enumerate(
                [(row[3], row[4]), (row[5], row[6]), (row[7], row[8])]):
            x = x_lab1 + c * col_w + col_w / 2
            ax.text(x, y0 - row_h * 0.32, grade, ha="center", va="center",
                    fontsize=10.5, fontweight="bold")
            ax.text(x, y0 - row_h * 0.68, detail, ha="center", va="center",
                    fontsize=7.6, color="#333333", linespacing=1.35)

    # 线：顶线、表头线、底线，行间细线
    ax.plot([0, 100], [y_top, y_top], color="black", lw=1.6)
    ax.plot([0, 100], [y_head, y_head], color="black", lw=0.9)
    y_bot = y_head - 5 * row_h
    ax.plot([0, 100], [y_bot, y_bot], color="black", lw=1.6)
    for r in range(1, 5):
        yy = y_head - r * row_h
        ax.plot([0, 100], [yy, yy], color="#AAAAAA", lw=0.5)
    for xx in (x_lab1, x_lab1 + col_w, x_lab1 + 2 * col_w):
        ax.plot([xx, xx], [y_bot, y_top], color="#AAAAAA", lw=0.5)

    ax.text(50, y_bot - 3.5,
            "共 29 个工作项：火星域内 25/25，含月球 28/29",
            ha="center", va="center", fontsize=9, color="#333333")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_framework_v8A.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- B: 纵向流程图
def make_B():
    fig, ax = plt.subplots(figsize=(9.5, 10.5))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    box(ax, 50, 94, 60, 7.5,
        "地球地震数据 + 预训练震相拾取器", fs=12, weight="bold", fill="#F2F2F2")
    arrow(ax, (50, 90.2), (50, 86.8))

    mods = [
        ("L1 接口模块", "重采样 · 频带 · 归一化 · 仪器响应", "判据：能否回到源域水平　→　直接可用"),
        ("L2 判别模块", "事件是否存在", "判据：AUC / TPR@FPR5%　→　需专用判据"),
        ("L3 定位模块", "起跳时刻在哪里", "判据：候选覆盖 / 挑选命中　→　必须重训"),
        ("L4 输出模块", "目录标签对应哪一种波形量", "判据：Pg 处是否有相位级签名　→　无相位级签名"),
        ("L5 结构模块", "站下速度界面", "判据：自相关界面峰　→　可定级（借文献）"),
    ]
    ys = [79, 64, 49, 34, 19]
    for (title, sub, crit), y in zip(mods, ys):
        box(ax, 50, y, 66, 10.5, "", fs=10)
        ax.text(50, y + 2.7, title, ha="center", va="center", fontsize=11,
                fontweight="bold")
        ax.text(50, y - 0.3, sub, ha="center", va="center", fontsize=9.5)
        ax.text(50, y - 3.3, crit, ha="center", va="center", fontsize=8.8,
                color="#333333")
    for y0, y1 in zip(ys[:-1], ys[1:]):
        arrow(ax, (50, y0 - 5.6), (50, y1 + 5.6))

    arrow(ax, (50, 13.6), (50, 10.0))
    box(ax, 50, 5.5, 70, 7.0,
        "诊断结论：瓶颈在目标物理量的可辨识性，不在模型容量",
        fs=10.5, weight="bold", fill="#F2F2F2")

    # 两侧旁注
    box(ax, 8.1, 64, 14, 14, "地球\n（源域\n基准）\n正对照\n\n82.5% → 4.5%",
        fs=8.2, fill="white")
    box(ax, 91.9, 49, 14, 22,
        "月球\n（第三域）\nE21\n\nL1 可适配\nL2/L3 为负\nL4 间接", fs=8.0, fill="white")
    ax.plot([15.2, 16.9], [64, 66], color="#777777", lw=0.8, ls=":")
    ax.plot([84.8, 83.2], [49, 52], color="#777777", lw=0.8, ls=":")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_framework_v8B.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- C: 横向流程条
def make_C():
    fig, ax = plt.subplots(figsize=(15.5, 6.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    ax.text(50, 93, "五层模块链：从接口到结构", ha="center", va="center",
            fontsize=13, fontweight="bold")
    ax.text(50, 86.5, "每一层给出判据与在火星目标域上的定级；地球为正对照，月球为第三域小样本",
            ha="center", va="center", fontsize=9.5, color="#444444")

    names = ["L1 接口", "L2 判别", "L3 定位", "L4 输出", "L5 结构"]
    criteria = ["是否回到\n源域水平", "AUC /\nTPR@FPR5%", "候选覆盖 /\n命中率",
                "是否有相位级\n签名", "自相关\n界面峰"]
    grades = ["直接可用", "需专用判据", "必须重训", "无相位级签名", "可定级（借文献）"]
    x0, w, gap = 2.5, 17.0, 2.4
    for i in range(5):
        x = x0 + i * (w + gap) + w / 2
        box(ax, x, 55, w, 30, "", fs=9)
        ax.text(x, 67.5, names[i], ha="center", va="center", fontsize=11,
                fontweight="bold")
        ax.text(x, 57.5, criteria[i], ha="center", va="center", fontsize=8.6,
                color="#444444", linespacing=1.3)
        ax.text(x, 44.5, grades[i], ha="center", va="center", fontsize=9.2,
                fontweight="bold")
        if i < 4:
            arrow(ax, (x + w / 2 + 0.3, 55), (x + w / 2 + gap - 0.3, 55))

    ax.text(50, 26,
            "地球（源域基准） 正对照 82.5%   ·   火星（目标域） 4.5%   ·   月球（第三域） E21 小样本",
            ha="center", va="center", fontsize=9.5, color="#333333")
    ax.text(50, 13,
            "结论：单台弱信号数据的瓶颈在目标物理量的可辨识性，不在模型容量",
            ha="center", va="center", fontsize=10.5, fontweight="bold")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_framework_v8C.{ext}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_A()
    make_B()
    make_C()
    print("saved A/B/C to", OUT)

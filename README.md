# 火星单台震相拾取：五层诊断与 E24 检测器

本仓库发布「地球预训练深度学习震相拾取器迁移到 InSight 单台火星数据」课题的代码与结果。
代码仓库：<https://github.com/nine309437/marsquake1>

主要交付为两篇论文（同一批数据、同一套代码）；其中五层框架论文投《地球物理学进展》，E24 检测器论文另有按《地球与行星物理论评（中英文）》格式排版的 v6 稿：

- `paper/E24_framework_paper_v7.pdf`（11 页）：**跨环境震相拾取的可迁移性研究**
- `paper/E24_paper_draft_v5.pdf`（10 页）：**单台火星震检测器的判别机制——2.4 Hz 带通与一维判据**
- `paper/E24_paper_draft_v6.pdf`（10 页）：**单台火星震检测器的判别机制研究**（《地球与行星物理论评（中英文）》格式）

## 主要结果

### 五层诊断（框架论文 v7）

- 端到端 ±2 s 命中率从地球正对照的 **82.5%（33/40）** 降到火星 **4.5%**。
- 落差按五个模块拆分：**L1 接口、L2 判别、L3 定位、L4 输出、L5 结构**。
  - L1 接口差异 25.0 个百分点，占端到端落差约三成（30.3%）；仪器响应去卷积后结论不变（E30）。
  - L2 判别需要专用判据：2.4 Hz 线相对宽带能量比 AUC 0.927（E29）。
  - L3 定位候选覆盖 67.4%，但挑选只有 4.1%（随机 2.5%），不能给出时刻。
  - L4 输出在 Pg 处没有相位级签名（E17）。
  - L5 结构在本数据上不能独立定级：低频自相关判不可行，Schimmel 复现判不成立。
- 月球第三域（E21，22 条记录）给出同向结果：接口可适配，判别与定位为负。
- 29 个工作项中，火星域内完成 25 项、含月球 28 项；台账见 `framework/框架总表.md`。
- 结论：瓶颈在目标物理量的可辨识性，不在模型容量。

### E24 检测器（论文 v5）

- 小型一维 CNN（4 层卷积，3→24→48→96→128）在按天留出的测试集上 **AUC≈0.93**；
  4 个随机种子的测试 AUC 为 0.9180±0.0060，E23 外部集 0.8209±0.0157（E28）。
- 整网频率响应近似 **1.8–3.80 Hz 带通**，2.484 Hz 处饱和；随机初始化对照没有频率选择性（E24）。
- 第一层卷积核是宽带的（核长 0.45 s，DFT 分箱 2.22 Hz），频率选择性来自层级组合，不是单个神经元的窄带滤波。
- 倒数第二层 256 维特征几乎压缩为一维：二维 LDA AUC 0.886（整网 0.9246）（E24）。
- 性能估计强烈依赖负样本构造：二维 AUC 分别为 0.989（带内嘈杂）、0.857（安静）、0.709（硬负）；
  硬负重训与边界负样本重训均无实质增益（E24）。
- 50 个最不确定窗的人工核验只有 4 个 event；APSS 气压相干不成立（两条指标 + 正对照）。
- 20 个硬负窗从原始 MSEED 重切窗核对：逐窗相关 r=1.0000（允许 ±2 采样点；不允许时为 9/20），
  没有发现漏标事件（`code/e24_detector/e24_forensic_match.py`）。

### S2 阶段的负结果

- 六方法对照（K=0.6）：四阶高通 0.08 Hz 为 +0.065，深度网络为 +0.037，谱相减为 +0.003，
  noop 为 0.000，中值滤波为 −0.061；**深度网络不优于高通**。
- 气压相干（包络与低频两条指标）不构成否决通道。
- 低频自相关在 6.15 s / 10.6 s 处没有离散峰，SNR 不随叠加窗数增长（1.12 对 √N 预期的 7.16）。

## 仓库结构

```
.
├── README.md
├── DATA_SOURCES.md        数据来源、版本与引用要求
├── LICENSE                MIT
├── requirements.txt / environment.yml
├── manifest_sha256.txt    冻结清单（sha256、字节数、mtime、路径）
├── code/                   E1–E31 实验脚本、E24 检测器、S2 去噪网络、框架图脚本
├── data/processed/         结果表（CSV/TXT）、审计记录与 E24 模型权重
├── paper/                  两篇论文及 E24 v6（tex + pdf）、图 3 的源图与数据
├── figs/                   论文用图（PNG + 矢量 PDF）
├── framework/              框架总表与图 1（五层模块链流程图）
├── docs/                   跨机重跑报告、E2 数据版本审计、清理报告
└── scripts/                数据下载与环境自检脚本
```

`data/raw/`（InSight 波形、APSS 气压、阿波罗月震，约 4.17 GB）**不随仓库分发**，
来源、版本、引用与获取方式见 `DATA_SOURCES.md`。

## 环境与运行

```powershell
# 建议 Python 3.11
pip install -r requirements.txt
# 若需 GPU：先单独安装与本机 CUDA 匹配的 PyTorch（见 requirements.txt 注释）

python scripts/verify_env.py                 # 环境自检
python scripts/download_insight.py --days 1  # 示例：下载 1 天花星波形（需网络）
```

多数实验脚本在运行时需要 `data/raw/` 下的原始波形，按 `DATA_SOURCES.md` 下载后可复跑；
各实验目录内的 `README.md` 给出该实验的目的、命令与产物。

## 复现约定（重要）

- **数据划分**：E24 按天切分训练/验证/测试（291 / 62 / 62 天）；正样本 346 / 89 / 75，负样本 2022 / 431 / 429（`code/e24_detector/README.md`）。
- **随机种子**：E24 默认 seed 0（`--seed` 可改）；E28 复用 s0–s3 四个 seed 的模型。
- **E2 主表**：`data/processed/e2_earth_events_usgs40.csv`（USGS 40 事件，主表）。
  `data/processed/e2_earth_events_scedc40.csv`（SCEDC 40）只作敏感性对照，**不进入主表**；
  两套表的选择依据见 `code/e2/README.md` 与 `data/processed/e2_audit_summary.txt`。
- **硬负窗核对**：20 个硬负窗从原始 MSEED 重切，与 npz 窗逐通道相关 r=1.0000，
  需允许 ±2 采样点对齐（不允许时 9/20）；见 `data/processed/e24_20_hardneg_match.csv`。
- **审计记录**：`data/processed/e2_audit_per_event.csv`、`e2_audit_summary.txt`、`e2_event_compare.txt`、
  `e24_*history.csv`、`e29_*` 等均保留在仓库中。
- **负结果**：六方法对照、高通与网络比较、气压相干、自相关等失败/阴性结果保留在
  `docs/跨机重跑报告_2026-11-29.md`、`framework/框架总表.md` 与各实验 README 中。
- **运行日志**：`*.log` 为运行时输出，不随仓库分发；相应数值保存在同目录的 CSV / TXT 中。

## 数据与资源

见 `DATA_SOURCES.md`：InSight SEIS 连续波形、MQS v14 目录、APSS 气压、阿波罗 PSE 月震数据的
来源、版本、DOI 与引用要求。

## 引用与存档

- 代码与数据存档（Zenodo，v1.0.1）：DOI [10.5281/zenodo.25647777](https://doi.org/10.5281/zenodo.25647777)
- 所有版本 DOI（concept DOI）：10.5281/zenodo.25647028
- GitHub：https://github.com/nine309437/marsquake1

## 许可

MIT License，见 `LICENSE`。

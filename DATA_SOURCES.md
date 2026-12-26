# 数据来源与引用

本仓库只随代码与派生结果发布；**原始波形（约 4.17 GB）不随仓库分发**，按下列公开来源获取。
数据均可公开获取，但各自有使用条款；使用时请按各数据集的引用要求执行。

## 1. InSight SEIS 连续波形（主线，火星域）

| 项 | 内容 |
|---|---|
| 台网 / 台站 / 位置 | XB / ELYSE / 02 |
| 通道 | BHU、BHV、BHW（20 Hz，三分量；FDSN 中无 BHZ/BHN/BHE） |
| 时段 | 2019-03-14 至 2022-08-31，共 415 天 |
| 体积 | 约 3.8 GB（20 Hz × 3 道，约 9–10 MB/天） |
| 获取 | EarthScope（原 IRIS）FDSN：`python scripts/download_insight.py`；NASA PDS；IPGP MSDS |

引用要求（缺一不可）：

1. 数据 DOI：`10.18715/SEIS.INSIGHT.XB_2016`
2. 实验论文：Lognonné P, Banerdt W B, Giardini D, et al. 2019. SEIS: Insight's seismic
   experiment for internal structure of Mars. *Space Science Reviews*, 215(1): 12.
   doi:10.1007/s11214-018-0574-6
3. EarthScope 数据发布说明中的 acknowledgement（逐字照抄，不得改写）

本仓库中与之对应的内容：`data/processed/e24_*`、`data/processed/e2_*`、`data/processed/e29_*` 等派生结果与
`code/e24_detector/`、`code/e2/` 等脚本。

## 2. Marsquake Service（MQS）目录 v14

| 项 | 内容 |
|---|---|
| 版本 | v14 |
| 来源 | EarthScope 火星事件服务；seis-insight.eu（按版本发布） |
| 文件 | `MQS_v14_mars.cxml` / `MQS_v14_mars.xml`（原始，未随仓库分发） |
| 派生 | `data/processed/mqs_events.csv`、`mqs_arrivals.csv`、`v14/` |

引用：Clinton J F, Ceylan S, van Driel M, et al. 2021. The Marsquake catalogue from InSight,
sols 0–478. *Physics of the Earth and Planetary Interiors*, 310: 106595.
doi:10.1016/j.pepi.2020.106595；Ceylan S, Clinton J F, Giardini D, et al. 2021. Companion guide
to the marsquake catalog from InSight, Sols 0–478: data content and non-seismic events.
*Physics of the Earth and Planetary Interiors*, 310: 106597. doi:10.1016/j.pepi.2020.106597。

## 3. APSS 气压（大气—地震耦合检验）

| 项 | 内容 |
|---|---|
| 来源 | NASA PDS，`ps_bundle/data_calibrated`（每个 sol 一个 10 Hz CSV） |
| 使用时段 | 2019-03-14 至 2019-08-27，共 16 天（VDO 通道，0.5 Hz） |
| 文件 | `ps_calib_*.csv` + 波形（原始，未随仓库分发） |
| 派生 | `data/processed/apss_*.csv` |

## 4. 阿波罗月震（E21，第三域）

| 项 | 内容 |
|---|---|
| 来源 | IRIS / EarthScope，PSE 数据；台网 XA，台站 S12 / S14 / S15 / S16 |
| 使用时段 | 1971–1975（PSE 月震记录） |
| 文件 | 原始波形与 PDS 目录（未随仓库分发） |
| 派生 | `data/processed/e21_*` |

## 5. E2 事件表（地球源域正对照）

| 文件 | 角色 |
|---|---|
| `data/processed/e2_earth_events_usgs40.csv` | **主表**：USGS 目录，2019-01-01 至 2019-02-10，M≥2.0，震中距 ≤1.5°，按 ak135 P 到时排序取前 40 |
| `data/processed/e2_earth_events_scedc40.csv` | **敏感性对照**：SCEDC 另一套 40 事件（2019-04-03 至 2019-07-04，26.1–345.4 km），不进入主表 |

两套表的来源、重合度与选择依据见 `code/e2/README.md` 与 `data/processed/e2_audit_summary.txt`。

## 6. 地球预训练模型与软件

- PhaseNet：Zhu W, Beroza G C. 2019a. doi:10.1093/gji/ggy423
- Earthquake Transformer：Mousavi S M, Ellsworth W L, Zhu W, et al. 2020. doi:10.1038/s41467-020-17591-w
- SeisBench：Woollam J, Münchmeyer J, Tilmann F, et al. 2022. *Seismological Research Letters*
  （模型下载与推理框架）
- DeepDenoiser：Zhu W, Mousavi S M, Beroza G C. 2019b. doi:10.1109/TGRS.2019.2926772

## 7. 本仓库不包含的内容

`data/raw/` 原始波形、第三方文献 PDF、会议录音、旧版论文与旧版图件。

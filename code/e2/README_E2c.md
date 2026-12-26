# E2c / E2b：补 E2 两个缺口的尝试记录

E2 原版有两个缺口，本轮试图补上。**结论：一个解决了数据路径，两个仍被外部服务限制阻断。**

## 缺口 一：震中距因素未真正变化（无近震）

**尝试**：用 SCEDC 按月（不带 arrivals）抓 2019 年 1–6 月 CI.PASC 周围 0.9° 内的
M ≥ 1.5 事件，得 **2059 个事件**（已缓存 `data/processed/e2c_catalog.csv`），
按距离分箱各取若干，凑齐近震到远震。

**结果**：

| 距离分箱 | 实际有样本 |
|---|---|
| 0–10 km | 0 |
| 10–30 km | 0 |
| 30–60 km | 0 |
| 60–100 km | 4（±2 s 命中 3，75%） |
| 100–200 km | 4（±2 s 命中 4，100%） |

选中的 18 个事件里只有 **8 个**能取到可用波形并切出合格窗口，
且**全部落在 60 km 以外**。近震（< 60 km）两个来源同时不足：
目录里少，且小震（M 1.5–2）在 EarthScope 常取不到连续 HH 道。

**状态：未解决。** 需要换一个"台站就在震源密集区"的组合（例如南加州更密的
台站、或改用其他区域目录），不是本会话能补完的。

## 缺口 二：真值用 ak135 而非人工 picks

**尝试一（按月查 arrivals）**：SCEDC `get_events(..., includearrivals=True)` 按季度
/按月查，反复出现 `IncompleteRead`、`RemoteDisconnected`、超时。
**结果：全部失败。**

**尝试二（按 eventid 单独查）**：先从无 arrivals 的查询拿 eventid，再对选中的
18 个事件逐个 `get_events(eventid=..., includearrivals=True)`。
**结果：人工 picks 0 条** —— 单事件查询也没返回可用的 PASC P 拾取。

**尝试三（换服务）**：`Client('IRIS')` 与 `Client('EARTHSCOPE')` 都报
`The current client does not have an event service`。

**状态：未解决。** 因此本轮的 ±0.1 s 一列仍无意义，判据只能停在 ±0.5 s 与 ±2 s。
这与 E2 原版的限制相同，没有改善。

## 缺口 三：APSS 只覆盖 5 个事件 —— **数据路径已打通**

**新发现**：APSS 数据不在 PDS Geosciences，而在 **PDS 大气节点（NMSU）**：

```
https://atmos.nmsu.edu/PDS/data/PDS4/InSight/ps_bundle/data_calibrated/
https://atmos.nmsu.edu/PDS/data/PDS4/InSight/twins_bundle/data_raw/   （风/温）
```

实测可得性：

| 项 | 数值 |
|---|---|
| 产品索引 | `insight_ps_data_calibrated_del_1-14.csv`，**1521 条** |
| 可用 ps_calib 产品 | **932 个**，sol 4–1219 |
| 时间覆盖 | 2018-11-30 → 2022-05-02 |
| 本地 611 个 Pg 事件中有气压覆盖 | **295 个**（原为 5 个） |
| 文件格式 | CSV，`PRESSURE` 单位 **Pa**（实测约 709 Pa），10 Hz，含 UTC 与 LMST |
| 单文件大小 | 约 90 MB / sol |

**关键技巧**：服务器支持 **HTTP Range**（实测 206，`Accept-Ranges: bytes`）。
因此不必下载 90 MB，而是按"事件在该产品时段内的比例"估算字节偏移，
只取 1–2 MB 连续块（约覆盖 ±5–10 分钟）。已实测成功（4/6、10/10）。

**产物**：`code/e11_apss/pds_pressure.py`，输出 `data/processed/e11b_pressure.csv`。

**瓶颈**：单事件取窗约 2–4 分钟（服务器慢 + HEAD 请求），295 个事件全量需十余小时。
当前在后台分批跑，已得部分样本。

**状态：路径打通、数据在采集中，尚未完成全量。**

## 三个缺口的最终状态

| 缺口 | 状态 | 可推进的方式 |
|---|---|---|
| 震中距（无近震） |  未解决 | 换"台站位于震源密集区"的组合，需重新选台 |
| 人工 picks 真值 |  未解决 | SCEDC/EarthScope 事件服务的 arrivals 当前不可稳定获取 |
| APSS 覆盖 | ️ 路径打通，采集中 | 后台继续跑；或改用 lower-rate 产品（若有） |

## 对既有结论的影响

**不影响**。E2 的核心结论——「三项处理类域差异只值 24 个百分点，
解释不了 82% → 4.5% 的崩塌」——只依赖 C0–C3 的处理链与 ±0.5/±2 s 判据，
不依赖近震样本，也不依赖人工 picks。

这两个缺口影响的是**精度上限**（±0.1 s 是否可评）与**因素的完备性**
（震中距是否真的无关），不影响主结论的方向。

## 方法学附注

- SCEDC 的 arrivals 类查询属"同类失败反复出现"，已按规程转系统排障
  （缩载荷、换 eventid 粒度、换服务），三次均不可用后才判为外部限制，
  而非继续重试。
- APSS 属"大数据 + 慢服务器"，按规程先算预算（295 × 90 MB ≈ 26 GB 不可行），
  再改用 Range 取窗，把单次开销压到 1–2 MB。

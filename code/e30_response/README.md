# E30（工作项 #2）：SEIS 仪器响应去卷积对 L1 接口的影响

## 问题

E2 的 L1 对照用“带通近似”模拟了仪器响应（C3），未做真正的响应去卷积。
本项用官方 StationXML 对 InSight 数据去响应（计数 → 速度），再看 L1 结论是否改变。

## 数据与方法

- 窗口：`data/processed/e24_located_windows.csv`，97 个（75 事件 + 22 虚警）。
- 响应：`code/s2_denoise/elyse_bh_inv.xml`（XB.ELYSE.02，BHU/BHV/BHW，覆盖 2019–2023）。
- 去响应：obspy `remove_response`，output=VEL，pre_filt=(0.02, 0.05, 8.0, 9.5)，
  water_level=60；对长段（t0−20 s 至 t0+80 s）处理后切回 60 s 窗。
- 比较：PhaseNet（original）对事件窗的 P 概率峰值、相对目录 Pg 的偏差、±2 s 命中；
  以及 E24 检测器的 p。

## 结果

| 项 | 原始计数 | 去响应（VEL） |
|---|---|---|
| PhaseNet 事件 P 概率中位 | 0.007 | 0.009 |
| ±2 s 命中（n=75） | 9/75 | 8/75 |
| E24 事件 p 中位 | 0.803 | 0.648 |
| E24 在 97 窗（75 事件 + 22 虚警）AUC | 0.4115 | 0.4988 |

响应本身：0.08–8 Hz 的 |H| 约 8.1×10¹⁰–1.1×10¹¹ counts/(m/s)，
2.4 Hz 相位 +3°；去响应主要是整体缩放与很小的相位旋转。

## 判读

- 去响应没有提升 PhaseNet 的拾取（9/75 → 8/75，中位 P 0.007 → 0.009）；
  L1 的结论维持“直接可用”，仪器响应不是接口损失的主因。
- E24 检测器未在去响应数据上重训，97 窗又只有事件 + 高分局虚警（非平衡），
  其 AUC 只作旁证，不作正式指标。
- 提示：E2 的 C3 用 0.5–6 Hz 带通近似响应，该近似的带通效应大于真实响应本身的效应，
  「仪器响应」这项接口差异的数值归因应在正式稿中以 E30 的实测为准。

## 文件

- 脚本：`code/e30_response/response_deconv.py`
- 输出：`data/processed/e30_response_deconv.csv`（运行日志为运行时输出，不随仓库分发）

## 复现

```
python code\e30_response\response_deconv.py
```

# `data/` 目录说明

- `data/raw/`：原始波形与目录（InSight SEIS、APSS 气压、阿波罗月震），**不随仓库分发**；
  来源、版本与引用要求见项目根目录的 `DATA_SOURCES.md`，可用 `scripts/download_insight.py` 等脚本获取。
- `data/processed/`：派生结果。包括各实验的结果表（CSV/TXT）、审计记录、E24 模型权重（`.pt`）。

## 主表与敏感性对照

E2 的主表固定为 `data/processed/e2_earth_events_usgs40.csv`（USGS 40 事件）；
`data/processed/e2_earth_events_scedc40.csv`（SCEDC 40）**只作敏感性对照**，不进入主表。
两套表的来源、重合度与选择依据见 `code/e2/README.md` 与 `data/processed/e2_audit_summary.txt`。

# US Quant (AlphaPilot 混合架构美股多因子量化项目)

基于 **AlphaPilot** 开源因子与回测引擎（`apilot`）构建的美股横截面多因子量化研究与每日调仓信号项目。

- **回测 & 因子引擎**：本地运行开源 `apilot`（Polars 向量化 DSL + 无状态防未来函数回测核）
- **双数据源支持**：
  - `yfinance`：开箱即用，一键拉取美股日线前复权数据并缓存为 Parquet
  - `AlphaPilot`：接入 AlphaPilot Antigravity 插件后，可拉取免费美股历史数据（**含退市股票、拆股表 `splits/us`、时点基本面**），自动做向后复权与无前视偏差对齐
- **信号输出**：每日生成调仓目标权重与买卖动作清单（Markdown + JSON，默认不自动下单）

---

## 目录结构

```text
├── config/
│   ├── default.yaml           # 股票池、因子权重、调仓频率与回测参数
│   └── holdings.example.yaml  # 当前持仓权重示例（复制到 config/holdings.yaml 即可对比调仓差额）
├── src/us_quant/
│   ├── config.py              # Pydantic 配置加载
│   ├── data/loader.py         # yfinance 与 AlphaPilot 数据加载、拆股复权、退市处理
│   ├── factors/library.py     # 量价/基本面因子库与 Rank IC/ICIR 检验
│   ├── strategies/multifactor.py # 横截面多因子排序策略（月频/周频调仓）
│   ├── backtest/runner.py     # 回测执行与报告导出
│   ├── signals/generator.py   # 每日调仓信号生成
│   └── cli.py                 # 命令行入口
└── tests/                     # 离线单元测试与端到端回测测试
```

---

## 快速开始

### 1. 安装依赖（已创建 `.venv`）

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### 2. 一键运行（基于 yfinance）

```powershell
# 1) 拉取并缓存 30 只美股日线行情
.\.venv\Scripts\python.exe -m us_quant.cli fetch

# 2) 评估各因子与合成因子的 Rank IC / ICIR
.\.venv\Scripts\python.exe -m us_quant.cli factor-eval

# 3) 运行多因子回测（输出到 outputs/backtests/）
.\.venv\Scripts\python.exe -m us_quant.cli backtest

# 4) 生成最新每日调仓信号（输出到 outputs/signals/）
.\.venv\Scripts\python.exe -m us_quant.cli signal
```

> 如需对比当前持仓给出 `BUY / SELL / INCREASE / DECREASE` 操作建议，可将 `config/holdings.example.yaml` 复制为 `config/holdings.yaml` 并填入实际权重。

---

## 接入 AlphaPilot 插件（获取含退市股与时点基本面的免费美股数据）

1. 在你自己的 PowerShell 终端中运行以下命令安装 AlphaPilot 插件（首次安装后按浏览器弹窗点击 **Allow** 完成 OAuth 登录）：

```powershell
git clone --depth 1 https://github.com/AlphaPilotHQ/alphapilot-plugin "$env:TEMP\alphapilot-plugin"
agy plugin install "$env:TEMP\alphapilot-plugin\plugins\alphapilot"
```

2. 重启 Antigravity 或新开一个会话，让对话调用 `get_account` 验证连接。
3. 连接成功后，让 Agent 从 AlphaPilot 下载美股行情、拆股表与基本面数据到 `data/alphapilot/`，并将 `config/default.yaml` 中的 `data.source` 改为 `alphapilot`，即可运行无幸存者偏差的完整美股回测。

---

## 每日定时生成信号（Windows 任务计划程序）

可在 Windows 任务计划程序中配置每日美股收盘后（如北京时间次日 06:00）自动执行：

```powershell
powershell -NoProfile -Command "cd c:\Users\wujun\Documents\projects\financial_mcp; .\.venv\Scripts\python.exe -m us_quant.cli fetch; .\.venv\Scripts\python.exe -m us_quant.cli signal"
```

也可以在 Antigravity 中使用 `/schedule` 创建定时任务。

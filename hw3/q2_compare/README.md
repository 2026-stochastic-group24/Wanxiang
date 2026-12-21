# 第二题 · 预测方法比较与误差分析

2026 随机过程 24 组 | PVOD `station00.csv` | 2019 年 5–6 月测试期

本实验复用第一题的 SeasonalNaive、AutoRidge 验证及测试预测，增加手工气象特征岭回归（NWP-Ridge），沿用原项目的 `ForecastData`、`rolling_cross_validate`、`rolling_test_forecast` 进行调参和滚动评测。三种方法在相同时间起点、相同 96 点预测窗和相同指标下比较。

## 环境和运行

在 Wanxiang 仓库根目录执行。锁定环境为 Python 3.11（实测 3.11.3 / Windows）。先确认当前解释器版本，再使用第二题独立环境，避免影响第一题的 Python 3.13 环境。

```bash
python --version
python -m pip install -r hw3/q2_compare/requirements.txt
python hw3/q2_compare/compare.py
python hw3/q2_compare/verify_results.py
```

如需建立独立虚拟环境，使用 Python 3.11 执行 `python -m venv hw3/q2_compare/.venv`，激活后运行上述安装与实验命令。仓库现有 Git 忽略规则已覆盖 `.venv/` 目录。也可使用已具备上述依赖的 Python 3.11 环境。程序直接调用仓库中的评测模块，所需第三方依赖以本目录 `requirements.txt` 为准。

默认输入为仓库随附的数据 `packages/energy-expert/dataset/PVOD/station00.csv` 和第一题的归档目录 `hw3/q1_repro/results/`。后者须含 `selection.json`、`validation_SeasonalNaive.csv`、`validation_AutoRidge.csv`、`test_comparison_forecasts.csv`、`validation_scores.csv`、`test_comparison_scores.csv`。代码会核对三个模型所有预测键、真值、窗口长度与评测边界，并复算第一题的误差。归档文件若不一致会报错。`run_info.json` 记录原始数据和这六份归档的 SHA-256，便于核对实验输入。

复核时发现原始 CSV 中 2019-01-01 01:15 有两条不同记录。与第一题归档 MASE 一致的清洗结果保留原文件内第二条记录。因此在调用原项目 `load_station()` 前，程序明确按原始行序保留重复时间戳的最后一条记录，确保不同 pandas 排序实现下的数据选择一致。其余去除缺口及完整时间网格校验沿用原流程。

可使用 `--station`、`--q1-results`、`--output` 指定其他位置。默认输出至 `hw3/q2_compare/results/`。NWP-Ridge 的训练、验证和绘图均为确定性过程，无随机抽样。第一题涉及 AutoML 搜索及绘图时的随机设置参见其复现记录。

`verify_results.py` 以本次实验的第一题 AutoRidge 配置与完整归档为复核对象，检查文件 SHA-256、输入时间网格、逐点预测值及误差、训练内超参选择、逐窗与分组结果。文件 SHA-256 按字节计算，若 Git 的换行符转换导致文件字节变化，请在数据内容与第一题配置一致的前提下，按上述顺序先运行 `compare.py` 再核验。AutoRidge 配置发生改变时需要核对等效模型公式，并重新确认报告中的结果。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| `compare.py` | 完整的训练期调参、冻结系数滚动预测、场景分类、指标计算和绘图程序 |
| `verify_results.py` | 独立复算三个模型的逐点预测、训练期调参、误差指标与天气场景，验证归档文件完整性 |
| `requirements.txt` | 实测 Python 3.11.3 环境的直接依赖及数值计算相关依赖版本 |
| `第二题分析.md` | 可直接并入实验报告的第二题正文及参考文献 |
| `汇报要点.md` | 约 1 分钟的 PPT 页面内容和口头讲稿 |
| `第二题汇报页.pptx` | 可合并至小组 PPT 的一张 16:9 幻灯片，含可编辑 MAE 表格、辐照曲线与演讲者备注 |
| `results/run_info.json` | 环境、数据分界、超参、场景阈值、最差窗口 |
| `results/tuning_scores.csv` | 91 个训练内滚动窗口的超参比较 |
| `results/validation_scores.csv`、`test_scores.csv` | 全量误差与验证集排名 |
| `results/validation_forecasts.csv`、`test_forecasts.csv` | 所有方法逐预测点原始结果 |
| `results/training_weather_reference.csv`、`test_scenarios.csv` | 训练期分位数计算依据、测试场景标签 |
| `results/scenario_scores.csv`、`test_window_scores.csv` | 场景对比表、逐窗口误差 |
| `results/lead_scores.csv` | 逐 6 小时组的误差与非零实测辐照点数。18–24 小时组无非零实测辐照点，其 `daylight_mae` 留空，属于无样本指标 |
| `results/worst_case_scores.csv`、`worst_case_points.csv` | 典型误差窗口的 MAE、RMSE、MASE、有符号偏差及逐点数值证据 |
| `results/scenario_mae.png`、`lead_mae.png`、`worst_case.png` | 结果图，可用于报告及 PPT |

## 核心结果

| 测试 MAE | SeasonalNaive | AutoRidge | NWP-Ridge |
| --- | ---: | ---: | ---: |
| 全部 32 窗 | 0.3727 | 0.3504 | **0.3266** |
| 稳定期 11 窗 | 0.1943 | **0.1727** | 0.2868 |
| 突变期 3 窗 | 0.7531 | 0.5354 | **0.3752** |

稳定场景历史功率很有价值，突变场景含天气预报的方法平均误差更低。三个模型仍会在预报偏差和天气时变导致的功率变化上产生误差，详见正文案例。天气分组使用事后实测进行诊断，实时模型选择另需预测时可用信息。

本研究属于三种预测方法的对比。模型结构与特征也存在差异，气象输入的独立贡献需要保持模型结构一致的额外对照实验。

## 复核记录

- 将提交包解压至干净的 Wanxiang 项目快照，在 Python 3.11.3 下重新执行默认命令，各结果 CSV 和 JSON 与归档逐文件一致。
- 用独立的岭回归矩阵求解复算 NWP-Ridge 的训练期调参、验证和测试预测。SeasonalNaive 按 lag-96 规则核对，AutoRidge 依据第一题归档的正则化系数与 lag-96 配置构造等效的日周期差分和一阶差分模型，验证与测试共 6,144 个 AutoRidge 预测值的最大绝对差约为 `4e-15`。
- 对验证和测试区间的实测功率及 LMD 进行扰动，NWP-Ridge 的 6,144 个预测值保持一致。将一个目标时刻的两项 NWP 辐照设为零，只有该点预测发生变化。验证、测试的每个预测窗口均通过输入时间边界核对。
- 独立核对训练期场景分位数、三类天气场景、四个时长区间的误差及典型案例，与报告中相应表格一致。

## 并入小组仓库

将整个 `hw3/q2_compare/` 目录放进小组 Fork。报告正文在 `第二题分析.md`，合并到现有报告的第二题章节即可。若组内报告已经更新，保留组员最新的其他章节。将 `第二题汇报页.pptx` 的幻灯片复制到小组完整 PPT。请在成员分工表填写实际负责人姓名及其任务，例如第二题模型实现与滚动评测、天气场景划分及误差归因。

# hw3 · 随机过程期末作业（2026随机过程24组）

- 组织：https://github.com/2026-stochastic-group24
- 上游项目：SLAI-wanxiang-automl/Wanxiang（本仓库为其 Fork）
- 截止日期：2026-12-23 17:00（推送仓库 + 邮件发助教）

## 目录

| 目录 | 内容 | 负责人 |
| --- | --- | --- |
| `q1_repro/` | 第一题：Agentic Workflow 复现（Route B + PVOD station00） | R2 |
| `q2_compare/` | 第二题：方法比较与误差分析（3 方法 × 3 场景） | R2/R3 |
| `q3_solution/` | 第三题：`solution.py`（fit/predict 接口）+ 实验 E1–E4 | R1 |
| `report/` | 实验报告（含分工、引用） | R3 |
| `slides/` | 汇报 PPT（7 分钟） | R3 |

## 运行环境

- Python ≥ 3.10，依赖见 `requirements.txt`（提交前锁定版本）
- 第三题数据 `train.csv`（6.4 MB）不入库：置于 `q3_solution/` 本地运行目录，来源为学生包 `Wanxiang_PV_Student.zip`
- 随机种子：42（所有涉及随机性的训练统一固定）

## 第三题本地自测

```bash
cd q3_solution
python run.py   # 输出 SeasonalNaive 与 solution 的本地验证 nMAE
```

基线锚点（本地验证口径）：SeasonalNaive 2.4727% / 原版岭回归 1.8383%。

## 第二题运行与独立复核

```bash
python hw3/q2_compare/compare.py          # 重跑全部实验（默认输出 q2_compare/results/）
python hw3/q2_compare/verify_results.py   # 独立复核归档数字（需先跑 compare.py，见 q2_compare/README.md 字节校验说明）
```

锁定环境 Python 3.11.3；已在 Python 3.13.5 / pandas 2.3.3 实测 compare+verify 全通过（2026-12-22 全面检查）。

## 状态（2026-12-23）

三题全部成稿入 main：实验报告（report/实验报告.pdf，定稿 v1.1：章节编号修复、补嵌 6 图、外部引用清零）、PPT（slides/光伏次日功率预测汇报.pptx，仓库版无演讲者备注）；第三题 solution.py 边界审计 20/20（锁定环境 sklearn 1.10.0 下 nMAE 锚定 1.8426）、第二题 verify 全 PASS、跨文档数字一致性核对全通过（审计脚本：q3_solution/experiments/audit_*.py）。仓库仅含提交要求的四类交付物（报告/可运行代码/依赖说明/PPT）及支撑它们的实验产物。

## 协作规范

- `main` 只进可运行版本；个人分支 `r1-solution` / `r2-repro` / `r3-report`
- 合入必须 PR + ≥1 人 review；commit 前缀 `[q1]/[q2]/[q3]/[doc]`
- 每日 22:00 检查点；12-23 13:00 仓库冻结

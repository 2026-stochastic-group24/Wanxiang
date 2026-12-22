# -*- coding: utf-8 -*-
"""汇报 PPT v1（7 分钟 8 页，设计方案 §7 大纲）。输出 slides/汇报v1.pptx"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

HERE = Path(__file__).resolve().parent          # hw3/slides
Q3 = HERE.parent / 'q3_solution' / 'experiments'
Q1 = HERE.parent / 'q1_repro' / 'results'

ACCENT = RGBColor(0x1F, 0x4E, 0x79)
GREY = RGBColor(0x59, 0x59, 0x59)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def add_slide(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.9))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title
    r.font.size = Pt(30); r.font.bold = True; r.font.color.rgb = ACCENT
    if subtitle:
        p2 = tf.add_paragraph()
        r2 = p2.add_run(); r2.text = subtitle
        r2.font.size = Pt(14); r2.font.color.rgb = GREY
    return s


def add_bullets(s, items, left=0.5, top=1.4, width=12.3, height=5.6, size=16):
    tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    first = True
    for it in items:
        lvl = 0; txt = it
        if isinstance(it, tuple):
            lvl, txt = it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = lvl
        r = p.add_run(); r.text = txt
        r.font.size = Pt(size - lvl * 2)
        p.space_after = Pt(6)
    return tb


def add_pic(s, path, left, top, width=None, height=None):
    kw = {}
    if width: kw['width'] = Inches(width)
    if height: kw['height'] = Inches(height)
    s.shapes.add_picture(str(path), Inches(left), Inches(top), **kw)


def add_table(s, rows, left, top, width, height, size=12, col0_bold=True):
    shp = s.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top),
                             Inches(width), Inches(height))
    tbl = shp.table
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = tbl.cell(i, j)
            c.text = str(v)
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size)
                    if i == 0:
                        r.font.bold = True
    return tbl

# ---- S1 封面 ----
s = prs.slides.add_slide(BLANK)
tb = s.shapes.add_textbox(Inches(1), Inches(2.2), Inches(11.3), Inches(3))
tf = tb.text_frame
for txt, sz, bold, col in [
    ('随机过程期末作业 · 万象光伏次日功率预测', 36, True, ACCENT),
    ('复现 → 比较 → 自主研究：ens3 集成算法', 20, False, GREY),
    ('2026随机过程24组 ｜ Lucas · 成员B · 成员C', 16, False, None),
    ('github.com/2026-stochastic-group24/Wanxiang', 14, False, GREY)]:
    p = tf.add_paragraph() if tf.paragraphs[0].runs else tf.paragraphs[0]
    r = p.add_run(); r.text = txt
    r.font.size = Pt(sz); r.font.bold = bold
    if col: r.font.color.rgb = col
    p.space_after = Pt(14)

# ---- S2 任务与数据 ----
s = add_slide('任务与数据', '三题递进：复现工作流 → 方法比较 → 自主研究（盲测计分）')
add_bullets(s, [
    '数据：A/B/C 三站（容量 8/15/25 MW）× 2025 全年 × 96 点/天 = 105,120 行',
    '设定：天气隐状态由参数未知 HMM 按日演变、不可观测；不要求还原生成模型',
    '第三题任务：7 天历史 + 次日 NWP 预报 → 一次性预测次日 96 点功率',
    (1, '可用：nwp_ghi / nwp_temp（预报，预测日前可得）；lmd_* 与 power 仅历史'),
    '评分：每站全点等权（含夜间）→ MAE/容量 → 三站 nMAE 算术平均',
    '基线锚点（本地 12 样本）：SeasonalNaive 2.4727% ｜ 原版岭回归 1.8383%',
    '预勘察（recon.py）：F1 残差-温度相关 −0.74（实测口径）；F2 高辐照效率饱和；F3 NWP 日均偏差 lag-1 自相关≈0；F4 夜间功率≈0',
])

# ---- S3 第一题 ----
s = add_slide('第一题 · Agentic Workflow 复现（Route B / energy-expert / PVOD）',
              '三段式决策链：训练集内调参（Optuna 91 窗）→ 验证集选型（MAE 排名 top-2）→ 测试集冻结评估')
add_bullets(s, [
    '验证集排名：① AutoRidge MAE 0.4993 ② SeasonalNaive 0.5082（集成权重 0.504/0.496）',
    '测试集（32 origins × 96 点）：AutoRidge MAE 0.3504 < SeasonalNaive 0.3727；集成无增益（F-c）',
    '关键发现 F-a：中选配置 uses_future_covariates=false —— NWP 气象预报完全没被用上',
    (1, '→ 第二题切入点（协变量版模型）；→ 第三题：自己把气象信息吃干榨净'),
    '环境：Python 3.13.5 venv 最小依赖（未装 torch 也能跑），复现记录+锁版本已入库',
], width=6.2, size=13)
add_pic(s, Q1 / 'test_windows.png', 6.9, 1.5, height=5.6)

# ---- S4 第二题 ----
s = add_slide('第二题 · 方法比较与误差分析', '统一划分/窗口/指标（沿用第一题 60/20/20，h=step=96）；场景阈值取训练期分位数 P25/P90')
add_bullets(s, [
    '方法：M1 SeasonalNaive ｜ M2 AutoRidge（第一题产物）｜ M3 NWP-Ridge（手工气象特征：辐照非线性+温度/时刻交互，α=100 内层 91 窗选定）',
    '整体（测试集 MAE）：**M3 0.3266** < M2 0.3504 < M1 0.3727 —— M3 三项指标全胜，验证集排名同样第一',
    'S1 稳定期（11 窗）：AutoRidge 最优 0.1727，M3 反而 0.2868 —— 天气持续时历史自相关够用',
    'S2 突变期（3 窗）：M3 0.3752 vs SN 0.7531（降 50%）；SN 误差达稳定期 3.88 倍 —— 气象预报是突变期唯一增量信息',
    'S3 时长维度：6–12h 为误差集中段；18–24h 全夜间点误差≈0 属数据性质（F-e，不作模型能力解读）',
    '最差窗归因（06-06，S2）：历史模型延续前窗低功率而低估峰值；M3 受 NWP 时序刻画偏差传导（峰值晚 1.5h，窗内相关仅 0.388）',
    '局限：S2 仅 3 窗且全为辐照上升段；场景标签用实测辐照事后分组 —— 结论为样本内描述性比较',
    '→ 第三题动机：气象信息的价值随天气状态改变；需研究隐状态下的信息融合',
], size=13)

# ---- S5 第三题·问题与假设 ----
s = add_slide('第三题 · 研究问题与假设',
              '隐状态不可观测时，"物理映射精细化" vs "近期历史校正" 对次日 nMAE 的贡献各有多大？')
add_bullets(s, [
    'H1 温度项+非线性效率显著降 nMAE（依据 F1）；预期夏季增益 > 冬季',
    'H2 近期偏差校正仅在"状态持续"时有效、"切换"时有害 → 需门控（依据 F3，可证伪）',
    'H3（可选）HMM 状态条件化优于单一全局模型 —— 时间预算不足，砍',
    '右图：F1 的 −0.74 是实测口径；nwp 口径衰减到 −0.1~−0.2（预报偏差 std≈108 W/m² 稀释）',
    'F3：日均偏差自相关≈0 → 无条件校正注定失败，H2 是可证伪假设',
], width=5.9, size=13)
add_pic(s, Q3 / 'evidence_f1_f3.png', 6.6, 1.7, width=6.4)

# ---- S6 第三题·算法 ----
s = add_slide('第三题 · 算法：ens3 三模型等权集成（冻结版）',
              'ratio = mean(M1, M2, M3)（仅日间）；夜间置0 → clip → 异常回退 SeasonalNaive（L4 兜底）')
add_bullets(s, [
    'M1 ridge0：过原点线性 ratio ~ nwp_ghi（原版基线方法，线性/全局）',
    'M2 bmedian：16 箱等频分箱中位数映射（非线性效率饱和 F2；MAE 口径中位数>均值）',
    'M3 gbm：HistGBR loss=absolute_error，特征 [nwp_ghi, nwp_temp, sin/cos 时刻]（温度×时段交互）',
    '分层设计 L0–L4 各层 = 一个消融开关；L2 门控偏差校正实现后经 E3 检验移除（见下页）',
    '调参纪律（防泄漏）：选型/超参只用内层 CV（1–9月拟合，10-01..11-29 每日滚动 53 窗/站，11月子窗作冬季代理）',
    (1, 'GBM 超参内层网格冻结：iter=300, lr=0.06, leaves=8, min_leaf=200, seed=42'),
    (1, '外层 12 样本冻结后只报告一次、不回调（§4.4 纪律）'),
    '选型关键：gbm 内层第一但外层 12 月翻车（C 站 2.22）；ridge 反之 → 等权集成对冲季节迁移风险',
], size=14)

# ---- S7 第三题·结果 ----
s = add_slide('第三题 · 结果：E1 消融 / E3 证伪 H2 / E4 失败案例')
add_table(s, [
    ['方法', '内层全窗', '内层11月', '外层12样本'],
    ['SeasonalNaive', '3.850', '3.239', '2.473'],
    ['ridge0（原版）', '2.743', '2.696', '1.839'],
    ['bmedian (L0)', '2.478', '2.417', '1.889'],
    ['gbm (L1b)', '2.434', '2.319', '1.985'],
    ['ens3（最终）', '2.503', '2.425', '1.843'],
    ['ens3+L2', '2.518', '2.428', '1.892'],
], 0.4, 1.35, 4.6, 3.2, size=11)
add_bullets(s, [
    'E3（159 窗）：L2 整体有害 Δ=+0.015pp，收益窗仅 20.8%',
    (1, '持续组（低CV）Δ=+0.056pp —— 与 H2 预期相反；切换组门控自动关闭 Δ=0'),
    (1, '→ H2 证伪：NWP 偏差近独立，历史校正不可用（预案内合格结论）'),
    'E2 三季滚动：ens3−ridge 全负（春−0.59/夏−0.24/秋−0.36pp）；gbm−ridge 春最大（−0.80）、夏最小（−0.26）→ H1 季节预期未兑现，增益主要来自非线性映射',
    'E4：最差样本 A01（12-07）= NWP 系统性低估 107 W/m²（晴报成阴）+ 状态切换期 → 不可约误差主导',
], 5.2, 1.35, 7.6, 3.3, size=12)
add_pic(s, Q3 / 'e4_worst_A01.png', 4.9, 4.65, height=2.7)

# ---- S8 结论与分工 ----
s = add_slide('结论 · 适用范围 · 分工')
add_bullets(s, [
    '结论1：nwp 口径下，非线性效率映射 + GBM 隐式温度/时段交互是可靠增益（内层 −0.27pp vs 线性基线）；显式参数化温度项收益有限 —— F1 强信号是实测口径现象',
    '结论2：近期历史校正不可用（H2 证伪，含门控版）：该数据生成机制下 NWP 偏差近独立同分布',
    '结论3：误差主导项是 NWP 预报偏差（std≈108 W/m²）而非映射形式；等权异质集成是低成本稳健对冲',
    '局限：外层仅 12 样本；E2 表明结论三季稳健；盲测为冬季 36 样本，分布或有差异（无日期硬编码 + L4 兜底）',
    '分工：R1 Lucas（方案/第三题算法与实验/第一题先行打通）｜ R2 成员B（第一题补充/第二题跑数/E2 脚本）｜ R3 成员C（第二题分析/E4 图注/统稿/PPT）',
    '合规：盲测自查九项全过（run.py MD5 一致、CLI 文件夹模式模拟通过、无文件/网络读取、种子固定）',
], size=14)

out = HERE / '汇报v1.pptx'
prs.save(out)
print('saved', out)

# -*- coding: utf-8 -*-
"""PPT v2 第二部分：10 页幻灯片。运行本文件生成 汇报v2.pptx。"""
from ppt_v2_part1 import *   # 设计系统与助手

# ============ S1 封面 ============
s = prs.slides.add_slide(BLANK)
PAGE[0] += 1
rect(s, 0, 0, 13.333, 0.18, NAVY)
rect(s, 0, 7.32, 13.333, 0.18, ORANGE)
text(s, 1.0, 1.05, 11.3, 0.4, [('随机过程期末作业 · 2026随机过程24组', 15, True, ORANGE)])
text(s, 1.0, 1.5, 11.5, 1.9, [
    ('光伏次日功率预测：', 40, True, DARK),
    ('从复现工作流到 ens3 集成算法', 40, True, NAVY),
])
pic(s, Q3 / 'cover_art.png', 1.0, 3.55, w=7.3)
text(s, 8.7, 3.7, 3.8, 2.6, [
    ('Lucas · 成员B · 成员C', 15, True, DARK),
    ('', 8, False, GRAY),
    ('github.com/', 12, False, GRAY),
    ('2026-stochastic-group24', 13, True, NAVY),
    ('/Wanxiang', 13, True, NAVY),
    ('', 8, False, GRAY),
    ('外层验证 nMAE 1.843%', 13, False, TEAL),
    ('内层 CV 较基线 −0.24pp', 13, False, TEAL),
])

# ============ S2 任务总览 ============
s = base('任务总览', '三步递进：复现 → 比较 → 自主研究')
steps = [('第一题 · 复现', 'Agentic Workflow 三段式\nRoute B · PVOD station00', TEAL),
         ('第二题 · 比较', '3 方法 × 3 天气场景\n气象预报值多少误差？', NAVY),
         ('第三题 · 研究', 'HMM 隐状态下 7天历史+NWP\n→ 次日 96 点 · 盲测计分', ORANGE)]
for i, (t, d, c) in enumerate(steps):
    x = 0.7 + i * 4.35
    rect(s, x, 1.9, 3.7, 1.95, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(s, x, 1.9, 3.7, 0.14, c)
    text(s, x + 0.25, 2.2, 3.2, 0.4, [(t, 17, True, c)])
    text(s, x + 0.25, 2.72, 3.3, 1.0, [(ln, 12, False, DARK) for ln in d.split('\n')])
    if i < 2:
        ar = rect(s, x + 3.78, 2.62, 0.5, 0.5, GRAY, shape=MSO_SHAPE.CHEVRON)
facts = [('3 场站', '容量 8 / 15 / 25 MW'), ('105,120 行', '2025 全年 · 15 分钟分辨率'),
         ('HMM 隐状态', '按日演变 · 不可观测'), ('评分 nMAE', 'MAE÷容量 · 三站平均')]
for i, (n, c) in enumerate(facts):
    x = 0.7 + i * 3.13
    rect(s, x, 4.5, 2.85, 1.5, WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=NAVY)
    text(s, x + 0.15, 4.72, 2.55, 0.5, [(n, 18, True, NAVY)], align=PP_ALIGN.CENTER)
    text(s, x + 0.15, 5.3, 2.55, 0.5, [(c, 11, False, GRAY)], align=PP_ALIGN.CENTER)
text(s, 0.7, 6.35, 12, 0.4, [('基线锚点：SeasonalNaive 2.4727% · 原版岭回归 1.8383%（第三题本地 12 样本口径）', 12, False, GRAY)])

# ============ S3 第一题 ============
s = base('第一题 · 复现', '复现成功——但赢家 AutoRidge 根本没用天气', TEAL)
flow = [('① 训练集调参', 'Optuna · 91 个内层滚动窗\nalpha≈4.56 · lag=96'),
        ('② 验证集选型', 'MAE 排名取 top-2\nAutoRidge 0.4993 胜出'),
        ('③ 测试集评估', '模型冻结 · 32 origins\n输出误差与对比图')]
for i, (t, d) in enumerate(flow):
    y = 1.75 + i * 1.28
    rect(s, 0.7, y, 3.1, 1.05, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, 0.9, y + 0.1, 2.8, 0.35, [(t, 14, True, TEAL)])
    text(s, 0.9, y + 0.47, 2.8, 0.55, [(ln, 10.5, False, DARK) for ln in d.split('\n')])
    if i < 2:
        rect(s, 2.05, y + 1.07, 0.4, 0.2, GRAY, shape=MSO_SHAPE.DOWN_ARROW)
stat_card(s, 4.1, 1.75, 4.3, 1.15, '0.3504  vs  0.3727', '测试集 MAE：AutoRidge 胜 SeasonalNaive（验证集 0.4993 vs 0.5082）', TEAL, num_size=20)
rect(s, 4.1, 3.1, 4.3, 3.55, RGBColor(0xFD, 0xF0, 0xE5), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 4.35, 3.3, 3.85, 3.2, [
    ('关键发现 F-a', 15, True, ORANGE),
    ('中选配置', 12.5, False, DARK),
    ('uses_future_covariates = false', 13.5, True, DARK),
    ('气象预报完全没被用上，纯 lag-96 自回归即胜出', 12.5, False, DARK),
    ('', 6, False, GRAY),
    ('→ 第二题切入点：把 NWP 吃进模型', 12.5, True, TEAL),
    ('→ 第三题：自己把气象信息吃干榨净', 12.5, True, ORANGE)])
rect(s, 8.6, 1.75, 4.2, 4.9, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
pic(s, Q1 / 'test_windows.png', 8.8, 1.95, h=4.5)
text(s, 8.6, 6.35, 4.2, 0.4, [('5 个测试窗口：实测 vs 两法预测', 10.5, False, GRAY)], align=PP_ALIGN.CENTER)

# ============ S4 第二题 ============
s = base('第二题 · 方法比较', '气象信息的价值，取决于天气稳不稳', NAVY)
rect(s, 0.7, 1.8, 7.3, 4.5, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
pic(s, Q3 / 'q2_scenario.png', 0.95, 1.98, w=6.85)
stat_card(s, 8.3, 1.8, 4.35, 1.32, 'M3 NWP-Ridge 全场最优', '测试 MAE 0.3266 · 较 AutoRidge −6.8%', ORANGE, num_size=17)
stat_card(s, 8.3, 3.3, 4.35, 1.32, 'S1 稳定期反而输', 'AutoRidge 0.173 最优 · 天气持续时历史自相关够用', TEAL, num_size=17)
stat_card(s, 8.3, 4.8, 4.35, 1.32, 'S2 突变期赢 50%', 'M3 0.375 vs SeasonalNaive 0.753 · 预报是唯一增量信息', NAVY, num_size=17)
text(s, 0.7, 6.5, 12, 0.4, [('局限如实披露：S2 仅 3 窗且全为辐照上升段 · 场景标签为实测辐照事后分组 · 结论为样本内描述性比较', 11.5, False, GRAY)])

# ============ S5 第三题·问题 ============
s = base('第三题 · 研究问题', '先破除一个幻觉：−0.74 是"实测口径"的假象', ORANGE)
rect(s, 0.7, 1.75, 7.75, 4.0, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
pic(s, Q3 / 'evidence_f1_f3.png', 0.9, 1.95, w=7.35)
text(s, 0.7, 5.9, 7.7, 0.9, [('左：残差-温度相关用实测(lmd)拟合是 −0.74，换成预测时可用的预报(nwp)口径只剩 −0.1~−0.2；右：NWP 日均偏差 lag-1 自相关≈0（F3）', 11.5, False, GRAY)])
qx = 8.75
chip(s, qx, 1.75, 3.9, 0.85, 'H1 温度项+非线性映射有效？', fg=WHITE, bg=NAVY, size=13, bold=True)
chip(s, qx, 2.75, 3.9, 0.85, 'H2 近期历史校正仅"状态持续"时有效？', fg=WHITE, bg=TEAL, size=12.5, bold=True)
rect(s, qx, 3.85, 3.9, 1.3, RGBColor(0xFD, 0xF0, 0xE5), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, qx + 0.2, 4.0, 3.5, 1.0, [
    ('误差主导项', 12, True, ORANGE),
    ('GHI 预报偏差 std≈108 W/m²', 15, True, DARK),
    ('而非映射形式本身', 12, False, GRAY)])
rect(s, qx, 5.35, 3.9, 1.3, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, qx + 0.2, 5.5, 3.5, 1.0, [
    ('研究问题', 12, True, NAVY),
    ('隐状态不可观测时，两类信息对次日 96 点 nMAE 的贡献各有多大？', 11.5, False, DARK)])

# ============ S6 第三题·算法 ============
s = base('第三题 · 算法', 'ens3：三个异质模型等权平均 + 输出保障', ORANGE)
chip(s, 0.7, 1.85, 2.1, 1.0, '输入\nnwp_ghi · nwp_temp\n时刻 sin/cos', fg=DARK, bg=LIGHT, size=11.5)
ms = [('M1 · ridge0', '过原点线性\n（原版基线方法）', TEAL),
      ('M2 · bmedian', '16 箱等频分箱\n中位数映射', NAVY),
      ('M3 · GBM', '分位数回归\n温度×时段交互', ORANGE)]
for i, (t, d, c) in enumerate(ms):
    y = 1.62 + i * 1.28
    rect(s, 3.35, y, 3.3, 1.1, WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=c)
    text(s, 3.55, y + 0.1, 3.0, 0.35, [(t, 13.5, True, c)])
    text(s, 3.55, y + 0.47, 3.0, 0.6, [(ln, 10.5, False, DARK) for ln in d.split('\n')])
    rect(s, 2.85, y + 0.42, 0.45, 0.26, GRAY, shape=MSO_SHAPE.RIGHT_ARROW)
rect(s, 7.05, 2.75, 0.9, 0.9, NAVY, shape=MSO_SHAPE.OVAL)
text(s, 7.05, 2.75, 0.9, 0.9, [('÷3', 18, True, WHITE)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
for i in range(3):
    y = 1.62 + i * 1.28
    rect(s, 6.7, y + 0.42, 0.35, 0.26, GRAY, shape=MSO_SHAPE.RIGHT_ARROW)
rect(s, 8.25, 2.35, 2.5, 1.7, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 8.45, 2.5, 2.2, 1.5, [
    ('L4 输出保障', 13.5, True, NAVY),
    ('夜间(≤2W/m²)置 0', 11, False, DARK),
    ('clip [0, capacity]', 11, False, DARK),
    ('异常→SeasonalNaive', 11, False, DARK)])
rect(s, 7.95, 3.07, 0.32, 0.26, GRAY, shape=MSO_SHAPE.RIGHT_ARROW)
chip(s, 11.05, 2.75, 1.75, 0.9, '96 点\n功率输出', fg=WHITE, bg=ORANGE, size=13, bold=True)
rect(s, 10.75, 3.07, 0.32, 0.26, GRAY, shape=MSO_SHAPE.RIGHT_ARROW)
rect(s, 0.7, 5.5, 6.1, 1.35, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 0.9, 5.62, 5.7, 1.15, [
    ('防泄漏调参纪律', 12.5, True, NAVY),
    ('选型/超参只用内层 CV（53 窗/站 + 11月冬季代理窗）', 11, False, DARK),
    ('GBM 超参冻结 seed=42 · 外层 12 样本只报告一次、不回调', 11, False, DARK)])
rect(s, 7.0, 5.5, 5.8, 1.35, RGBColor(0xF7, 0xEB, 0xEA), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 7.2, 5.62, 5.4, 1.15, [
    ('L2 近期偏差校正 —— 实现后经 E3 检验证伪，移除', 12.5, True, RED),
    ('历史状态特征（近3日效率比/清晴比CV）同样无增益', 11, False, DARK)])

# ============ S7 第三题·结果 ============
s = base('第三题 · 结果', '内层 CV 大胜基线；H2 被干净利落地证伪', ORANGE)
rows = [('方法', '内层全窗', '内层11月', '外层12样本'),
        ('SeasonalNaive', '3.850', '3.239', '2.473'),
        ('ridge0（原版基线）', '2.743', '2.696', '1.839'),
        ('bmedian (L0)', '2.478', '2.417', '1.889'),
        ('gbm (L1b)', '2.434', '2.319', '1.985'),
        ('ens3（最终）', '2.503', '2.425', '1.843'),
        ('ens3 + L2', '2.518', '2.428', '1.892')]
tbl = s.shapes.add_table(7, 4, Inches(0.7), Inches(1.8), Inches(5.9), Inches(3.3)).table
tbl.columns[0].width = Inches(2.3)
for c in (1, 2, 3):
    tbl.columns[c].width = Inches(1.2)
for i, row in enumerate(rows):
    for j, v in enumerate(row):
        tbl.cell(i, j).text = v
style_table(tbl, size=12, best_col=3, best_rows=(5,))
text(s, 0.7, 5.25, 5.9, 0.6, [('nMAE %，越低越好。内层=53窗/站每日滚动；外层=run.py 官方口径 12 样本（n 小噪声大）', 10.5, False, GRAY)])
qx = 7.0
rect(s, qx, 1.8, 5.8, 2.3, RGBColor(0xF7, 0xEB, 0xEA), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, qx + 0.25, 1.95, 5.3, 2.0, [
    ('E3 · L2 门控校正（159 窗）→ H2 证伪', 14, True, RED),
    ('整体 Δ = +0.015pp（有害）· 收益窗仅 20.8%', 12.5, False, DARK),
    ('"持续组" Δ = +0.056pp —— 与预期完全相反', 12.5, False, DARK),
    ('切换组门控 g→0 自动关闭（Δ=0，机制正常）', 12.5, False, DARK)])
rect(s, qx, 4.3, 5.8, 1.55, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, qx + 0.25, 4.45, 5.3, 1.3, [
    ('E2 · 三季滚动（每窗独立 fit 无泄漏）', 14, True, NAVY),
    ('ens3−ridge 三季全负：春 −0.59 / 夏 −0.24 / 秋 −0.36pp', 12.5, False, DARK),
    ('H1 季节预期未兑现：增益春最大、夏最小 → 非线性映射主导', 11.5, False, GRAY)])
rect(s, qx, 6.05, 5.8, 0.8, RGBColor(0xFD, 0xF0, 0xE5), shape=MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, qx + 0.25, 6.18, 5.4, 0.55, [[('选型披露：', 12, True, ORANGE),
     ('gbm 内层第一但外层 C 站翻车 → ens3 买尾部保险', 12, False, DARK)]])

# ============ S8 第三题·失败案例 ============
s = base('第三题 · 失败案例 (E4)', '最差的一天，是预报自己崩掉的一天', ORANGE)
rect(s, 0.7, 1.75, 7.9, 5.0, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
pic(s, Q3 / 'e4_worst_A01.png', 1.55, 1.95, h=4.6)
qx = 8.95
stat_card(s, qx, 1.75, 3.7, 1.15, 'A01 · 12-07', '最差样本 ens3 3.664% · 模型分歧也最大', RED, num_size=19)
chips = [('GHI 预报系统性低估 107 W/m²', '晴天报成阴天 → 全部基于 nwp 的映射必然低估'),
         ('近 3 日清晴比 CV = 0.191', '状态切换期 · 历史校正与门控双双失效'),
         ('最差三样本同在 12-07', 'A01/B01/C01 —— 不可约误差主导，非模型缺陷')]
for i, (t, d) in enumerate(chips):
    y = 3.1 + i * 1.25
    rect(s, qx, y, 3.7, 1.08, WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=ORANGE)
    text(s, qx + 0.18, y + 0.1, 3.35, 0.4, [(t, 12, True, DARK)])
    text(s, qx + 0.18, y + 0.52, 3.35, 0.5, [(d, 10.5, False, GRAY)])

# ============ S9 结论 ============
s = base('结论', '三条结论，一条纪律', NAVY)
concl = [('1', '非线性映射 + GBM 隐式交互是可靠增益', '内层 −0.27pp vs 线性基线，三季稳健；显式温度项收益有限，机理归因需谨慎', TEAL),
         ('2', '近期历史校正不可用（H2 证伪）', 'NWP 偏差近独立同分布 —— 门控也救不回来；证伪同样是合格结论', RED),
         ('3', '误差主导项是预报偏差，集成是低成本对冲', 'std≈108 W/m²；等权异质集成对冲单模型季节迁移风险（gbm 外层翻车为鉴）', NAVY)]
for i, (n, t, d, c) in enumerate(concl):
    y = 1.75 + i * 1.42
    rect(s, 0.7, y, 8.6, 1.25, LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(s, 0.95, y + 0.28, 0.7, 0.7, c, shape=MSO_SHAPE.OVAL)
    text(s, 0.95, y + 0.28, 0.7, 0.7, [(n, 22, True, WHITE)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 1.9, y + 0.14, 7.2, 0.4, [(t, 15, True, DARK)])
    text(s, 1.9, y + 0.6, 7.2, 0.6, [(d, 11.5, False, GRAY)])
rect(s, 9.6, 1.75, 3.2, 4.24, WHITE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=NAVY)
text(s, 9.85, 1.95, 2.7, 3.9, [
    ('盲测合规', 14, True, NAVY),
    ('边界审计 20/20', 12, False, DARK),
    ('run.py MD5 一致', 12, False, DARK),
    ('CLI 文件夹模式模拟通过', 12, False, DARK),
    ('无文件/网络读取', 12, False, DARK),
    ('无日期硬编码', 12, False, DARK),
    ('seed=42 全程可复现', 12, False, DARK),
    ('', 6, False, GRAY),
    ('局限', 14, True, ORANGE),
    ('外层仅 12 样本', 12, False, DARK),
    ('盲测分布或有差异', 12, False, DARK)])
text(s, 0.7, 6.35, 12, 0.45, [('纪律：所有选型只信内层 CV；外层数字冻结后只报告一次、从未回调 —— 报告 v0.6 全文可查', 12.5, True, TEAL)])

# ============ S10 分工 ============
s = base('分工与仓库', '每一行代码都有名字', NAVY)
rows = [('成员', '角色', '交付'),
        ('Lucas', 'R1 算法主程', '方案设计 · 第三题算法与全部实验 · 审计 · PPT · 第一题先行打通'),
        ('成员B', 'R2 复现与评测', '第二题全部（compare/verify · 场景与误差分析 · PR #1）'),
        ('成员C', 'R3 分析与文稿', '报告终审 · PPT 美化（E4 分析与 PPT v1/v2 暂由 R1 代做）')]
tbl = s.shapes.add_table(4, 3, Inches(0.7), Inches(1.85), Inches(12.0), Inches(2.6)).table
tbl.columns[0].width = Inches(1.6); tbl.columns[1].width = Inches(2.4); tbl.columns[2].width = Inches(8.0)
for i, row in enumerate(rows):
    for j, v in enumerate(row):
        tbl.cell(i, j).text = v
style_table(tbl, size=13)
chip(s, 0.7, 5.0, 5.9, 1.0, '仓库 · github.com/2026-stochastic-group24/Wanxiang\n5 个 PR 全记录 · 每步可追溯', fg=NAVY, bg=LIGHT, size=13, bold=True)
chip(s, 6.8, 5.0, 5.9, 1.0, '复现 · requirements 锁版本 + 审计脚本入库\npython run.py → 1.8426% 可复现', fg=TEAL, bg=LIGHT, size=13, bold=True)
text(s, 0.7, 6.35, 12, 0.5, [('谢谢 · 欢迎提问', 20, True, NAVY)], align=PP_ALIGN.CENTER)

out = HERE / '汇报v2.pptx'
prs.save(out)
print('saved', out)

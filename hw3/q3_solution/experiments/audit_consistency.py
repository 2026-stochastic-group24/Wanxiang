# -*- coding: utf-8 -*-
"""跨文档数字一致性核对：csv 归档 vs 实验记录.md vs 实验报告.md vs PPT 文本。"""
import re
from pathlib import Path
import pandas as pd
import numpy as np

repo = Path(r"C:\Users\p'c\.openclaw\workspace\hw3-random\Wanxiang\hw3")
work = Path(r"C:\Users\p'c\.openclaw\workspace\hw3-random\q3_solution\experiments")

fails = []
def check(name, cond, detail=''):
    if not cond:
        fails.append(name)
    print(f"{'OK ' if cond else '!!MISMATCH'} {name} {detail}")

# ---- E1: csv vs 报告表格 ----
e1 = pd.read_csv(work / 'e1_final_table.csv')
report = (repo / 'report' / '实验报告.md').read_text(encoding='utf-8')
rec = (repo / 'q3_solution' / '实验记录.md').read_text(encoding='utf-8')
for _, r in e1.iterrows():
    m = r.model if r.model != 'ens3_L2' else 'ens3+L2'
    for col, key in [('inner_full', None), ('inner_nov', None), ('outer12', None)]:
        v = f'{r[col]:.4f}'
        check(f'E1 {m} {col}={v} 在报告', v in report, '' if v in report else '(报告缺失)')
        check(f'E1 {m} {col}={v} 在实验记录', v in rec or f'{r[col]:.3f}' in rec)

# ---- E2: 从 csv 重算 vs 实验记录表 ----
e2 = pd.read_csv(work / 'e2_seasonal_results.csv')
piv = e2.pivot_table(index=['season', 'model'], columns='site', values='nmae', aggfunc='mean')
for (season, model), row in piv.iterrows():
    for site in 'ABC':
        v3 = f'{row[site]:.3f}'
        check(f'E2 {season}/{model}/{site}={v3}', v3 in rec)
# 差值结论
g = e2[e2.model == 'gbm'].groupby(['season', 'window', 'site']).nmae.mean()
r = e2[e2.model == 'ridge0'].groupby(['season', 'window', 'site']).nmae.mean()
ens = e2[e2.model == 'ens3'].groupby(['season', 'window', 'site']).nmae.mean()
d_gr = (g - r).groupby('season').mean()
d_er = (ens - r).groupby('season').mean()
print('  gbm-ridge:', d_gr.round(4).to_dict())
print('  ens3-ridge:', d_er.round(4).to_dict())
seasons = list(d_er.index)
for claim, ser in [('ens3−ridge 三季全负', d_er), ('gbm−ridge 三季均负', d_gr)]:
    check(claim, (ser < 0).all(), str(ser.round(4).to_dict()))
check('gbm−ridge 春季最大（H1季节预期未兑现）', d_gr.abs().idxmax() == '春', f'argmax={d_gr.abs().idxmax()}')

# ---- E3: csv vs 声称数字 ----
e3 = pd.read_csv(work / 'e3_l2_results.csv')
q1, q2 = e3.cv.quantile([1/3, 2/3])
grp_persist = e3[e3.cv <= q1]
delta_all = e3.delta.mean()
delta_p = grp_persist.delta.mean()
check('E3 整体Δ=+0.015', abs(delta_all - 0.0149) < 0.001, f'{delta_all:+.4f}')
check('E3 持续组Δ=+0.056', abs(delta_p - 0.056) < 0.001, f'{delta_p:+.4f}')
check('E3 收益窗20.8%', abs((e3.delta < 0).mean()*100 - 20.8) < 0.15, f'{(e3.delta<0).mean()*100:.1f}%')
check('E3 n=159', len(e3) == 159, f'{len(e3)}')

# ---- Q1/Q2 锚点 vs 报告 ----
for v, where in [('2.4727', report), ('1.8383', report), ('0.3504', report), ('0.3727', report),
                 ('0.4993', report), ('0.5082', report), ('0.3266', report), ('0.1727', report),
                 ('0.2868', report), ('0.3752', report), ('0.7531', report)]:
    check(f'锚点 {v} 在报告', v in where)
run_info = pd.read_json(repo / 'q2_compare' / 'results' / 'run_info.json', typ='series')
check('Q2 selected_alpha=100', run_info['selected_alpha'] == 100.0)
check('Q2 阈值 P25=0.088165', abs(run_info['stable_cv_p25'] - 0.088165) < 1e-5)

# ---- PPT 文本抽查 ----
from pptx import Presentation
prs = Presentation(repo / 'slides' / '汇报v2.pptx')
texts = []
for s in prs.slides:
    for sh in s.shapes:
        if sh.has_text_frame:
            texts.append(sh.text_frame.text)
        if getattr(sh, 'has_table', False) and sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells:
                    texts.append(cell.text)
alltext = '\n'.join(texts)
for v in ['1.843', '2.4727', '1.8383', '2.503', '2.425', '0.3266', '0.3504', '0.3727',
          '0.173', '0.375', '0.753', '+0.015', '20.8%', '107 W/m']:   # PPT 用 3 位小数口径
    check(f'PPT 含 {v}', v in alltext)

print(f'\n== 一致性核对: {"全部通过" if not fails else f"{len(fails)} 处不一致: {fails}"}')

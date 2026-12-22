# -*- coding: utf-8 -*-
"""E2 表格重建（正确季节标签）+ 差值结论，输出 markdown 行。"""
import pandas as pd
from pathlib import Path

p = Path(__file__).parent / 'e2_seasonal_results.csv'
e2 = pd.read_csv(p)
piv = e2.pivot_table(index=['season', 'model'], columns='site', values='nmae', aggfunc='mean')
piv['avg'] = piv.mean(axis=1)
for season in ['春', '夏', '秋']:
    for model in ['SeasonalNaive', 'ridge0', 'gbm', 'ens3']:
        r = piv.loc[(season, model)]
        print(f'| {season} | {model} | {r["A"]:.3f} | {r["B"]:.3f} | {r["C"]:.3f} | {r["avg"]:.3f} |')

ens = e2[e2.model == 'ens3'].groupby(['season', 'window', 'site']).nmae.mean()
rid = e2[e2.model == 'ridge0'].groupby(['season', 'window', 'site']).nmae.mean()
gb = e2[e2.model == 'gbm'].groupby(['season', 'window', 'site']).nmae.mean()
print('ens3-ridge:', (ens - rid).groupby('season').mean().round(4).to_dict())
print('gbm-ridge:', (gb - rid).groupby('season').mean().round(4).to_dict())
print('gbm-ridge 夏 per-site:', (gb - rid).loc['夏'].round(4).to_dict())
print('ens3-gbm:', (ens - gb).groupby('season').mean().round(4).to_dict())

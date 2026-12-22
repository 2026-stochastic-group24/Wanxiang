# -*- coding: utf-8 -*-
"""PPT v2 素材图：cover_art.png（封面曲线）+ q2_scenario.png（重绘场景对比）。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solution as S

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

root = Path(__file__).resolve().parents[1]
out = Path(__file__).parent
NAVY, ORANGE, TEAL, GRAY = '#1F4E79', '#ED7D31', '#138477', '#595959'

# ---------- 封面艺术图：A 站 12-15 样本（A02，误差最小的一天） ----------
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
cutoff = train.time.min() + pd.Timedelta(days=int(365 - 32))
tr = train[train.time < cutoff]
models = S.fit(tr.copy())

dA = train[train.site == 'A']
# 12-15 那天
day = dA[(dA.time >= '2025-12-15') & (dA.time < '2025-12-16')]
hist = dA[(dA.time >= '2025-12-08') & (dA.time < '2025-12-15')]
fc = day[['site', 'time', 'capacity_mw', 'nwp_ghi', 'nwp_temp']]
pred = S.predict(models, hist.copy(), fc.copy())

fig, ax = plt.subplots(figsize=(9.2, 3.4), dpi=160)
h = fc.time.dt.hour + fc.time.dt.minute / 60
ax.fill_between(h, day.power_mw, alpha=0.14, color=NAVY)
ax.plot(h, day.power_mw, color=NAVY, lw=2.6, label='实测功率')
ax.plot(h, pred, color=ORANGE, lw=2.2, ls='--', label='ens3 预测')
ax.set_xlim(0, 24); ax.set_ylim(0, day.power_mw.max() * 1.25)
ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
ax.spines[['top', 'right']].set_visible(False)
ax.spines[['left', 'bottom']].set_color(GRAY)
ax.tick_params(colors=GRAY, labelsize=10)
ax.set_ylabel('MW', color=GRAY, fontsize=11)
ax.legend(frameon=False, fontsize=11, loc='upper left')
ax.set_title('A 站 2025-12-15 · 外层 12 样本中最好的一天（nMAE 0.26%）',
             color=GRAY, fontsize=11, loc='left', pad=10)
fig.tight_layout()
fig.savefig(out / 'cover_art.png', transparent=False, facecolor='white')
plt.close(fig)
print('saved cover_art.png')

# ---------- Q2 场景对比重绘（横向分组条形） ----------
q2 = pd.read_csv(root.parent / 'Wanxiang' / 'hw3' / 'q2_compare' / 'results' / 'scenario_scores.csv')
q2 = q2[q2.scenario.isin(['All', 'S1 stable', 'S2 abrupt'])]
labels = {'All': '全部 32 窗', 'S1 stable': 'S1 稳定期 11 窗', 'S2 abrupt': 'S2 突变期 3 窗'}
models3 = ['SeasonalNaive', 'AutoRidge', 'NWP-Ridge']
colors = {'SeasonalNaive': GRAY, 'AutoRidge': TEAL, 'NWP-Ridge': ORANGE}

fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=160)
y = np.arange(3)
bar_h = 0.24
for i, mname in enumerate(models3):
    vals = [q2[(q2.scenario == s) & (q2.model == mname)].mae.iloc[0] for s in ['All', 'S1 stable', 'S2 abrupt']]
    bars = ax.barh(y + (i - 1) * bar_h, vals, height=bar_h * 0.92,
                   color=colors[mname], label=mname, zorder=3)
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=10, color='#202731')
ax.set_yticks(y, [labels[s] for s in ['All', 'S1 stable', 'S2 abrupt']], fontsize=12)
ax.invert_yaxis()
ax.set_xlabel('测试集 MAE（原始功率单位，越低越好）', fontsize=11, color=GRAY)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.spines['bottom'].set_color(GRAY)
ax.tick_params(colors=GRAY)
ax.grid(axis='x', alpha=0.25, zorder=0)
ax.legend(frameon=False, fontsize=11, ncol=3, loc='lower right')
ax.set_xlim(0, 0.92)
fig.tight_layout()
fig.savefig(out / 'q2_scenario.png', facecolor='white')
plt.close(fig)
print('saved q2_scenario.png')

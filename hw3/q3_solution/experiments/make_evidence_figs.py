"""PPT 证据图：F1 残差-温度相关（lmd vs nwp 口径对比）+ F3 日均 NWP 偏差自相关。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

root = Path(__file__).resolve().parents[1]
out = Path(__file__).parent
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
d = train[train.site == 'A']
cap = float(d.capacity_mw.iloc[0])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# 左：F1 两种口径
ax = axes[0]
for xs_col, t_col, color, lab in [('lmd_ghi', 'lmd_temp', 'C3', 'lmd 口径(实测)'),
                                  ('nwp_ghi', 'nwp_temp', 'C0', 'nwp 口径(预报)')]:
    x = d[xs_col].to_numpy(float) / 1000
    y = (d.power_mw / cap).to_numpy(float)
    coef = (x @ y) / (x @ x)
    resid = y - coef * x
    m = d[xs_col].to_numpy(float) > 200
    r = np.corrcoef(resid[m], d[t_col].to_numpy(float)[m])[0, 1]
    idx = np.random.default_rng(42).choice(m.sum(), 800, replace=False)
    ax.scatter(d[t_col].to_numpy(float)[m][idx], resid[m][idx], s=3, alpha=0.3,
               color=color, label=f'{lab} corr={r:+.2f}')
ax.axhline(0, color='k', lw=0.5)
ax.set_xlabel('温度 (°C)')
ax.set_ylabel('线性拟合残差 (power/cap)')
ax.set_title('F1: 残差-温度相关是"实测口径"现象')
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

# 右：F3 日均偏差自相关
ax = axes[1]
daily = d.copy()
daily['date'] = daily.time.dt.normalize()
daily['bias'] = daily.lmd_ghi - daily.nwp_ghi
dd = daily.groupby('date').bias.mean()
lags = range(1, 8)
ac = [dd.autocorr(l) for l in lags]
ax.bar(list(lags), ac, color='C2', alpha=0.8)
ax.axhline(0, color='k', lw=0.5)
ax.axhline(2 / np.sqrt(len(dd)), color='r', ls='--', lw=1, label='±2/√n 显著界')
ax.axhline(-2 / np.sqrt(len(dd)), color='r', ls='--', lw=1)
ax.set_xlabel('滞后 (天)')
ax.set_ylabel('自相关')
ax.set_title(f'F3: 日均 NWP 偏差自相关≈0 (lag1={ac[0]:.3f})')
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

fig.tight_layout()
p = out / 'evidence_f1_f3.png'
fig.savefig(p, dpi=150)
print('saved', p)

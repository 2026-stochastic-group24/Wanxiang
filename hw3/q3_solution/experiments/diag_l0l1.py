"""诊断：L0 分箱映射形状、L1 beta、训练内/验证集分解。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solution
import solution_baseline

root = Path(__file__).resolve().parents[1]
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
cutoff = train.time.min() + pd.Timedelta(days=int(365 - 32))
tr = train[train.time < cutoff]
va = train[train.time >= cutoff]

# fit L0+L1 (no L2)
solution.ENABLE_L1 = True
solution.ENABLE_L2 = False
models = solution.fit(tr.copy())

for site, m in models.items():
    print(f'--- site {site} cap={m["capacity"]} beta={m["beta"]:.5f}')
    print('  bin centers (ghi):', np.round(m['centers'], 1))
    print('  bin values (ratio):', np.round(m['values'], 4))
    print('  t_centers:', np.round(m['t_centers'], 1))
    print('  t_values:', np.round(m['t_values'], 2))

# 原版岭回归系数
base_models = solution_baseline.fit(tr.copy())
print('ridge coef:', {k: round(v, 4) for k, v in base_models.items()})

# 训练内 nMAE（日间点）对比
def insample_nmae(pred_ratio_fn):
    out = {}
    for site, df in tr.groupby('site'):
        ghi = df.nwp_ghi.to_numpy(float)
        temp = df.nwp_temp.to_numpy(float)
        cap = float(df.capacity_mw.iloc[-1])
        truth = df.power_mw.to_numpy(float)
        pred = pred_ratio_fn(site, ghi, temp) * cap
        day = ghi > 2
        out[site] = (np.abs(pred[day] - truth[day]) / cap).mean() * 100
    return out

def mine(site, ghi, temp):
    m = models[site]
    r = np.interp(ghi, m['centers'], m['values'])
    tref = np.interp(ghi, m['t_centers'], m['t_values'])
    r = r + m['beta'] * (temp - tref)
    return np.where(ghi <= 2, 0, r)

def mine_l0(site, ghi, temp):
    m = models[site]
    return np.where(ghi <= 2, 0, np.interp(ghi, m['centers'], m['values']))

def ridge(site, ghi, temp):
    return np.clip(base_models[site] * ghi / 1000, 0, 1)

print('\n训练内日间 nMAE%:')
print('  L0     ', {k: round(v, 4) for k, v in insample_nmae(mine_l0).items()})
print('  L0+L1  ', {k: round(v, 4) for k, v in insample_nmae(mine).items()})
print('  ridge  ', {k: round(v, 4) for k, v in insample_nmae(ridge).items()})

# 验证期（12-07 等 4 天 x 3 站在 va 内，但 va 是全部 32 天）——粗看整段 va 日间
def va_nmae(fn):
    out = {}
    for site, df in va.groupby('site'):
        ghi = df.nwp_ghi.to_numpy(float)
        temp = df.nwp_temp.to_numpy(float)
        cap = float(df.capacity_mw.iloc[-1])
        truth = df.power_mw.to_numpy(float)
        pred = fn(site, ghi, temp) * cap
        day = ghi > 2
        out[site] = (np.abs(pred[day] - truth[day]) / cap).mean() * 100
    return out

print('\n验证期32天日间 nMAE% (直接用当日 nwp,非评测口径):')
print('  L0     ', {k: round(v, 4) for k, v in va_nmae(mine_l0).items()})
print('  L0+L1  ', {k: round(v, 4) for k, v in va_nmae(mine).items()})
print('  ridge  ', {k: round(v, 4) for k, v in va_nmae(ridge).items()})

# 12月温度范围 vs 训练温度范围
for site in ['A', 'B', 'C']:
    t_tr = tr[tr.site == site].nwp_temp
    t_va = va[va.site == site].nwp_temp
    g_va = va[va.site == site].nwp_ghi
    print(f'\nsite {site}: train temp [{t_tr.min():.1f},{t_tr.max():.1f}]  va temp [{t_va.min():.1f},{t_va.max():.1f}]')
    print(f'  va ghi range [{g_va.min():.1f},{g_va.max():.1f}], bin centers low end: {np.round(models[site]["centers"][:5],1)}')

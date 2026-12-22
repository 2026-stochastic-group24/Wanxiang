"""诊断2：
1) 残差与 nwp_temp / lmd_temp 的相关性对比（训练期）
2) nwp vs lmd 偏差结构
3) 分箱均值 vs 分箱中位数（MAE 口径应该用中位数）
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solution

root = Path(__file__).resolve().parents[1]
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
cutoff = train.time.min() + pd.Timedelta(days=int(365 - 32))
tr = train[train.time < cutoff]

for site, d in tr.groupby('site'):
    cap = float(d.capacity_mw.iloc[0])
    ghi = d.nwp_ghi.to_numpy(float)
    temp_n = d.nwp_temp.to_numpy(float)
    temp_l = d.lmd_temp.to_numpy(float)
    ghi_l = d.lmd_ghi.to_numpy(float)
    ratio = d.power_mw.to_numpy(float) / cap
    day = ghi > 2

    # ridge on nwp (同 run.py 基线)
    x = ghi / 1000
    coef = (x @ ratio) / (x @ x)
    resid_ridge = ratio - coef * x
    m2 = day & (ghi > 200)
    print(f'--- site {site}: ridge coef={coef:.4f}')
    print(f'  corr(resid_ridge, nwp_temp) ghi>200: {np.corrcoef(resid_ridge[m2], temp_n[m2])[0,1]:.3f}')
    print(f'  corr(resid_ridge, lmd_temp) ghi>200: {np.corrcoef(resid_ridge[m2], temp_l[m2])[0,1]:.3f}')
    print(f'  corr(nwp_temp, lmd_temp): {np.corrcoef(temp_n[day], temp_l[day])[0,1]:.3f}  '
          f'bias std: {(temp_n[day]-temp_l[day]).std():.2f}')
    bias = ghi_l - ghi
    print(f'  ghi bias (lmd-nwp): mean {bias[day].mean():.1f} std {bias[day].std():.1f}')

    # 分箱：均值 vs 中位数（用 lmd_ghi 拟合、nwp_ghi 拟合各看一次残差相关）
    sol_centers, sol_mean = solution._binned_means(ghi[day], ratio[day])
    # 中位数版
    order = np.argsort(ghi[day], kind='stable')
    xs, ys = ghi[day][order], ratio[day][order]
    n = len(xs); nb = 16
    idx = np.minimum((np.arange(n) * nb) // n, nb - 1)
    cmed, vmed = [], []
    for i in range(nb):
        m = idx == i
        cmed.append(xs[m].mean()); vmed.append(np.median(ys[m]))
    cmed, vmed = np.asarray(cmed), np.asarray(vmed)

    resid_mean = ratio[day] - np.interp(ghi[day], sol_centers, sol_mean)
    resid_med = ratio[day] - np.interp(ghi[day], cmed, vmed)
    print(f'  corr(resid_binmean, nwp_temp) day: {np.corrcoef(resid_mean, temp_n[day])[0,1]:.3f}')
    print(f'  corr(resid_binmedian, nwp_temp) day: {np.corrcoef(resid_med, temp_n[day])[0,1]:.3f}')
    print(f'  in-sample MAE(day)/cap: mean-map {np.abs(resid_mean).mean()*100:.3f}%  median-map {np.abs(resid_med).mean()*100:.3f}%')

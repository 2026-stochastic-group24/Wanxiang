"""E3：L2 门控偏差校正专项检验（H2）。

在内层 CV 口径（1-9 月拟合，10-01..11-29 每日滚动，53 窗/站）上比较
ens3（L2 off）vs ens3+L2（on），并按门控指标（近 3 日清晴比 CV）三分位分组：
  持续组（CV 低 1/3）预期 L2 有收益（Δ<0）；切换组（CV 高 1/3）预期 L2 有害（Δ>0）。
若整体 Δ≥0 且分组无显著符号差异 → H2 的"整体无收益"分支成立，L2 移出最终算法。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solution as S

root = Path(__file__).resolve().parents[1]
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
cutoff = train.time.min() + pd.Timedelta(days=int(365 - 32))
tr = train[train.time < cutoff].copy()

INNER_DAYS = 60
inner_start = tr.time.max().normalize() - pd.Timedelta(days=INNER_DAYS - 1)
fit_df = tr[tr.time < inner_start]
inner_df = tr[tr.time >= inner_start]


def gate_cv(history):
    """与 solution._apply_l2 相同的门控指标。"""
    lmd = history.lmd_ghi.to_numpy(float)
    nwp = history.nwp_ghi.to_numpy(float)
    n = len(lmd) // 96
    lmd = lmd[-n * 96:].reshape(n, 96)[-3:].sum(axis=1)
    nwp = np.maximum(nwp[-n * 96:].reshape(n, 96)[-3:].sum(axis=1), 1e-6)
    r = lmd / nwp
    return float(r.std() / max(r.mean(), 1e-6))


def predict_ens(models, site, ghi, temp, times, capacity):
    day = ghi > S.GHI_DAY_THRESHOLD
    ratio = np.zeros(96)
    if day.any():
        m = models[site]
        g_d, t_d = ghi[day], temp[day]
        r1 = np.clip(m['coef'] * g_d / 1000.0, 0, 1)
        r2 = np.interp(g_d, m['centers'], m['values'])
        s, co = S._tod_features(times[day])
        r3 = m['model'].predict(np.column_stack([g_d, t_d, s, co]))
        ratio[day] = (r1 + r2 + r3) / 3.0
    return np.clip(np.where(day, ratio * capacity, 0.0), 0, capacity)


def main():
    models = S.fit(fit_df.copy())

    rows = []   # (site, date, cv, err_off, err_on)
    for site, d in inner_df.groupby('site'):
        d = d.sort_values('time').reset_index(drop=True)
        n_days = len(d) // 96
        for i in range(7, n_days):
            day_df = d.iloc[i * 96:(i + 1) * 96]
            hist = d.iloc[max(0, (i - 7) * 96):i * 96]
            if len(day_df) < 96 or len(hist) < 3 * 96:
                continue
            ghi = day_df.nwp_ghi.to_numpy(float)
            temp = day_df.nwp_temp.to_numpy(float)
            times = day_df.time.to_numpy()
            truth = day_df.power_mw.to_numpy(float)
            cap = float(day_df.capacity_mw.iloc[0])

            p_off = predict_ens(models, site, ghi, temp, times, cap)
            ghi_l2 = S._apply_l2(ghi, hist)
            p_on = predict_ens(models, site, ghi_l2, temp, times, cap)

            e_off = (np.abs(p_off - truth) / cap).mean() * 100
            e_on = (np.abs(p_on - truth) / cap).mean() * 100
            rows.append((site, day_df.time.iloc[0], gate_cv(hist), e_off, e_on))

    df = pd.DataFrame(rows, columns=['site', 'date', 'cv', 'e_off', 'e_on'])
    df['delta'] = df.e_on - df.e_off    # <0 = L2 有收益

    q1, q2 = df.cv.quantile([1 / 3, 2 / 3])
    groups = {'持续组(CV低1/3)': df.cv <= q1,
              '中间组': (df.cv > q1) & (df.cv <= q2),
              '切换组(CV高1/3)': df.cv > q2}

    print(f'n = {len(df)} 窗（{df.site.nunique()} 站 × {len(df)//df.site.nunique()} 天）')
    print(f'整体: L2 off {df.e_off.mean():.4f}  on {df.e_on.mean():.4f}  Δ={df.delta.mean():+.4f}')
    print(f'L2 有收益的窗占比: {(df.delta < 0).mean()*100:.1f}%')
    print(f"\n门控 CV 三分位: q1={q1:.4f} q2={q2:.4f}")
    for name, mask in groups.items():
        g = df[mask]
        print(f'{name:<16} n={len(g):3d}  off {g.e_off.mean():.4f}  on {g.e_on.mean():.4f}  '
              f'Δ={g.delta.mean():+.4f}  收益窗占比 {(g.delta < 0).mean()*100:.0f}%')
    df.to_csv(root / 'experiments' / 'e3_l2_results.csv', index=False)
    print('\n结果已存 experiments/e3_l2_results.csv')


if __name__ == '__main__':
    main()

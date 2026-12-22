"""E2 季节稳健性：春/夏/秋各 3 个 8 天滚动窗（每窗第 8 天为预测日）× 3 站。

防泄漏：每个窗独立 fit（只用窗起点之前的数据）。比较 SeasonalNaive / ridge0 / gbm / ens3。
H1 机理二次检验：gbm−ridge 的增益差在夏季（温度效应强）应大于春/秋。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solution as S

root = Path(__file__).resolve().parents[1]
outdir = Path(__file__).parent
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])

WINDOWS = {   # 季节: [(窗起点, )] 8天窗，第8天预测
    '春': ['2025-04-08', '2025-04-22', '2025-05-13'],
    '夏': ['2025-07-01', '2025-07-15', '2025-08-05'],
    '秋': ['2025-10-01', '2025-10-15', '2025-11-04'],
}

results = []   # (season, window, site, model, nmae)
for season, starts in WINDOWS.items():
    for ws in starts:
        w0 = pd.Timestamp(ws)
        pred_day_start = w0 + pd.Timedelta(days=7)
        fit_df = train[train.time < w0]
        models = S.fit(fit_df.copy())
        # ridge 系数（S.fit 已含 coef）
        for site, d in train.groupby('site'):
            day_df = d[(d.time >= pred_day_start) &
                       (d.time < pred_day_start + pd.Timedelta(days=1))]
            hist = d[(d.time >= w0) & (d.time < pred_day_start)]
            if len(day_df) != 96 or len(hist) < 96:
                print(f'skip {season} {ws} {site}: {len(day_df)}/{len(hist)}')
                continue
            truth = day_df.power_mw.to_numpy(float)
            cap = float(day_df.capacity_mw.iloc[0])
            ghi = day_df.nwp_ghi.to_numpy(float)
            temp = day_df.nwp_temp.to_numpy(float)
            times = day_df.time.to_numpy()
            day = ghi > S.GHI_DAY_THRESHOLD
            m = models[site]

            p_naive = np.clip(hist.power_mw.to_numpy(float)[-96:], 0, cap)
            r1 = np.clip(m['coef'] * ghi / 1000.0, 0, 1)
            p_ridge = np.clip(np.where(day, r1 * cap, 0.0), 0, cap)
            ratio = np.zeros(96)
            if day.any():
                s, co = S._tod_features(times[day])
                ratio[day] = m['model'].predict(
                    np.column_stack([ghi[day], temp[day], s, co]))
            p_gbm = np.clip(np.where(day, ratio * cap, 0.0), 0, cap)
            p_bins = np.clip(np.where(day, np.interp(ghi, m['centers'], m['values']) * cap, 0.0), 0, cap)
            p_ens = (p_ridge + p_bins + p_gbm) / 3.0

            for name, p in [('SeasonalNaive', p_naive), ('ridge0', p_ridge),
                            ('gbm', p_gbm), ('ens3', p_ens)]:
                results.append((season, ws, site, name,
                                (np.abs(p - truth) / cap).mean() * 100))
        print(f'done {season} {ws}')

df = pd.DataFrame(results, columns=['season', 'window', 'site', 'model', 'nmae'])
df.to_csv(outdir / 'e2_seasonal_results.csv', index=False, float_format='%.4f')

piv = df.pivot_table(index=['season', 'model'], columns='site', values='nmae', aggfunc='mean')
piv['avg'] = piv.mean(axis=1)
print('\n== E2 季节滚动 nMAE% ==')
print(piv.round(4).to_string())

# H1 机理检验：gbm − ridge 差值按季节
diff = (df[df.model == 'gbm'].groupby(['season', 'window', 'site']).nmae.mean() -
        df[df.model == 'ridge0'].groupby(['season', 'window', 'site']).nmae.mean())
print('\ngbm-ridge diff (neg=gbm better), by season:')
print(diff.groupby('season').mean().round(4).to_string())
ens_diff = (df[df.model == 'ens3'].groupby(['season', 'window', 'site']).nmae.mean() -
            df[df.model == 'ridge0'].groupby(['season', 'window', 'site']).nmae.mean())
print('\nens3-ridge diff, by season:')
print(ens_diff.groupby('season').mean().round(4).to_string())

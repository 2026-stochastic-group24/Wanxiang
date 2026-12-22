"""E0e：blend 的内层 CV 验证（季节感知）。

模型：ridge0 / bmedian / gbm（冻结超参）/ blend50（ridge+gbm 各半）/ blend70（0.3ridge+0.7gbm）
评测：内层 60 天每日滚动（同 e0c 口径），分别报告全窗（53d）与 11 月子窗（最接近盲测的冬季条件）。
选型规则（写入报告）：以全窗为主、11 月子窗为季节稳健性参考；若两者冲突，选在两窗口均不劣于
最差单模型、且在子窗更优者（稳健性优先）。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution import GHI_DAY_THRESHOLD, GBM_PARAMS, _binned_median, _tod_features

root = Path(__file__).resolve().parents[1]
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
cutoff = train.time.min() + pd.Timedelta(days=int(365 - 32))
tr = train[train.time < cutoff].copy()

INNER_DAYS = 60
inner_start = tr.time.max().normalize() - pd.Timedelta(days=INNER_DAYS - 1)
fit_df = tr[tr.time < inner_start]
inner_df = tr[tr.time >= inner_start]
NOV_START = pd.Timestamp(fit_df.time.max().year, 11, 1)


def fit_all(d):
    ridge, bins, gbm = {}, {}, {}
    for site, dd in d.groupby('site'):
        dd = dd.sort_values('time')
        ghi = dd.nwp_ghi.to_numpy(float)
        temp = dd.nwp_temp.to_numpy(float)
        ratio = (dd.power_mw / dd.capacity_mw).to_numpy(float)
        cap = float(dd.capacity_mw.iloc[-1])
        day = ghi > GHI_DAY_THRESHOLD

        x = ghi / 1000
        ridge[site] = ((x @ ratio) / (x @ x + 1e-9), cap)
        c, v = _binned_median(ghi[day], ratio[day])
        bins[site] = (c, v, cap)
        s, co = _tod_features(dd.time.to_numpy()[day])
        m = HistGradientBoostingRegressor(**GBM_PARAMS)
        m.fit(np.column_stack([ghi[day], temp[day], s, co]), ratio[day])
        gbm[site] = (m, cap)
    return ridge, bins, gbm


def predict_day(ridge, bins, gbm, site, day_df):
    ghi = day_df.nwp_ghi.to_numpy(float)
    temp = day_df.nwp_temp.to_numpy(float)
    day = ghi > GHI_DAY_THRESHOLD
    cap = ridge[site][1]

    r_ridge = np.clip(ridge[site][0] * ghi / 1000, 0, 1)
    p_ridge = np.where(day, r_ridge * cap, 0.0)

    c, v, _ = bins[site]
    p_bins = np.clip(np.where(day, np.interp(ghi, c, v) * cap, 0.0), 0, cap)

    ratio = np.zeros(96)
    if day.any():
        s, co = _tod_features(day_df.time.to_numpy()[day])
        ratio[day] = gbm[site][0].predict(np.column_stack([ghi[day], temp[day], s, co]))
    p_gbm = np.clip(np.where(day, ratio * cap, 0.0), 0, cap)

    return {
        'ridge0': np.clip(p_ridge, 0, cap),
        'bmedian': p_bins,
        'gbm': p_gbm,
        'blend50': np.clip(0.5 * p_ridge + 0.5 * p_gbm, 0, cap),
        'blend70': np.clip(0.3 * p_ridge + 0.7 * p_gbm, 0, cap),
        'ens3': np.clip((p_ridge + p_bins + p_gbm) / 3.0, 0, cap),
    }


def main():
    ridge, bins, gbm = fit_all(fit_df)
    names = ['ridge0', 'bmedian', 'gbm', 'blend50', 'blend70', 'ens3']
    res_full = {n: {s: [] for s in 'ABC'} for n in names}
    res_nov = {n: {s: [] for s in 'ABC'} for n in names}

    for site, d in inner_df.groupby('site'):
        d = d.sort_values('time').reset_index(drop=True)
        n_days = len(d) // 96
        for i in range(7, n_days):
            day_df = d.iloc[i * 96:(i + 1) * 96]
            if len(day_df) < 96:
                break
            truth = day_df.power_mw.to_numpy(float)
            cap = float(day_df.capacity_mw.iloc[0])
            date = day_df.time.iloc[0]
            preds = predict_day(ridge, bins, gbm, site, day_df)
            for n in names:
                e = (np.abs(preds[n] - truth) / cap).mean() * 100
                res_full[n][site].append(e)
                if date >= NOV_START:
                    res_nov[n][site].append(e)

    def show(title, res):
        print(f'\n== {title} ==')
        print(f"{'model':<9} {'A':>7} {'B':>7} {'C':>7} {'avg':>7}  n")
        for n in names:
            per = {s: np.mean(v) for s, v in res[n].items() if v}
            avg = np.mean(list(per.values())) if per else float('nan')
            nn = len(res[n]['A'])
            print(f"{n:<9} {per.get('A', np.nan):7.4f} {per.get('B', np.nan):7.4f} "
                  f"{per.get('C', np.nan):7.4f} {avg:7.4f}  {nn}")

    show('内层全窗 (10-01..11-22 每日)', res_full)
    show('11月子窗 (最接近冬季)', res_nov)


if __name__ == '__main__':
    main()


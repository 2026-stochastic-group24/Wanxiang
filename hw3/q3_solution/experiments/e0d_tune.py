"""E0d：GBM 超参小网格（内层每日滚动 CV，同 e0c 口径）。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution import GHI_DAY_THRESHOLD

root = Path(__file__).resolve().parents[1]
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
cutoff = train.time.min() + pd.Timedelta(days=int(365 - 32))
tr = train[train.time < cutoff].copy()

INNER_DAYS = 60
inner_start = tr.time.max().normalize() - pd.Timedelta(days=INNER_DAYS - 1)
fit_df = tr[tr.time < inner_start]
inner_df = tr[tr.time >= inner_start]


def tod_features(times):
    times = pd.to_datetime(times)
    mins = times.dt.hour.to_numpy() * 60 + times.dt.minute.to_numpy()
    ang = 2 * np.pi * mins / 1440.0
    return np.sin(ang), np.cos(ang)


def site_xy(dd):
    dd = dd.sort_values('time')
    day = (dd.nwp_ghi > GHI_DAY_THRESHOLD).to_numpy()
    d2 = dd[day]
    g = d2.nwp_ghi.to_numpy(float)
    t = d2.nwp_temp.to_numpy(float)
    r = (d2.power_mw / d2.capacity_mw).to_numpy(float)
    s, co = tod_features(d2.time)
    return np.column_stack([g, t, s, co]), r


GRID = [
    dict(max_iter=200, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=100),
    dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100),
    dict(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50),
    dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=8, min_samples_leaf=200),
    dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=100),
]


def main():
    fits = {}
    for gi, gp in enumerate(GRID):
        models = {}
        for site, dd in fit_df.groupby('site'):
            X, y = site_xy(dd)
            m = HistGradientBoostingRegressor(loss='absolute_error', random_state=42, **gp)
            m.fit(X, y)
            models[site] = (m, float(dd.capacity_mw.iloc[-1]))
        fits[gi] = models

    results = {gi: {s: [] for s in 'ABC'} for gi in fits}
    for site, d in inner_df.groupby('site'):
        d = d.sort_values('time').reset_index(drop=True)
        n_days = len(d) // 96
        for i in range(7, n_days):
            day_df = d.iloc[i * 96:(i + 1) * 96]
            if len(day_df) < 96:
                break
            ghi = day_df.nwp_ghi.to_numpy(float)
            temp = day_df.nwp_temp.to_numpy(float)
            truth = day_df.power_mw.to_numpy(float)
            cap = float(day_df.capacity_mw.iloc[0])
            day = ghi > GHI_DAY_THRESHOLD
            s, co = tod_features(day_df.time[day])
            X = np.column_stack([ghi[day], temp[day], s, co])
            for gi, models in fits.items():
                m, _ = models[site]
                ratio = np.zeros_like(ghi)
                ratio[day] = m.predict(X)
                p = np.clip(np.where(day, ratio * cap, 0.0), 0.0, cap)
                results[gi][site].append((np.abs(p - truth) / cap).mean() * 100)

    print(f"{'grid':<44} {'A':>7} {'B':>7} {'C':>7} {'avg':>7}")
    for gi, gp in enumerate(GRID):
        per = {s: np.mean(v) for s, v in results[gi].items()}
        avg = np.mean(list(per.values()))
        label = ','.join(f'{k}={v}' for k, v in gp.items())
        print(f"{label:<44} {per['A']:7.4f} {per['B']:7.4f} {per['C']:7.4f} {avg:7.4f}")


if __name__ == '__main__':
    main()

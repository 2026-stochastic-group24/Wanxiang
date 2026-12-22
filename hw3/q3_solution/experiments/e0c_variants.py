"""E0c：GBM 历史特征变体 × 每日滚动评测（内层 60 天，除前 7 天外逐日评）。

变体：
  gbm_q       无历史特征（E0 冠军基线）
  gbm_h       f_eff + f_cv
  gbm_he      仅 f_eff
  gbm_he_s    f_eff 收缩版 0.5*(f_eff + 全局中位数) + f_cv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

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


def daily_state_table(d):
    d = d.copy()
    d['date'] = d.time.dt.normalize()
    rows = []
    for date, g in d.groupby('date'):
        gd = g[g.nwp_ghi > GHI_DAY_THRESHOLD]
        cap = float(g.capacity_mw.iloc[0])
        sum_p = float(g.power_mw.sum())
        sum_nwp_day = float(gd.nwp_ghi.sum()) / 1000.0 if len(gd) else np.nan
        nwp_all = float(g.nwp_ghi.sum())
        lmd_all = float(g.lmd_ghi.sum())
        eff = sum_p / (cap * sum_nwp_day) if sum_nwp_day and sum_nwp_day > 0.1 else np.nan
        clear = lmd_all / nwp_all if nwp_all > 1 else np.nan
        rows.append((date, eff, clear))
    t = pd.DataFrame(rows, columns=['date', 'eff', 'clear']).sort_values('date')
    t['f_eff'] = t.eff.shift(1).rolling(3, min_periods=1).mean()
    t['f_cv'] = (t.clear.shift(1).rolling(3, min_periods=3).std() /
                 t.clear.shift(1).rolling(3, min_periods=3).mean().clip(lower=1e-6))
    return t.set_index('date')


state = {site: daily_state_table(d) for site, d in tr.groupby('site')}
EFF_MED = {site: float(np.nanmedian(state[site].f_eff)) for site in state}


def build_xy(d, st, variant):
    d = d.sort_values('time')
    day = (d.nwp_ghi > GHI_DAY_THRESHOLD).to_numpy()
    dd = d[day]
    g = dd.nwp_ghi.to_numpy(float)
    t = dd.nwp_temp.to_numpy(float)
    r = (dd.power_mw / dd.capacity_mw).to_numpy(float)
    s, co = tod_features(dd.time)
    dates = dd.time.dt.normalize()
    f_eff = st.reindex(dates).f_eff.to_numpy(dtype=float)
    f_cv = st.reindex(dates).f_cv.to_numpy(dtype=float)
    return g, t, s, co, r, f_eff, f_cv


def hist_cols(variant, f_eff, f_cv, eff_med, n=None):
    if variant == 'gbm_q':
        return []
    if n is not None:
        f_eff = np.full(n, f_eff if np.isfinite(f_eff) else eff_med)
        f_cv = np.full(n, f_cv if np.isfinite(f_cv) else 0.1)
    f_eff = np.where(np.isfinite(f_eff), f_eff, eff_med)
    f_cv = np.where(np.isfinite(f_cv), f_cv, 0.1)
    if variant == 'gbm_h':
        return [f_eff, f_cv]
    if variant == 'gbm_he':
        return [f_eff]
    if variant == 'gbm_he_s':
        return [0.5 * (f_eff + eff_med), f_cv]
    raise ValueError(variant)


def fit_variant(d, variant):
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = {}
    for site, dd in d.groupby('site'):
        st = state[site]
        g, t, s, co, r, f_eff, f_cv = build_xy(dd, st, variant)
        cols = [g, t, s, co] + hist_cols(variant, f_eff, f_cv, EFF_MED[site])
        m = HistGradientBoostingRegressor(
            loss='absolute_error', max_iter=200, learning_rate=0.08,
            max_leaf_nodes=15, min_samples_leaf=100, random_state=42)
        m.fit(np.column_stack(cols), r)
        out[site] = (m, float(dd.capacity_mw.iloc[-1]))
    return out


def predict_day(model, site, day_df, variant):
    m, cap = model[site]
    ghi = day_df.nwp_ghi.to_numpy(float)
    temp = day_df.nwp_temp.to_numpy(float)
    day = ghi > GHI_DAY_THRESHOLD
    ratio = np.zeros_like(ghi)
    if day.any():
        s, co = tod_features(day_df.time[day])
        date = day_df.time.dt.normalize().iloc[0]
        st = state[site]
        if date in st.index:
            row = st.loc[date]
            fe, fc = float(row.f_eff), float(row.f_cv)
        else:
            fe, fc = EFF_MED[site], 0.1
        cols = [ghi[day], temp[day], s, co] + hist_cols(variant, fe, fc, EFF_MED[site], n=int(day.sum()))
        ratio[day] = m.predict(np.column_stack(cols))
    power = np.where(ghi <= GHI_DAY_THRESHOLD, 0.0, ratio * cap)
    return np.clip(power, 0.0, cap)


def main():
    variants = ['gbm_q', 'gbm_h', 'gbm_he', 'gbm_he_s']
    models = {v: fit_variant(fit_df, v) for v in variants}
    results = {v: {s: [] for s in 'ABC'} for v in variants}

    for site, d in inner_df.groupby('site'):
        d = d.sort_values('time').reset_index(drop=True)
        n_days = len(d) // 96
        for i in range(7, n_days):           # 每日滚动
            day_df = d.iloc[i * 96:(i + 1) * 96]
            if len(day_df) < 96:
                break
            truth = day_df.power_mw.to_numpy(float)
            cap = float(day_df.capacity_mw.iloc[0])
            for v in variants:
                p = predict_day(models[v], site, day_df, v)
                results[v][site].append((np.abs(p - truth) / cap).mean() * 100)

    print(f"{'model':<10} {'A':>8} {'B':>8} {'C':>8} {'avg':>8}  n_days")
    for v in variants:
        per = {s: np.mean(x) for s, x in results[v].items() if x}
        avg = np.mean(list(per.values()))
        n = len(results[v]['A'])
        print(f"{v:<10} {per.get('A', np.nan):8.4f} {per.get('B', np.nan):8.4f} "
              f"{per.get('C', np.nan):8.4f} {avg:8.4f}  {n}")


if __name__ == '__main__':
    main()

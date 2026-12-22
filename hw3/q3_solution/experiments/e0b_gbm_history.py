"""E0b：GBM + 历史状态特征（内层 CV 同口径）。

新特征（全部只用 history，合规）：
  f_eff  = 近 3 天「日总功率 / (cap·日总日间 nwp_ghi/1000)」均值（状态相关效率）
  f_cv   = 近 3 天清晴比（日总 lmd/日总 nwp）的变异系数（L2 门控指标，顺便喂给模型）
对照：gbm_q（无历史特征，E0 冠军）、bmed_t。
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
    """按日聚合：效率比、清晴比。d 需含 time/site/nwp_ghi/lmd_ghi/power_mw/capacity_mw。"""
    d = d.copy()
    d['date'] = d.time.dt.normalize()
    day = d.nwp_ghi > GHI_DAY_THRESHOLD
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
    # 近 3 天（不含当日）特征
    t['f_eff'] = t.eff.shift(1).rolling(3, min_periods=1).mean()
    t['f_cv'] = (t.clear.shift(1).rolling(3, min_periods=3).std() /
                 t.clear.shift(1).rolling(3, min_periods=3).mean().clip(lower=1e-6))
    return t.set_index('date')


def build_xy(d, state):
    d = d.sort_values('time')
    day = (d.nwp_ghi > GHI_DAY_THRESHOLD).to_numpy()
    dd = d[day]
    g = dd.nwp_ghi.to_numpy(float)
    t = dd.nwp_temp.to_numpy(float)
    r = (dd.power_mw / dd.capacity_mw).to_numpy(float)
    s, co = tod_features(dd.time)
    dates = dd.time.dt.normalize()
    f_eff = state.reindex(dates).f_eff.to_numpy()
    f_cv = state.reindex(dates).f_cv.to_numpy()
    return g, t, s, co, r, dates, f_eff, f_cv


def fit_gbm(d, state, use_hist):
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = {}
    for site, dd in d.groupby('site'):
        g, t, s, co, r, dates, f_eff, f_cv = build_xy(dd, state[site])
        cols = [g, t, s, co]
        if use_hist:
            cols += [np.nan_to_num(f_eff, nan=float(np.nanmedian(f_eff))),
                     np.nan_to_num(f_cv, nan=0.1)]
        X = np.column_stack(cols)
        m = HistGradientBoostingRegressor(
            loss='absolute_error', max_iter=200, learning_rate=0.08,
            max_leaf_nodes=15, min_samples_leaf=100, random_state=42)
        m.fit(X, r)
        out[site] = (m, float(dd.capacity_mw.iloc[-1]), use_hist)
    return out


def predict_day(model, site, day_df, state_row):
    m, cap, use_hist = model[site]
    ghi = day_df.nwp_ghi.to_numpy(float)
    temp = day_df.nwp_temp.to_numpy(float)
    day = ghi > GHI_DAY_THRESHOLD
    ratio = np.zeros_like(ghi)
    if day.any():
        s, co = tod_features(day_df.time[day])
        cols = [ghi[day], temp[day], s, co]
        if use_hist:
            fe = state_row.f_eff if np.isfinite(state_row.f_eff) else 0.8
            fc = state_row.f_cv if np.isfinite(state_row.f_cv) else 0.1
            cols += [np.full(day.sum(), fe), np.full(day.sum(), fc)]
        ratio[day] = m.predict(np.column_stack(cols))
    power = np.where(ghi <= GHI_DAY_THRESHOLD, 0.0, ratio * cap)
    return np.clip(power, 0.0, cap)


def main():
    # 状态表要用「评测日前已知」的数据：把 fit+inner 全量按站算表（每日特征只用前几日，无泄漏）
    state = {site: daily_state_table(d) for site, d in tr.groupby('site')}

    models = {
        'gbm_q': {name: fit_gbm(fit_df, state, False) for name in ['x']}['x'],
        'gbm_h': fit_gbm(fit_df, state, True),
    }

    results = {name: {s: [] for s in 'ABC'} for name in models}
    for site, d in inner_df.groupby('site'):
        d = d.sort_values('time').reset_index(drop=True)
        n_days = len(d) // 96
        # inner 段之前的历史也要用于状态表 → state 已按全训练期算好
        for i in range(7, n_days, 8):
            day_df = d.iloc[i * 96:(i + 1) * 96]
            if len(day_df) < 96:
                break
            date = day_df.time.dt.normalize().iloc[0]
            srow = state[site].loc[date] if date in state[site].index else None
            truth = day_df.power_mw.to_numpy(float)
            cap = float(day_df.capacity_mw.iloc[0])
            for name, mdl in models.items():
                p = predict_day(mdl, site, day_df, srow)
                results[name][site].append((np.abs(p - truth) / cap).mean() * 100)

    print(f"{'model':<8} {'A':>8} {'B':>8} {'C':>8} {'avg':>8}")
    for name in models:
        per = {s: np.mean(v) for s, v in results[name].items() if v}
        avg = np.mean(list(per.values()))
        print(f"{name:<8} {per.get('A', np.nan):8.4f} {per.get('B', np.nan):8.4f} "
              f"{per.get('C', np.nan):8.4f} {avg:8.4f}")


if __name__ == '__main__':
    main()

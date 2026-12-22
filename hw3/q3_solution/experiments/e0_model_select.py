"""E0 模型选择（内层 CV，防泄漏）：在训练期最后 60 天做滚动窗口验证，比较候选映射。

候选：
  ridge0   原版岭回归（过原点，nwp_ghi）
  bmean    L0 等频分箱均值
  bmedian  L0 等频分箱中位数
  bmed_t   分箱中位数 + 温度残差二次分箱修正（2D）
  gbm_q    HistGradientBoostingRegressor(loss='absolute_error')，特征 [nwp_ghi, nwp_temp, tod sin/cos]

协议：训练期 = cutoff 前全部数据去掉最后 60 天作为拟合集；最后 60 天切成 8 天窗口，
每窗口第 8 天为评测日（用当日 nwp 直接预测，L2 关闭），指标 = 日间+夜间全点 nMAE（与盲测同口径）。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solution
from solution import _binned_means, GHI_DAY_THRESHOLD

root = Path(__file__).resolve().parents[1]
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
cutoff = train.time.min() + pd.Timedelta(days=int(365 - 32))
tr = train[train.time < cutoff].copy()

INNER_DAYS = 60
inner_start = tr.time.max() - pd.Timedelta(days=INNER_DAYS)
fit_df = tr[tr.time < inner_start]
inner_df = tr[tr.time >= inner_start]


def binned_median(x, y, n_bins=16, min_samples=100):
    order = np.argsort(x, kind='stable')
    xs, ys = x[order], y[order]
    n = len(xs)
    idx = np.minimum((np.arange(n) * n_bins) // n, n_bins - 1)
    cx, cy = [], []
    bx, by = [], []
    for i in range(n_bins):
        m = idx == i
        if not m.any():
            continue
        bx.append(xs[m]); by.append(ys[m])
        if sum(len(b) for b in bx) >= min_samples or i == n_bins - 1:
            cx.append(float(np.concatenate(bx).mean()))
            cy.append(float(np.median(np.concatenate(by))))
            bx, by = [], []
    return np.asarray(cx), np.asarray(cy)


def tod_features(times):
    times = pd.to_datetime(times)
    mins = times.dt.hour.to_numpy() * 60 + times.dt.minute.to_numpy()
    ang = 2 * np.pi * mins / 1440.0
    return np.sin(ang), np.cos(ang)


def make_candidates():
    cands = {}

    def fit_ridge0(d):
        out = {}
        for site, dd in d.groupby('site'):
            x = dd.nwp_ghi.to_numpy(float) / 1000
            y = (dd.power_mw / dd.capacity_mw).to_numpy(float)
            out[site] = ('ridge0', (x @ y) / (x @ x + 1e-9), float(dd.capacity_mw.iloc[-1]))
        return out

    def fit_bmean(d):
        out = {}
        for site, dd in d.groupby('site'):
            day = dd.nwp_ghi > GHI_DAY_THRESHOLD
            g = dd.nwp_ghi.to_numpy(float)[day.values]
            r = (dd.power_mw / dd.capacity_mw).to_numpy(float)[day.values]
            c, v = _binned_means(g, r)
            out[site] = ('interp', c, v, float(dd.capacity_mw.iloc[-1]))
        return out

    def fit_bmedian(d, n_bins=16):
        out = {}
        for site, dd in d.groupby('site'):
            day = (dd.nwp_ghi > GHI_DAY_THRESHOLD).to_numpy()
            g = dd.nwp_ghi.to_numpy(float)[day]
            r = (dd.power_mw / dd.capacity_mw).to_numpy(float)[day]
            c, v = binned_median(g, r, n_bins=n_bins)
            out[site] = ('interp', c, v, float(dd.capacity_mw.iloc[-1]))
        return out

    def fit_bmed_t(d):
        """分箱中位数 + 残差对 (temp - tref(ghi)) 的二次分箱修正。"""
        out = {}
        for site, dd in d.groupby('site'):
            dd = dd.sort_values('time')
            day = (dd.nwp_ghi > GHI_DAY_THRESHOLD).to_numpy()
            g = dd.nwp_ghi.to_numpy(float)[day]
            t = dd.nwp_temp.to_numpy(float)[day]
            r = (dd.power_mw / dd.capacity_mw).to_numpy(float)[day]
            c, v = binned_median(g, r)
            tc, tv = _binned_means(g, t)          # tref(ghi) 用均值
            resid = r - np.interp(g, c, v)
            dt = t - np.interp(g, tc, tv)
            dc, dv = binned_median(dt, resid, n_bins=8, min_samples=200)
            out[site] = ('interp_t', (c, v), (tc, tv), (dc, dv), float(dd.capacity_mw.iloc[-1]))
        return out

    def fit_gbm(d):
        from sklearn.ensemble import HistGradientBoostingRegressor
        out = {}
        for site, dd in d.groupby('site'):
            dd = dd.sort_values('time')
            day = (dd.nwp_ghi > GHI_DAY_THRESHOLD).to_numpy()
            g = dd.nwp_ghi.to_numpy(float)[day]
            t = dd.nwp_temp.to_numpy(float)[day]
            r = (dd.power_mw / dd.capacity_mw).to_numpy(float)[day]
            s, co = tod_features(dd.time[day])
            X = np.column_stack([g, t, s, co])
            m = HistGradientBoostingRegressor(
                loss='absolute_error', max_iter=200, learning_rate=0.08,
                max_leaf_nodes=15, min_samples_leaf=100, random_state=42)
            m.fit(X, r)
            out[site] = ('gbm', m, float(dd.capacity_mw.iloc[-1]))
        return out

    def predict_one(model, site, ghi, temp, times):
        m = model[site]
        cap = m[-1]
        if m[0] == 'ridge0':
            ratio = np.clip(m[1] * ghi / 1000, 0, 1)
        elif m[0] == 'interp':
            ratio = np.interp(ghi, m[1], m[2])
        elif m[0] == 'interp_t':
            _, (c, v), (tc, tv), (dc, dv), _ = m
            ratio = np.interp(ghi, c, v)
            dt = temp - np.interp(ghi, tc, tv)
            ratio = ratio + np.interp(dt, dc, dv)
        else:
            s, co = tod_features(times)
            day = ghi > GHI_DAY_THRESHOLD
            ratio = np.zeros_like(ghi)
            if day.any():
                ratio[day] = m[1].predict(np.column_stack([ghi[day], temp[day], s[day], co[day]]))
        power = np.where(ghi <= GHI_DAY_THRESHOLD, 0.0, ratio * cap)
        return np.clip(power, 0.0, cap)

    cands['ridge0'] = (fit_ridge0, predict_one)
    cands['bmean'] = (fit_bmean, predict_one)
    cands['bmedian'] = (fit_bmedian, predict_one)
    cands['bmed_t'] = (fit_bmed_t, predict_one)
    cands['gbm_q'] = (fit_gbm, predict_one)
    return cands


def main():
    cands = make_candidates()
    models = {name: fit(fit_df) for name, (fit, _) in cands.items()}

    # 滚动窗口：inner 60 天 → 8 天窗口取第 8 天，共 ~7 个评测日
    results = {name: {s: [] for s in 'ABC'} for name in cands}
    for site, d in inner_df.groupby('site'):
        d = d.sort_values('time').reset_index(drop=True)
        n_days = len(d) // 96
        for i in range(7, n_days, 8):
            day_df = d.iloc[i * 96:(i + 1) * 96]
            if len(day_df) < 96:
                break
            ghi = day_df.nwp_ghi.to_numpy(float)
            temp = day_df.nwp_temp.to_numpy(float)
            truth = day_df.power_mw.to_numpy(float)
            cap = float(day_df.capacity_mw.iloc[0])
            for name, (_, pred) in cands.items():
                p = pred(models[name], site, ghi, temp, day_df.time)
                results[name][site].append((np.abs(p - truth) / cap).mean() * 100)

    print(f"{'model':<10} {'A':>8} {'B':>8} {'C':>8} {'avg':>8}")
    for name in cands:
        per = {s: np.mean(v) for s, v in results[name].items() if v}
        avg = np.mean(list(per.values()))
        print(f"{name:<10} {per.get('A', float('nan')):8.4f} {per.get('B', float('nan')):8.4f} "
              f"{per.get('C', float('nan')):8.4f} {avg:8.4f}")


if __name__ == '__main__':
    main()

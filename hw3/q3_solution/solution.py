"""第三题 solution：三模型等权集成（冻结版 v3, 2026-12-22）。

架构（ens3）：ratio = mean(ridge0, binned_median, gbm_quantile)，仅日间点；
夜间（nwp_ghi ≤ 2 W/m²）置 0；clip [0, capacity]；异常回退 SeasonalNaive（L4）。

三个子模型（均只用 nwp_ghi/nwp_temp/时刻；fit 只用传入训练数据）：
  M1 ridge0   过原点线性回归 ratio ~ nwp_ghi/1000（原版基线方法，线性/全局）
  M2 bmedian  ratio 对 nwp_ghi 的 16 箱等频分箱中位数映射（非参数/效率饱和 F2；
              MAE 口径下中位数优于均值，内层 CV 验证）
  M3 gbm      HistGradientBoostingRegressor(loss='absolute_error')，
              特征 [nwp_ghi, nwp_temp, sin/cos(时刻)]（非参数/温度×时段交互）

选型依据（内层每日滚动 CV：1-9 月拟合，10-01..11-29 逐日评，53 窗/站；
11 月子窗 29 天为冬季代理；见 experiments/e0*.py）：
  - gbm 内层最优（2.4341 / 11月 2.3185），但外层 12 样本翻车（1.985，C 站 2.220）；
  - ridge 内层最差（2.7426）但外层 12 样本最优（1.839）；
  - ens3 两个内层窗口均列第 2（2.5030 / 2.4253），外层 1.842 与 ridge 差 0.003pp（n=12 噪声级）；
  - 盲测 = 训练期后 36 个冬季样本，与内层大样本证据更贴近 → 按稳健性优先选 ens3，
    对冲单一模型的季节迁移风险。选型在冻结前完成，外层数字只报告、不回调（§4.4 纪律）。
- 历史特征（近 3 日效率比 / 清晴比 CV）内层 CV 无增益（gbm_h 2.61 vs gbm_q 2.48）
  → 不采用；与 F3（NWP 日均偏差 lag-1 自相关≈0）一致，支持 H2 的"整体无收益"分支。
- L2 门控偏差校正：保留开关 ENABLE_L2（默认关），供 E3 分组消融正式检验 H2。

超参（内层 CV 冻结）：GBM max_iter=300, learning_rate=0.06, max_leaf_nodes=8,
min_samples_leaf=200, loss='absolute_error', random_state=42。
分箱：N_BINS=16, MIN_BIN_SAMPLES=100。
依赖：numpy, pandas, scikit-learn≥1.3（缺失时自动降级为 ridge+bmedian 两模型均值）。
本算法除 GBM（已固定 random_state=42）外全程确定性。
"""
import numpy as np

GHI_DAY_THRESHOLD = 2.0   # W/m²，夜间判定（F4）
ENABLE_L2 = False         # L2 门控偏差校正（E3 消融用；默认关）
L2_HALF_LIFE = 2.0
L2_CHAT = 0.5
GATE_CV_LO = 0.05
GATE_CV_HI = 0.20

GBM_PARAMS = dict(loss='absolute_error', max_iter=300, learning_rate=0.06,
                  max_leaf_nodes=8, min_samples_leaf=200, random_state=42)
N_BINS = 16
MIN_BIN_SAMPLES = 100


def _tod_features(times):
    import pandas as pd
    idx = pd.DatetimeIndex(pd.to_datetime(times))
    mins = idx.hour.to_numpy() * 60 + idx.minute.to_numpy()
    ang = 2 * np.pi * mins / 1440.0
    return np.sin(ang), np.cos(ang)


def _binned_median(x, y, n_bins=N_BINS, min_samples=MIN_BIN_SAMPLES):
    """等频分箱中位数映射（小样本箱向后合并）。返回 (箱中心, 箱中位数)。"""
    order = np.argsort(x, kind='stable')
    xs, ys = x[order], y[order]
    n = len(xs)
    idx = np.minimum((np.arange(n) * n_bins) // n, n_bins - 1)
    cx, cy, bx, by = [], [], [], []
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


def fit(train):
    """只用传入的训练数据拟合。返回 {site: params}。"""
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        has_gbm = True
    except Exception:
        has_gbm = False

    models = {}
    for site, df in train.groupby('site'):
        df = df.sort_values('time')
        capacity = float(df.capacity_mw.iloc[-1])
        ghi = df.nwp_ghi.to_numpy(dtype=float)
        temp = df.nwp_temp.to_numpy(dtype=float)
        ratio = (df.power_mw.to_numpy(dtype=float) /
                 df.capacity_mw.to_numpy(dtype=float))
        day = ghi > GHI_DAY_THRESHOLD

        # M1 ridge0（过原点）
        x = ghi / 1000.0
        coef = float((x @ ratio) / (x @ x + 1e-9))

        # M2 bmedian（仅日间）
        centers, values = _binned_median(ghi[day], ratio[day])

        entry = dict(capacity=capacity, coef=coef, centers=centers, values=values,
                     model=None)
        # M3 gbm（仅日间）
        if has_gbm and day.sum() > 1000:
            s, co = _tod_features(df.time.to_numpy()[day])
            X = np.column_stack([ghi[day], temp[day], s, co])
            m = HistGradientBoostingRegressor(**GBM_PARAMS)
            m.fit(X, ratio[day])
            entry['model'] = m
        models[site] = entry
    return models


def _seasonal_naive_fallback(history, capacity):
    p = history.power_mw.to_numpy(dtype=float)[-96:]
    if p.shape != (96,) or not np.isfinite(p).all():
        p = np.zeros(96)
    return np.clip(p, 0.0, capacity)


def _apply_l2(ghi_forecast, history):
    """L2：逐时段 NWP 偏差校正 + 状态持续性门控（消融开关，默认关闭）。"""
    lmd = history.lmd_ghi.to_numpy(dtype=float)
    nwp = history.nwp_ghi.to_numpy(dtype=float)
    n_days = len(lmd) // 96
    if n_days < 3:
        return ghi_forecast
    lmd = lmd[-n_days * 96:].reshape(n_days, 96)
    nwp = nwp[-n_days * 96:].reshape(n_days, 96)
    k = np.arange(n_days - 1, -1, -1, dtype=float)   # 最近一天 k=0
    w = 0.5 ** (k / L2_HALF_LIFE)
    e = (w[:, None] * (lmd - nwp)).sum(axis=0) / w.sum()
    day_lmd = lmd[-3:].sum(axis=1)
    day_nwp = np.maximum(nwp[-3:].sum(axis=1), 1e-6)
    r = day_lmd / day_nwp
    cv = float(r.std() / max(r.mean(), 1e-6))
    g = float(np.clip((GATE_CV_HI - cv) / max(GATE_CV_HI - GATE_CV_LO, 1e-9), 0.0, 1.0))
    ghi_corr = ghi_forecast + L2_CHAT * g * e
    return np.where(ghi_forecast <= GHI_DAY_THRESHOLD, ghi_forecast,
                    np.maximum(ghi_corr, 0.0))


def predict(models, history, forecast):
    """按 forecast 行序返回 (96,) 功率预测（MW）。只使用 history + forecast。"""
    try:
        site = forecast.site.iloc[0]
        m = models[site]
        capacity = m['capacity']
        ghi = forecast.nwp_ghi.to_numpy(dtype=float)
        temp = forecast.nwp_temp.to_numpy(dtype=float)
        if ghi.shape != (96,):
            raise ValueError('unexpected forecast shape')

        if ENABLE_L2:
            ghi = _apply_l2(ghi, history)

        day = ghi > GHI_DAY_THRESHOLD
        ratio = np.zeros(96)
        if day.any():
            g_d, t_d = ghi[day], temp[day]
            # M1
            r1 = np.clip(m['coef'] * g_d / 1000.0, 0.0, 1.0)
            # M2
            r2 = np.interp(g_d, m['centers'], m['values'])
            parts = [r1, r2]
            # M3
            if m['model'] is not None:
                s, co = _tod_features(forecast.time.to_numpy()[day])
                r3 = m['model'].predict(np.column_stack([g_d, t_d, s, co]))
                parts.append(r3)
            ratio[day] = np.mean(parts, axis=0)

        power = np.where(day, ratio * capacity, 0.0)
        power = np.clip(power, 0.0, capacity)
        power = np.asarray(power, dtype=float).ravel()
        if power.shape != (96,) or not np.isfinite(power).all():
            raise ValueError('bad output')
        return power
    except Exception:
        try:
            cap = float(models[forecast.site.iloc[0]]['capacity'])
        except Exception:
            cap = float(np.nanmax(forecast.capacity_mw.to_numpy(dtype=float)))
        return _seasonal_naive_fallback(history, cap)

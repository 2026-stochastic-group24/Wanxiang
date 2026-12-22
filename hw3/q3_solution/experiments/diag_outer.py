"""外层 12 样本分站诊断：ridge / gbm / bmedian / blend，12-07/15/23/31 × ABC。
仅诊断用（协议：不据此回调超参；结论写入报告的局限性讨论）。"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solution
import solution_baseline
from solution import GHI_DAY_THRESHOLD, _binned_median, _tod_features

root = Path(__file__).resolve().parents[1]
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
cutoff = train.time.min() + pd.Timedelta(days=int(365 - 32))
tr = train[train.time < cutoff]

cases, labels = [], []
for site, d in train[train.time >= cutoff].groupby('site'):
    for i in range(4):
        c = d.iloc[i * 768:(i + 1) * 768]
        cases.append((f'{site}{i+1:02d}', c.iloc[:-96], c.iloc[-96:, :5]))
        labels.append(c.iloc[-96:])
truth = pd.concat(labels, ignore_index=True)

# 各模型 fit
m_ridge = solution_baseline.fit(tr.copy())
m_gbm = solution.fit(tr.copy())

# bmedian
m_bins = {}
for site, df in tr.groupby('site'):
    df = df.sort_values('time')
    day = (df.nwp_ghi > GHI_DAY_THRESHOLD).to_numpy()
    c, v = _binned_median(df.nwp_ghi.to_numpy(float)[day],
                          (df.power_mw / df.capacity_mw).to_numpy(float)[day])
    m_bins[site] = (c, v, float(df.capacity_mw.iloc[-1]))


def pred_ridge(f):
    site = f.site.iloc[0]
    cap = float(f.capacity_mw.iloc[0])
    ghi = f.nwp_ghi.to_numpy(float)
    r = np.clip(m_ridge[site] * ghi / 1000, 0, 1)
    return np.where(ghi <= GHI_DAY_THRESHOLD, 0.0, r * cap)


def pred_gbm(f):
    return solution.predict(m_gbm, None, f)


def pred_bins(f):
    site = f.site.iloc[0]
    c, v, cap = m_bins[site]
    ghi = f.nwp_ghi.to_numpy(float)
    r = np.interp(ghi, c, v)
    return np.clip(np.where(ghi <= GHI_DAY_THRESHOLD, 0.0, r * cap), 0, cap)


def nmae(pred, mask=None):
    t = truth.power_mw.to_numpy()
    cap = truth.capacity_mw.to_numpy()
    e = np.abs(pred - t) / cap
    return (e[mask].mean() * 100) if mask is not None else e.mean() * 100


all_pred = {}
for name, fn in [('ridge', pred_ridge), ('gbm', pred_gbm), ('bins', pred_bins)]:
    ps = [fn(f) for _, _, f in cases]
    all_pred[name] = np.concatenate(ps)
all_pred['blend'] = 0.5 * (all_pred['ridge'] + all_pred['gbm'])
all_pred['blend70'] = 0.3 * all_pred['ridge'] + 0.7 * all_pred['gbm']
all_pred['blend30'] = 0.7 * all_pred['ridge'] + 0.3 * all_pred['gbm']
all_pred['ridge_bins'] = 0.5 * (all_pred['ridge'] + all_pred['bins'])
all_pred['ens3'] = (all_pred['ridge'] + all_pred['bins'] + all_pred['gbm']) / 3.0

t = truth.power_mw.to_numpy()
cap = truth.capacity_mw.to_numpy()
sites = truth.site.to_numpy()

print(f"{'model':<8} {'all':>7} {'A':>7} {'B':>7} {'C':>7}   逐日(A1..C4)")
for name, p in all_pred.items():
    e = np.abs(p - t) / cap * 100
    row = [e.mean(), e[sites == 'A'].mean(), e[sites == 'B'].mean(), e[sites == 'C'].mean()]
    # 逐 case
    per_case = [e[i * 96:(i + 1) * 96].mean() for i in range(12)]
    print(f"{name:<8} " + ' '.join(f'{x:7.3f}' for x in row) + '   ' +
          ' '.join(f'{x:.2f}' for x in per_case))

# 白天/夜间分解 + 高/低 GHI 分解（诊断 gbm 输在哪）
ghi_all = np.concatenate([f.nwp_ghi.to_numpy(float) for _, _, f in cases])
for name in ['ridge', 'gbm']:
    e = np.abs(all_pred[name] - t) / cap * 100
    day = ghi_all > 2
    print(f"\n{name}: 日间 {e[day].mean():.3f}  夜间 {e[~day].mean():.4f}")
    for lo, hi in [(2, 100), (100, 300), (300, 500), (500, 1100)]:
        m = (ghi_all > lo) & (ghi_all <= hi)
        if m.sum():
            print(f"  ghi({lo},{hi}]: n={m.sum():5d}  ridge_e={np.abs(all_pred['ridge']-t)[m].mean()/1:.0f}  "
                  f"e_mean={e[m].mean():.3f}")

"""E4 失败案例：外层 12 样本中 ens3 误差最大的样本 + 模型分歧最大的样本。

每样本一图：96 点预测(ens3/ridge/gbm) vs 真值 + nwp_ghi 预报 vs lmd_ghi 实测双曲线。
归因输出到 e4_notes.md。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solution as S

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

root = Path(__file__).resolve().parents[1]
outdir = Path(__file__).parent
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
cutoff = train.time.min() + pd.Timedelta(days=int(365 - 32))
tr = train[train.time < cutoff]

models = S.fit(tr.copy())

cases = []
for site, d in train[train.time >= cutoff].groupby('site'):
    for i in range(4):
        c = d.iloc[i * 768:(i + 1) * 768]
        cases.append((f'{site}{i+1:02d}', site, c.iloc[:-96], c.iloc[-96:]))


def preds_for(site, hist, fc):
    ghi = fc.nwp_ghi.to_numpy(float)
    temp = fc.nwp_temp.to_numpy(float)
    times = fc.time.to_numpy()
    cap = float(fc.capacity_mw.iloc[0])
    m = models[site]
    day = ghi > S.GHI_DAY_THRESHOLD
    r1 = np.clip(m['coef'] * ghi / 1000.0, 0, 1)
    p_ridge = np.clip(np.where(day, r1 * cap, 0.0), 0, cap)
    p_bins = np.clip(np.where(day, np.interp(ghi, m['centers'], m['values']) * cap, 0.0), 0, cap)
    ratio = np.zeros(96)
    if day.any():
        s, co = S._tod_features(times[day])
        ratio[day] = m['model'].predict(np.column_stack([ghi[day], temp[day], s, co]))
    p_gbm = np.clip(np.where(day, ratio * cap, 0.0), 0, cap)
    p_ens = (p_ridge + p_bins + p_gbm) / 3.0
    return p_ridge, p_bins, p_gbm, p_ens


rows = []
store = {}
for cid, site, hist, fc in cases:
    truth = fc.power_mw.to_numpy(float)
    cap = float(fc.capacity_mw.iloc[0])
    p_ridge, p_bins, p_gbm, p_ens = preds_for(site, hist, fc)
    e_ens = (np.abs(p_ens - truth) / cap).mean() * 100
    spread = (np.abs(p_gbm - p_ridge) / cap).mean() * 100
    rows.append((cid, e_ens, spread))
    store[cid] = (site, hist, fc, truth, p_ridge, p_bins, p_gbm, p_ens)

df = pd.DataFrame(rows, columns=['case', 'e_ens', 'spread']).sort_values('e_ens', ascending=False)
print(df.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
df.to_csv(outdir / 'e4_case_ranking.csv', index=False, float_format='%.4f')

worst = df.iloc[0]['case']
d2 = df.sort_values('spread', ascending=False)
divergent = d2[d2.case != worst].iloc[0]['case']


def plot_case(cid, tag):
    site, hist, fc, truth, p_ridge, p_bins, p_gbm, p_ens = store[cid]
    hours = fc.time.dt.hour + fc.time.dt.minute / 60
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1]))
    ax = axes[0]
    ax.plot(hours, truth, 'k-', lw=2, label='真值 power_mw')
    ax.plot(hours, p_ens, 'C0--', lw=2, label='ens3（最终）')
    ax.plot(hours, p_ridge, 'C1:', lw=1.2, label='ridge0')
    ax.plot(hours, p_gbm, 'C2:', lw=1.2, label='gbm')
    ax.set_ylabel('功率 (MW)')
    ax.set_title(f'E4 {tag}: 样本 {cid}（{site} 站，{fc.time.iloc[0].date()}）')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(alpha=0.3)
    ax2 = axes[1]
    # 预报日的 lmd 不在 fc 里？fc = c.iloc[-96:] 含全部列（本地验证真值可得，仅诊断用）
    has_lmd = 'lmd_ghi' in fc.columns and fc.lmd_ghi.notna().all()
    ax2.plot(hours, fc.nwp_ghi, 'C3-', lw=1.5, label='nwp_ghi 预报')
    if has_lmd:
        ax2.plot(hours, fc.lmd_ghi, 'C4--', lw=1.5, label='lmd_ghi 实测')
    ax2.set_ylabel('GHI (W/m²)')
    ax2.set_xlabel('时刻 (h)')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    p = outdir / f'e4_{tag}_{cid}.png'
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print('saved', p)
    # 归因数字
    day = fc.nwp_ghi > 2
    bias = (fc.nwp_ghi - truth * 0) if False else None
    if has_lmd:
        ghi_err = (fc.nwp_ghi.to_numpy(float)[day] - fc.lmd_ghi.to_numpy(float)[day])
        print(f'  日间 GHI 预报偏差: mean {ghi_err.mean():.1f}, MAE {np.abs(ghi_err).mean():.1f} W/m2')
        # 清晴比与门控 CV
        lmd = hist.lmd_ghi.to_numpy(float); nwp = hist.nwp_ghi.to_numpy(float)
        n = len(lmd)//96
        rl = lmd[-n*96:].reshape(n,96)[-3:].sum(1); rn = np.maximum(nwp[-n*96:].reshape(n,96)[-3:].sum(1),1e-6)
        r = rl/rn
        print(f'  近3日清晴比: {np.round(r,3)}  CV={r.std()/r.mean():.3f}')


plot_case(worst, 'worst')
plot_case(divergent, 'divergent')

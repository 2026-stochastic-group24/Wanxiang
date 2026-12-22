"""E1 终版消融表：SeasonalNaive / ridge0 / bmedian / gbm / ens3(L2 off) / ens3+L2。

两套口径：
  内层 CV：1-9 月拟合，10-01..11-29 每日滚动（53 窗/站），含 11 月子窗（冬季代理）；
  外层：run.py 同口径 12 样本（12-07/15/23/31 × ABC），拟合 1-01..11-29。
输出 csv + markdown 表，供报告直接引用。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solution as S
import solution_baseline

root = Path(__file__).resolve().parents[1]
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
cutoff = train.time.min() + pd.Timedelta(days=int(365 - 32))
tr = train[train.time < cutoff].copy()

INNER_DAYS = 60
inner_start = tr.time.max().normalize() - pd.Timedelta(days=INNER_DAYS - 1)
fit_df = tr[tr.time < inner_start]
inner_df = tr[tr.time >= inner_start]
NOV_START = pd.Timestamp(fit_df.time.max().year, 11, 1)

MODELS = ['SeasonalNaive', 'ridge0', 'bmedian', 'gbm', 'ens3', 'ens3_L2']


def pred_all(models, base_models, site, day_df, hist=None, l2=False):
    """返回 {model_name: pred(96,)}。"""
    ghi = day_df.nwp_ghi.to_numpy(float)
    temp = day_df.nwp_temp.to_numpy(float)
    times = day_df.time.to_numpy()
    cap = float(day_df.capacity_mw.iloc[0])
    day = ghi > S.GHI_DAY_THRESHOLD
    m = models[site]
    out = {}

    r1 = np.clip(m['coef'] * ghi / 1000.0, 0, 1)
    p1 = np.where(day, r1 * cap, 0.0)
    out['ridge0'] = np.clip(p1, 0, cap)

    r2 = np.interp(ghi, m['centers'], m['values'])
    out['bmedian'] = np.clip(np.where(day, r2 * cap, 0.0), 0, cap)

    ratio = np.zeros(96)
    if day.any():
        s, co = S._tod_features(times[day])
        ratio[day] = m['model'].predict(np.column_stack([ghi[day], temp[day], s, co]))
    out['gbm'] = np.clip(np.where(day, ratio * cap, 0.0), 0, cap)

    out['ens3'] = np.clip((out['ridge0'] + out['bmedian'] + out['gbm']) / 3.0, 0, cap)

    if l2 and hist is not None:
        ghi_l2 = S._apply_l2(ghi, hist)
        day2 = ghi_l2 > S.GHI_DAY_THRESHOLD
        r1b = np.clip(m['coef'] * ghi_l2 / 1000.0, 0, 1)
        p1b = np.clip(np.where(day2, r1b * cap, 0.0), 0, cap)
        r2b = np.interp(ghi_l2, m['centers'], m['values'])
        p2b = np.clip(np.where(day2, r2b * cap, 0.0), 0, cap)
        ratio_b = np.zeros(96)
        if day2.any():
            s, co = S._tod_features(times[day2])
            ratio_b[day2] = m['model'].predict(
                np.column_stack([ghi_l2[day2], temp[day2], s, co]))
        p3b = np.clip(np.where(day2, ratio_b * cap, 0.0), 0, cap)
        out['ens3_L2'] = np.clip((p1b + p2b + p3b) / 3.0, 0, cap)
    else:
        out['ens3_L2'] = out['ens3']
    return out


def inner_eval():
    models = S.fit(fit_df.copy())
    res = {n: {s: [] for s in 'ABC'} for n in MODELS}
    res_nov = {n: {s: [] for s in 'ABC'} for n in MODELS}
    for site, d in inner_df.groupby('site'):
        d = d.sort_values('time').reset_index(drop=True)
        n_days = len(d) // 96
        for i in range(7, n_days):
            day_df = d.iloc[i * 96:(i + 1) * 96]
            hist = d.iloc[max(0, (i - 7) * 96):i * 96]
            if len(day_df) < 96:
                break
            truth = day_df.power_mw.to_numpy(float)
            cap = float(day_df.capacity_mw.iloc[0])
            preds = pred_all(models, None, site, day_df, hist=hist, l2=True)
            preds['SeasonalNaive'] = hist.power_mw.to_numpy(float)[-96:]
            date = day_df.time.iloc[0]
            for n in MODELS:
                e = (np.abs(preds[n] - truth) / cap).mean() * 100
                res[n][site].append(e)
                if date >= NOV_START:
                    res_nov[n][site].append(e)
    return res, res_nov


def outer_eval():
    models = S.fit(tr.copy())
    base = solution_baseline.fit(tr.copy())
    cases, labels = [], []
    for site, d in train[train.time >= cutoff].groupby('site'):
        for i in range(4):
            c = d.iloc[i * 768:(i + 1) * 768]
            cases.append((f'{site}{i+1:02d}', site, c.iloc[:-96], c.iloc[-96:, :5], c.iloc[-96:]))
    res = {n: [] for n in MODELS}
    for cid, site, hist, fc, lab in cases:
        truth = lab.power_mw.to_numpy(float)
        cap = float(fc.capacity_mw.iloc[0])
        day_df = fc.copy()
        day_df['power_mw'] = np.nan
        preds = pred_all(models, base, site, fc, hist=hist, l2=True)
        preds['SeasonalNaive'] = hist.power_mw.to_numpy(float)[-96:]
        for n in MODELS:
            res[n].append((np.abs(preds[n] - truth) / cap).mean() * 100)
    return res


def fmt(per_site_or_list):
    if isinstance(per_site_or_list, dict):
        vals = [np.mean(v) for v in per_site_or_list.values() if v]
        return np.mean(vals) if vals else np.nan
    return np.mean(per_site_or_list)


def main():
    res_in, res_nov = inner_eval()
    res_out = outer_eval()
    rows = []
    for n in MODELS:
        rows.append(dict(
            model=n,
            inner_full=fmt(res_in[n]),
            inner_nov=fmt(res_nov[n]),
            outer12=fmt(res_out[n]),
            outer_A=np.mean(res_out[n][0:4]), outer_B=np.mean(res_out[n][4:8]),
            outer_C=np.mean(res_out[n][8:12]),
        ))
    df = pd.DataFrame(rows)
    out_csv = Path(__file__).parent / 'e1_final_table.csv'
    df.to_csv(out_csv, index=False, float_format='%.4f')
    print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'\n已存 {out_csv}')
    # markdown
    md = ['| 方法 | 内层CV全窗 | 内层CV11月 | 外层12样本 |',
          '| --- | ---: | ---: | ---: |']
    for _, r in df.iterrows():
        md.append(f"| {r.model} | {r.inner_full:.4f}% | {r.inner_nov:.4f}% | {r.outer12:.4f}% |")
    (Path(__file__).parent / 'e1_final_table.md').write_text('\n'.join(md), encoding='utf-8')


if __name__ == '__main__':
    main()

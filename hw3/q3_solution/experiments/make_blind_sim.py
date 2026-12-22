"""盲测 CLI 路径模拟：构造 history/forecast 文件夹（3 站，用训练期最后 8 天），跑 run.py 文件夹模式。"""
import pandas as pd
from pathlib import Path

root = Path(__file__).resolve().parents[1]
train = pd.read_csv(root / 'train.csv', parse_dates=['time'])
out = root / 'experiments' / '_blind_sim'
out.mkdir(exist_ok=True)
cols_f = ['site', 'time', 'capacity_mw', 'nwp_ghi', 'nwp_temp']
rows_h, rows_f = [], []
for site, d in train.groupby('site'):
    c = d.iloc[-8 * 96:]
    h = c.iloc[:-96].copy()
    f = c.iloc[-96:][cols_f].copy()
    h['case_id'] = site + '_blind'
    f['case_id'] = site + '_blind'
    rows_h.append(h)
    rows_f.append(f)
pd.concat(rows_h).to_csv(out / 'history.csv', index=False)
pd.concat(rows_f).to_csv(out / 'forecast.csv', index=False)
print('sim cases written:', out)

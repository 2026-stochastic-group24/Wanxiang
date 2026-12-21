# -*- coding: utf-8 -*-
import pandas as pd, numpy as np

df = pd.read_csv(r"C:\Users\p'c\.openclaw\workspace\hw3-random\Wanxiang_PV_Student\train.csv", parse_dates=["time"])
print(df.shape)
print(df.dtypes.to_dict())
for site, d in df.groupby("site"):
    cap = d.capacity_mw.unique()
    print(f"\n=== site {site} cap={cap} rows={len(d)} span {d.time.min()} .. {d.time.max()}")
    day = d.set_index("time").resample("1D").agg(
        ghi_max=("lmd_ghi", "max"),
        power_sum=("power_mw", "sum"),
        nwp_bias=("nwp_ghi", "mean"),
        lmd_mean=("lmd_ghi", "mean"),
    )
    day["clearness_proxy"] = day.power_sum / day.capacity_mw.iloc[0] if False else day.power_sum / cap[0]
    print("daily clearness proxy quantiles:", np.round(day.clearness_proxy.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).values, 3))
    # NWP bias: mean(lmd_ghi - nwp_ghi) daily, and its day-to-day autocorr
    dd = d.set_index("time").resample("1D").apply(lambda x: (x.lmd_ghi - x.nwp_ghi).mean())
    print("daily NWP bias mean/std/lag1-autocorr:", round(dd.mean(), 2), round(dd.std(), 2), round(dd.autocorr(1), 3))
    # power vs ghi relation nonlinearity check: ratio at high ghi
    hi = d[d.lmd_ghi > 600]
    ratio = (hi.power_mw / cap[0]) / (hi.lmd_ghi / 1000)
    print("ratio power/(ghi) at ghi>600: mean %.3f std %.3f" % (ratio.mean(), ratio.std()))
    night = d[d.lmd_ghi <= 1]
    print("night power max:", round(night.power_mw.max(), 4) if len(night) else "n/a")
    # temp correlation with residual of simple linear fit
    x = d.lmd_ghi / 1000
    y = d.power_mw / cap[0]
    coef = (x @ y) / (x @ x + 1e-9)
    resid = y - coef * x
    mask = d.lmd_ghi > 200
    print("corr(resid, temp) at ghi>200:", round(np.corrcoef(resid[mask], d.lmd_temp[mask])[0, 1], 3))

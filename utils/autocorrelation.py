import pandas as pd, numpy as np

d = pd.read_csv("data/walkforward/daily_ic.csv")
for sig in ["imbalance", "ridge"]:
    for h in [1, 5, 10, 30]:
        x = (d[(d.signal == sig) & (d.horizon_s == h)]
               .sort_values("day")["ic"].reset_index(drop=True))
        n = len(x)
        t = x.mean() / (x.std(ddof=1) / np.sqrt(n))
        r = x.autocorr(lag=1)
        print(f"{sig:9s} h={h:2d}  t={t:6.2f}  lag-1 autocorr={r:5.2f}  "
              f"adjusted t={t * np.sqrt((1 - r) / (1 + r)):6.2f}")
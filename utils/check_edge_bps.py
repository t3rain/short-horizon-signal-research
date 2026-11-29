import numpy as np, pandas as pd
from pathlib import Path
from signal_research.dataset import find_days, load_columns
from signal_research.labels import make_labels
from signal_research.trading import trailing_threshold

root = Path("data"); z = np.load("data/walkforward/preds_ridge.npz")
dates = [str(d) for d in z["days"]]
horizons = [int(h) for h in z["horizons"]]; hi = horizons.index(10)
days = find_days(root, "BTCUSDT"); first = [d for d, _ in days].index(dates[0])
cols = load_columns(days[first:first + len(dates)], ["mid"])
import sys
RAW = "--raw" in sys.argv     # --raw: the old, unnormalised predictions (shows the drift)
pred = [z["preds"][k][:, hi].astype(float) for k in range(len(dates))]
if not RAW:   # same signal as 04: remove the intercept, divide by the fold's scale
    pred = [(p - z["ybar"][k, hi]) / z["scale"][k, hi] for k, p in enumerate(pred)]
print("signal:", "raw ridge predictions" if RAW else "ridge predictions normalised by fold scale")
label = [make_labels(c["mid"], (10,), 1)[10] for c in cols]
ap = [np.abs(p) for p in pred]

rows = []
for k in range(1, len(dates)):
    r = {"day": dates[k]}
    for q in (0.10, 0.05):
        thr = trailing_threshold(ap, k, q, 5)
        ok = (ap[k] > thr) & np.isfinite(label[k])
        r[f"n_{q}"] = int(ok.sum())
        r[f"edge_{q}"] = float(np.mean(np.sign(pred[k][ok]) * label[k][ok])) if ok.any() else np.nan
    rows.append(r)
df = pd.DataFrame(rows)
print(df.round(3).to_string())
print(df.describe().round(3))
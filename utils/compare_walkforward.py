"""One-off check: the new 03 run must give exactly the same predictions and IC as the old one.
Usage: python utils/compare_walkforward.py data/walkforward_old data/walkforward
"""
import sys
import numpy as np
import pandas as pd

a, b = sys.argv[1], sys.argv[2]
za, zb = np.load(f"{a}/preds_ridge.npz"), np.load(f"{b}/preds_ridge.npz")
print("NaN pattern identical:", bool((np.isnan(za["preds"]) == np.isnan(zb["preds"])).all()))
print("max |pred difference|:", float(np.nanmax(np.abs(za["preds"] - zb["preds"]))))
ia, ib = pd.read_csv(f"{a}/daily_ic.csv"), pd.read_csv(f"{b}/daily_ic.csv")
print("max |daily IC difference|:", float((ia.select_dtypes("number") - ib.select_dtypes("number")).abs().max().max()))
print("rho identical:", pd.read_csv(f"{a}/rho.csv").equals(pd.read_csv(f"{b}/rho.csv")))
if "scale" in zb.files:
    s = zb["scale"]
    hi = list(zb["horizons"]).index(10)
    print("\nfold signal scale at h=10 s: min %.3g  median %.3g  max %.3g  (max/min = %.1f)"
          % (s[:, hi].min(), np.median(s[:, hi]), s[:, hi].max(), s[:, hi].max() / s[:, hi].min()))
    print("raw prediction std of the test day, max/min across folds: %.1f"
          % (lambda v: v.max() / v.min())(np.array([np.nanstd(p[:, hi]) for p in zb["preds"]])))

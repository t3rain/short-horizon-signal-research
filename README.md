# Short-horizon signal research on BTCUSDT perpetual futures

Can the top of the order book predict the next few seconds of mid-price, and is any of it tradable
after fees? Short answer: **yes to the first, no to the second.** The signal is real and
statistically solid, but it is worth roughly 0.1 to 0.3 bps per trade against about 10 bps
(taker), 7 bps (taker entry, passive exit) or 4 bps (maker, optimistic) of round-trip cost.

## Setup

- **Data:** Binance USD-M BTCUSDT `bookTicker` and `aggTrades`, 2024-01-01 to 2024-03-30 (90 days).
- **Grid:** one row per second, labelled by its end time. Features use only the last event strictly
  before that second.
- **Target:** forward mid-price return in bps, `(mid[t+L+h] / mid[t+L] - 1) * 1e4`, with
  execution latency L = 1 s and horizons h = 1, 5, 10, 30 s. **Primary: h = 10 s.**
- **Features:** 15 book/trade state features (imbalance, spread, depth, update rate, signed order
  and trade flow, and so on).
- **Baseline:** the raw top-of-book imbalance, scored as is, with no fitting. Declared before any
  results were looked at.
- **Model:** ridge regression on all 15 features, one model per horizon, solved in closed form from
  per-day sufficient statistics. The shrinkage strength is chosen on validation IC. Before any
  thresholding, predictions are divided by their fold's own signal scale (see "What did not work").
- **Validation:** expanding-window walk-forward at day level. 30 days minimum training (25 fit +
  5 validation), 60 out-of-sample test days (2024-01-31 to 2024-03-30), 60 s purge between train
  and test.
- **Metric:** Spearman IC per day, then mean and t-statistic across days. Comparisons between
  signals are paired by day.

## Results

Mean daily IC over the 60 test days (t-statistic across days in brackets):

| Horizon | Imbalance (baseline) | Ridge | Ridge - imbalance (paired t) |
|---|---|---|---|
| 1 s | 0.1928 (18.4) | 0.1902 (18.2) | -0.0026 (-6.8) |
| 5 s | 0.1627 (12.3) | 0.1608 (12.3) | -0.0019 (-4.6) |
| **10 s** | **0.1278 (11.2)** | **0.1268 (11.3)** | **-0.0010 (-1.5)** |
| 30 s | 0.0679 (10.1) | 0.0712 (10.6) | +0.0033 (+3.3) |

![Daily IC over the 60 test days](docs/figures/ic_over_time.png)

- Almost all of the signal is in one raw feature. Ridge on all 15 features is slightly worse than
the single imbalance feature at 1 and 5 s, indistinguishable at 10 s, and slightly better at 30 s.
- Realised 10 s return by tenth of the ridge prediction: -0.27 bps in the lowest tenth, +0.29 bps in
the highest; top minus bottom +0.57 bps (t = 16). For the raw imbalance: -0.29 and +0.31, top
minus bottom +0.60 bps (t = 20).
- Daily ICs are positively autocorrelated (lag-1 autocorrelation about 0.7, because volatility regimes persist for days), so     the t-statistics above overstate the evidence. A simple correction, multiplying t by √((1 − r)/(1 + r)), cuts them by more than half: the imbalance IC is still strongly significant (adjusted t about 7.2, 5.0, 4.7 and 4.7 at 1, 5, 10 and 30 s), but the ridge-minus-imbalance differences shrink to about −3.5, −3.6, −1.0 and +1.7. The correction assumes a simple AR(1) pattern; a Newey-West standard error would be the more careful version.

### Costs and PnL

Trade only the strongest predictions (|prediction| above the level that the top x% of the previous
5 days' predictions would have cleared), one position at a time, held for 10 s. Gross edge per
trade is also the break-even round-trip cost. The same rule is applied to ridge and to the raw
imbalance.

| Nominal top fraction | Ridge: trades per day | Ridge: gross bps per trade | Imbalance: trades per day | Imbalance: gross bps per trade |
|---|---|---|---|---|
| 10% | 3,403 | 0.258 | 3,857 | 0.286 |
| 5% | 2,034 | 0.217 | 2,608 | 0.278 |
| 2% | 940 | 0.198 | 1,375 | 0.239 |
| 1% | 486 | 0.133 | 789 | 0.236 |
| 0.5% | 256 | 0.176 | 431 | 0.223 |
| 0.1% | 74 | 0.227 | 91 | 0.236 |

| Round-trip cost | bps |
|---|---|
| Taker: 2 x 5 bps fee + spread crossed (the spread is about 0.02 bps on BTCUSDT) | about 10 |
| Mixed: taker fee to enter, a resting limit order to exit (5 + 2 bps; the half spread paid on entry is earned back on exit, so the spread nets out). Assumes the exit fills in time | about 7 |
| Maker: 2 x 2 bps fee, assuming every order fills and there is no adverse selection | about 4 |

![Gross edge per trade against round-trip costs](docs/figures/edge_vs_cost.png)

At the best threshold the edge is about 0.29 bps per trade for the raw imbalance and 0.26 for ridge.
For the imbalance that is roughly 14 times too small for a maker (an upper bound), 24 times for
taker entry with a passive exit, and 35 times for a taker. Net per trade is about -3.7, -6.7 and
-9.7 bps (ridge: -3.7, -6.7 and -9.8). The bars (ridge) are labelled with the nominal threshold and,
in brackets, the share of rows that actually cleared it (see "What did not work").

Threshold chosen on the first 29 test days and judged on the last 30, mean daily PnL. Ridge: zero
cost +789 bps/day (t = 10.3), maker -222 (t = -3.4), mixed -424 (t = -3.6), taker -633 (t = -3.6).
Raw imbalance: +930 (t = 12.0), -344, -618 and -894 (t = -8.1, -8.3, -8.4). With costs, the rule
picks the smallest fraction (fewest trades), which loses least, and the loss is reliably negative.
**There is no profitable configuration.** The deciding fact is the per-trade arithmetic above, not
the t-statistic of the 30-day totals (daily PnL is autocorrelated too).

### The edge depends on the market regime

IC is much higher on quiet days. The daily imbalance IC at 10 s ranges from 0.004 to 0.34; the mean
is 0.10 on weekdays (43 days) and 0.21 on weekends (17 days). It correlates -0.93 with log same-day
volatility. Split by *previous-day* volatility (usable in real time), ridge, top 1% of predictions:

| Previous-day volatility | IC | Label std (bps) | Gross bps per trade |
|---|---|---|---|
| Low | 0.208 | 2.1 | 0.17 |
| Middle | 0.115 | 3.0 | 0.15 |
| High | 0.057 | 4.3 | 0.10 |

![Daily IC against same-day volatility](docs/figures/ic_vs_volatility.png)

IC is scale-free, and the label's standard deviation grows with volatility, so the edge in bps falls
somewhat less than the IC does. The raw imbalance shows the same pattern at higher levels (0.30,
0.24 and 0.19 bps). Even the best regime is far below costs.

## Checks

- **Unit and perturbation tests:** changing any data after time t must not change features at t;
  changing test-day data must not change predictions for earlier days.
- **Placebo:** scoring the signal against another day's labels, or against its own day's labels
  rotated by 1 h or 6 h, gives IC about 0. Note: this checks for patterns shared by signal and
  label and shows the null noise level. It does **not** detect look-ahead; in a planted-leak test
  the real IC was 0.83 and the placebo still 0.
- **Latency decay:** IC falls as the assumed latency L rises, which is what a real, perishable
  signal does and what a look-ahead bug would not do.

  ![IC against assumed execution latency](docs/figures/ic_vs_latency.png)
- **Purge sensitivity:** a 3,600 s purge instead of 60 s changes ridge IC by at most 0.0005.
- **Data repair:** 19 `bookTicker` days were interleaved in Binance's own CSV. They are re-sorted
  by `update_id`. Their higher IC turned out to be the volatility regime (after controlling for
  volatility, update rate and weekends, the repaired-day effect is -0.0065, t = -0.55).

## What did not work

- **Ridge did not beat a single feature.** The signal is close to one-dimensional: a linear
  combination of all 15 features is no better than raw imbalance at horizons up to 10 s. In trading
  terms it is worse: at every threshold the raw imbalance has the larger gross edge per trade (0.24
  against 0.13 bps at the top 1%), and ridge's most extreme predictions are not its most informative
  (its two lowest deciles are nearly equal). A plausible reason, not tested here: IC is dominated by
  the bulk of the distribution, while the extremes of the fitted combination are driven by
  fat-tailed flow features and by offsetting coefficients on the near-duplicate `imbalance` and
  `micro_dev_bps` features.
- **Nothing survives costs.** Not at any threshold or regime tested, and not under the optimistic
  maker assumption or a taker-entry, passive-exit mix.
- **Same-day volatility is not a filter.** It explains IC beautifully but is unknown in advance.
- **Choosing ridge strength by squared error** hurt at weak signal (IC 0.013 versus 0.020 at a
  10 s latency), so strength is chosen by validation IC. Not an issue at L = 1 s.
- **The trailing-quantile threshold drifted, and the cause was the ridge strength.** The level for
  "top x%" comes from the previous 5 days' predictions. IC is rank-based and almost flat in the
  strength rho (at 10 s the mean validation IC moves by about 0.004 across the whole grid, and the
  best rho beats the runner-up by less than 0.0001 in 40 of 60 folds), so the chosen rho is close to
  a coin flip between 1e-6 and 100. But rho sets the *scale* of the predictions: the standard
  deviation of the fitted signal varied 46-fold across folds. The trailing threshold pooled
  predictions of different scale, so "top 10%" cleared no rows at all on 8 days and 82,989 (96% of
  the day) on 2024-03-12. The fix is to divide each fold's prediction (less its intercept) by that
  fold's signal scale. Predictions, IC and chosen rho are unchanged. Afterwards no day is empty and
  the daily count of top-10% signals ranges from 3,184 to 15,897 against a nominal 8,640; the
  remaining spread follows the market regime.
- **Edge per signal at the extreme thresholds is still not interpretable.** For ridge it reads
  0.26, 0.23, 0.28, 0.31, 0.42 and 1.02 bps from the top 10% to the top 0.1%, but overlapping
  signals arrive in clusters; with one position at a time the same top 0.1% gives 0.23 bps (t = 1.1).
  I do not interpret its shape.

## Limitations

- One symbol, one quarter, one fee schedule; a single regime sequence.
- Only a linear model is evaluated here. A non-linear model might extract more of the signal; the
  conclusion above is about ridge and the raw feature.
- 1-second bars throw away everything inside the second; real HFT edge lives in microseconds.
- 1 s latency is far slower than a colocated trader.
- Costs: Binance regular-user fees (maker 0.02%, taker 0.05%, 10% BNB discount not applied); higher
  VIP tiers or rebates would lower them. No market impact, no queue position, no funding.
- The maker scenario ignores fill probability and adverse selection (filled when price moves against you), so it is optimistic.
- The mixed scenario assumes the passive exit fills at the quote within the 10 s hold; if it does not, you either carry the position or cross the spread and pay the taker fee.

## Future extensions

- **Tail test:** edge by fine bucket in the top and bottom 1% of predictions, ridge against imbalance.
- **Ridge strength:** gross per trade split by the chosen rho; a floor on rho, or dropping the
  near-duplicate `micro_dev_bps`.
- **Non-linear models** (for example gradient-boosted trees) on the same walk-forward.
- **Execution:** queue position, fill probability and adverse selection for passive orders.
- **Longer horizons**, where the edge per trade can be larger relative to costs.
- **Rolling window** instead of an expanding one; Newey-West standard errors for the t-statistics.
- **Fee tier:** check the 2024 fee schedule for the tier actually used.

## Layout

```
scripts/   01_fetch_binance.py  02_build_features.py  03_run_walkforward.py  04_costs_and_pnl.py
utils/     audit_raw.py  check_csv_order.py  check_edge_bps.py  diagnose_repaired_days.py
           latency_table.py  list_runs.py  make_plots.py  placebo_checks.py  rho_diagnostic.py
src/signal_research/   config, features, labels, metrics, dataset, walkforward, placebo, trading
tests/     pytest suite (features, labels, metrics, walk-forward, placebo, trading)
docs/figures/          the figures above
NOTES.md   running log: decisions, data findings, lessons
```

## Reproduce

```
pip install -r requirements.txt
pip install -e .
python scripts/01_fetch_binance.py download --start 2024-01-01 --end 2024-03-30
python utils/audit_raw.py
python scripts/02_build_features.py --start 2024-01-01 --end 2024-03-30
pytest
python scripts/03_run_walkforward.py            # ridge + baselines -> data/walkforward
python scripts/04_costs_and_pnl.py              # deciles, edge, costs, regimes
python utils/placebo_checks.py
python utils/diagnose_repaired_days.py
python utils/make_plots.py                      # -> docs/figures
```

The latency figure also needs runs at other latencies, for example
`python scripts/03_run_walkforward.py --latency 5 --out data/wf_L5`, one folder per latency
(`wf_L0`, `wf_L2`, `wf_L5`, `wf_L10`). `python utils/list_runs.py` lists every results folder with
the settings that produced it.

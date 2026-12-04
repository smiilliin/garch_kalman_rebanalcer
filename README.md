# GARCH-Student-t + Kalman trained pipeline

A dynamic portfolio risk management system that combines GARCH-Student-t and Kalman filtering to estimate market volatility and adapt portfolio allocations to evolving risk conditions.

## What is trained?

### 1) Zero-mean GARCH(1,1)-Student-t

Estimated jointly by maximum likelihood:
- omega
- alpha
- beta
- Student-t degrees of freedom (df)

Conditional mean is fixed to zero in this baseline. Student-t innovations are
standardized to unit variance, so the GARCH recursion is the conditional variance.

### 2) Scalar Kalman state-space model

Estimated by maximizing the Gaussian innovation likelihood:
- phi: latent-state persistence
- q: process-noise variance
- r: observation-noise variance

The state and covariance are then recursively updated each intraday interval.

## Expected input

For each ticker:
- `daily_returns`: 1D chronological array of daily decimal returns.
- `intraday_realized_variances`: 2D chronological array shaped `[days, 4]`,
  each row holding the realized variance for each of four intraday intervals.

Example:
```python
data_by_ticker = {
    "449190.KS": {
        "daily_returns": returns,
        "intraday_realized_variances": intraday_rv,  # shape (n_days, 4)
    }
}
```

Train:
```python
from trainer import train_universe
trained = train_universe(data_by_ticker)
```

## Yahoo Finance Korean-market backtest

Run `python main.py` to fetch adjusted 1-hour bars for the five Korean listings
`449190.KS`, `452360.KS`, `319640.KS`, `261240.KS`, and `153130.KS`. Yahoo
Finance does not require API credentials. The script uses the first 80% of
shared sessions for training and backtests the remaining 20% chronologically.
It converts KRX-session bars (09:00-15:30 Asia/Seoul) into four intraday
intervals, then reports annualized return/volatility, Sharpe ratio, maximum
drawdown, and turnover against the fixed strategic weights.

Yahoo's 1-hour history is limited to about two years; this project defaults to
700 calendar days and rejects lookbacks above 720 days. The hourly bars are a
coarser realized-variance estimate than 5-minute bars.

The script saves `backtest_results.png` with equity, drawdown, and allocation
charts, and `trained_models.json` with the fitted model parameters and latest
GARCH/Kalman inference states. The JSON artifact omits API credentials and raw
market bars. Its parameters are fit through the training end date; its recursive
states are advanced through the end of the backtest.

Load saved models with:
```python
from model_store import load_trained_models

models = load_trained_models("trained_models.json")
forecast = models["449190.KS"].forecast_interval(interval_index=0)
```

## Comparing risk settings

Run `python parameter_sweep.py` to compare a baseline with one-at-a-time
variations of risk aversion, EWMA smoothing, rebalance band, and shock threshold.
The script fetches Yahoo data once, then evaluates each candidate on three
expanding walk-forward folds (starting with 55% of the sessions for training).
It prints candidates ranked by mean fold Sharpe ratio and writes each fold's
metrics to `parameter_sweep_results.csv`. This reruns model fitting for each
candidate and fold, so execution may take a while. Override the history, folds,
or output path with `--lookback-days`, `--folds`, and `--output`.

Yahoo data is accessed with `yfinance`; plotting uses Matplotlib.

Hourly bars are an approximation of realized variance, not tick-level
measurements. The first interval includes the return from the previous close to
the first regular-session bar. The backtest assumes no fees,
slippage, taxes, or market impact, and is not evidence of future performance or
investment advice.

## Forecast/update loop

Before an interval starts:
```python
forecast = trained["449190.KS"].forecast_interval(interval_index=0)
```

After the interval closes:
```python
update = trained["449190.KS"].kalman.update(
    realized_variance=observed_interval_rv,
    baseline_interval_variance=(
        trained["449190.KS"].garch.forecast_next().variance
        * trained["449190.KS"].interval_fractions[0]
    ),
)
```

Then use the updated Kalman state to forecast the NEXT interval. The forecast used
to score a completed interval must have been generated before that interval began.

## Important caveats

- Equal interval fractions are placeholders. Estimate them from historical time-of-day
  variance profiles; pass them to `train_universe`.
- This training routine uses fitted GARCH conditional variance paths to build KF
  observations. For strict walk-forward evaluation, refit/forecast GARCH chronologically
  and build each KF observation using only information available before that day.
- The KF observation model assumes Gaussian errors in log variance ratios. Realized
  variance errors may be non-Gaussian and heteroskedastic; treat this as a baseline.
- GARCH and KF are fitted per ticker independently; cross-asset correlations are not modeled.
- No broker execution, costs, taxes, cash constraints, or full portfolio optimizer are included.
- Synthetic example data is for smoke testing only, not evidence of model performance.

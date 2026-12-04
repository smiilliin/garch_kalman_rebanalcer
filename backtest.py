from __future__ import annotations

import numpy as np

from portfolio import PortfolioRiskAllocator, PortfolioRiskConfig
from model_store import save_trained_models
from trainer import train_universe


def _performance_metrics(daily_returns):
    returns = np.asarray(daily_returns, dtype=float)
    if returns.ndim != 1 or len(returns) == 0:
        raise ValueError("At least one daily portfolio return is required.")
    if not np.all(np.isfinite(returns)) or np.any(returns <= -1.0):
        raise ValueError("Portfolio returns must be finite and greater than -100%.")

    equity = np.cumprod(1.0 + returns)
    drawdown_path = np.concatenate(([1.0], equity))
    drawdowns = drawdown_path / np.maximum.accumulate(drawdown_path) - 1.0
    daily_volatility = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    sharpe = (
        float(np.mean(returns) / daily_volatility * np.sqrt(252))
        if daily_volatility > 0
        else None
    )

    return {
        "total_return": float(equity[-1] - 1.0),
        "annualized_return": float(equity[-1] ** (252.0 / len(returns)) - 1.0),
        "annualized_volatility": float(daily_volatility * np.sqrt(252)),
        "sharpe_ratio": sharpe,
        "max_drawdown": float(np.min(drawdowns)),
    }


def run_backtest(
    data_by_ticker,
    strategic_weights,
    train_fraction=0.8,
    config: PortfolioRiskConfig | None = None,
    model_output_path=None,
    model_metadata=None,
):
    """Run a chronological, interval-by-interval out-of-sample backtest."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between zero and one.")
    if not strategic_weights or any(
        not np.isfinite(weight) or weight < 0
        for weight in strategic_weights.values()
    ):
        raise ValueError("Provide finite, non-negative strategic weights.")
    weight_total = sum(strategic_weights.values())
    if weight_total <= 0:
        raise ValueError("Strategic weights must have a positive sum.")

    tickers = tuple(strategic_weights)
    missing_tickers = [ticker for ticker in tickers if ticker not in data_by_ticker]
    if missing_tickers:
        raise ValueError(f"Missing market data for tickers: {missing_tickers}")
    first_ticker = tickers[0]
    dates = data_by_ticker[first_ticker].get("dates")
    daily_returns = {}
    interval_returns = {}
    realized_variances = {}

    for ticker in tickers:
        item = data_by_ticker[ticker]
        returns = np.asarray(item["daily_returns"], dtype=float)
        interval_ret = np.asarray(item["interval_returns"], dtype=float)
        interval_rv = np.asarray(item["intraday_realized_variances"], dtype=float)
        if (
            returns.ndim != 1
            or interval_ret.shape != (len(returns), 4)
            or interval_rv.shape != (len(returns), 4)
        ):
            raise ValueError(f"{ticker}: market-data arrays have incompatible shapes.")
        if (
            not np.all(np.isfinite(returns))
            or not np.all(np.isfinite(interval_ret))
            or not np.all(np.isfinite(interval_rv))
            or np.any(interval_rv <= 0)
        ):
            raise ValueError(f"{ticker}: market data contains invalid values.")
        item_dates = item.get("dates")
        if (
            (item_dates is None) != (dates is None)
            or (
                item_dates is not None
                and list(item_dates) != list(dates)
            )
        ):
            raise ValueError("Ticker data must have identical, aligned dates.")
        if dates is not None and len(dates) != len(returns):
            raise ValueError(f"{ticker}: dates and returns have different lengths.")
        daily_returns[ticker] = returns
        interval_returns[ticker] = interval_ret
        realized_variances[ticker] = interval_rv

    session_count = len(daily_returns[first_ticker])
    if any(len(values) != session_count for values in daily_returns.values()):
        raise ValueError("Ticker return series must have identical lengths.")
    train_count = int(session_count * train_fraction)
    test_count = session_count - train_count
    if train_count < 100:
        raise ValueError("The training split must contain at least 100 sessions.")
    if test_count < 1:
        raise ValueError("The test split must contain at least one session.")

    training_data = {
        ticker: {
            "daily_returns": daily_returns[ticker][:train_count],
            "intraday_realized_variances": realized_variances[ticker][:train_count],
        }
        for ticker in tickers
    }
    interval_shares = np.mean(
        [
            np.mean(
                training_data[ticker]["intraday_realized_variances"]
                / training_data[ticker]["intraday_realized_variances"].sum(
                    axis=1, keepdims=True
                ),
                axis=0,
            )
            for ticker in tickers
        ],
        axis=0,
    )
    interval_fractions = tuple(interval_shares / interval_shares.sum())
    trained = train_universe(training_data, interval_fractions=interval_fractions)
    engine = PortfolioRiskAllocator(
        trained,
        strategic_weights,
        config=config or PortfolioRiskConfig(),
    )

    base_weights = {
        ticker: weight / weight_total
        for ticker, weight in strategic_weights.items()
    }
    current_weights = dict(base_weights)
    strategy_daily_returns = []
    benchmark_daily_returns = []
    cumulative_turnover = 0.0
    weights_history = {ticker: [] for ticker in tickers}
    prior_forecasts = engine.start_interval(interval_index=0)

    for day_index in range(train_count, session_count):
        strategy_return = 0.0
        benchmark_return = 0.0

        for interval_index in range(4):
            interval_asset_returns = {
                ticker: float(interval_returns[ticker][day_index, interval_index])
                for ticker in tickers
            }
            strategy_interval_return = sum(
                current_weights[ticker] * interval_asset_returns[ticker]
                for ticker in tickers
            )
            benchmark_interval_return = sum(
                base_weights[ticker] * interval_asset_returns[ticker]
                for ticker in tickers
            )
            strategy_return = (
                (1.0 + strategy_return) * (1.0 + strategy_interval_return) - 1.0
            )
            benchmark_return = (
                (1.0 + benchmark_return) * (1.0 + benchmark_interval_return) - 1.0
            )
            drifted_weights = {
                ticker: (
                    current_weights[ticker]
                    * (1.0 + interval_asset_returns[ticker])
                    / (1.0 + strategy_interval_return)
                )
                for ticker in tickers
            }

            interval_rv = {
                ticker: float(realized_variances[ticker][day_index, interval_index])
                for ticker in tickers
            }
            finish_args = {}
            if interval_index == 3:
                finish_args["realized_daily_returns"] = {
                    ticker: float(daily_returns[ticker][day_index])
                    for ticker in tickers
                }
            result = engine.finish_interval(
                prior_forecasts=prior_forecasts,
                realized_returns=interval_asset_returns,
                realized_variances=interval_rv,
                completed_interval_index=interval_index,
                **finish_args,
            )
            next_weights = engine.apply_rebalance_band(
                drifted_weights, result["target_weights"]
            )
            cumulative_turnover += 0.5 * sum(
                abs(next_weights[ticker] - drifted_weights[ticker])
                for ticker in tickers
            )
            current_weights = next_weights
            prior_forecasts = result["next_interval_forecasts"]

        strategy_daily_returns.append(strategy_return)
        benchmark_daily_returns.append(benchmark_return)
        for ticker in tickers:
            weights_history[ticker].append(current_weights[ticker])

    test_dates = dates[train_count:] if dates is not None else None
    strategy_returns_array = np.asarray(strategy_daily_returns, dtype=float)
    benchmark_returns_array = np.asarray(benchmark_daily_returns, dtype=float)
    strategy_equity = np.cumprod(1.0 + strategy_returns_array)
    benchmark_equity = np.cumprod(1.0 + benchmark_returns_array)
    strategy_drawdown = (
        np.concatenate(([1.0], strategy_equity))
        / np.maximum.accumulate(np.concatenate(([1.0], strategy_equity)))
        - 1.0
    )
    benchmark_drawdown = (
        np.concatenate(([1.0], benchmark_equity))
        / np.maximum.accumulate(np.concatenate(([1.0], benchmark_equity)))
        - 1.0
    )
    series_dates = (
        [dates[train_count - 1], *test_dates]
        if dates is not None
        else list(range(test_count + 1))
    )
    training_dates = (
        (dates[0], dates[train_count - 1]) if dates is not None else None
    )
    backtest_dates = (
        (test_dates[0], test_dates[-1]) if test_dates is not None else None
    )
    model_path = None
    if model_output_path is not None:
        artifact_metadata = dict(model_metadata or {})
        artifact_metadata.update({
            "training_dates": training_dates,
            "backtest_dates": backtest_dates,
            "model_state_as_of": (
                backtest_dates[1] if backtest_dates is not None else None
            ),
            "parameter_fit_ended": (
                training_dates[1] if training_dates is not None else None
            ),
        })
        model_path = save_trained_models(
            trained, model_output_path, metadata=artifact_metadata
        )

    result = {
        "training_sessions": train_count,
        "test_sessions": test_count,
        "training_dates": training_dates,
        "test_dates": backtest_dates,
        "strategy": _performance_metrics(strategy_daily_returns),
        "benchmark": _performance_metrics(benchmark_daily_returns),
        "cumulative_one_way_turnover": float(cumulative_turnover),
        "final_weights": {
            ticker: float(weight) for ticker, weight in current_weights.items()
        },
        "interval_fractions": interval_fractions,
        "daily_series": {
            "dates": series_dates,
            "test_dates": list(test_dates) if test_dates is not None else None,
            "strategy_daily_returns": strategy_returns_array.tolist(),
            "benchmark_daily_returns": benchmark_returns_array.tolist(),
            "strategy_equity": np.concatenate(([1.0], strategy_equity)).tolist(),
            "benchmark_equity": np.concatenate(([1.0], benchmark_equity)).tolist(),
            "strategy_drawdown": strategy_drawdown.tolist(),
            "benchmark_drawdown": benchmark_drawdown.tolist(),
            "weights": {
                ticker: values for ticker, values in weights_history.items()
            },
        },
    }
    if model_path is not None:
        result["model_path"] = str(model_path)
    return result

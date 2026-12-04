from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from backtest import run_backtest
from market_data import fetch_yahoo_data
from portfolio import PortfolioRiskConfig


TICKERS = ("449190.KS", "452360.KS", "319640.KS", "261240.KS", "153130.KS")
STRATEGIC_WEIGHTS = {
    "449190.KS": 0.30,
    "452360.KS": 0.35,
    "319640.KS": 0.08,
    "261240.KS": 0.13,
    "153130.KS": 0.14,
}


def build_expanding_folds(
    session_count: int,
    fold_count: int = 3,
    initial_train_fraction: float = 0.55,
):
    if session_count <= 0 or fold_count < 1:
        raise ValueError("session_count and fold_count must be positive.")
    if not 0.0 < initial_train_fraction < 1.0:
        raise ValueError("initial_train_fraction must be between zero and one.")

    initial_train_end = int(session_count * initial_train_fraction)
    if initial_train_end < 100:
        raise ValueError("Each fold needs at least 100 initial training sessions.")
    if session_count - initial_train_end < fold_count:
        raise ValueError("Not enough out-of-sample sessions for the requested folds.")

    folds = []
    train_end = initial_train_end
    for fold_index in range(1, fold_count + 1):
        test_end = initial_train_end + (
            (session_count - initial_train_end) * fold_index // fold_count
        )
        folds.append((train_end, test_end))
        train_end = test_end
    return folds


def _candidate_configs():
    baseline = PortfolioRiskConfig()
    candidates = [("baseline", baseline)]
    variations = (
        ("risk_aversion", (0.25, 0.75, 1.0)),
        ("ewma_alpha", (0.6, 0.9)),
        ("rebalance_band", (0.01, 0.05)),
        ("shock_threshold", (1.0, 2.0)),
    )
    for parameter, values in variations:
        for value in values:
            candidates.append((
                f"{parameter}={value:g}",
                replace(baseline, **{parameter: value}),
            ))
    return candidates


def _prefix_data(data_by_ticker, end_index):
    return {
        ticker: {
            key: value[:end_index]
            for key, value in ticker_data.items()
        }
        for ticker, ticker_data in data_by_ticker.items()
    }


def _summarize(rows):
    summaries = []
    for candidate in dict.fromkeys(row["candidate"] for row in rows):
        candidate_rows = [
            row for row in rows if row["candidate"] == candidate
        ]
        sharpe_values = [
            row["sharpe_ratio"]
            for row in candidate_rows
            if row["sharpe_ratio"] is not None
        ]
        summaries.append({
            "candidate": candidate,
            "mean_sharpe_ratio": (
                float(np.mean(sharpe_values)) if sharpe_values else None
            ),
            "mean_annualized_return": float(np.mean([
                row["annualized_return"] for row in candidate_rows
            ])),
            "mean_max_drawdown": float(np.mean([
                row["max_drawdown"] for row in candidate_rows
            ])),
            "mean_turnover": float(np.mean([
                row["turnover"] for row in candidate_rows
            ])),
            "benchmark_mean_sharpe_ratio": float(np.mean([
                row["benchmark_sharpe_ratio"] for row in candidate_rows
                if row["benchmark_sharpe_ratio"] is not None
            ])) if any(
                row["benchmark_sharpe_ratio"] is not None
                for row in candidate_rows
            ) else None,
            "benchmark_mean_annualized_return": float(np.mean([
                row["benchmark_annualized_return"] for row in candidate_rows
            ])),
            "benchmark_mean_max_drawdown": float(np.mean([
                row["benchmark_max_drawdown"] for row in candidate_rows
            ])),
        })
    return sorted(
        summaries,
        key=lambda row: (
            row["mean_sharpe_ratio"] is not None,
            row["mean_sharpe_ratio"]
            if row["mean_sharpe_ratio"] is not None
            else float("-inf"),
        ),
        reverse=True,
    )


def run_parameter_sweep(data_by_ticker, fold_count=3, output_path=None):
    first_ticker = next(iter(data_by_ticker), None)
    if first_ticker is None:
        raise ValueError("No market data was provided.")
    session_count = len(data_by_ticker[first_ticker]["daily_returns"])
    folds = build_expanding_folds(session_count, fold_count=fold_count)
    rows = []

    for candidate_name, config in _candidate_configs():
        for fold_index, (train_end, test_end) in enumerate(folds, start=1):
            fold_data = _prefix_data(data_by_ticker, test_end)
            train_fraction = (train_end + 0.5) / test_end
            result = run_backtest(
                fold_data,
                strategic_weights=STRATEGIC_WEIGHTS,
                train_fraction=train_fraction,
                config=config,
            )
            metrics = result["strategy"]
            benchmark = result["benchmark"]
            rows.append({
                "candidate": candidate_name,
                "fold": fold_index,
                "provider": "Yahoo Finance",
                "interval": "1h",
                "tickers": ",".join(TICKERS),
                "training_sessions": result["training_sessions"],
                "test_sessions": result["test_sessions"],
                "test_start": (
                    result["test_dates"][0]
                    if result["test_dates"] is not None
                    else ""
                ),
                "test_end": (
                    result["test_dates"][1]
                    if result["test_dates"] is not None
                    else ""
                ),
                "total_return": metrics["total_return"],
                "annualized_return": metrics["annualized_return"],
                "annualized_volatility": metrics["annualized_volatility"],
                "sharpe_ratio": metrics["sharpe_ratio"],
                "max_drawdown": metrics["max_drawdown"],
                "turnover": result["cumulative_one_way_turnover"],
                "benchmark_annualized_return": benchmark["annualized_return"],
                "benchmark_sharpe_ratio": benchmark["sharpe_ratio"],
                "benchmark_max_drawdown": benchmark["max_drawdown"],
            })
            print(
                f"{candidate_name}: fold {fold_index}/{fold_count} complete"
            )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    return rows, _summarize(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Compare portfolio risk settings with expanding walk-forward tests."
    )
    parser.add_argument("--lookback-days", type=int, default=700)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("parameter_sweep_results.csv"),
    )
    args = parser.parse_args()

    data = fetch_yahoo_data(
        TICKERS,
        lookback_days=args.lookback_days,
    )
    _, summaries = run_parameter_sweep(
        data,
        fold_count=args.folds,
        output_path=args.output,
    )
    print("Data provider: Yahoo Finance (1h, Asia/Seoul)")
    print("\nRanked by mean Sharpe ratio across folds:")
    for summary in summaries:
        sharpe = summary["mean_sharpe_ratio"]
        sharpe_text = f"{sharpe:.2f}" if sharpe is not None else "n/a"
        benchmark_sharpe = summary["benchmark_mean_sharpe_ratio"]
        benchmark_sharpe_text = (
            f"{benchmark_sharpe:.2f}" if benchmark_sharpe is not None else "n/a"
        )
        print(
            f"{summary['candidate']:<24} "
            f"Sharpe={sharpe_text:>5} "
            f"ann_return={summary['mean_annualized_return']:>7.2%} "
            f"max_drawdown={summary['mean_max_drawdown']:>7.2%} "
            f"benchmark_sharpe={benchmark_sharpe_text:>5} "
            f"turnover={summary['mean_turnover']:.2f}x"
        )
    print("Saved fold results:", args.output)


if __name__ == "__main__":
    main()

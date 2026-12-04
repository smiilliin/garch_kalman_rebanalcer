"""End-to-end wiring for Yahoo Finance Korean-market data."""

from pathlib import Path

from backtest import run_backtest
from market_data import fetch_yahoo_data
from portfolio import PortfolioRiskConfig
from visualization import save_backtest_plot

TICKERS = ("449190.KS", "452360.KS", "319640.KS", "261240.KS", "153130.KS")
STRATEGIC_WEIGHTS = {
    "449190.KS": 0.30,
    "452360.KS": 0.35,
    "319640.KS": 0.08,
    "261240.KS": 0.13,
    "153130.KS": 0.14,
}


def run_live_backtest(lookback_days=700, train_fraction=0.8):
    data = fetch_yahoo_data(TICKERS, lookback_days=lookback_days)
    result = run_backtest(
        data,
        strategic_weights=STRATEGIC_WEIGHTS,
        train_fraction=train_fraction,
        model_output_path=Path(__file__).with_name("trained_models.json"),
        model_metadata={
            "provider": "Yahoo Finance",
            "interval": "1h",
            "exchange_timezone": "Asia/Seoul",
        },
        config=PortfolioRiskConfig(
            shock_threshold=1.5,
            downside_threshold=-0.01,
            tail_probability_limit=0.05,
            tail_weight=1.0,
            ewma_alpha=0.8,
            risk_aversion=0.25,
            rebalance_band=0.02,
        ),
    )
    return result


if __name__ == "__main__":
    result = run_live_backtest()
    print("Data provider: Yahoo Finance (1h, Asia/Seoul)")
    print("Saved trained models:", result["model_path"])
    print(f"Training sessions: {result['training_sessions']}")
    print(f"Test sessions: {result['test_sessions']}")
    print(f"Training dates: {result['training_dates']}")
    print(f"Test dates: {result['test_dates']}")
    for label in ("strategy", "benchmark"):
        metrics = result[label]
        sharpe = (
            f"{metrics['sharpe_ratio']:.2f}"
            if metrics["sharpe_ratio"] is not None
            else "n/a"
        )
        print(
            f"{label.title()}: total return={metrics['total_return']:.2%}, "
            f"annualized return={metrics['annualized_return']:.2%}, "
            f"annualized volatility={metrics['annualized_volatility']:.2%}, "
            f"Sharpe={sharpe}, max drawdown={metrics['max_drawdown']:.2%}"
        )
    print(
        "Cumulative one-way turnover:",
        f"{result['cumulative_one_way_turnover']:.2f}x",
    )
    print("Final weights:", result["final_weights"])
    plot_path = save_backtest_plot(
        result, Path(__file__).with_name("backtest_results.png")
    )
    print("Saved visualization:", plot_path)

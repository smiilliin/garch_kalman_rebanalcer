from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


def save_backtest_plot(result, output_path):
    """Save equity, drawdown, and allocation charts for a backtest result."""
    series = result["daily_series"]
    dates = series["dates"]
    test_dates = series["test_dates"]
    if not dates or not test_dates:
        raise ValueError("The backtest result must include dated observations.")

    chart_dates = [datetime.fromisoformat(date) for date in dates]
    allocation_dates = [datetime.fromisoformat(date) for date in test_dates]
    output_path = Path(output_path)

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(12, 12),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1, 1.5]},
        layout="constrained",
    )

    axes[0].plot(
        chart_dates,
        series["strategy_equity"],
        label="Risk-adjusted strategy",
        linewidth=1.8,
    )
    axes[0].plot(
        chart_dates,
        series["benchmark_equity"],
        label="Fixed strategic weights",
        linewidth=1.5,
    )
    axes[0].set_title("Out-of-sample portfolio performance")
    axes[0].set_ylabel("Growth of $1")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        chart_dates,
        np.asarray(series["strategy_drawdown"]) * 100,
        label="Risk-adjusted strategy",
        linewidth=1.5,
    )
    axes[1].plot(
        chart_dates,
        np.asarray(series["benchmark_drawdown"]) * 100,
        label="Fixed strategic weights",
        linewidth=1.3,
    )
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    weight_series = series["weights"]
    axes[2].stackplot(
        allocation_dates,
        *(weight_series[ticker] for ticker in weight_series),
        labels=weight_series.keys(),
        alpha=0.85,
    )
    axes[2].set_title("Strategy allocation at each test-session close")
    axes[2].set_ylabel("Portfolio weight")
    axes[2].set_ylim(0, 1)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(loc="upper left", ncol=4)
    axes[2].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes[2].xaxis.set_major_formatter(mdates.ConciseDateFormatter(axes[2].xaxis.get_major_locator()))
    axes[2].set_xlabel("Date")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path

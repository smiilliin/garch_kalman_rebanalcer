"""Synthetic example: train GARCH-t and Kalman parameters for a universe."""
import numpy as np
from trainer import train_universe


def synthetic_data(n_days=800, seed=7):
    rng = np.random.default_rng(seed)
    # Demonstration-only synthetic daily returns and four interval RVs.
    # Not intended to represent actual market data.
    out = {}
    for ticker, annual_vol in {"QQQM": 0.22, "SCHD": 0.14,
                               "XLV": 0.13, "IAUM": 0.16}.items():
        daily_sigma = annual_vol / np.sqrt(252)
        daily_returns = rng.standard_t(df=6, size=n_days) * daily_sigma * np.sqrt(4/6)
        # Split a rough daily variance into four intervals and add lognormal noise.
        daily_var_proxy = daily_sigma**2
        fractions = np.array([0.28, 0.22, 0.24, 0.26])
        noise = rng.lognormal(mean=0.0, sigma=0.35, size=(n_days, 4))
        rv = daily_var_proxy * fractions[None, :] * noise
        out[ticker] = {
            "daily_returns": daily_returns,
            "intraday_realized_variances": rv,
        }
    return out


if __name__ == "__main__":
    trained = train_universe(synthetic_data())
    for ticker, model in trained.items():
        print(f"\\n{ticker}")
        print("GARCH-t:", model.garch.params)
        print("Kalman:", model.kalman.params)
        print("Next daily forecast:", model.garch.forecast_next())
        print("Next interval forecast:", model.forecast_interval(0))

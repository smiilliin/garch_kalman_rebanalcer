from __future__ import annotations

from datetime import date, datetime, time
import unittest
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from market_data import _prepare_ticker_data, fetch_yahoo_data


_EXCHANGE_TIMEZONE = ZoneInfo("Asia/Seoul")


def _session_frame(session_date: date, start_price: float):
    timestamps = pd.date_range(
        datetime.combine(session_date, time(9)),
        periods=6,
        freq="h",
        tz=_EXCHANGE_TIMEZONE,
    )
    closes = []
    for index in range(len(timestamps)):
        start_price *= np.exp(0.0001 * (index + 1))
        closes.append(start_price)
    hourly_frame = pd.DataFrame({"Close": closes}, index=timestamps)
    daily_close = start_price * np.exp(0.0002)
    daily_timestamp = pd.DatetimeIndex([
        datetime.combine(session_date, time(0)).replace(tzinfo=_EXCHANGE_TIMEZONE)
    ])
    daily_frame = pd.DataFrame({"Close": [daily_close]}, index=daily_timestamp)
    return hourly_frame, daily_frame, daily_close


class YahooMarketDataTests(unittest.TestCase):
    def test_builds_daily_returns_and_four_interval_variances(self):
        first_hourly, first_daily, first_close = _session_frame(
            date(2026, 1, 5), 100.0
        )
        second_hourly, second_daily, _ = _session_frame(
            date(2026, 1, 6), first_close
        )

        data = _prepare_ticker_data(
            pd.concat([first_hourly, second_hourly]),
            pd.concat([first_daily, second_daily]),
        )

        self.assertEqual(data["dates"], ["2026-01-06"])
        self.assertEqual(data["intraday_realized_variances"].shape, (1, 4))
        self.assertTrue(np.all(data["intraday_realized_variances"] > 0))
        self.assertAlmostEqual(
            float(np.prod(1.0 + data["interval_returns"][0]) - 1.0),
            float(data["daily_returns"][0]),
        )

    def test_retains_sessions_with_zero_hourly_close_variance(self):
        first_hourly, first_daily, first_close = _session_frame(
            date(2026, 1, 5), 100.0
        )
        flat_hourly, flat_daily, _ = _session_frame(
            date(2026, 1, 6), first_close
        )
        flat_hourly["Close"] = first_close
        flat_daily["Close"] = first_close

        data = _prepare_ticker_data(
            pd.concat([first_hourly, flat_hourly]),
            pd.concat([first_daily, flat_daily]),
        )

        self.assertEqual(data["dates"], ["2026-01-06"])
        self.assertTrue(np.all(data["intraday_realized_variances"][0] > 0))

    def test_fetches_adjusted_hourly_data_for_korean_ticker(self):
        hourly_sessions = []
        daily_sessions = []
        start_price = 100.0
        for session_date in pd.bdate_range("2025-01-02", periods=102):
            hourly, daily, start_price = _session_frame(
                session_date.date(), start_price
            )
            hourly_sessions.append(hourly)
            daily_sessions.append(daily)
        histories = [pd.concat(hourly_sessions), pd.concat(daily_sessions)]
        ticker_client = Mock()
        ticker_client.history.side_effect = histories

        with patch("market_data.yf.Ticker", return_value=ticker_client):
            data = fetch_yahoo_data(("449190.KS",), lookback_days=700)

        self.assertEqual(ticker_client.history.call_count, 2)
        self.assertEqual(ticker_client.history.call_args_list[0].kwargs["interval"], "1h")
        self.assertEqual(ticker_client.history.call_args_list[1].kwargs["interval"], "1d")
        self.assertTrue(ticker_client.history.call_args_list[0].kwargs["auto_adjust"])
        self.assertTrue(ticker_client.history.call_args_list[1].kwargs["auto_adjust"])
        self.assertEqual(len(data["449190.KS"]["dates"]), 101)

    def test_rejects_lookback_beyond_hourly_history_limit(self):
        with self.assertRaisesRegex(ValueError, "between 1 and 720"):
            fetch_yahoo_data(("449190.KS",), lookback_days=721)

    def test_requires_korean_yahoo_symbol_suffix(self):
        with self.assertRaisesRegex(ValueError, r"\.KS or \.KQ"):
            fetch_yahoo_data(("449190",))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from parameter_sweep import build_expanding_folds, run_parameter_sweep


class ExpandingFoldTests(unittest.TestCase):
    def test_folds_expand_training_and_cover_remaining_sessions(self):
        folds = build_expanding_folds(1000, fold_count=3)

        self.assertEqual(folds, [(550, 700), (700, 850), (850, 1000)])
        self.assertTrue(all(train_end < test_end for train_end, test_end in folds))
        self.assertEqual(folds[0][0], 550)
        self.assertEqual(folds[-1][1], 1000)

    def test_rejects_insufficient_training_sessions(self):
        with self.assertRaises(ValueError):
            build_expanding_folds(100, fold_count=3)

    @patch("parameter_sweep.run_backtest")
    def test_sweep_writes_each_candidate_fold_result(self, run_backtest_mock):
        run_backtest_mock.return_value = {
            "training_sessions": 550,
            "test_sessions": 150,
            "test_dates": ("2025-01-01", "2025-07-01"),
            "strategy": {
                "total_return": 0.05,
                "annualized_return": 0.10,
                "annualized_volatility": 0.15,
                "sharpe_ratio": 0.8,
                "max_drawdown": -0.1,
            },
            "benchmark": {
                "annualized_return": 0.08,
                "sharpe_ratio": 0.6,
                "max_drawdown": -0.12,
            },
            "cumulative_one_way_turnover": 1.2,
        }
        data = {"QLD": {"daily_returns": [0.0] * 1000}}

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "results.csv"
            rows, summaries = run_parameter_sweep(
                data, fold_count=3, output_path=output_path
            )
            saved_rows = output_path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(rows), 30)
        self.assertEqual(len(summaries), 10)
        self.assertEqual(run_backtest_mock.call_count, 30)
        self.assertEqual(len(saved_rows), 31)


if __name__ == "__main__":
    unittest.main()

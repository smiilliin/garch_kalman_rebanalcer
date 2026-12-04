from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from garch_student_t import GarchStudentT
from kalman import LogVarianceKalman
from model_store import load_trained_models, save_trained_models
from models import GarchTParameters, KalmanParameters
from trainer import TrainedTickerModel


class ModelStoreTests(unittest.TestCase):
    def test_round_trip_preserves_forecasts_and_filter_state(self):
        garch = GarchStudentT()
        garch.params = GarchTParameters(
            mu=0.0, omega=0.00001, alpha=0.05, beta=0.9, df=8.0
        )
        garch.last_return = 0.01
        garch.last_variance = 0.0002
        garch.conditional_variances = np.array([0.0001, 0.0002])
        kalman = LogVarianceKalman(
            KalmanParameters(
                phi=0.9,
                q=0.01,
                r=0.1,
                initial_x=0.0,
                initial_p=0.1,
            )
        )
        kalman.x = 0.25
        kalman.p = 0.04
        original = {
            "QQQ": TrainedTickerModel(
                garch=garch,
                kalman=kalman,
                interval_fractions=(0.25, 0.25, 0.25, 0.25),
                ticker="QQQ",
            )
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "trained_models.json"
            save_trained_models(
                original, path, metadata={"provider": "Yahoo Finance"}
            )
            loaded = load_trained_models(path)

        forecast_before = original["QQQ"].forecast_interval(0)
        forecast_after = loaded["QQQ"].forecast_interval(0)
        self.assertEqual(forecast_before, forecast_after)
        self.assertEqual(loaded["QQQ"].kalman.x, kalman.x)
        self.assertEqual(loaded["QQQ"].kalman.p, kalman.p)
        np.testing.assert_array_equal(
            loaded["QQQ"].garch.conditional_variances,
            garch.conditional_variances,
        )


if __name__ == "__main__":
    unittest.main()

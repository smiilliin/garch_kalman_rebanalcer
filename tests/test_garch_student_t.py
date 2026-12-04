from __future__ import annotations

import unittest

import numpy as np

from garch_student_t import GarchStudentT


class GarchStudentTTests(unittest.TestCase):
    def test_fit_handles_low_volatility_returns(self):
        returns = (
            np.random.default_rng(42).standard_t(8, size=368) * 1.1e-4
        )

        model = GarchStudentT().fit(returns)

        self.assertGreater(model.params.omega, 0)
        self.assertLess(model.params.alpha + model.params.beta, 0.999)
        self.assertAlmostEqual(
            model.last_variance,
            float(model.conditional_variances[-1]),
        )
        self.assertGreater(model.forecast_next().variance, 0)


if __name__ == "__main__":
    unittest.main()

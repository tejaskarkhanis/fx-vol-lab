import unittest

import numpy as np

from fx_vol_lab.pricing import forward
from fx_vol_lab.surface import (
    SmileQuotes, butterfly_arbitrage_free, calendar_arbitrage_free,
    calibrate_sabr, forward_vol, sabr_vol, smile_call_prices, smile_points,
)

S, T, RD, RF = 1.10, 0.25, 0.04, 0.03


class TestSurface(unittest.TestCase):
    def test_quote_conversion(self):
        q = SmileQuotes(atm=0.08, rr25=-0.012, bf25=0.004)
        self.assertAlmostEqual(q.call25_vol, 0.08 + 0.004 - 0.006)
        self.assertAlmostEqual(q.put25_vol, 0.08 + 0.004 + 0.006)
        # identities: RR and BF recovered
        self.assertAlmostEqual(q.call25_vol - q.put25_vol, q.rr25)
        self.assertAlmostEqual(0.5 * (q.call25_vol + q.put25_vol) - q.atm, q.bf25)

    def test_smile_points_ordering(self):
        q = SmileQuotes(atm=0.08, rr25=-0.012, bf25=0.004)
        strikes, vols = smile_points(q, S, T, RD, RF)
        self.assertTrue(strikes[0] < strikes[1] < strikes[2])
        self.assertAlmostEqual(strikes[1], forward(S, T, RD, RF))

    def test_sabr_recovers_flat_smile(self):
        F = forward(S, T, RD, RF)
        strikes = np.array([0.95, 1.0, 1.05, 1.10, 1.15, 1.20])
        vols = np.full_like(strikes, 0.08)
        params = calibrate_sabr(strikes, vols, F, T, beta=1.0)
        self.assertLess(params.rmse_vol_points, 0.05)
        self.assertAlmostEqual(sabr_vol(F, F, T, params.alpha, 1.0,
                                        params.rho, params.nu), 0.08, delta=0.002)

    def test_sabr_calibration_to_quotes(self):
        q = SmileQuotes(atm=0.08, rr25=-0.012, bf25=0.004)
        strikes, vols = smile_points(q, S, T, RD, RF)
        F = forward(S, T, RD, RF)
        params = calibrate_sabr(strikes, vols, F, T)
        self.assertLess(params.rmse_vol_points, 0.10)  # < 0.1 vol point
        self.assertLess(params.rho, 0)  # negative RR -> negative rho here

    def test_arbitrage_checks(self):
        q = SmileQuotes(atm=0.08, rr25=-0.012, bf25=0.004)
        strikes, vols = smile_points(q, S, T, RD, RF)
        prices = smile_call_prices(strikes, vols, S, T, RD, RF)
        self.assertTrue(butterfly_arbitrage_free(strikes, prices))
        bad = prices.copy(); bad[1] += 0.05
        self.assertFalse(butterfly_arbitrage_free(strikes, bad))

        self.assertTrue(calendar_arbitrage_free(
            np.array([0.25, 0.5, 1.0]), np.array([0.09, 0.085, 0.08])))
        self.assertFalse(calendar_arbitrage_free(
            np.array([0.25, 0.5]), np.array([0.12, 0.06])))

    def test_forward_vol(self):
        fv = forward_vol(0.25, 0.09, 0.5, 0.085)
        total = 0.09**2 * 0.25 + fv**2 * 0.25
        self.assertAlmostEqual(total, 0.085**2 * 0.5, places=12)
        with self.assertRaises(ValueError):
            forward_vol(0.25, 0.12, 0.5, 0.06)


if __name__ == "__main__":
    unittest.main()

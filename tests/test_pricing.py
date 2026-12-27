import math
import unittest

from fx_vol_lab.pricing import forward, greeks, implied_vol, price, strike_from_forward_delta

S, K, T, RD, RF, SIG = 1.10, 1.12, 0.25, 0.04, 0.03, 0.08


class TestPricing(unittest.TestCase):
    def test_put_call_parity(self):
        c = price(S, K, T, RD, RF, SIG, "call")
        p = price(S, K, T, RD, RF, SIG, "put")
        rhs = S * math.exp(-RF * T) - K * math.exp(-RD * T)
        self.assertAlmostEqual(c - p, rhs, places=12)

    def test_expiry_payoff(self):
        self.assertEqual(price(1.20, K, 0.0, RD, RF, SIG, "call"), 1.20 - K)
        self.assertEqual(price(1.20, K, 0.0, RD, RF, SIG, "put"), 0.0)

    def test_zero_vol_forward_intrinsic(self):
        fwd = forward(S, T, RD, RF)
        expected = math.exp(-RD * T) * max(fwd - K, 0.0)
        self.assertAlmostEqual(price(S, K, T, RD, RF, 0.0, "call"), expected, places=12)

    def test_implied_vol_round_trip(self):
        for option in ("call", "put"):
            px = price(S, K, T, RD, RF, 0.123, option)
            self.assertAlmostEqual(implied_vol(px, S, K, T, RD, RF, option), 0.123, places=8)

    def test_delta_bounds_and_signs(self):
        gc = greeks(S, K, T, RD, RF, SIG, "call")
        gp = greeks(S, K, T, RD, RF, SIG, "put")
        self.assertTrue(0 < gc.delta_spot < 1)
        self.assertTrue(-1 < gp.delta_spot < 0)
        # call delta - put delta = exp(-rf T)
        self.assertAlmostEqual(gc.delta_spot - gp.delta_spot, math.exp(-RF * T), places=12)
        self.assertGreater(gc.gamma, 0)
        self.assertGreater(gc.vega, 0)
        self.assertLess(gc.theta, 0)  # ATM-ish long option bleeds theta

    def test_greeks_finite_difference(self):
        g = greeks(S, K, T, RD, RF, SIG, "call")
        h = 1e-6
        fd_delta = (price(S + h, K, T, RD, RF, SIG, "call")
                    - price(S - h, K, T, RD, RF, SIG, "call")) / (2 * h)
        fd_vega = (price(S, K, T, RD, RF, SIG + h, "call")
                   - price(S, K, T, RD, RF, SIG - h, "call")) / (2 * h)
        fd_gamma = (price(S + h, K, T, RD, RF, SIG, "call")
                    - 2 * price(S, K, T, RD, RF, SIG, "call")
                    + price(S - h, K, T, RD, RF, SIG, "call")) / h**2
        self.assertAlmostEqual(g.delta_spot, fd_delta, places=6)
        self.assertAlmostEqual(g.vega, fd_vega, places=5)
        self.assertAlmostEqual(g.gamma, fd_gamma, delta=1e-3)

    def test_strike_from_delta_round_trip(self):
        for delta, option in [(0.25, "call"), (-0.25, "put"), (0.10, "call")]:
            k = strike_from_forward_delta(delta, S, T, RD, RF, SIG, option)
            g = greeks(S, k, T, RD, RF, SIG, option)
            self.assertAlmostEqual(g.delta_forward, delta, places=10)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            price(-1.0, K, T, RD, RF, SIG, "call")
        with self.assertRaises(ValueError):
            price(S, K, T, RD, RF, SIG, "straddle")


if __name__ == "__main__":
    unittest.main()

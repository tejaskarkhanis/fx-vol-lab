import unittest

import numpy as np
import pandas as pd

from fx_vol_lab.hedging import simulate_delta_hedge, vega_hedge
from fx_vol_lab.realized import (
    evaluate_forecasts, ewma_variance_forecast, har_variance_forecast, log_returns,
)


def synthetic_returns(n=2500, seed=3):
    rng = np.random.default_rng(seed)
    vol = 0.005
    r = np.empty(n)
    for t in range(n):
        r[t] = vol * rng.standard_normal()
        vol = np.sqrt(0.90 * vol**2 + 0.05 * r[t] ** 2 + 0.05 * 0.005**2)
    return pd.Series(r)


class TestRealized(unittest.TestCase):
    def test_log_returns(self):
        px = pd.Series([100.0, 101.0, 99.0])
        r = log_returns(px)
        self.assertAlmostEqual(r.iloc[0], np.log(1.01), places=12)

    def test_ewma_no_lookahead(self):
        r = synthetic_returns(500).to_numpy()
        base = ewma_variance_forecast(r)
        shocked = r.copy(); shocked[-1] *= 10
        alt = ewma_variance_forecast(shocked)
        np.testing.assert_allclose(base, alt)  # last return affects no forecast in-sample

    def test_har_forecast_positive_and_finite(self):
        r = synthetic_returns().to_numpy()
        fc = har_variance_forecast(r, min_train=5 * 252)
        tail = fc[5 * 252:]
        self.assertTrue(np.all(np.isfinite(tail)))
        self.assertTrue(np.all(tail > 0))

    def test_evaluate_forecasts_shape(self):
        table = evaluate_forecasts(synthetic_returns(), min_train_years=5)
        self.assertEqual(set(table.index),
                         {"trailing_22d", "ewma_0.94", "garch_1_1", "har_rv"})
        self.assertTrue((table["n_obs"] > 500).all())
        self.assertTrue(np.isfinite(table[["rmse_vol_pp", "qlike"]]).all().all())


class TestHedging(unittest.TestCase):
    def test_fair_vol_hedged_pnl_near_zero_before_costs(self):
        res = simulate_delta_hedge(implied_vol=0.08, realised_vol=0.08,
                                   cost_bps=0.0, n_paths=3000, seed=11)
        # mean within ~3 standard errors of zero
        self.assertLess(abs(res.pnl_mean), 3 * res.pnl_std / np.sqrt(res.n_paths) + 1e-4)

    def test_realised_above_implied_long_gamma_profits(self):
        res = simulate_delta_hedge(implied_vol=0.06, realised_vol=0.12,
                                   cost_bps=0.0, n_paths=3000, seed=11)
        self.assertGreater(res.pnl_mean, 0)

    def test_more_frequent_hedging_costs_more_cuts_variance(self):
        daily = simulate_delta_hedge(hedge_every=1, cost_bps=2.0, n_paths=3000, seed=5)
        weekly = simulate_delta_hedge(hedge_every=5, cost_bps=2.0, n_paths=3000, seed=5)
        self.assertGreater(daily.mean_cost, weekly.mean_cost)
        self.assertLess(daily.pnl_std, weekly.pnl_std)

    def test_vega_hedge_reduces_residual(self):
        exposure = np.array([100.0, -60.0, 20.0, 0.0])  # vega by tenor bucket
        H = np.array([[90.0, 10.0, 0.0],
                      [30.0, 80.0, 10.0],
                      [5.0, 30.0, 70.0],
                      [0.0, 5.0, 40.0]])
        x = vega_hedge(exposure, H, hedge_costs=np.array([1.0, 1.0, 1.0]),
                       cost_weight=0.01)
        self.assertLess(np.linalg.norm(exposure + H @ x), 0.25 * np.linalg.norm(exposure))


if __name__ == "__main__":
    unittest.main()

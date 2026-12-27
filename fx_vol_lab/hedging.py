"""Delta-hedging simulation and cost-aware vega hedging.

The simulator makes the textbook point numerically: a delta-hedged long
option earns gamma P&L and pays theta; in a Black-Scholes world with
realised vol equal to implied, expected P&L is ~zero before costs and
negative after. Hedging more often cuts P&L variance but pays more spread.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from scipy.stats import norm

from .pricing import price


@dataclass(frozen=True)
class HedgeResult:
    pnl_mean: float
    pnl_std: float
    pnl_p05: float
    pnl_p95: float
    mean_cost: float
    hedge_every: int
    n_paths: int


def simulate_delta_hedge(S0: float = 1.10, K: float = 1.10, T: float = 0.25,
                         rd: float = 0.04, rf: float = 0.03,
                         implied_vol: float = 0.08, realised_vol: float = 0.08,
                         steps: int = 63, hedge_every: int = 1,
                         cost_bps: float = 2.0, n_paths: int = 4000,
                         seed: int = 7, option: str = "call") -> HedgeResult:
    """Long one option, delta-hedged in spot, financed at rd.

    P&L in domestic currency per unit foreign notional. Hedge trades pay
    `cost_bps` of traded spot notional. Rates held constant; vol flat.
    """
    rng = np.random.default_rng(seed)
    dt = T / steps
    drift = (rd - rf - 0.5 * realised_vol**2) * dt
    shocks = rng.standard_normal((n_paths, steps))
    log_paths = np.log(S0) + np.cumsum(drift + realised_vol * np.sqrt(dt) * shocks, axis=1)
    paths = np.hstack([np.full((n_paths, 1), S0), np.exp(log_paths)])

    premium = price(S0, K, T, rd, rf, implied_vol, option)
    cash = np.full(n_paths, -premium)
    hedge_pos = np.zeros(n_paths)  # foreign currency held
    total_cost = np.zeros(n_paths)

    for i in range(steps + 1):
        t = i * dt
        tau = max(T - t, 0.0)
        if i > 0:
            cash *= np.exp(rd * dt)       # domestic cash earns rd
            hedge_pos *= np.exp(rf * dt)  # foreign cash earns rf
        if i == steps:
            payoff = np.maximum(paths[:, -1] - K, 0) if option == "call" \
                else np.maximum(K - paths[:, -1], 0)
            cash += payoff + hedge_pos * paths[:, -1]
            break
        if i % hedge_every == 0:
            d1 = (np.log(paths[:, i] / K)
                  + (rd - rf + 0.5 * implied_vol**2) * tau) / (implied_vol * np.sqrt(tau))
            if option == "call":
                deltas = np.exp(-rf * tau) * norm.cdf(d1)
            else:
                deltas = -np.exp(-rf * tau) * norm.cdf(-d1)
            target = -deltas  # short delta against long option
            trade = target - hedge_pos
            cost = np.abs(trade) * paths[:, i] * cost_bps / 1e4
            cash -= trade * paths[:, i] + cost
            total_cost += cost
            hedge_pos = target
    return HedgeResult(
        pnl_mean=float(np.mean(cash)), pnl_std=float(np.std(cash)),
        pnl_p05=float(np.percentile(cash, 5)), pnl_p95=float(np.percentile(cash, 95)),
        mean_cost=float(np.mean(total_cost)), hedge_every=hedge_every,
        n_paths=n_paths,
    )


def vega_hedge(exposure: np.ndarray, hedge_vegas: np.ndarray,
               hedge_costs: np.ndarray, cost_weight: float = 1.0) -> np.ndarray:
    """Choose hedge notionals minimising residual vega + cost penalty.

    exposure: vega by tenor bucket (e.g. [1M, 3M, 6M, 1Y]).
    hedge_vegas: matrix, rows = buckets, cols = hedge instruments,
        vega per unit notional in each bucket.
    hedge_costs: spread cost per unit notional (same currency units as
        the residual-vega penalty after scaling by cost_weight).
    Objective: ||exposure + H x||^2 + cost_weight * sum(costs * |x|).
    """
    exposure = np.asarray(exposure, dtype=float)
    H = np.asarray(hedge_vegas, dtype=float)
    costs = np.asarray(hedge_costs, dtype=float)

    def objective(x: np.ndarray) -> float:
        resid = exposure + H @ x
        return float(resid @ resid + cost_weight * np.sum(costs * np.abs(x)))

    sol = minimize(objective, np.zeros(H.shape[1]), method="Nelder-Mead",
                   options={"maxiter": 5000, "xatol": 1e-8, "fatol": 1e-10})
    return sol.x

"""FX vol-surface construction from market quotes.

Market convention used here (stated explicitly because sign conventions
flip with pair quotation):
    RR25 = sigma(25d call) - sigma(25d put)
    BF25 = 0.5 * (sigma(25d call) + sigma(25d put)) - sigma(ATM)
so
    sigma(25d call) = ATM + BF25 + RR25 / 2
    sigma(25d put)  = ATM + BF25 - RR25 / 2
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .pricing import price, strike_from_forward_delta


@dataclass(frozen=True)
class SmileQuotes:
    atm: float
    rr25: float
    bf25: float

    @property
    def call25_vol(self) -> float:
        return self.atm + self.bf25 + self.rr25 / 2.0

    @property
    def put25_vol(self) -> float:
        return self.atm + self.bf25 - self.rr25 / 2.0


def smile_points(quotes: SmileQuotes, S: float, T: float, rd: float, rf: float):
    """Return (strikes, vols) for 25d put, ATM-forward, 25d call."""
    from .pricing import forward
    k_put = strike_from_forward_delta(-0.25, S, T, rd, rf, quotes.put25_vol, "put")
    k_atm = forward(S, T, rd, rf)
    k_call = strike_from_forward_delta(0.25, S, T, rd, rf, quotes.call25_vol, "call")
    strikes = np.array([k_put, k_atm, k_call])
    vols = np.array([quotes.put25_vol, quotes.atm, quotes.call25_vol])
    return strikes, vols


def sabr_vol(F: float, K: float, T: float, alpha: float, beta: float,
             rho: float, nu: float) -> float:
    """Hagan et al. (2002) SABR implied vol approximation."""
    if F <= 0 or K <= 0 or T <= 0:
        raise ValueError("F, K, T must be positive")
    if abs(F - K) < 1e-12:
        fk_beta = F ** (1 - beta)
        term = (1 + (((1 - beta) ** 2 / 24) * alpha**2 / F ** (2 - 2 * beta)
                     + 0.25 * rho * beta * nu * alpha / fk_beta
                     + (2 - 3 * rho**2) / 24 * nu**2) * T)
        return alpha / fk_beta * term
    log_fk = math.log(F / K)
    fk_mid = (F * K) ** ((1 - beta) / 2)
    z = nu / alpha * fk_mid * log_fk
    x_z = math.log((math.sqrt(1 - 2 * rho * z + z**2) + z - rho) / (1 - rho))
    denom = fk_mid * (1 + (1 - beta) ** 2 / 24 * log_fk**2
                      + (1 - beta) ** 4 / 1920 * log_fk**4)
    numer = alpha * z / x_z if abs(z) > 1e-10 else alpha
    correction = 1 + (((1 - beta) ** 2 / 24) * alpha**2 / (F * K) ** (1 - beta)
                      + 0.25 * rho * beta * nu * alpha / fk_mid
                      + (2 - 3 * rho**2) / 24 * nu**2) * T
    return numer / denom * correction


@dataclass(frozen=True)
class SabrParams:
    alpha: float
    beta: float
    rho: float
    nu: float
    rmse_vol_points: float


def calibrate_sabr(strikes: np.ndarray, vols: np.ndarray, F: float, T: float,
                   beta: float = 1.0) -> SabrParams:
    """Least-squares SABR fit with beta fixed (beta=1 is standard for FX)."""
    strikes = np.asarray(strikes, dtype=float)
    vols = np.asarray(vols, dtype=float)
    atm_vol = float(np.interp(F, strikes, vols))
    alpha0 = atm_vol * F ** (1 - beta)

    def resid(p):
        alpha, rho, nu = p
        return np.array([sabr_vol(F, k, T, alpha, beta, rho, nu) for k in strikes]) - vols

    sol = least_squares(resid, x0=[alpha0, -0.2, 0.4],
                        bounds=([1e-6, -0.999, 1e-6], [5.0, 0.999, 5.0]))
    alpha, rho, nu = sol.x
    rmse = float(np.sqrt(np.mean(resid(sol.x) ** 2)) * 100)  # vol points
    return SabrParams(alpha=float(alpha), beta=beta, rho=float(rho),
                      nu=float(nu), rmse_vol_points=rmse)


def butterfly_arbitrage_free(strikes: np.ndarray, call_prices: np.ndarray,
                             tol: float = 1e-10) -> bool:
    """Call prices must be convex in strike (non-negative implied density)."""
    strikes = np.asarray(strikes, dtype=float)
    call_prices = np.asarray(call_prices, dtype=float)
    order = np.argsort(strikes)
    k, c = strikes[order], call_prices[order]
    slopes = np.diff(c) / np.diff(k)
    return bool(np.all(np.diff(slopes) >= -tol))


def calendar_arbitrage_free(tenors: np.ndarray, atm_vols: np.ndarray,
                            tol: float = 1e-12) -> bool:
    """Total ATM variance sigma^2 * T must be non-decreasing in tenor."""
    total_var = np.asarray(atm_vols, dtype=float) ** 2 * np.asarray(tenors, dtype=float)
    order = np.argsort(tenors)
    return bool(np.all(np.diff(total_var[order]) >= -tol))


def forward_vol(T1: float, sigma1: float, T2: float, sigma2: float) -> float:
    """Implied vol between T1 and T2 from total-variance difference."""
    if not 0 <= T1 < T2:
        raise ValueError("require 0 <= T1 < T2")
    var = (sigma2**2 * T2 - sigma1**2 * T1) / (T2 - T1)
    if var < 0:
        raise ValueError("negative forward variance: calendar arbitrage in inputs")
    return math.sqrt(var)


def smile_call_prices(strikes: np.ndarray, vols: np.ndarray, S: float, T: float,
                      rd: float, rf: float) -> np.ndarray:
    return np.array([price(S, k, T, rd, rf, v, "call") for k, v in zip(strikes, vols)])

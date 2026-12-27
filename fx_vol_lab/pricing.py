"""Garman-Kohlhagen FX option pricing and Greeks.

Conventions
-----------
S : spot, domestic currency per 1 unit of foreign currency
K : strike, same quotation as S
rd: domestic risk-free rate (continuously compounded)
rf: foreign risk-free rate (continuously compounded)
T : time to expiry in years
sigma: implied volatility (annualised, e.g. 0.08 for 8%)

A "call" is a call on the foreign currency (right to buy foreign,
pay domestic). Prices are in domestic currency per unit foreign notional.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.optimize import brentq
from scipy.stats import norm


def _check(S: float, K: float, T: float, sigma: float) -> None:
    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive")
    if T < 0:
        raise ValueError("T must be non-negative")
    if sigma < 0:
        raise ValueError("sigma must be non-negative")


def d1_d2(S: float, K: float, T: float, rd: float, rf: float, sigma: float) -> tuple[float, float]:
    _check(S, K, T, sigma)
    if T == 0 or sigma == 0:
        raise ValueError("d1/d2 undefined at expiry or zero vol")
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (rd - rf + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def forward(S: float, T: float, rd: float, rf: float) -> float:
    """Outright forward under covered interest parity."""
    return S * math.exp((rd - rf) * T)


def price(S: float, K: float, T: float, rd: float, rf: float, sigma: float,
          option: str = "call") -> float:
    _check(S, K, T, sigma)
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    if T == 0:
        return max(S - K, 0.0) if option == "call" else max(K - S, 0.0)
    if sigma == 0:
        fwd = forward(S, T, rd, rf)
        payoff = max(fwd - K, 0.0) if option == "call" else max(K - fwd, 0.0)
        return math.exp(-rd * T) * payoff
    d1, d2 = d1_d2(S, K, T, rd, rf, sigma)
    df_d, df_f = math.exp(-rd * T), math.exp(-rf * T)
    if option == "call":
        return S * df_f * norm.cdf(d1) - K * df_d * norm.cdf(d2)
    return K * df_d * norm.cdf(-d2) - S * df_f * norm.cdf(-d1)


@dataclass(frozen=True)
class Greeks:
    delta_spot: float        # dV/dS, foreign units per unit foreign notional
    delta_forward: float     # delta w.r.t. forward quotation
    delta_premium_adj: float # delta_spot - V/S (premium paid in foreign ccy)
    gamma: float             # d2V/dS2
    vega: float              # dV/dsigma, per 1.00 (100 vol points)
    theta: float             # dV/dt per year (calendar time passing)
    vanna: float             # d2V/(dS dsigma)
    volga: float             # d2V/dsigma2
    rho_domestic: float      # dV/drd
    rho_foreign: float       # dV/drf


def greeks(S: float, K: float, T: float, rd: float, rf: float, sigma: float,
           option: str = "call") -> Greeks:
    _check(S, K, T, sigma)
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    if T == 0 or sigma == 0:
        raise ValueError("Greeks require T > 0 and sigma > 0")
    d1, d2 = d1_d2(S, K, T, rd, rf, sigma)
    df_d, df_f = math.exp(-rd * T), math.exp(-rf * T)
    pdf = norm.pdf(d1)
    sqrt_t = math.sqrt(T)
    v = price(S, K, T, rd, rf, sigma, option)

    if option == "call":
        delta_spot = df_f * norm.cdf(d1)
        theta = (-S * df_f * pdf * sigma / (2 * sqrt_t)
                 + rf * S * df_f * norm.cdf(d1)
                 - rd * K * df_d * norm.cdf(d2))
        rho_d = K * T * df_d * norm.cdf(d2)
        rho_f = -S * T * df_f * norm.cdf(d1)
    else:
        delta_spot = -df_f * norm.cdf(-d1)
        theta = (-S * df_f * pdf * sigma / (2 * sqrt_t)
                 - rf * S * df_f * norm.cdf(-d1)
                 + rd * K * df_d * norm.cdf(-d2))
        rho_d = -K * T * df_d * norm.cdf(-d2)
        rho_f = S * T * df_f * norm.cdf(-d1)

    gamma = df_f * pdf / (S * sigma * sqrt_t)
    vega = S * df_f * pdf * sqrt_t
    vanna = -df_f * pdf * d2 / sigma
    volga = vega * d1 * d2 / sigma
    return Greeks(
        delta_spot=delta_spot,
        delta_forward=delta_spot * math.exp(rf * T),
        delta_premium_adj=delta_spot - v / S,
        gamma=gamma, vega=vega, theta=theta, vanna=vanna, volga=volga,
        rho_domestic=rho_d, rho_foreign=rho_f,
    )


def implied_vol(target_price: float, S: float, K: float, T: float,
                rd: float, rf: float, option: str = "call") -> float:
    """Invert Garman-Kohlhagen for sigma via Brent's method."""
    lo, hi = 1e-6, 5.0
    f_lo = price(S, K, T, rd, rf, lo, option) - target_price
    f_hi = price(S, K, T, rd, rf, hi, option) - target_price
    if f_lo > 0 or f_hi < 0:
        raise ValueError("target price outside no-arbitrage bounds for vol in (0, 5]")
    return brentq(lambda s: price(S, K, T, rd, rf, s, option) - target_price,
                  lo, hi, xtol=1e-12)


def strike_from_forward_delta(delta: float, S: float, T: float, rd: float,
                              rf: float, sigma: float, option: str = "call") -> float:
    """Strike whose forward delta equals `delta` (signed: calls +, puts -)."""
    if option == "call":
        if not 0 < delta < 1:
            raise ValueError("call forward delta must be in (0, 1)")
        d1 = norm.ppf(delta)
    elif option == "put":
        if not -1 < delta < 0:
            raise ValueError("put forward delta must be in (-1, 0)")
        d1 = norm.ppf(1.0 + delta)  # forward delta_put = N(d1) - 1
    else:
        raise ValueError("option must be 'call' or 'put'")
    log_sk = d1 * sigma * math.sqrt(T) - (rd - rf + 0.5 * sigma**2) * T
    return S / math.exp(log_sk)

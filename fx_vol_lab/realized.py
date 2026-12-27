"""Realized-volatility estimation and forecasting.

Forecasters compared out-of-sample, walk-forward, no look-ahead:
  - trailing 22d realized vol (naive)
  - EWMA variance (RiskMetrics lambda = 0.94)
  - GARCH(1,1) Gaussian MLE, refit annually, filtered daily
  - HAR-RV (Corsi 2009): daily/weekly/monthly realized-variance components,
    OLS refit monthly
Target: mean daily variance over the next `horizon` trading days.
Losses: RMSE/MAE on annualised vol, QLIKE on variance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

TRADING_DAYS = 252


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices / prices.shift(1)).dropna()


def realized_vol(returns: pd.Series, window: int = 22) -> pd.Series:
    """Annualised realized vol from daily log returns (zero-mean convention)."""
    return np.sqrt(TRADING_DAYS * (returns**2).rolling(window).mean())


def ewma_variance_forecast(returns: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """One-step-ahead daily variance forecast aligned to returns index.

    out[t] uses returns up to t-1 only.
    """
    r2 = returns**2
    var0 = r2[:22].mean()
    # var[t] = lam*var[t-1] + (1-lam)*r2[t-1], var[0] = var0
    inp = np.empty_like(r2)
    inp[0] = var0
    inp[1:] = (1 - lam) * r2[:-1]
    return lfilter([1.0], [1.0, -lam], inp)


def _garch_variance(params: np.ndarray, r_pct: np.ndarray) -> np.ndarray:
    """Conditional variance path; var[t] is forecast for return t."""
    omega, alpha, beta = params
    inp = np.empty_like(r_pct)
    inp[0] = omega / max(1 - alpha - beta, 1e-6)
    inp[1:] = omega + alpha * r_pct[:-1] ** 2
    return lfilter([1.0], [1.0, -beta], inp)


def _garch_neg_loglik(params: np.ndarray, r_pct: np.ndarray) -> float:
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
        return 1e10
    var = _garch_variance(params, r_pct)
    return float(0.5 * np.sum(np.log(var) + r_pct**2 / var))


def fit_garch(returns: np.ndarray) -> tuple[float, float, float]:
    """GARCH(1,1) on returns in percent; returns (omega, alpha, beta) in %^2 units."""
    r_pct = returns * 100.0
    x0 = np.array([0.01, 0.05, 0.90])
    sol = minimize(_garch_neg_loglik, x0, args=(r_pct,), method="Nelder-Mead",
                   options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6})
    omega, alpha, beta = sol.x
    return float(omega), float(alpha), float(beta)


def garch_variance_forecast(returns: np.ndarray, refit_every: int = TRADING_DAYS,
                            min_train: int = 5 * TRADING_DAYS) -> np.ndarray:
    """Walk-forward one-step daily variance forecast (decimal-return units).

    Parameters refit every `refit_every` days on expanding window; variance
    filtered daily with realised returns. NaN before `min_train`.
    """
    n = len(returns)
    out = np.full(n, np.nan)
    params = None
    var_pct = None
    for t in range(n):
        if t >= min_train and (params is None or (t - min_train) % refit_every == 0):
            params = fit_garch(returns[:t])
            omega, alpha, beta = params
            var_path = _garch_variance(params, returns[:t] * 100.0)
            var_pct = omega + alpha * (returns[t - 1] * 100.0) ** 2 + beta * var_path[-1]
        if params is not None:
            out[t] = var_pct / 100.0**2
            omega, alpha, beta = params
            var_pct = omega + alpha * (returns[t] * 100.0) ** 2 + beta * var_pct
    return out


def har_variance_forecast(returns: np.ndarray, horizon: int = 5,
                          refit_every: int = 21,
                          min_train: int = 5 * TRADING_DAYS) -> np.ndarray:
    """HAR-RV forecast of mean daily variance over next `horizon` days.

    Features at t: mean r^2 over past 1 / 5 / 22 days (returns before t).
    Target during training: mean r^2 over [t, t+horizon).
    """
    r2 = returns**2 * 1e4  # scale for OLS conditioning; undone on output
    n = len(r2)
    csum = np.concatenate([[0.0], np.cumsum(r2)])
    idx = np.arange(n)
    X = np.full((n, 4), np.nan)
    X[:, 0] = 1.0
    for j, w in enumerate((1, 5, 22), start=1):
        X[w:, j] = (csum[idx[w:]] - csum[idx[w:] - w]) / w
    y = np.full(n, np.nan)
    y[:n - horizon] = (csum[idx[:n - horizon] + horizon] - csum[idx[:n - horizon]]) / horizon

    out = np.full(n, np.nan)
    coef = None
    for t in range(22, n):
        if t >= min_train and (coef is None or (t - min_train) % refit_every == 0):
            coef, *_ = np.linalg.lstsq(X[22:t - horizon + 1], y[22:t - horizon + 1],
                                       rcond=None)
        if coef is not None:
            out[t] = max(float(X[t] @ coef), 1e-6) / 1e4
    return out


def evaluate_forecasts(returns: pd.Series, horizon: int = 5,
                       min_train_years: int = 5) -> pd.DataFrame:
    """Walk-forward comparison; one row per forecaster.

    Multi-day target is compared against each forecaster's implied mean
    daily variance over the horizon (one-step forecasts held flat — a
    deliberate simplification, stated in the README).
    """
    r = returns.to_numpy()
    n = len(r)
    min_train = min_train_years * TRADING_DAYS
    r2 = r**2
    csum = np.concatenate([[0.0], np.cumsum(r2)])
    target_var = np.full(n, np.nan)
    for t in range(n - horizon):
        target_var[t] = (csum[t + horizon] - csum[t]) / horizon

    trailing22 = np.full(n, np.nan)
    for t in range(22, n):
        trailing22[t] = (csum[t] - csum[t - 22]) / 22

    forecasts = {
        "trailing_22d": trailing22,
        "ewma_0.94": ewma_variance_forecast(r),
        "garch_1_1": garch_variance_forecast(r, min_train=min_train),
        "har_rv": har_variance_forecast(r, horizon=horizon, min_train=min_train),
    }
    rows = []
    for name, fc in forecasts.items():
        mask = np.isfinite(fc) & np.isfinite(target_var)
        mask[:min_train] = False
        f, y = fc[mask], target_var[mask]
        vol_f, vol_y = np.sqrt(f * TRADING_DAYS), np.sqrt(y * TRADING_DAYS)
        rows.append({
            "forecaster": name,
            "n_obs": int(mask.sum()),
            "rmse_vol_pp": float(np.sqrt(np.mean((vol_f - vol_y) ** 2)) * 100),
            "mae_vol_pp": float(np.mean(np.abs(vol_f - vol_y)) * 100),
            "qlike": float(np.mean(y / f - np.log(y / f) - 1)),
            "bias_vol_pp": float(np.mean(vol_f - vol_y) * 100),
        })
    return pd.DataFrame(rows).set_index("forecaster")

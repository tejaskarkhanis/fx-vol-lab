"""Run the realized-vol forecasting study + generate README charts.

Usage: python scripts/run_study.py [--cache data/ecb-hist.xml]
Downloads ECB reference rates if the cache file is absent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fx_vol_lab.data import crosses, download_ecb, parse_ecb
from fx_vol_lab.hedging import simulate_delta_hedge
from fx_vol_lab.pricing import forward
from fx_vol_lab.realized import (
    evaluate_forecasts, har_variance_forecast, log_returns, realized_vol,
)
from fx_vol_lab.surface import SmileQuotes, calibrate_sabr, sabr_vol, smile_points

ROOT = Path(__file__).resolve().parents[1]
START = "2005-01-01"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "data" / "ecb-hist.xml"))
    args = ap.parse_args()
    cache = Path(args.cache)
    if not cache.exists():
        download_ecb(cache)
    df = parse_ecb(cache).loc[START:]
    pairs = crosses(df)
    print(f"ECB reference rates {df.index.min().date()} to {df.index.max().date()}, "
          f"{len(df)} days")

    tables = {}
    for name, series in pairs.items():
        r = log_returns(series.dropna())
        tables[name] = evaluate_forecasts(r, horizon=5, min_train_years=5)
        print(f"\n{name}  (n returns {len(r)})")
        print(tables[name].round(3).to_string())

    combined = pd.concat(tables, names=["pair", "forecaster"])
    (ROOT / "results").mkdir(exist_ok=True)
    combined.to_csv(ROOT / "results" / "realized_vol_study.csv")
    avg = combined.groupby("forecaster")[["rmse_vol_pp", "mae_vol_pp", "qlike",
                                         "bias_vol_pp"]].mean()
    summary = {
        "data": "ECB euro reference rates (fixings, not tradable quotes)",
        "start": str(df.index.min().date()), "end": str(df.index.max().date()),
        "pairs": list(pairs), "horizon_days": 5, "min_train_years": 5,
        "average_across_pairs": avg.round(4).to_dict(orient="index"),
        "per_pair": {k: v.round(4).to_dict(orient="index") for k, v in tables.items()},
    }
    (ROOT / "results" / "realized_vol_study.json").write_text(
        json.dumps(summary, indent=2))
    print("\nAverage across pairs:\n", avg.round(3).to_string())

    docs = ROOT / "docs"; docs.mkdir(exist_ok=True)

    # Chart 1: EURUSD realized vol + HAR forecast
    eur = log_returns(pairs["EURUSD"].dropna())
    rv = realized_vol(eur, 22) * 100
    har = np.sqrt(har_variance_forecast(eur.to_numpy(), horizon=5,
                                        min_train=5 * 252) * 252) * 100
    har_series = pd.Series(har, index=eur.index)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rv.index, rv, lw=0.8, label="22d realized vol")
    ax.plot(har_series.index, har_series, lw=0.8, label="HAR-RV 5d forecast")
    ax.set_ylabel("annualised vol (%)"); ax.set_title("EURUSD realized volatility")
    ax.legend(); fig.tight_layout(); fig.savefig(docs / "eurusd_realized_vol.svg", dpi=150)
    plt.close(fig)

    # Chart 2: SABR smile from illustrative quotes (labelled as such)
    S, T, rd, rf = 1.10, 0.25, 0.04, 0.03
    quotes = SmileQuotes(atm=0.08, rr25=-0.012, bf25=0.004)
    strikes, vols = smile_points(quotes, S, T, rd, rf)
    F = forward(S, T, rd, rf)
    params = calibrate_sabr(strikes, vols, F, T)
    grid = np.linspace(strikes[0] * 0.97, strikes[-1] * 1.03, 100)
    fitted = [sabr_vol(F, k, T, params.alpha, params.beta, params.rho, params.nu) * 100
              for k in grid]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(grid, fitted, label=f"SABR fit (rho={params.rho:.2f}, nu={params.nu:.2f}, "
                                 f"RMSE {params.rmse_vol_points:.3f} vp)")
    ax.scatter(strikes, vols * 100, color="crimson", zorder=5,
               label="25d put / ATM / 25d call quotes (illustrative)")
    ax.set_xlabel("strike"); ax.set_ylabel("implied vol (%)")
    ax.set_title("FX smile: ATM/RR/BF quotes to SABR surface (3M, illustrative quotes)")
    ax.legend(); fig.tight_layout(); fig.savefig(docs / "sabr_smile.svg", dpi=150)
    plt.close(fig)

    # Chart 3: hedging frequency trade-off
    rows = []
    for every in (1, 2, 3, 5, 10, 21):
        res = simulate_delta_hedge(hedge_every=every, cost_bps=2.0,
                                   n_paths=6000, seed=7)
        rows.append((every, res.pnl_mean * 1e4, res.pnl_std * 1e4,
                     res.mean_cost * 1e4))
    rows = np.array(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(rows[:, 0], rows[:, 2], marker="o", label="P&L std (bp of notional)")
    ax.plot(rows[:, 0], rows[:, 3], marker="s", label="mean hedging cost (bp)")
    ax.set_xlabel("hedge every N trading days"); ax.set_ylabel("bp of foreign notional")
    ax.set_title("Delta-hedging frequency: variance vs transaction cost (simulated)")
    ax.legend(); fig.tight_layout(); fig.savefig(docs / "hedging_frequency.svg", dpi=150)
    plt.close(fig)
    print("\nHedging frequency (every, mean bp, std bp, cost bp):")
    print(np.round(rows, 2))
    print(f"\nSABR illustrative fit: alpha={params.alpha:.4f} rho={params.rho:.3f} "
          f"nu={params.nu:.3f} rmse={params.rmse_vol_points:.4f} vol points")


if __name__ == "__main__":
    main()

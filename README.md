# fx-vol-lab

Systematic FX options research toolkit: Garman-Kohlhagen pricing with FX
delta conventions, ATM/RR/BF smile construction with SABR calibration and
no-arbitrage checks, walk-forward realized-volatility forecasting on real
ECB reference-rate data, and delta/vega hedging simulation under
transaction costs.

Built as a research portfolio project. Everything is reproducible from
public data; simulated and illustrative inputs are labelled as such, and
no live-trading or alpha claim is made anywhere in this repo.

## Findings first

**Realized-vol forecasting** — 9 G10 pairs, ECB daily reference rates
2005-01-03 to 2026-12-23, walk-forward (5-year minimum train, expanding
window, no look-ahead), target = mean daily variance over the next 5
trading days, 4,361 out-of-sample observations per pair. Averages across
pairs (full per-pair table in `results/realized_vol_study.csv`):

| Forecaster | RMSE (vol pp) | MAE (vol pp) | QLIKE | Bias (vol pp) |
|---|---|---|---|---|
| Trailing 22d | 4.40 | 3.09 | 0.428 | +0.51 |
| EWMA (λ=0.94) | 4.25 | **3.01** | 0.396 | +0.60 |
| GARCH(1,1) | **4.23** | 3.10 | **0.380** | +1.03 |
| HAR-RV | 4.41 | 3.36 | 0.403 | +1.53 |

Honest read:

- GARCH(1,1) wins on RMSE and QLIKE; EWMA is close and wins on MAE. The
  simple methods are hard to beat at a 5-day horizon on daily fixings.
- HAR-RV as implemented here **underperforms** — a negative result worth
  reporting. Likely causes: OLS on variance levels is dominated by
  crisis observations, daily squared returns are an extremely noisy
  realized-variance proxy (HAR was designed for intraday RV), and
  converting a variance forecast to vol via square root induces positive
  bias versus realized vol (Jensen), visible in every forecaster's bias
  and largest for HAR.
- All forecasters over-predict vol on average (+0.5 to +1.5 pp), partly
  the Jensen effect above and partly because the evaluation window is
  dominated by the low-vol post-2012 regime relative to training data
  that includes 2008-2011.

![EURUSD realized vol](docs/eurusd_realized_vol.svg)

**Hedging frequency** — simulated long 3M ATM call, delta-hedged in spot
at 2 bp per hedge trade, realised vol = implied vol (6,000 paths).
Daily hedging: P&L std 18.9 bp of notional, mean cost 6.6 bp. Weekly:
std 40.5 bp, cost 3.6 bp. Mean P&L is negative at every frequency by
approximately the hedging cost — gamma is not free; theta and spread
collect it back.

![Hedging frequency](docs/hedging_frequency.svg)

**Smile construction** — ATM/RR/BF quotes converted to strikes under
stated conventions, SABR (β=1) calibrated by least squares; the
illustrative 3M quotes in the chart fit with RMSE < 0.001 vol points,
ρ = -0.27, ν = 1.58. Quotes are illustrative, not market data.

![SABR smile](docs/sabr_smile.svg)

## What's in the box

- `fx_vol_lab/pricing.py` — Garman-Kohlhagen price, Greeks (delta spot /
  forward / premium-adjusted, gamma, vega, theta, vanna, volga, rhos),
  implied-vol inversion, strike-from-delta.
- `fx_vol_lab/surface.py` — ATM/RR/BF quote conversion (sign convention
  documented in-module), SABR vol + calibration, butterfly/calendar
  no-arbitrage checks, forward vol.
- `fx_vol_lab/realized.py` — realized vol, EWMA / GARCH(1,1) / HAR-RV
  walk-forward forecasters, QLIKE/RMSE/MAE evaluation.
- `fx_vol_lab/hedging.py` — delta-hedging Monte Carlo with financing and
  transaction costs; cost-aware vega-hedge optimiser across tenor buckets.
- `fx_vol_lab/data.py` — ECB euro reference-rate download/parse, G10 crosses.
- `scripts/run_study.py` — reproduces the study, results files and charts.
- `docs/research-note.md` — research design note: variance-risk-premium
  and skew-carry hypotheses, validation plan, kill criteria.
- `tests/` — 22 unit tests (parity, finite-difference Greeks, delta
  round-trips, no-look-ahead, arbitrage checks, hedging economics).

## Conventions (stated, because FX conventions flip signs)

- Spot `S` = domestic currency per 1 unit foreign; a call is a call on
  the foreign currency. Prices in domestic per unit foreign notional.
- `RR25 = σ(25Δ call) − σ(25Δ put)`,
  `BF25 = ½(σ(25Δ call) + σ(25Δ put)) − σ(ATM)`.
- Premium-adjusted delta is defined as `delta_spot − V/S`.
- ECB rates are daily reference fixings, not tradable quotes; crosses are
  derived arithmetically. Results are about forecasting methodology, not
  executable P&L.

## Run it

```bash
pip install numpy pandas scipy matplotlib
python -m unittest discover -s tests   # 22 tests
python scripts/run_study.py            # downloads ECB data, writes results/ + docs/*.svg
```

## Limitations and next steps

- Daily fixings only: no intraday realized variance, no implied-vol
  history (no free public source), so variance-risk-premium work is a
  design note, not a backtest.
- One-step forecasts are held flat over the 5-day target horizon for
  EWMA/GARCH/trailing (stated simplification); HAR forecasts the horizon
  directly.
- Hedging simulation assumes flat vol, constant rates, GBM spot — no
  jumps, no smile dynamics (sticky-strike/delta), no liquidity gaps.
- Next: log-variance HAR / weighted least squares, Diebold-Mariano tests
  on loss differentials, regime-split evaluation, event-vol term
  structure study, EM pairs with jump-robust estimators.

## References

Garman & Kohlhagen (1983); Hagan et al., "Managing Smile Risk" (2002);
Corsi, "A Simple Approximate Long-Memory Model of Realized Volatility"
(2009); Wystup, *FX Options and Structured Products*; Clark, *Foreign
Exchange Option Pricing: A Practitioner's Guide*; Gatheral, *The
Volatility Surface*.

MIT license. Research code — not investment advice, not a trading system.

# Research note: systematic FX option strategies — design and validation

Status: design note. No strategy backtest is claimed here; free public
data does not include a reliable implied-vol surface history, and
fabricating one would invalidate the exercise. This note specifies what
would be tested, how, and what would kill each idea — the discipline is
the deliverable at this stage.

## Hypothesis 1: variance risk premium, conditioned on regime

Observation: implied vol typically exceeds subsequently realized vol;
selling vol earns carry most of the time and loses heavily in jumps.
The unconditional premium is compensation for tail/liquidity risk, not
free alpha. The research question is conditioning: when is the premium
rich or cheap relative to the risk actually retained?

Signal sketch:
- Implied: ATM vol by pair/tenor; forecast realized from the
  EWMA/GARCH ensemble validated in this repo.
- Spread = implied variance − forecast realized variance, normalised by
  its own trailing distribution (no full-sample z-scores — leakage).
- Conditioners: vol-of-vol, skew level, rates/credit stress, event
  calendar (central banks, elections), liquidity proxies.

Implementation sketch: delta-hedged short straddle/strangle or variance
swap where available; vega-bucket limits; wing hedges sized by scenario
loss, not vega; position size by expected shortfall contribution.

Kill criteria: premium concentrated in a handful of crisis-avoidance
days; net-of-cost Sharpe < 0.5 out-of-sample; drawdown > 3× annualised
carry in stress replay (2008, 2015 CHF, 2020, 2022); capacity below
desk-relevant size at quoted spreads.

## Hypothesis 2: skew carry vs realised skew

Observation: risk reversals price spot-vol correlation and jump
asymmetry. Implied skew persistently richer than realised skew (measured
from delta-hedged wing P&L or realised spot-vol co-movement) may be
harvestable via RR structures, delta-hedged, with vega neutralised
against ATM.

Risks: skew is exactly the insurance that pays in devaluations —
especially EM. Any backtest that excludes a devaluation episode is
marketing. EM and G10 must be evaluated separately, with jump scenarios
priced explicitly.

Kill criteria: P&L explained by a short-jump factor with no residual;
hedge slippage in fast markets erases carry; signal only works at
tenors/strikes without tradable liquidity.

## Hypothesis 3: event forward-vol relative value

Observation: term structures embed event variance (central-bank
meetings, elections, data). Forward vol between expiries bracketing an
event isolates the implied event move. Cross-currency comparison of the
same event (e.g. FOMC implied move in EURUSD vs USDJPY vs AUDUSD) may
reveal inconsistent pricing of a common shock.

Validation: implied event variance vs historical event-day realized
variance, by event type; no pooling across regimes without a stated
reason.

## Validation standards (all hypotheses)

1. Mechanism first: who pays the premium, and why would it persist?
2. Timestamp discipline: signal uses only information tradable at
   decision time; fixing prices are not execution prices.
3. Walk-forward with purged/embargoed splits for overlapping horizons;
   parameters chosen in-sample are reported, not hidden.
4. Multiple-testing control: count the pairs × tenors × parameters
   actually tried; deflated Sharpe or equivalent haircut.
5. Realistic implementation: bid/ask by strike/tenor, hedge costs,
   partial fills, margin/capital, position limits, capacity estimate.
6. Attribution: signal, carry/roll-down, hedging, costs, residual —
   live P&L must reconcile to the backtest's decomposition.
7. Stress and regime splits pre-registered, not chosen ex post.
8. Live controls: sizing rule, decay detection (live vs backtest
   attribution drift), kill switch defined before deployment.

## What this repo already establishes

- Pricing/surface machinery with tested conventions and no-arbitrage
  checks (`pricing.py`, `surface.py`).
- A realized-vol forecasting baseline with honest out-of-sample losses,
  including a negative HAR result and its diagnosis (`realized.py`,
  `results/`).
- Hedging-cost economics: frequency/variance trade-off and cost-aware
  vega hedging (`hedging.py`).

The missing input for strategy backtests is implied-vol surface history.
With desk data, Hypothesis 1 is the first test: it reuses the validated
realized-vol forecaster directly.

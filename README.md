# GS Marquee · Global Macro Regime & Tactical Asset Allocation (TAA) Dashboard

A strictly causal, zero-look-ahead **Global Macro Regime & Tactical Asset Allocation (TAA)** engine and 5-tab interactive HTML dashboard powered directly by live **Goldman Sachs Marquee API** macro datasets paired with a 13-ETF multi-asset universe.

## Live GS Marquee Datasets Integrated

| Marquee Dataset | Frequency | Role in Regime & TAA Engine |
|---|---|---|
| `RAI` | Daily (2000–present) | Official Global Risk Appetite Indicator, RAI Momentum, PC1–PC4 (contrarian & momentum equity tilts) |
| `CAI` | Monthly (2000–present) | Current Activity Indicator across 17 economies (level, 3M momentum, Hard vs. Soft, 5-sector decomposition; strictly shifted to next month start for zero look-ahead) |
| `FCI` | Daily (2000–present) | Financial Conditions Index, Real FCI, 3M easing/tightening impulse, and 6-factor attribution |
| `MAP` | Daily (2000–present) | Macro-data Assessment Platform 21D surprise index (Hard vs. Soft & sector surprises) |
| `RATES_INDICATORS_V1_STANDARD` | Daily (2012–present) | US Rates Fund Positioning Indicator (`gir_fpi_score`) & 50%/75% percentile bands (contrarian duration tilt) |
| `GSDEER_GSFEER` & `FXFORECASTS` | Daily | Dynamic & Fundamental Equilibrium Exchange Rate fair-value misalignment across G10 & EM FX |

## 5-Tab Interactive Dashboard

1. **Macro Regime & Cycle Clock**: 4-quadrant classification (*Goldilocks, Reflation, Slowdown, Stagflation*), softmax regime probabilities, interactive 18-month Cycle Clock with 8-region switcher, and multi-pillar time series with regime shading.
2. **Regional Macro Scorecard (`CAI` · `FCI` · `MAP`)**: 17-economy heatmap table with interactive click-to-inspect FCI Factor Attribution and CAI Sector Decomposition.
3. **Live TAA Portfolio & Regime Matrix**: Live tactical weights vs. strategic multi-asset benchmark across 13 ETFs (`SPY`, `VGK`, `EWJ`, `EFA`, `EEM`, `SHY`, `IEF`, `TLT`, `LQD`, `HYG`, `GLD`, `DBC`, `UUP`), active OW/UW tilts with signal rationale, and strictly causal regime-conditional return & Sharpe matrix.
4. **Walk-Forward Backtest**: Monthly-rebalanced walk-forward simulation (net of 10 bps transaction costs, signals strictly lagged 1D) vs. 60/40 (`SPY/IEF`) and Strategic Multi-Asset benchmarks, underwater drawdowns, and historical asset-class allocation timeline.
5. **FX Fair Value (`GSDEER`/`GSFEER`), Rates `FPI` & Audit**: Live FX valuation misalignment chart & table, US Rates FPI chart with percentile bands, and full pipeline freshness audit.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# Set GS Marquee API credentials
export GS_MARQUEE_CLIENT_ID="..."
export GS_MARQUEE_CLIENT_SECRET="..."

# Run full live pipeline (Marquee API + Yahoo Finance ETFs -> dist/index.html)
gs-macro-taa -v run --refresh

# Rebuild HTML dashboard from cached payload
gs-macro-taa dashboard

# Serve locally
gs-macro-taa serve --port 8766

# Run unit & strict zero-look-ahead causality tests
pytest -v
```

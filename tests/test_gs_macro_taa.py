"""Unit & strict zero-look-ahead causality tests for gs_macro_taa."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gs_macro_taa.config import ALL_TICKERS, ASSET_BY_TICKER, CORE_REGIONS
from gs_macro_taa.data_loader import MacroDataBundle
from gs_macro_taa.payload import build_dashboard_payload
from gs_macro_taa.regime_engine import build_regime_model, classify_regime, regime_probabilities
from gs_macro_taa.taa_engine import run_taa_backtest


def _make_synthetic_bundle(n_days: int = 900) -> MacroDataBundle:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-02", periods=n_days)

    rai = pd.DataFrame(
        {
            "rai_headline": np.sin(np.linspace(0, 10, n_days)) + rng.normal(0, 0.2, n_days),
            "rai_momentum": np.cos(np.linspace(0, 10, n_days)) * 0.8,
            "rai_global_growth_pc1": np.sin(np.linspace(0, 8, n_days)) * 2.0,
            "rai_monetary_policy_pc2": np.cos(np.linspace(0, 6, n_days)) * 1.5,
        },
        index=dates,
    )

    m_dates = pd.date_range("2020-01-01", periods=45, freq="MS")
    cai_rows = []
    for geo, _ in CORE_REGIONS:
        for i, dt in enumerate(m_dates):
            cai_rows.append({"date": dt, "geographyId": geo, "metricName": "CAI_HEADLINE", "metricValue": 2.5 + np.sin(i / 4.0)})
    cai_raw = pd.DataFrame(cai_rows)

    fci_rows = []
    for geo, _ in CORE_REGIONS:
        vals = 100.0 + np.cumsum(rng.normal(0, 0.05, n_days))
        for dt, v in zip(dates, vals):
            fci_rows.append({"date": dt, "geographyId": geo, "fci": v, "realFCI": v - 0.5})
    fci_raw = pd.DataFrame(fci_rows)

    map_rows = []
    for geo, _ in CORE_REGIONS:
        vals = np.sin(np.linspace(0, 12, n_days)) * 0.5
        for dt, v in zip(dates, vals):
            map_rows.append({"date": dt, "geographyId": geo, "metricName": "map_21d_ma", "metricValue": v})
    map_raw = pd.DataFrame(map_rows)

    rates_fpi = pd.DataFrame(
        {
            "gir_fpi_score": np.clip(rng.normal(0, 0.9, n_days), -2, 2),
            "fund_positioning_indicator": rng.normal(0, 0.5, n_days),
        },
        index=dates,
    )

    px = {}
    for t in ALL_TICKERS:
        px[t] = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n_days)))
    etf_prices = pd.DataFrame(px, index=dates)

    return MacroDataBundle(
        rai=rai,
        cai_raw=cai_raw,
        fci_raw=fci_raw,
        map_raw=map_raw,
        rates_fpi=rates_fpi,
        gsdeer=pd.DataFrame(),
        fx_forecasts=pd.DataFrame(),
        etf_prices=etf_prices,
        audit=[],
    )


def _truncate_bundle(b: MacroDataBundle, cutoff: pd.Timestamp) -> MacroDataBundle:
    return MacroDataBundle(
        rai=b.rai.loc[:cutoff].copy(),
        cai_raw=b.cai_raw[b.cai_raw["date"] <= cutoff].copy(),
        fci_raw=b.fci_raw[b.fci_raw["date"] <= cutoff].copy(),
        map_raw=b.map_raw[b.map_raw["date"] <= cutoff].copy(),
        rates_fpi=b.rates_fpi.loc[:cutoff].copy(),
        gsdeer=b.gsdeer.copy(),
        fx_forecasts=b.fx_forecasts.copy(),
        etf_prices=b.etf_prices.loc[:cutoff].copy(),
        audit=[],
    )


def test_regime_classification_and_probabilities():
    assert classify_regime(1.0, 0.5) == "Goldilocks"
    assert classify_regime(1.0, -0.5) == "Reflation"
    assert classify_regime(-1.0, 0.5) == "Slowdown"
    assert classify_regime(-1.0, -0.5) == "Stagflation"
    probs = regime_probabilities(1.2, 0.8)
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    assert probs["Goldilocks"] > probs["Stagflation"]


def test_strict_zero_lookahead_causality():
    full_bundle = _make_synthetic_bundle(n_days=900)
    cutoff = full_bundle.etf_prices.index[650]
    trunc_bundle = _truncate_bundle(full_bundle, cutoff)

    full_reg = build_regime_model(full_bundle)
    trunc_reg = build_regime_model(trunc_bundle)

    # Check exact truncation invariance (< 1e-12) for all global macro impulses & regimes
    for col in ("growth_impulse", "conditions_impulse", "macro_score", "cai", "fci", "map_21d"):
        a = full_reg.global_df.loc[:cutoff, col].dropna()
        b = trunc_reg.global_df.loc[:cutoff, col].dropna()
        common = a.index.intersection(b.index)
        assert len(common) > 300
        max_diff = float((a.loc[common] - b.loc[common]).abs().max())
        assert max_diff < 1e-12, f"Look-ahead leak detected in {col}: max_diff={max_diff}"

    assert (full_reg.global_df.loc[:cutoff, "regime"] == trunc_reg.global_df.loc[:cutoff, "regime"]).all()

    # Check TAA backtest weights & bounds
    taa_full = run_taa_backtest(full_bundle.etf_prices, full_reg)
    taa_trunc = run_taa_backtest(trunc_bundle.etf_prices, trunc_reg)
    common_w = taa_full.weights_history.index.intersection(taa_trunc.weights_history.index)
    # Exclude the cutoff date itself because rebalance on the final day of trunc is skipped (i < len-1)
    common_w = common_w[:-1]
    w_diff = float((taa_full.weights_history.loc[common_w] - taa_trunc.weights_history.loc[common_w]).abs().max().max())
    assert w_diff < 1e-12, f"Look-ahead leak detected in TAA weights: max_diff={w_diff}"


def test_taa_weights_respect_bounds_and_sum_to_one():
    bundle = _make_synthetic_bundle(n_days=600)
    reg = build_regime_model(bundle)
    taa = run_taa_backtest(bundle.etf_prices, reg)
    assert abs(sum(taa.live_weights.values()) - 1.0) < 1e-6
    for t, w in taa.live_weights.items():
        spec = ASSET_BY_TICKER[t]
        assert spec.min_weight - 1e-6 <= w <= spec.max_weight + 1e-6

    payload = build_dashboard_payload(bundle, reg, taa)
    assert payload["current_regime"]["name"] in ("Goldilocks", "Reflation", "Slowdown", "Stagflation")
    assert len(payload["taa"]["live_tilts"]) == len(ALL_TICKERS)

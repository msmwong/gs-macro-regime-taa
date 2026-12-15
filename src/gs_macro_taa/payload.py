"""Serialize Macro Regime & TAA analytics into compact JSON payload for the interactive dashboard."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from gs_macro_taa.config import ALL_TICKERS, ASSET_BY_TICKER, CORE_REGIONS, DIST_DIR, REGIME_META
from gs_macro_taa.data_loader import MacroDataBundle
from gs_macro_taa.regime_engine import RegimeModelOutput, regime_probabilities
from gs_macro_taa.taa_engine import TAABacktestOutput


def _clean(val: Any, digits: int = 3) -> Any:
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        if np.isnan(val) or np.isinf(val):
            return None
        return round(float(val), digits)
    if isinstance(val, (int, np.integer)):
        return int(val)
    return val


def _series_list(s: pd.Series, digits: int = 3) -> List[Optional[float]]:
    return [_clean(v, digits) for v in s.values]


def build_dashboard_payload(
    bundle: MacroDataBundle,
    regime_out: RegimeModelOutput,
    taa_out: TAABacktestOutput,
) -> Dict[str, Any]:
    """Assemble full JSON-serializable payload powering all 5 dashboard tabs."""
    gdf = regime_out.global_df
    last_dt = gdf.index[-1]
    last_row = gdf.iloc[-1]
    curr_regime = str(last_row["regime"])
    curr_probs = regime_probabilities(
        float(last_row["growth_impulse"]) if pd.notna(last_row["growth_impulse"]) else 0.0,
        float(last_row["conditions_impulse"]) if pd.notna(last_row["conditions_impulse"]) else 0.0,
    )

    # Weekly-sampled global time series (every Friday / last trading day of week + latest day) for crisp fast SVG rendering
    wk_idx = gdf.resample("W-FRI").last().index
    wk_idx = gdf.index[gdf.index.isin(wk_idx) | (gdf.index == last_dt)]
    # Fallback if exact W-FRI dates aren't trading days: take last trading day of each ISO week
    wk_dates = gdf.groupby(gdf.index.to_period("W")).apply(lambda x: x.index[-1]).values
    wk_idx = pd.DatetimeIndex(sorted(set(wk_dates) | {last_dt}))
    g_wk = gdf.loc[wk_idx]

    # Regional cycle clock trails (last 18 month-ends + latest date)
    clock_trails: Dict[str, List[Dict[str, Any]]] = {}
    for geo_id, _geo_name in CORE_REGIONS:
        rp = regime_out.regional_panels[geo_id]
        m_dates = rp.groupby(rp.index.to_period("M")).apply(lambda x: x.index[-1]).values
        m_idx = pd.DatetimeIndex(sorted(set(m_dates[-18:]) | {rp.index[-1]}))
        sub = rp.loc[m_idx]
        clock_trails[geo_id] = [
            {
                "date": dt.strftime("%Y-%m-%d"),
                "label": dt.strftime("%b '%y"),
                "growth": _clean(row["growth_impulse"], 3),
                "conditions": _clean(row["conditions_impulse"], 3),
                "regime": str(row["regime"]),
                "cai": _clean(row["cai"], 2),
                "fci": _clean(row["fci"], 2),
                "map_21d": _clean(row["map_21d"], 2),
            }
            for dt, row in sub.iterrows()
            if pd.notna(row["growth_impulse"]) and pd.notna(row["conditions_impulse"])
        ]

    # Backtest equity curves (weekly sampled for lightweight HTML)
    eq = taa_out.equity_curves
    dd = taa_out.drawdowns
    bt_wk_dates = eq.groupby(eq.index.to_period("W")).apply(lambda x: x.index[-1]).values
    bt_wk_idx = pd.DatetimeIndex(sorted(set(bt_wk_dates) | {eq.index[-1]}))
    eq_wk = eq.loc[bt_wk_idx]
    dd_wk = dd.loc[bt_wk_idx]

    # Monthly allocation stacked series
    ma = taa_out.monthly_allocation
    alloc_timeline = {
        "dates": [d.strftime("%Y-%m-%d") for d in ma.index],
        "series": {col: _series_list(ma[col], 1) for col in ma.columns},
    }

    # GSDEER / GSFEER FX fair value table
    fx_val_rows: List[Dict[str, Any]] = []
    if bundle.gsdeer is not None and not bundle.gsdeer.empty:
        # Build quick FX forecasts lookup if available
        fxf_map: Dict[str, Dict[str, Any]] = {}
        if bundle.fx_forecasts is not None and not bundle.fx_forecasts.empty and "bbid" in bundle.fx_forecasts.columns:
            for _, r in bundle.fx_forecasts.iterrows():
                b = str(r.get("bbid", ""))
                if b:
                    fxf_map[b] = r.to_dict()

        for _, r in bundle.gsdeer.iterrows():
            bbid = str(r.get("bbid", ""))
            spot = _clean(r.get("spot"), 4)
            gsdeer = _clean(r.get("gsdeer"), 4)
            gsfeer = _clean(r.get("gsfeer"), 4)
            mis_deer = _clean(r.get("deer_misalignment_pct"), 1)
            mis_feer = _clean(r.get("feer_misalignment_pct"), 1)
            if spot is None or gsdeer is None or mis_deer is None:
                continue
            # Filter extreme outlier data artifacts (e.g. >150% misalignment)
            if abs(mis_deer) > 150:
                continue
            fx_val_rows.append(
                {
                    "pair": bbid,
                    "spot": spot,
                    "gsdeer": gsdeer,
                    "gsfeer": gsfeer,
                    "deer_misalignment_pct": mis_deer,
                    "feer_misalignment_pct": mis_feer,
                    "horizon": f"{r.get('year', '')} {r.get('quarter', '')}".strip(),
                    "date": str(r.get("date", ""))[:10],
                }
            )
        fx_val_rows.sort(key=lambda x: x["deer_misalignment_pct"], reverse=True)

    # US Rates FPI weekly series (since 2012)
    fpi_df = bundle.rates_fpi
    fpi_series: Dict[str, Any] = {"dates": [], "fpi": [], "score": [], "u75": [], "l75": [], "u50": [], "l50": []}
    if fpi_df is not None and not fpi_df.empty:
        fpi_wk_dates = fpi_df.groupby(fpi_df.index.to_period("W")).apply(lambda x: x.index[-1]).values
        fpi_wk_idx = pd.DatetimeIndex(sorted(set(fpi_wk_dates) | {fpi_df.index[-1]}))
        fw = fpi_df.loc[fpi_wk_idx]
        fpi_series = {
            "dates": [d.strftime("%Y-%m-%d") for d in fw.index],
            "fpi": _series_list(fw["fund_positioning_indicator"], 3) if "fund_positioning_indicator" in fw else [],
            "score": _series_list(fw["gir_fpi_score"], 2) if "gir_fpi_score" in fw else [],
            "u75": _series_list(fw["fpi_upper_band_75"], 3) if "fpi_upper_band_75" in fw else [],
            "l75": _series_list(fw["fpi_lower_band_75"], 3) if "fpi_lower_band_75" in fw else [],
            "u50": _series_list(fw["fpi_upper_band_50"], 3) if "fpi_upper_band_50" in fw else [],
            "l50": _series_list(fw["fpi_lower_band_50"], 3) if "fpi_lower_band_50" in fw else [],
        }

    # Asset class summary for live TAA
    ac_summary: List[Dict[str, Any]] = []
    for ac in ("Equities", "Rates", "Credit", "Real Assets", "FX/Cash"):
        taa_sum = sum(x["taa_weight_pct"] for x in taa_out.live_active_tilts if x["asset_class"] == ac)
        bm_sum = sum(x["bench_weight_pct"] for x in taa_out.live_active_tilts if x["asset_class"] == ac)
        ac_summary.append(
            {
                "asset_class": ac,
                "taa_pct": round(taa_sum, 1),
                "bench_pct": round(bm_sum, 1),
                "active_pct": round(taa_sum - bm_sum, 1),
            }
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "as_of_date": last_dt.strftime("%Y-%m-%d"),
        "current_regime": {
            "name": curr_regime,
            "meta": REGIME_META[curr_regime],
            "probabilities": {k: round(v * 100.0, 1) for k, v in curr_probs.items()},
            "growth_impulse": _clean(last_row["growth_impulse"], 2),
            "conditions_impulse": _clean(last_row["conditions_impulse"], 2),
            "macro_score": _clean(last_row["macro_score"], 2),
            "rai_headline": _clean(last_row["rai_headline"], 2),
            "rai_momentum": _clean(last_row["rai_momentum"], 2),
            "rai_pc1_growth": _clean(last_row["rai_pc1_growth"], 2),
            "rai_pc2_policy": _clean(last_row["rai_pc2_policy"], 2),
            "global_cai": _clean(last_row["cai"], 2),
            "global_cai_3m": _clean(last_row["cai_3m_chg"], 2),
            "global_fci": _clean(last_row["fci"], 2),
            "global_fci_3m": _clean(last_row["fci_3m_chg"], 2),
            "global_map_21d": _clean(last_row["map_21d"], 2),
            "us_rates_fpi_score": _clean(last_row["us_rates_fpi_score"], 2),
        },
        "regime_meta": REGIME_META,
        "core_regions": [{"id": gid, "name": gname} for gid, gname in CORE_REGIONS],
        "global_timeseries": {
            "dates": [d.strftime("%Y-%m-%d") for d in g_wk.index],
            "growth_impulse": _series_list(g_wk["growth_impulse"], 3),
            "conditions_impulse": _series_list(g_wk["conditions_impulse"], 3),
            "macro_score": _series_list(g_wk["macro_score"], 3),
            "rai_headline": _series_list(g_wk["rai_headline"], 3),
            "rai_momentum": _series_list(g_wk["rai_momentum"], 3),
            "cai": _series_list(g_wk["cai"], 2),
            "fci": _series_list(g_wk["fci"], 2),
            "map_21d": _series_list(g_wk["map_21d"], 2),
            "regime": [str(r) for r in g_wk["regime"].values],
        },
        "clock_trails": clock_trails,
        "scorecard": regime_out.scorecard,
        "fci_attribution": regime_out.fci_attribution,
        "cai_sectors": regime_out.cai_sectors,
        "taa": {
            "live_tilts": taa_out.live_active_tilts,
            "asset_class_summary": ac_summary,
            "metrics": taa_out.metrics,
            "regime_asset_matrix": taa_out.regime_asset_matrix,
            "tickers": [t for t in ALL_TICKERS if t in bundle.etf_prices.columns],
            "ticker_names": {t: ASSET_BY_TICKER[t].name for t in ALL_TICKERS if t in bundle.etf_prices.columns},
            "equity_curves": {
                "dates": [d.strftime("%Y-%m-%d") for d in eq_wk.index],
                "taa": _series_list(eq_wk["taa"], 2),
                "bench_60_40": _series_list(eq_wk["bench_60_40"], 2),
                "strategic_ma": _series_list(eq_wk["strategic_ma"], 2),
            },
            "drawdowns": {
                "dates": [d.strftime("%Y-%m-%d") for d in dd_wk.index],
                "taa": _series_list(dd_wk["taa"], 2),
                "bench_60_40": _series_list(dd_wk["bench_60_40"], 2),
                "strategic_ma": _series_list(dd_wk["strategic_ma"], 2),
            },
            "allocation_timeline": alloc_timeline,
        },
        "fx_valuation": fx_val_rows,
        "rates_fpi": fpi_series,
        "audit": bundle.audit,
    }
    return payload


def save_payload(payload: Dict[str, Any], out_dir: Path = DIST_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "dashboard_payload.json"
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return path

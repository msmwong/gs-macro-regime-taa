"""Strictly causal Global Macro Regime & Cycle Clock engine powered by GS Marquee."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from gs_macro_taa.config import CORE_REGIONS, REGIME_META, REGION_NAME_MAP, SCORECARD_REGIONS
from gs_macro_taa.data_loader import MacroDataBundle


def rolling_zscore(series: pd.Series, window: int = 252, min_periods: int = 126, clip: float = 4.0) -> pd.Series:
    """Strictly causal rolling z-score using only current and past observations."""
    mean = series.rolling(window=window, min_periods=min_periods).mean()
    std = series.rolling(window=window, min_periods=min_periods).std(ddof=1)
    z = (series - mean) / std.replace(0.0, np.nan)
    return z.clip(-clip, clip)


def align_causal(series: pd.Series, calendar: pd.DatetimeIndex, shift_month_end: bool = False) -> pd.Series:
    """Align a series to a trading calendar using forward-fill only (zero look-ahead).

    If shift_month_end=True (e.g., monthly CAI stamped YYYY-MM-01), stamps are shifted to
    the first calendar day of the following month so month M data is only usable after month M ends.
    """
    if series is None or series.empty:
        return pd.Series(np.nan, index=calendar, dtype=float)
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return pd.Series(np.nan, index=calendar, dtype=float)
    idx = pd.DatetimeIndex(s.index).normalize()
    if shift_month_end:
        idx = idx + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)
    s.index = idx
    s = s[~s.index.duplicated(keep="last")].sort_index()
    union = s.index.union(calendar).sort_values()
    aligned = s.reindex(union).ffill().reindex(calendar)
    return aligned


def classify_regime(growth: float, conditions: float) -> str:
    """Classify 4-quadrant macro regime from Growth Impulse and Conditions/Risk Impulse."""
    if np.isnan(growth) or np.isnan(conditions):
        return "Slowdown"
    if growth >= 0.0 and conditions >= 0.0:
        return "Goldilocks"
    if growth >= 0.0 and conditions < 0.0:
        return "Reflation"
    if growth < 0.0 and conditions >= 0.0:
        return "Slowdown"
    return "Stagflation"


def regime_probabilities(growth: float, conditions: float, temperature: float = 0.65) -> Dict[str, float]:
    """Smooth softmax probabilities over the 4 macro quadrants for low-turnover TAA transitions."""
    if np.isnan(growth) or np.isnan(conditions):
        return {"Goldilocks": 0.25, "Reflation": 0.25, "Slowdown": 0.25, "Stagflation": 0.25}
    g = float(np.clip(growth, -3.0, 3.0))
    c = float(np.clip(conditions, -3.0, 3.0))
    # Quadrant centroids at (+/- 1, +/- 1)
    centroids = {
        "Goldilocks": (1.0, 1.0),
        "Reflation": (1.0, -1.0),
        "Slowdown": (-1.0, 1.0),
        "Stagflation": (-1.0, -1.0),
    }
    logits = {k: -((g - cx) ** 2 + (c - cy) ** 2) / (2.0 * temperature) for k, (cx, cy) in centroids.items()}
    m = max(logits.values())
    exps = {k: float(np.exp(v - m)) for k, v in logits.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


def _weighted_blend(series_weights: List[tuple[pd.Series, float]]) -> pd.Series:
    """Row-wise weighted average that gracefully renormalizes across available non-NaN pillars."""
    idx = series_weights[0][0].index
    num = pd.Series(0.0, index=idx, dtype=float)
    den = pd.Series(0.0, index=idx, dtype=float)
    for s, w in series_weights:
        valid = s.notna()
        num = num + s.fillna(0.0) * w
        den = den + valid.astype(float) * w
    return num / den.replace(0.0, np.nan)


@dataclass
class RegimeModelOutput:
    calendar: pd.DatetimeIndex
    global_df: pd.DataFrame  # daily global regime panel
    regional_panels: Dict[str, pd.DataFrame]  # geo_id -> daily growth/conditions/regime panel
    scorecard: List[Dict[str, Any]]  # cross-country latest macro scorecard
    fci_attribution: Dict[str, Dict[str, Any]]  # geo_id -> latest FCI contributions
    cai_sectors: Dict[str, Dict[str, Any]]  # geo_id -> latest CAI sector contributions & heatmap


def build_regime_model(bundle: MacroDataBundle) -> RegimeModelOutput:
    """Build strictly causal Global & Regional Macro Regime panels from GS Marquee data."""
    calendar = pd.DatetimeIndex(bundle.etf_prices.index).sort_values().unique()

    # Global RAI series (official GS Marquee daily)
    rai_headline = align_causal(bundle.rai["rai_headline"], calendar) if "rai_headline" in bundle.rai else pd.Series(np.nan, index=calendar)
    rai_momentum = align_causal(bundle.rai["rai_momentum"], calendar) if "rai_momentum" in bundle.rai else pd.Series(np.nan, index=calendar)
    rai_pc1 = align_causal(bundle.rai["rai_global_growth_pc1"], calendar) if "rai_global_growth_pc1" in bundle.rai else pd.Series(np.nan, index=calendar)
    rai_pc2 = align_causal(bundle.rai["rai_monetary_policy_pc2"], calendar) if "rai_monetary_policy_pc2" in bundle.rai else pd.Series(np.nan, index=calendar)

    # US Rates FPI
    fpi_score = align_causal(bundle.rates_fpi["gir_fpi_score"], calendar) if "gir_fpi_score" in bundle.rates_fpi else pd.Series(np.nan, index=calendar)
    fpi_raw = align_causal(bundle.rates_fpi["fund_positioning_indicator"], calendar) if "fund_positioning_indicator" in bundle.rates_fpi else pd.Series(np.nan, index=calendar)

    # Pre-index CAI, FCI, MAP by geographyId
    cai_head = bundle.cai_raw[bundle.cai_raw["metricName"] == "CAI_HEADLINE"] if not bundle.cai_raw.empty else pd.DataFrame()
    map_21d = bundle.map_raw[bundle.map_raw["metricName"] == "map_21d_ma"] if not bundle.map_raw.empty else pd.DataFrame()

    regional_panels: Dict[str, pd.DataFrame] = {}

    for geo_id, _geo_name in CORE_REGIONS:
        # CAI (monthly, strictly shifted to next month start to prevent look-ahead)
        c_sub = cai_head[cai_head["geographyId"] == geo_id].set_index("date")["metricValue"] if not cai_head.empty else pd.Series(dtype=float)
        cai_s = align_causal(c_sub, calendar, shift_month_end=True)

        # FCI (daily, higher = tighter, so invert for easing impulse)
        f_sub = bundle.fci_raw[bundle.fci_raw["geographyId"] == geo_id].set_index("date")["fci"] if not bundle.fci_raw.empty else pd.Series(dtype=float)
        fci_s = align_causal(f_sub, calendar)

        # MAP 21D MA (daily macro surprise)
        m_sub = map_21d[map_21d["geographyId"] == geo_id].set_index("date")["metricValue"] if not map_21d.empty else pd.Series(dtype=float)
        map_s = align_causal(m_sub, calendar)

        # Causal standardized impulses
        cai_level_z = rolling_zscore(cai_s, window=756, min_periods=126)
        cai_mom_z = rolling_zscore(cai_s.diff(63), window=504, min_periods=126)
        map_z = rolling_zscore(map_s, window=252, min_periods=63)

        growth_raw = _weighted_blend([(cai_level_z, 0.35), (cai_mom_z, 0.35), (map_z, 0.30)])
        growth_smooth = growth_raw.ewm(span=10, min_periods=1, adjust=False).mean()

        # Conditions / Risk Impulse (+ = easing/supportive, - = tightening/stress)
        fci_ease_mom_z = rolling_zscore(-fci_s.diff(63), window=252, min_periods=63)
        fci_ease_lvl_z = rolling_zscore(-fci_s, window=756, min_periods=126)
        rai_w = 0.30 if geo_id == "GLagg" else 0.20
        fci_mom_w = 0.45 if geo_id == "GLagg" else 0.55
        cond_raw = _weighted_blend([(fci_ease_mom_z, fci_mom_w), (fci_ease_lvl_z, 0.25), (rai_headline, rai_w)])
        cond_smooth = cond_raw.ewm(span=10, min_periods=1, adjust=False).mean()

        macro_score = 0.5 * growth_smooth + 0.5 * cond_smooth
        regimes = [classify_regime(g, c) for g, c in zip(growth_smooth.values, cond_smooth.values)]

        panel = pd.DataFrame(
            {
                "cai": cai_s,
                "cai_3m_chg": cai_s.diff(63),
                "fci": fci_s,
                "fci_3m_chg": fci_s.diff(63),
                "map_21d": map_s,
                "growth_impulse": growth_smooth,
                "conditions_impulse": cond_smooth,
                "macro_score": macro_score,
                "regime": regimes,
            },
            index=calendar,
        )
        if geo_id == "GLagg":
            panel["rai_headline"] = rai_headline
            panel["rai_momentum"] = rai_momentum
            panel["rai_pc1_growth"] = rai_pc1
            panel["rai_pc2_policy"] = rai_pc2
            panel["us_rates_fpi_score"] = fpi_score
            panel["us_rates_fpi"] = fpi_raw
        regional_panels[geo_id] = panel

    global_df = regional_panels["GLagg"].copy()

    # Cross-country latest Macro Scorecard + FCI attribution + CAI sector decomposition
    scorecard: List[Dict[str, Any]] = []
    fci_attribution: Dict[str, Dict[str, Any]] = {}
    cai_sectors: Dict[str, Dict[str, Any]] = {}

    for geo_id, geo_name in SCORECARD_REGIONS:
        # Latest CAI
        c_geo = bundle.cai_raw[bundle.cai_raw["geographyId"] == geo_id] if not bundle.cai_raw.empty else pd.DataFrame()
        cai_val = cai_chg = cai_hard = cai_soft = cai_pct = None
        cai_date = None
        if not c_geo.empty:
            c_hl = c_geo[c_geo["metricName"] == "CAI_HEADLINE"].sort_values("date")
            if not c_hl.empty:
                cai_val = float(c_hl["metricValue"].iloc[-1])
                cai_date = c_hl["date"].iloc[-1].strftime("%Y-%m-%d")
                if len(c_hl) >= 4:
                    cai_chg = float(c_hl["metricValue"].iloc[-1] - c_hl["metricValue"].iloc[-4])
            latest_c_dt = c_geo["date"].max()
            c_lat = c_geo[c_geo["date"] == latest_c_dt].set_index("metricName")["metricValue"].to_dict()
            cai_hard = _opt_float(c_lat.get("CAI_CONTRIBUTION_TYPE_HARD"))
            cai_soft = _opt_float(c_lat.get("CAI_CONTRIBUTION_TYPE_SOFT"))
            cai_pct = _opt_float(c_lat.get("CAI_PERCENT_COMPONENTS_RELEASED"))
            cai_sectors[geo_id] = {
                "date": latest_c_dt.strftime("%Y-%m-%d"),
                "consumer": _opt_float(c_lat.get("CAI_CONTRIBUTION_SECTOR_CONSUMER")),
                "housing": _opt_float(c_lat.get("CAI_CONTRIBUTION_SECTOR_HOUSING")),
                "labor": _opt_float(c_lat.get("CAI_CONTRIBUTION_SECTOR_LABOR")),
                "manufacturing": _opt_float(c_lat.get("CAI_CONTRIBUTION_SECTOR_MANUFACTURING")),
                "other": _opt_float(c_lat.get("CAI_CONTRIBUTION_SECTOR_OTHER")),
                "hard": cai_hard,
                "soft": cai_soft,
            }

        # Latest FCI
        f_geo = bundle.fci_raw[bundle.fci_raw["geographyId"] == geo_id].sort_values("date") if not bundle.fci_raw.empty else pd.DataFrame()
        fci_val = real_fci = fci_chg_3m = None
        fci_date = None
        if not f_geo.empty:
            last_f = f_geo.iloc[-1]
            fci_val = _opt_float(last_f.get("fci"))
            real_fci = _opt_float(last_f.get("realFCI"))
            fci_date = last_f["date"].strftime("%Y-%m-%d")
            if len(f_geo) >= 64 and fci_val is not None:
                prev_f = _opt_float(f_geo["fci"].iloc[-64])
                if prev_f is not None:
                    fci_chg_3m = fci_val - prev_f
            fci_attribution[geo_id] = {
                "date": fci_date,
                "fci": fci_val,
                "realFCI": real_fci,
                "longRates": _opt_float(last_f.get("longRatesContribution")),
                "shortRates": _opt_float(last_f.get("shortRatesContribution")),
                "corporateSpread": _opt_float(last_f.get("corporateSpreadContribution")),
                "sovereignSpread": _opt_float(last_f.get("sovereignSpreadContribution")),
                "equities": _opt_float(last_f.get("equitiesContribution")),
                "twi": _opt_float(last_f.get("twiContribution")),
            }

        # Latest MAP
        m_geo = bundle.map_raw[bundle.map_raw["geographyId"] == geo_id] if not bundle.map_raw.empty else pd.DataFrame()
        map_val = map_hard = map_soft = None
        map_date = None
        if not m_geo.empty:
            m_21 = m_geo[m_geo["metricName"] == "map_21d_ma"].sort_values("date")
            if not m_21.empty:
                map_val = _opt_float(m_21["metricValue"].iloc[-1])
                map_date = m_21["date"].iloc[-1].strftime("%Y-%m-%d")
            latest_m_dt = m_geo["date"].max()
            m_lat = m_geo[m_geo["date"] == latest_m_dt].set_index("metricName")["metricValue"].to_dict()
            map_hard = _opt_float(m_lat.get("map_type_hard_21d_ma"))
            map_soft = _opt_float(m_lat.get("map_type_soft_21d_ma"))

        # Determine regional regime
        if geo_id in regional_panels:
            rp = regional_panels[geo_id].iloc[-1]
            reg = str(rp["regime"])
            g_imp = _opt_float(rp["growth_impulse"])
            c_imp = _opt_float(rp["conditions_impulse"])
        else:
            # Lightweight heuristic for extended scorecard countries
            g_est = (cai_chg if cai_chg is not None else 0.0) * 0.5 + (map_val if map_val is not None else 0.0) * 0.5
            c_est = -(fci_chg_3m if fci_chg_3m is not None else 0.0)
            reg = classify_regime(g_est, c_est)
            g_imp = round(g_est, 2)
            c_imp = round(c_est, 2)

        scorecard.append(
            {
                "geo_id": geo_id,
                "name": geo_name,
                "regime": reg,
                "regime_color": REGIME_META[reg]["color"],
                "growth_impulse": g_imp,
                "conditions_impulse": c_imp,
                "cai": cai_val,
                "cai_3m_chg": cai_chg,
                "cai_hard": cai_hard,
                "cai_soft": cai_soft,
                "cai_pct_released": cai_pct,
                "cai_date": cai_date,
                "fci": fci_val,
                "real_fci": real_fci,
                "fci_3m_chg": fci_chg_3m,
                "fci_date": fci_date,
                "map_21d": map_val,
                "map_hard": map_hard,
                "map_soft": map_soft,
                "map_date": map_date,
            }
        )

    return RegimeModelOutput(
        calendar=calendar,
        global_df=global_df,
        regional_panels=regional_panels,
        scorecard=scorecard,
        fci_attribution=fci_attribution,
        cai_sectors=cai_sectors,
    )


def _opt_float(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        f = float(val)
        return None if np.isnan(f) or np.isinf(f) else f
    except (TypeError, ValueError):
        return None

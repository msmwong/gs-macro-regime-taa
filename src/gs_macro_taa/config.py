"""Configuration constants for GS Macro Regime & TAA Dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
DIST_DIR = ROOT_DIR / "dist"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

HISTORY_START = "2006-01-01"
BACKTEST_START = "2007-06-01"  # Allows >1Y warmup for strictly causal 252D z-scores and ETF inception (UUP/DBC/HYG)

# Core regions for interactive cycle clock and regional time series
CORE_REGIONS: List[Tuple[str, str]] = [
    ("GLagg", "Global"),
    ("US", "United States"),
    ("EAagg", "Euro Area"),
    ("CN", "China"),
    ("JP", "Japan"),
    ("GB", "United Kingdom"),
    ("DMagg", "Developed Markets"),
    ("EMagg", "Emerging Markets"),
]

# Extended regions for the cross-country macro scorecard heatmap
SCORECARD_REGIONS: List[Tuple[str, str]] = [
    ("GLagg", "Global"),
    ("DMagg", "Developed Markets"),
    ("EMagg", "Emerging Markets"),
    ("US", "United States"),
    ("EAagg", "Euro Area"),
    ("CN", "China"),
    ("JP", "Japan"),
    ("GB", "United Kingdom"),
    ("CA", "Canada"),
    ("AU", "Australia"),
    ("DE", "Germany"),
    ("FR", "France"),
    ("BR", "Brazil"),
    ("IN", "India"),
    ("KR", "South Korea"),
    ("TW", "Taiwan"),
    ("MX", "Mexico"),
]

REGION_NAME_MAP: Dict[str, str] = dict(SCORECARD_REGIONS)


@dataclass(frozen=True)
class AssetSpec:
    ticker: str
    name: str
    asset_class: str  # Equities, Rates, Credit, Real Assets, FX/Cash
    region: str
    benchmark_weight: float
    min_weight: float
    max_weight: float
    color: str


# Multi-Asset ETF Universe: Classic Multi-Asset + Regional Equities + Duration + Credit + Real Assets/FX
ASSET_UNIVERSE: List[AssetSpec] = [
    AssetSpec("SPY", "US Equities (S&P 500)", "Equities", "US", 0.30, 0.05, 0.45, "#2563eb"),
    AssetSpec("VGK", "Europe Equities", "Equities", "EAagg", 0.08, 0.00, 0.18, "#3b82f6"),
    AssetSpec("EWJ", "Japan Equities", "Equities", "JP", 0.05, 0.00, 0.14, "#60a5fa"),
    AssetSpec("EFA", "DM ex-US Equities", "Equities", "DMagg", 0.07, 0.00, 0.16, "#1d4ed8"),
    AssetSpec("EEM", "EM Equities", "Equities", "EMagg", 0.10, 0.00, 0.20, "#0284c7"),
    AssetSpec("SHY", "US Treasury 1-3Y (Cash)", "Rates", "US", 0.05, 0.00, 0.35, "#64748b"),
    AssetSpec("IEF", "US Treasury 7-10Y", "Rates", "US", 0.15, 0.00, 0.35, "#0d9488"),
    AssetSpec("TLT", "US Treasury 20Y+", "Rates", "US", 0.05, 0.00, 0.25, "#14b8a6"),
    AssetSpec("LQD", "US IG Credit", "Credit", "US", 0.05, 0.00, 0.18, "#8b5cf6"),
    AssetSpec("HYG", "US HY Credit", "Credit", "US", 0.05, 0.00, 0.18, "#a855f7"),
    AssetSpec("GLD", "Gold", "Real Assets", "GLagg", 0.03, 0.00, 0.20, "#d97706"),
    AssetSpec("DBC", "Broad Commodities", "Real Assets", "GLagg", 0.02, 0.00, 0.18, "#ea580c"),
    AssetSpec("UUP", "US Dollar Index", "FX/Cash", "US", 0.00, 0.00, 0.15, "#475569"),
]

ASSET_BY_TICKER: Dict[str, AssetSpec] = {a.ticker: a for a in ASSET_UNIVERSE}
ALL_TICKERS: List[str] = [a.ticker for a in ASSET_UNIVERSE]

# Four-quadrant Macro Regime metadata
REGIME_META: Dict[str, Dict[str, str]] = {
    "Goldilocks": {
        "short": "Goldilocks",
        "subtitle": "Expanding Growth + Easing / Supportive Conditions",
        "color": "#10b981",
        "bg": "rgba(16, 185, 129, 0.14)",
        "playbook": "Overweight Global & EM Equities, HY Credit, and Cyclicals; Underweight Cash & USD.",
    },
    "Reflation": {
        "short": "Reflation",
        "subtitle": "Expanding Growth + Tightening Conditions / Inflationary",
        "color": "#f59e0b",
        "bg": "rgba(245, 158, 11, 0.14)",
        "playbook": "Overweight Commodities, Gold, Regional Cyclical Equities & Short Rates; Underweight Long Duration (TLT).",
    },
    "Slowdown": {
        "short": "Slowdown",
        "subtitle": "Cooling Growth + Easing / Supportive Conditions",
        "color": "#3b82f6",
        "bg": "rgba(59, 130, 246, 0.14)",
        "playbook": "Overweight Duration (IEF/TLT), IG Credit & Gold; Trim Cyclical/EM Equities.",
    },
    "Stagflation": {
        "short": "Stagflation",
        "subtitle": "Cooling Growth + Tightening Conditions / Stress",
        "color": "#ef4444",
        "bg": "rgba(239, 68, 68, 0.14)",
        "playbook": "Defensive Posture: Overweight Cash (SHY), Gold, USD & Commodities; Underweight Equities & HY Credit.",
    },
}

# Regime-based tactical weight priors (sum to 1.0), dynamically modulated by live GS Marquee signals
REGIME_WEIGHT_PRIORS: Dict[str, Dict[str, float]] = {
    "Goldilocks": {
        "SPY": 0.34, "VGK": 0.09, "EWJ": 0.06, "EFA": 0.07, "EEM": 0.14,
        "SHY": 0.02, "IEF": 0.08, "TLT": 0.02,
        "LQD": 0.05, "HYG": 0.08,
        "GLD": 0.03, "DBC": 0.02, "UUP": 0.00,
    },
    "Reflation": {
        "SPY": 0.26, "VGK": 0.08, "EWJ": 0.07, "EFA": 0.06, "EEM": 0.10,
        "SHY": 0.10, "IEF": 0.04, "TLT": 0.00,
        "LQD": 0.03, "HYG": 0.06,
        "GLD": 0.09, "DBC": 0.09, "UUP": 0.02,
    },
    "Slowdown": {
        "SPY": 0.20, "VGK": 0.04, "EWJ": 0.03, "EFA": 0.04, "EEM": 0.04,
        "SHY": 0.10, "IEF": 0.22, "TLT": 0.13,
        "LQD": 0.09, "HYG": 0.01,
        "GLD": 0.08, "DBC": 0.00, "UUP": 0.02,
    },
    "Stagflation": {
        "SPY": 0.10, "VGK": 0.02, "EWJ": 0.02, "EFA": 0.02, "EEM": 0.02,
        "SHY": 0.28, "IEF": 0.12, "TLT": 0.04,
        "LQD": 0.04, "HYG": 0.00,
        "GLD": 0.16, "DBC": 0.08, "UUP": 0.10,
    },
}

# Yahoo Finance spot tickers for GSDEER/GSFEER FX pairs (standard convention USDXXX or XXXUSD)
FX_BBID_TO_YF: Dict[str, Tuple[str, bool]] = {
    # bbid: (yahoo_ticker, invert_spot_to_match_bbid)
    "USDEUR": ("EURUSD=X", True),
    "EURUSD": ("EURUSD=X", False),
    "USDGBP": ("GBPUSD=X", True),
    "GBPUSD": ("GBPUSD=X", False),
    "USDAUD": ("AUDUSD=X", True),
    "AUDUSD": ("AUDUSD=X", False),
    "USDNZD": ("NZDUSD=X", True),
    "NZDUSD": ("NZDUSD=X", False),
    "USDJPY": ("JPY=X", False),
    "USDCHF": ("CHF=X", False),
    "USDCAD": ("CAD=X", False),
    "USDNOK": ("NOK=X", False),
    "USDSEK": ("SEK=X", False),
    "USDCNY": ("CNY=X", False),
    "USDHKD": ("HKD=X", False),
    "USDKRW": ("KRW=X", False),
    "USDTWD": ("TWD=X", False),
    "USDSGD": ("SGD=X", False),
    "USDINR": ("INR=X", False),
    "USDIDR": ("IDR=X", False),
    "USDMYR": ("MYR=X", False),
    "USDPHP": ("PHP=X", False),
    "USDTHB": ("THB=X", False),
    "USDBRL": ("BRL=X", False),
    "USDMXN": ("MXN=X", False),
    "USDCLP": ("CLP=X", False),
    "USDCOP": ("COP=X", False),
    "USDPLN": ("PLN=X", False),
    "USDZAR": ("ZAR=X", False),
    "USDTRY": ("TRY=X", False),
    "USDILS": ("ILS=X", False),
}

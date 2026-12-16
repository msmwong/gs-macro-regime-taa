"""Data loader & local cache for GS Marquee macro datasets and Yahoo Finance ETFs."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from gs_macro_taa.config import (
    ALL_TICKERS,
    CACHE_DIR,
    CORE_REGIONS,
    FX_BBID_TO_YF,
    HISTORY_START,
    SCORECARD_REGIONS,
)
from gs_macro_taa.marquee_client import MarqueeClient

LOGGER = logging.getLogger(__name__)

CAI_METRICS = [
    "CAI_HEADLINE",
    "CAI_CONTRIBUTION_TYPE_HARD",
    "CAI_CONTRIBUTION_TYPE_SOFT",
    "CAI_CONTRIBUTION_SECTOR_CONSUMER",
    "CAI_CONTRIBUTION_SECTOR_HOUSING",
    "CAI_CONTRIBUTION_SECTOR_LABOR",
    "CAI_CONTRIBUTION_SECTOR_MANUFACTURING",
    "CAI_CONTRIBUTION_SECTOR_OTHER",
    "CAI_HEATMAP_SECTOR_CONSUMER",
    "CAI_HEATMAP_SECTOR_HOUSING",
    "CAI_HEATMAP_SECTOR_LABOR",
    "CAI_HEATMAP_SECTOR_MANUFACTURING",
    "CAI_HEATMAP_SECTOR_OTHER",
    "CAI_PERCENT_COMPONENTS_RELEASED",
]

MAP_METRICS = [
    "map",
    "map_21d_ma",
    "map_type_hard_21d_ma",
    "map_type_soft_21d_ma",
    "map_sector_consumer_21d_ma",
    "map_sector_housing_21d_ma",
    "map_sector_labor_21d_ma",
    "map_sector_manufacturing_21d_ma",
    "map_sector_other_21d_ma",
]


@dataclass
class MacroDataBundle:
    rai: pd.DataFrame  # index=date, cols=11 rai metrics
    cai_raw: pd.DataFrame  # long format: date, geographyId, metricName, metricValue
    fci_raw: pd.DataFrame  # long/wide: date, geographyId, fci, realFCI, contributions...
    map_raw: pd.DataFrame  # long format: date, geographyId, metricName, metricValue
    rates_fpi: pd.DataFrame  # index=date, cols=8 rates FPI metrics
    gsdeer: pd.DataFrame  # latest GSDEER/GSFEER valuation rows with resolved bbid & live spot
    fx_forecasts: pd.DataFrame  # latest FXFORECASTS rows
    etf_prices: pd.DataFrame  # index=date, cols=ALL_TICKERS (adjusted close)
    audit: List[Dict[str, Any]]  # provenance & freshness table


def _ensure_cache_dir(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)


def _save_df(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=True)


def _load_df(path: Path, parse_index_date: bool = False) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0)
    if parse_index_date:
        df.index = pd.to_datetime(df.index)
    return df


def _fetch_rai(client: MarqueeClient, start_year: int, end_year: int) -> pd.DataFrame:
    rows = client.query_dataset_chunked(
        "RAI",
        start_year=start_year,
        end_year=end_year,
        chunk_years=6,
        where={"geographyId": ["GLagg"]},
    )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["metricValue"] = pd.to_numeric(df["metricValue"], errors="coerce")
    piv = df.pivot_table(index="date", columns="metricName", values="metricValue", aggfunc="last")
    return piv.sort_index()


def _fetch_cai(client: MarqueeClient, start_year: int, end_year: int, geos: List[str]) -> pd.DataFrame:
    # Full 20Y history for headline CAI (lightweight & fast)
    rows_hl = client.query_dataset_chunked(
        "CAI",
        start_year=start_year,
        end_year=end_year,
        chunk_years=10,
        where={"geographyId": geos, "metricName": ["CAI_HEADLINE"]},
    )
    # Recent 12M full sector + hard/soft decomposition for scorecard drill-down
    rows_recent = client.query_dataset(
        "CAI",
        start_date=f"{max(end_year - 1, start_year):04d}-01-01",
        end_date=f"{end_year:04d}-12-31",
        where={"geographyId": geos, "metricName": CAI_METRICS},
    )
    rows = rows_hl + rows_recent
    if not rows:
        return pd.DataFrame(columns=["date", "geographyId", "metricName", "metricValue"])
    df = pd.DataFrame(rows)[["date", "geographyId", "metricName", "metricValue"]]
    df["date"] = pd.to_datetime(df["date"])
    df["metricValue"] = pd.to_numeric(df["metricValue"], errors="coerce")
    return df.drop_duplicates(subset=["date", "geographyId", "metricName"], keep="last").sort_values("date")


def _fetch_fci(client: MarqueeClient, start_year: int, end_year: int, geos: List[str]) -> pd.DataFrame:
    core_geos = [g for g, _ in CORE_REGIONS]
    rows_core = client.query_dataset_chunked(
        "FCI",
        start_year=start_year,
        end_year=end_year,
        chunk_years=5,
        where={"geographyId": core_geos},
    )
    extra_geos = [g for g in geos if g not in core_geos]
    rows_extra: List[Dict[str, Any]] = []
    if extra_geos:
        rows_extra = client.query_dataset(
            "FCI",
            start_date=f"{max(end_year - 1, start_year):04d}-01-01",
            end_date=f"{end_year:04d}-12-31",
            where={"geographyId": extra_geos},
        )
    rows = rows_core + rows_extra
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    keep = [
        c
        for c in [
            "date",
            "geographyId",
            "fci",
            "realFCI",
            "longRatesContribution",
            "shortRatesContribution",
            "corporateSpreadContribution",
            "sovereignSpreadContribution",
            "equitiesContribution",
            "twiContribution",
        ]
        if c in df.columns
    ]
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in keep:
        if c not in ("date", "geographyId"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop_duplicates(subset=["date", "geographyId"], keep="last").sort_values("date")


def _fetch_map(client: MarqueeClient, start_year: int, end_year: int, geos: List[str]) -> pd.DataFrame:
    # Fetch core regions full history for map_21d_ma + recent 2 years for all scorecard regions & decompositions
    core_geos = [g for g, _ in CORE_REGIONS]
    rows_core = client.query_dataset_chunked(
        "MAP",
        start_year=start_year,
        end_year=end_year,
        chunk_years=5,
        where={"geographyId": core_geos, "metricName": ["map_21d_ma", "map_type_hard_21d_ma", "map_type_soft_21d_ma"]},
    )
    rows_recent = client.query_dataset(
        "MAP",
        start_date=f"{max(end_year - 1, start_year):04d}-01-01",
        end_date=f"{end_year:04d}-12-31",
        where={"geographyId": geos, "metricName": MAP_METRICS},
    )
    rows = rows_core + rows_recent
    if not rows:
        return pd.DataFrame(columns=["date", "geographyId", "metricName", "metricValue"])
    df = pd.DataFrame(rows)[["date", "geographyId", "metricName", "metricValue"]]
    df["date"] = pd.to_datetime(df["date"])
    df["metricValue"] = pd.to_numeric(df["metricValue"], errors="coerce")
    return df.drop_duplicates(subset=["date", "geographyId", "metricName"], keep="last").sort_values("date")


def _fetch_rates_fpi(client: MarqueeClient, start_year: int, end_year: int) -> pd.DataFrame:
    rows = client.query_dataset_chunked(
        "RATES_INDICATORS_V1_STANDARD",
        start_year=max(start_year, 2012),
        end_year=end_year,
        chunk_years=8,
        where={"geographyId": ["US"]},
    )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["metricValue"] = pd.to_numeric(df["metricValue"], errors="coerce")
    piv = df.pivot_table(index="date", columns="metricName", values="metricValue", aggfunc="last")
    return piv.sort_index()


def _fetch_gsdeer_and_fx(client: MarqueeClient) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Pull recent 30 days of GSDEER_GSFEER and keep the nearest-horizon estimate per assetId
    today = date.today()
    start_30d = (pd.Timestamp(today) - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    end_str = today.strftime("%Y-%m-%d")

    raw_deer = client.query_dataset("GSDEER_GSFEER", start_date=start_30d, end_date=end_str)
    if not raw_deer:
        raw_deer = client.query_last("GSDEER_GSFEER")

    deer_df = pd.DataFrame(raw_deer)
    if not deer_df.empty:
        aids = sorted(deer_df["assetId"].dropna().unique().tolist())
        meta = client.resolve_assets(aids)
        deer_df["bbid"] = deer_df["assetId"].map(lambda x: (meta.get(x) or {}).get("bbid") or (meta.get(x) or {}).get("ticker") or x)
        deer_df["name"] = deer_df["assetId"].map(lambda x: (meta.get(x) or {}).get("name") or x)
        deer_df["date"] = pd.to_datetime(deer_df["date"])
        deer_df["gsdeer"] = pd.to_numeric(deer_df["gsdeer"], errors="coerce")
        deer_df["gsfeer"] = pd.to_numeric(deer_df["gsfeer"], errors="coerce")
        # Keep the latest publication date per asset, and select the current-quarter fair value (nearest to today)
        deer_df["year_int"] = pd.to_numeric(deer_df["year"], errors="coerce")
        deer_df["q_int"] = deer_df["quarter"].astype(str).str.extract(r"(\d)").astype(float)
        deer_df["horizon_num"] = deer_df["year_int"] * 10 + deer_df["q_int"]
        curr_q = (today.month - 1) // 3 + 1
        target_horizon = today.year * 10 + curr_q
        deer_df["horizon_dist"] = (deer_df["horizon_num"] - target_horizon).abs()
        latest_dates = deer_df.groupby("bbid")["date"].transform("max")
        deer_latest = (
            deer_df[deer_df["date"] == latest_dates]
            .sort_values(["bbid", "horizon_dist", "horizon_num"])
            .groupby("bbid", as_index=False)
            .first()
        )

        # Fetch live FX spot from Yahoo Finance for misalignment %
        yf_tickers = sorted({FX_BBID_TO_YF[b][0] for b in deer_latest["bbid"] if b in FX_BBID_TO_YF})
        spot_map: Dict[str, float] = {}
        if yf_tickers:
            try:
                fx_px = yf.download(yf_tickers, period="10d", progress=False, auto_adjust=True)
                close = fx_px["Close"] if isinstance(fx_px.columns, pd.MultiIndex) else fx_px[["Close"]]
                if not isinstance(fx_px.columns, pd.MultiIndex) and len(yf_tickers) == 1:
                    close.columns = yf_tickers
                for t in yf_tickers:
                    if t in close.columns:
                        s = close[t].dropna()
                        if not s.empty:
                            spot_map[t] = float(s.iloc[-1])
            except Exception as exc:
                LOGGER.warning("FX spot fetch via yfinance failed: %s", exc)

        spots = []
        for bbid in deer_latest["bbid"]:
            if bbid in FX_BBID_TO_YF:
                yt, invert = FX_BBID_TO_YF[bbid]
                val = spot_map.get(yt)
                if val and val > 0:
                    spots.append(1.0 / val if invert else val)
                else:
                    spots.append(np.nan)
            else:
                spots.append(np.nan)
        deer_latest["spot"] = spots
        # Positive misalignment = currency is UNDERVALUED vs USD (spot > gsdeer for USDXXX means local ccy is weak/cheap)
        # Wait: for USDXXX (e.g. USDJPY=150, GSDEER=120), spot > gsdeer means USD is overvalued / JPY is undervalued by (spot/gsdeer - 1)
        deer_latest["deer_misalignment_pct"] = (deer_latest["spot"] / deer_latest["gsdeer"] - 1.0) * 100.0
        deer_latest["feer_misalignment_pct"] = (deer_latest["spot"] / deer_latest["gsfeer"] - 1.0) * 100.0
    else:
        deer_latest = pd.DataFrame()

    # FX Forecasts
    try:
        raw_fxf = client.query_last("FXFORECASTS")
        fxf_df = pd.DataFrame(raw_fxf)
        if not fxf_df.empty and "assetId" in fxf_df.columns:
            aids = sorted(fxf_df["assetId"].dropna().unique().tolist())
            meta = client.resolve_assets(aids)
            fxf_df["bbid"] = fxf_df["assetId"].map(lambda x: (meta.get(x) or {}).get("bbid") or (meta.get(x) or {}).get("ticker") or x)
    except Exception as exc:
        LOGGER.warning("FXFORECASTS query failed: %s", exc)
        fxf_df = pd.DataFrame()

    return deer_latest, fxf_df


def _closed_session_quote(
    meta: Dict[str, Any], now: Optional[pd.Timestamp] = None
) -> Optional[Tuple[pd.Timestamp, float]]:
    """Return (New York session date, last price) from Yahoo quote metadata, or None.

    The quote time stops moving at the closing bell, so a quote under 30 minutes old may
    still be an intraday price and is ignored. This also handles early closes.
    """
    price, quoted = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
    if price is None or quoted is None:
        return None
    price = float(price)
    if not np.isfinite(price) or price <= 0.0:
        return None
    ts = pd.Timestamp(quoted, unit="s") if isinstance(quoted, (int, float)) else pd.Timestamp(quoted)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    if now - ts < pd.Timedelta(minutes=30):
        return None
    return ts.tz_convert("America/New_York").tz_localize(None).normalize(), price


def _recover_latest_close(prices: pd.DataFrame, now: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Fill the latest completed session when Yahoo's daily bars come back blank.

    Yahoo can blank the newest daily close for US ETFs for a few hours in the New York
    evening (seen around 09:00-12:00 HKT) while the quote still holds the closing price.
    All gaps are filled together or not at all, so one date never mixes fresh and stale ETFs.
    """
    tickers = [t for t in prices.columns if prices[t].notna().any()]
    if not tickers:
        return prices
    quotes: Dict[str, Tuple[pd.Timestamp, float]] = {}
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            tk.history(period="5d", auto_adjust=False)
            quote = _closed_session_quote(tk.history_metadata or {}, now)
            if quote:
                quotes[t] = quote
        except Exception as exc:
            LOGGER.warning("Quote lookup failed for %s: %s", t, exc)
    if not quotes:
        return prices

    session = max(d for d, _ in quotes.values())
    have = prices.loc[session] if session in prices.index else pd.Series(np.nan, index=prices.columns)
    gaps = [t for t in tickers if pd.isna(have[t])]
    if not gaps or session < prices.dropna(how="all").index.max():
        return prices
    unfilled = [t for t in gaps if t not in quotes or quotes[t][0] != session]
    if unfilled:
        LOGGER.warning("Latest close %s still missing for %s; not filled", session.date(), ", ".join(unfilled))
        return prices
    out = prices.copy()
    # The newest bar needs no dividend or split adjustment, so the quote equals its adjusted close
    for t in gaps:
        out.loc[session, t] = quotes[t][1]
    LOGGER.info("Filled blank %s close from Yahoo quotes for %d ETFs", session.date(), len(gaps))
    return out.sort_index()


def _fetch_etf_prices(start_date: str = HISTORY_START) -> pd.DataFrame:
    LOGGER.info("Downloading %d multi-asset ETFs from Yahoo Finance since %s", len(ALL_TICKERS), start_date)
    raw = yf.download(
        ALL_TICKERS,
        start=start_date,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned empty ETF price dataframe.")
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].copy()
        prices.columns = ALL_TICKERS[:1]
    prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
    prices = prices.sort_index()

    # Retry any missing or all-NaN tickers sequentially (handles transient Yahoo DNS timeouts)
    missing = [t for t in ALL_TICKERS if t not in prices.columns or prices[t].dropna().empty]
    for t in missing:
        LOGGER.info("Retrying Yahoo Finance download for %s sequentially", t)
        try:
            sub = yf.download(t, start=start_date, auto_adjust=True, progress=False, threads=False)
            if sub is not None and not sub.empty:
                s = sub["Close"].squeeze()
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                prices[t] = s.reindex(prices.index)
        except Exception as exc:
            LOGGER.warning("Retry failed for %s: %s", t, exc)

    present = [t for t in ALL_TICKERS if t in prices.columns and not prices[t].dropna().empty]
    return _recover_latest_close(prices[present]).dropna(how="all")


def load_all_data(refresh: bool = False, cache_dir: Path = CACHE_DIR) -> MacroDataBundle:
    """Load GS Marquee macro datasets + Yahoo Finance ETF prices (cached or refreshed live)."""
    _ensure_cache_dir(cache_dir)
    paths = {
        "rai": cache_dir / "marquee_rai.csv",
        "cai": cache_dir / "marquee_cai.csv",
        "fci": cache_dir / "marquee_fci.csv",
        "map": cache_dir / "marquee_map.csv",
        "rates_fpi": cache_dir / "marquee_rates_fpi.csv",
        "gsdeer": cache_dir / "marquee_gsdeer.csv",
        "fx_forecasts": cache_dir / "marquee_fx_forecasts.csv",
        "etf_prices": cache_dir / "etf_prices.csv",
    }

    cache_ready = all(p.exists() for p in paths.values())
    if not refresh and cache_ready:
        LOGGER.info("Loading cached Marquee & ETF datasets from %s", cache_dir)
        rai = _load_df(paths["rai"], parse_index_date=True)
        cai_raw = _load_df(paths["cai"])
        cai_raw["date"] = pd.to_datetime(cai_raw["date"])
        fci_raw = _load_df(paths["fci"])
        fci_raw["date"] = pd.to_datetime(fci_raw["date"])
        map_raw = _load_df(paths["map"])
        map_raw["date"] = pd.to_datetime(map_raw["date"])
        rates_fpi = _load_df(paths["rates_fpi"], parse_index_date=True)
        gsdeer = _load_df(paths["gsdeer"])
        fx_forecasts = _load_df(paths["fx_forecasts"])
        etf_prices = _load_df(paths["etf_prices"], parse_index_date=True)
    else:
        client = MarqueeClient()
        start_year = int(HISTORY_START[:4])
        end_year = date.today().year
        geos = [g for g, _ in SCORECARD_REGIONS]

        rai = _fetch_rai(client, start_year, end_year)
        cai_raw = _fetch_cai(client, start_year, end_year, geos)
        fci_raw = _fetch_fci(client, start_year, end_year, geos)
        map_raw = _fetch_map(client, start_year, end_year, geos)
        rates_fpi = _fetch_rates_fpi(client, start_year, end_year)
        gsdeer, fx_forecasts = _fetch_gsdeer_and_fx(client)
        etf_prices = _fetch_etf_prices(HISTORY_START)

        _save_df(rai, paths["rai"])
        _save_df(cai_raw, paths["cai"])
        _save_df(fci_raw, paths["fci"])
        _save_df(map_raw, paths["map"])
        _save_df(rates_fpi, paths["rates_fpi"])
        _save_df(gsdeer, paths["gsdeer"])
        _save_df(fx_forecasts, paths["fx_forecasts"])
        _save_df(etf_prices, paths["etf_prices"])

    def _date_range(df: pd.DataFrame, date_col: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
        if df is None or df.empty:
            return None, None
        if date_col and date_col in df.columns:
            s = pd.to_datetime(df[date_col]).dropna()
        else:
            s = pd.to_datetime(df.index).dropna()
        if s.empty:
            return None, None
        return s.min().strftime("%Y-%m-%d"), s.max().strftime("%Y-%m-%d")

    audit = [
        {
            "dataset": "RAI",
            "source": "GS Marquee API",
            "description": "Global Risk Appetite Indicator + PC1-PC4 + 5 Subindices",
            "rows": int(len(rai)),
            "start": _date_range(rai)[0],
            "end": _date_range(rai)[1],
            "coverage": f"{len(rai.columns)} metrics (GLagg)",
        },
        {
            "dataset": "CAI",
            "source": "GS Marquee API",
            "description": "Current Activity Indicator (Headline, Hard/Soft, 5 Sectors)",
            "rows": int(len(cai_raw)),
            "start": _date_range(cai_raw, "date")[0],
            "end": _date_range(cai_raw, "date")[1],
            "coverage": f"{cai_raw['geographyId'].nunique() if not cai_raw.empty else 0} regions",
        },
        {
            "dataset": "FCI",
            "source": "GS Marquee API",
            "description": "Financial Conditions Index + Real FCI + Factor Attribution",
            "rows": int(len(fci_raw)),
            "start": _date_range(fci_raw, "date")[0],
            "end": _date_range(fci_raw, "date")[1],
            "coverage": f"{fci_raw['geographyId'].nunique() if not fci_raw.empty else 0} regions",
        },
        {
            "dataset": "MAP",
            "source": "GS Marquee API",
            "description": "Macro-data Assessment Platform Surprise Index (21D MA)",
            "rows": int(len(map_raw)),
            "start": _date_range(map_raw, "date")[0],
            "end": _date_range(map_raw, "date")[1],
            "coverage": f"{map_raw['geographyId'].nunique() if not map_raw.empty else 0} regions",
        },
        {
            "dataset": "RATES_INDICATORS_V1_STANDARD",
            "source": "GS Marquee API",
            "description": "US Rates Fund Positioning Indicator (FPI) + Percentile Bands",
            "rows": int(len(rates_fpi)),
            "start": _date_range(rates_fpi)[0],
            "end": _date_range(rates_fpi)[1],
            "coverage": f"{len(rates_fpi.columns)} metrics (US)",
        },
        {
            "dataset": "GSDEER_GSFEER",
            "source": "GS Marquee API",
            "description": "FX Dynamic & Fundamental Equilibrium Fair Value Models",
            "rows": int(len(gsdeer)),
            "start": _date_range(gsdeer, "date")[0],
            "end": _date_range(gsdeer, "date")[1],
            "coverage": f"{len(gsdeer)} FX pairs",
        },
        {
            "dataset": "Multi-Asset ETFs",
            "source": "Yahoo Finance (Adj Close)",
            "description": ", ".join(etf_prices.columns.tolist()),
            "rows": int(len(etf_prices)),
            "start": _date_range(etf_prices)[0],
            "end": _date_range(etf_prices)[1],
            "coverage": f"{len(etf_prices.columns)} ETFs",
        },
    ]

    return MacroDataBundle(
        rai=rai,
        cai_raw=cai_raw,
        fci_raw=fci_raw,
        map_raw=map_raw,
        rates_fpi=rates_fpi,
        gsdeer=gsdeer,
        fx_forecasts=fx_forecasts,
        etf_prices=etf_prices,
        audit=audit,
    )

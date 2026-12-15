"""Strictly causal Tactical Asset Allocation (TAA) engine & walk-forward backtest."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from gs_macro_taa.config import (
    ALL_TICKERS,
    ASSET_BY_TICKER,
    ASSET_UNIVERSE,
    BACKTEST_START,
    REGIME_WEIGHT_PRIORS,
)
from gs_macro_taa.regime_engine import RegimeModelOutput, regime_probabilities

TC_BPS = 10.0  # 10 bps round-trip transaction cost per unit of one-way turnover


@dataclass
class TAABacktestOutput:
    weights_history: pd.DataFrame  # daily target weights (rebalanced monthly, strictly lagged)
    live_weights: Dict[str, float]  # current recommended weights on latest trading date
    live_active_tilts: List[Dict[str, Any]]  # per-asset weight vs benchmark + signal rationale
    equity_curves: pd.DataFrame  # columns: taa, bench_60_40, strategic_ma
    drawdowns: pd.DataFrame  # columns: taa, bench_60_40, strategic_ma
    metrics: Dict[str, Dict[str, float]]  # performance stats per strategy
    regime_asset_matrix: Dict[str, Dict[str, Dict[str, float]]]  # regime -> ticker -> {ann_ret, sharpe, hit_rate}
    monthly_allocation: pd.DataFrame  # monthly asset-class weights for stacked area chart


def _project_weights(raw_weights: Dict[str, float], tickers: List[str]) -> Dict[str, float]:
    """Clip weights to [min_weight, max_weight] and iteratively normalize to sum to 1.0."""
    w = {t: max(0.0, float(raw_weights.get(t, 0.0))) for t in tickers}
    for _ in range(15):
        # Clip to bounds
        for t in tickers:
            spec = ASSET_BY_TICKER[t]
            w[t] = float(np.clip(w[t], spec.min_weight, spec.max_weight))
        total = sum(w.values())
        if abs(total - 1.0) < 1e-9:
            break
        diff = 1.0 - total
        if diff > 0:
            headroom = {t: ASSET_BY_TICKER[t].max_weight - w[t] for t in tickers}
        else:
            headroom = {t: w[t] - ASSET_BY_TICKER[t].min_weight for t in tickers}
        cap = sum(max(0.0, h) for h in headroom.values())
        if cap <= 1e-12:
            break
        for t in tickers:
            h = max(0.0, headroom[t])
            w[t] += diff * (h / cap)
    # Final exact normalization
    total = sum(w.values())
    if total > 0:
        w = {t: v / total for t, v in w.items()}
    return w


def compute_signal_weights(
    dt: pd.Timestamp,
    regime_out: RegimeModelOutput,
    spy_vol_63d: float,
    tickers: List[str],
) -> Tuple[Dict[str, float], Dict[str, List[str]]]:
    """Compute strictly causal TAA weights at date `dt` using only data available on or before `dt`."""
    g_row = regime_out.global_df.loc[dt]
    g_imp = float(g_row["growth_impulse"]) if pd.notna(g_row["growth_impulse"]) else 0.0
    c_imp = float(g_row["conditions_impulse"]) if pd.notna(g_row["conditions_impulse"]) else 0.0
    rai = float(g_row["rai_headline"]) if pd.notna(g_row["rai_headline"]) else 0.0
    rai_mom = float(g_row["rai_momentum"]) if pd.notna(g_row["rai_momentum"]) else 0.0
    fpi = float(g_row["us_rates_fpi_score"]) if pd.notna(g_row["us_rates_fpi_score"]) else 0.0

    # 1. Softmax regime prior blend
    probs = regime_probabilities(g_imp, c_imp, temperature=0.65)
    w = {t: 0.0 for t in tickers}
    reasons: Dict[str, List[str]] = {t: [] for t in tickers}

    dom_regime = max(probs.items(), key=lambda kv: kv[1])[0]
    for reg, p in probs.items():
        prior = REGIME_WEIGHT_PRIORS[reg]
        for t in tickers:
            w[t] += p * prior.get(t, 0.0)

    for t in tickers:
        reasons[t].append(f"Regime blend ({dom_regime} {probs[dom_regime]*100:.0f}%)")

    # 2. Official GS RAI Contrarian & Momentum Tilt
    if rai < -1.4 and rai_mom > -0.5:
        # Contrarian extreme fear buying opportunity (GS Global Strategy Paper No. 33)
        w["SPY"] += 0.04
        w["EEM"] += 0.02
        w["HYG"] += 0.02
        w["SHY"] -= 0.05
        w["UUP"] -= 0.03
        for t in ("SPY", "EEM", "HYG"):
            reasons[t].append(f"Contrarian RAI={rai:+.2f} (extreme fear)")
    elif rai > 1.2 and rai_mom < 0.0:
        # Euphoria + fading momentum -> trim beta into duration & gold
        w["SPY"] -= 0.04
        w["EEM"] -= 0.02
        w["IEF"] += 0.03
        w["GLD"] += 0.03
        for t in ("SPY", "EEM"):
            reasons[t].append(f"RAI={rai:+.2f} w/ negative mom (trim beta)")
        for t in ("IEF", "GLD"):
            reasons[t].append("Defensive rotation on stretched RAI")

    # 3. Regional Growth Divergence Tilt (US / Europe / Japan / EM vs Global)
    reg_map = [("SPY", "US"), ("VGK", "EAagg"), ("EWJ", "JP"), ("EEM", "EMagg")]
    for t, geo in reg_map:
        if t in w and geo in regime_out.regional_panels and dt in regime_out.regional_panels[geo].index:
            rg = regime_out.regional_panels[geo].loc[dt, "growth_impulse"]
            if pd.notna(rg):
                spread = float(np.clip(rg - g_imp, -1.5, 1.5))
                tilt = 0.025 * spread
                w[t] += tilt
                if abs(tilt) >= 0.008:
                    sign = "+" if tilt > 0 else ""
                    reasons[t].append(f"{geo} vs GL growth {sign}{spread:.2f}σ")

    # 4. US Rates FPI Contrarian Duration Tilt (GS Proprietary Rates Indicators)
    if abs(fpi) >= 0.75:
        # FPI > +0.75 = crowded long duration -> trim TLT/IEF into SHY; FPI < -0.75 = crowded short -> add duration
        dur_tilt = -0.03 * float(np.clip(fpi, -2.0, 2.0))
        w["TLT"] += dur_tilt * 0.55
        w["IEF"] += dur_tilt * 0.45
        w["SHY"] -= dur_tilt
        lbl = "crowded short (add duration)" if fpi < 0 else "crowded long (trim duration)"
        for t in ("TLT", "IEF", "SHY"):
            reasons[t].append(f"US Rates FPI={fpi:+.2f}: {lbl}")

    # 5. Causal Volatility / Stress Guardrail
    if pd.notna(spy_vol_63d) and spy_vol_63d > 0.25 and rai < -0.75:
        cut = min(0.10, (spy_vol_63d - 0.25) * 0.4)
        w["SPY"] -= cut * 0.5
        w["EEM"] -= cut * 0.3
        w["HYG"] -= cut * 0.2
        w["SHY"] += cut * 0.6
        w["GLD"] += cut * 0.4
        for t in ("SHY", "GLD"):
            reasons[t].append(f"Vol guardrail (SPY 63D vol {spy_vol_63d*100:.1f}%)")

    proj = _project_weights(w, tickers)
    return proj, reasons


def _perf_stats(returns: pd.Series, bench_returns: pd.Series | None = None, turnover_ann: float = 0.0) -> Dict[str, float]:
    r = returns.dropna()
    if len(r) < 20:
        return {}
    n_years = len(r) / 252.0
    cum = (1.0 + r).prod()
    cagr = float(cum ** (1.0 / n_years) - 1.0)
    vol = float(r.std(ddof=1) * np.sqrt(252.0))
    sharpe = float((r.mean() * 252.0) / vol) if vol > 1e-12 else 0.0
    downside = r[r < 0.0]
    down_vol = float(downside.std(ddof=1) * np.sqrt(252.0)) if len(downside) > 2 else vol
    sortino = float((r.mean() * 252.0) / down_vol) if down_vol > 1e-12 else 0.0
    eq = (1.0 + r).cumprod()
    dd = eq / eq.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    # Monthly win rate
    m_ret = (1.0 + r).resample("ME").prod() - 1.0
    win_rate = float((m_ret > 0).mean())

    out = {
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 2),
        "monthly_win_rate_pct": round(win_rate * 100.0, 1),
        "ann_turnover_pct": round(turnover_ann * 100.0, 1),
        "total_return_pct": round((cum - 1.0) * 100.0, 1),
    }

    if bench_returns is not None:
        aligned = pd.concat([r, bench_returns], axis=1, join="inner").dropna()
        if len(aligned) > 20:
            active = aligned.iloc[:, 0] - aligned.iloc[:, 1]
            te = float(active.std(ddof=1) * np.sqrt(252.0))
            ann_active = float(active.mean() * 252.0)
            out["info_ratio"] = round(ann_active / te, 2) if te > 1e-12 else 0.0
            out["excess_cagr_pct"] = round(ann_active * 100.0, 2)
    return out


def run_taa_backtest(prices: pd.DataFrame, regime_out: RegimeModelOutput) -> TAABacktestOutput:
    """Run strictly causal monthly-rebalanced walk-forward TAA backtest."""
    tickers = [t for t in ALL_TICKERS if t in prices.columns]
    px = prices[tickers].ffill()
    rets = px.pct_change().fillna(0.0)
    spy_vol_63d = rets["SPY"].rolling(63, min_periods=21).std(ddof=1) * np.sqrt(252.0)

    bt_dates = px.index[px.index >= pd.Timestamp(BACKTEST_START)]
    if bt_dates.empty:
        bt_dates = px.index[63:]

    # Identify month-end trading dates for rebalancing
    month_ends = set(px.loc[bt_dates].groupby(px.loc[bt_dates].index.to_period("M")).apply(lambda g: g.index[-1]).values)

    # Walk-forward daily simulation (weights chosen at close of day t apply to day t+1 returns!)
    current_w = {t: ASSET_BY_TICKER[t].benchmark_weight for t in tickers}
    # Ensure initial weights computed strictly on first backtest date
    first_dt = bt_dates[0]
    current_w, _ = compute_signal_weights(first_dt, regime_out, float(spy_vol_63d.loc[first_dt]) if pd.notna(spy_vol_63d.loc[first_dt]) else 0.15, tickers)

    w_records: List[Dict[str, float]] = []
    taa_rets = pd.Series(0.0, index=bt_dates, dtype=float)
    total_turnover = 0.0

    # Also track 60/40 and Strategic Multi-Asset benchmarks with monthly rebalancing
    w_6040 = {"SPY": 0.60, "IEF": 0.40}
    w_strat = {t: ASSET_BY_TICKER[t].benchmark_weight for t in tickers}
    s_sum = sum(w_strat.values())
    w_strat = {t: v / s_sum for t, v in w_strat.items()}

    bench_6040_rets = pd.Series(0.0, index=bt_dates, dtype=float)
    strat_ma_rets = pd.Series(0.0, index=bt_dates, dtype=float)

    for i, dt in enumerate(bt_dates):
        day_r = rets.loc[dt]
        # Portfolio return earned on day dt using weights established at close of dt-1
        p_ret = sum(current_w[t] * float(day_r[t]) for t in tickers)
        b_ret = 0.60 * float(day_r.get("SPY", 0.0)) + 0.40 * float(day_r.get("IEF", 0.0))
        sm_ret = sum(w_strat[t] * float(day_r[t]) for t in tickers)

        # Drift weights intraday -> close
        drifted_w = {t: current_w[t] * (1.0 + float(day_r[t])) for t in tickers}
        d_sum = sum(drifted_w.values())
        if d_sum > 0:
            drifted_w = {t: v / d_sum for t, v in drifted_w.items()}

        # Rebalance at month-end close (applies to NEXT trading day; TC charged on rebalance day)
        tc = 0.0
        if dt in month_ends and i < len(bt_dates) - 1:
            vol_val = float(spy_vol_63d.loc[dt]) if pd.notna(spy_vol_63d.loc[dt]) else 0.15
            target_w, _ = compute_signal_weights(dt, regime_out, vol_val, tickers)
            one_way_to = 0.5 * sum(abs(target_w[t] - drifted_w[t]) for t in tickers)
            total_turnover += one_way_to
            tc = one_way_to * (TC_BPS / 10000.0)
            current_w = target_w
        else:
            current_w = drifted_w

        taa_rets.loc[dt] = p_ret - tc
        bench_6040_rets.loc[dt] = b_ret
        strat_ma_rets.loc[dt] = sm_ret
        w_records.append(dict(current_w))

    weights_history = pd.DataFrame(w_records, index=bt_dates)

    # Latest live recommended weights on the final trading date
    last_dt = bt_dates[-1]
    last_vol = float(spy_vol_63d.loc[last_dt]) if pd.notna(spy_vol_63d.loc[last_dt]) else 0.15
    live_weights, live_reasons = compute_signal_weights(last_dt, regime_out, last_vol, tickers)

    live_active_tilts: List[Dict[str, Any]] = []
    for t in tickers:
        spec = ASSET_BY_TICKER[t]
        w_taa = live_weights[t]
        w_bm = spec.benchmark_weight
        active = w_taa - w_bm
        live_active_tilts.append(
            {
                "ticker": t,
                "name": spec.name,
                "asset_class": spec.asset_class,
                "region": spec.region,
                "taa_weight_pct": round(w_taa * 100.0, 1),
                "bench_weight_pct": round(w_bm * 100.0, 1),
                "active_tilt_pct": round(active * 100.0, 1),
                "stance": "OW" if active > 0.005 else ("UW" if active < -0.005 else "Neutral"),
                "color": spec.color,
                "rationale": " · ".join(live_reasons.get(t, [])),
            }
        )

    # Equity curves & drawdowns (normalized to 100)
    eq_taa = 100.0 * (1.0 + taa_rets).cumprod()
    eq_6040 = 100.0 * (1.0 + bench_6040_rets).cumprod()
    eq_strat = 100.0 * (1.0 + strat_ma_rets).cumprod()
    equity_curves = pd.DataFrame({"taa": eq_taa, "bench_60_40": eq_6040, "strategic_ma": eq_strat})
    drawdowns = equity_curves.div(equity_curves.cummax()).sub(1.0).mul(100.0)

    n_years = max(len(bt_dates) / 252.0, 1.0)
    ann_to = total_turnover / n_years
    metrics = {
        "taa": _perf_stats(taa_rets, bench_6040_rets, turnover_ann=ann_to),
        "bench_60_40": _perf_stats(bench_6040_rets, turnover_ann=0.05),
        "strategic_ma": _perf_stats(strat_ma_rets, bench_6040_rets, turnover_ann=0.08),
    }

    # Strictly causal Regime-Conditional Asset Return Matrix:
    # Pair regime observed at close of day t-1 with ETF return on day t!
    lagged_regime = regime_out.global_df["regime"].shift(1).reindex(bt_dates)
    bt_rets = rets.loc[bt_dates]
    regime_asset_matrix: Dict[str, Dict[str, Dict[str, float]]] = {}
    for reg in ("Goldilocks", "Reflation", "Slowdown", "Stagflation"):
        mask = lagged_regime == reg
        sub = bt_rets[mask]
        n_days = int(mask.sum())
        reg_dict: Dict[str, Dict[str, float]] = {"_meta": {"days": n_days, "pct_time": round(100.0 * n_days / max(len(bt_dates), 1), 1)}}
        for t in tickers:
            s = sub[t].dropna()
            if len(s) >= 20:
                ann_r = float(s.mean() * 252.0)
                ann_v = float(s.std(ddof=1) * np.sqrt(252.0))
                sh = ann_r / ann_v if ann_v > 1e-12 else 0.0
                reg_dict[t] = {
                    "ann_ret_pct": round(ann_r * 100.0, 1),
                    "vol_pct": round(ann_v * 100.0, 1),
                    "sharpe": round(sh, 2),
                }
            else:
                reg_dict[t] = {"ann_ret_pct": 0.0, "vol_pct": 0.0, "sharpe": 0.0}
        regime_asset_matrix[reg] = reg_dict

    # Monthly asset-class weights for historical allocation stacked chart
    ac_cols: Dict[str, pd.Series] = {}
    for ac in ("Equities", "Rates", "Credit", "Real Assets", "FX/Cash"):
        ac_tickers = [t for t in tickers if ASSET_BY_TICKER[t].asset_class == ac]
        ac_cols[ac] = weights_history[ac_tickers].sum(axis=1) * 100.0
    monthly_allocation = pd.DataFrame(ac_cols).resample("ME").last().round(1)

    return TAABacktestOutput(
        weights_history=weights_history,
        live_weights=live_weights,
        live_active_tilts=live_active_tilts,
        equity_curves=equity_curves,
        drawdowns=drawdowns,
        metrics=metrics,
        regime_asset_matrix=regime_asset_matrix,
        monthly_allocation=monthly_allocation,
    )

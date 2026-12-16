"""Tests for recovering the latest ETF close when Yahoo's daily bars are blank."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gs_macro_taa import data_loader as dl

D14, D15 = pd.Timestamp("2026-12-14"), pd.Timestamp("2026-12-15")
CLOSE_15 = pd.Timestamp("2026-12-15 16:00", tz="America/New_York")
NIGHT = pd.Timestamp("2026-12-16 01:33", tz="UTC")


def _quotes(monkeypatch, metas):
    class FakeTicker:
        def __init__(self, t):
            self.history_metadata = metas[t]

        def history(self, **kwargs):
            return pd.DataFrame()

    monkeypatch.setattr(dl.yf, "Ticker", FakeTicker)


def _meta(price, ts=CLOSE_15):
    return {"regularMarketPrice": price, "regularMarketTime": int(ts.timestamp())}


@pytest.mark.parametrize("row_present", [True, False])
def test_fills_blank_or_missing_latest_session(monkeypatch, row_present):
    px = pd.DataFrame({"SPY": [100.0], "GLD": [50.0]}, index=[D14])
    if row_present:
        px.loc[D15] = np.nan
    _quotes(monkeypatch, {"SPY": _meta(101.0), "GLD": _meta(51.0)})
    out = dl._recover_latest_close(px, NIGHT)
    assert out.index[-1] == D15
    assert out.loc[D15].to_dict() == {"SPY": 101.0, "GLD": 51.0}
    assert out.loc[D14].to_dict() == {"SPY": 100.0, "GLD": 50.0}


def test_keeps_existing_close(monkeypatch):
    px = pd.DataFrame({"SPY": [100.0, 102.0], "GLD": [50.0, np.nan]}, index=[D14, D15])
    _quotes(monkeypatch, {"SPY": _meta(999.0), "GLD": _meta(51.0)})
    assert dl._recover_latest_close(px, NIGHT).loc[D15].to_dict() == {"SPY": 102.0, "GLD": 51.0}


def test_no_partial_fill_when_one_quote_is_stale(monkeypatch):
    px = pd.DataFrame({"SPY": [100.0], "GLD": [50.0]}, index=[D14])
    _quotes(monkeypatch, {"SPY": _meta(101.0), "GLD": _meta(50.0, CLOSE_15 - pd.Timedelta(days=1))})
    pd.testing.assert_frame_equal(dl._recover_latest_close(px, NIGHT), px)


def test_ignores_intraday_quote():
    noon = pd.Timestamp("2026-12-15 12:00", tz="America/New_York")
    assert dl._closed_session_quote(_meta(101.0, noon), noon + pd.Timedelta(minutes=1)) is None


@pytest.mark.parametrize("quoted", [int(CLOSE_15.timestamp()), CLOSE_15])
def test_accepts_epoch_and_timestamp_quote_times(quoted):
    meta = {"regularMarketPrice": 101.0, "regularMarketTime": quoted}
    assert dl._closed_session_quote(meta, NIGHT) == (D15, 101.0)

import logging, pandas as pd, yfinance as yf
from gs_macro_taa import data_loader as dl
from gs_macro_taa.config import ALL_TICKERS
logging.basicConfig(level=logging.INFO); pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
print("NOW", pd.Timestamp.now(tz="UTC"))
raw = yf.download(ALL_TICKERS, start="2026-12-08", auto_adjust=True, progress=False)
print("RAW\n", raw["Close"].tail(4)); print("VOL\n", raw["Volume"].tail(2))
for t in ("SPY","GLD"):
    k=yf.Ticker(t); print(t, k.history(period="5d",auto_adjust=False).tail(2).to_dict("index")); m=k.history_metadata; print({x:m.get(x) for x in ("regularMarketPrice","regularMarketTime","marketState")})
print("FIXED\n", dl._fetch_etf_prices("2026-12-08").tail(4))

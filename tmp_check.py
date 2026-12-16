import logging, pandas as pd, yfinance as yf
from gs_macro_taa import data_loader as dl
from gs_macro_taa.config import ALL_TICKERS
logging.basicConfig(level=logging.INFO, format="%(message)s"); logging.getLogger("yfinance").setLevel(logging.ERROR)
F=dict(SPY=688.57,VGK=82.53,EWJ=85.00,EFA=95.82,EEM=54.79,SHY=81.50,IEF=92.17,TLT=82.33,LQD=104.07,HYG=76.07,GLD=339.13,DBC=28.40,UUP=30.26)
print("NOW", pd.Timestamp.now(tz="UTC")); d="2026-12-15"
def at(h,col):
    s=h[h.index.strftime("%Y-%m-%d")==d][col]; return None if s.empty or s.isna().all() else round(float(s.dropna().iloc[-1]),4)
print("tkr filled daily adj quote quote_time last1h div diff")
for t in ALL_TICKERS:
    k=yf.Ticker(t); h=k.history(period="5d",auto_adjust=False); m=k.history_metadata
    i=k.history(period="5d",interval="1h",auto_adjust=False)
    c=at(h,"Close"); print(t,F[t],c,at(h,"Adj Close"),m.get("regularMarketPrice"),m.get("regularMarketTime"),at(i,"Close"),at(h,"Dividends"),None if c is None else round(c-F[t],4))
real=dl._recover_latest_close
new=dl._fetch_etf_prices("2026-12-08"); dl._recover_latest_close=lambda p,now=None:p; old=dl._fetch_etf_prices("2026-12-08")
print("OLD last", old.index[-1], "blank:",list(old.columns[old.iloc[-1].isna()])); print("NEW last", new.index[-1], new.iloc[-1].round(4).to_dict())

"""Stock lists for the Strategy page that do not know the future.

A list of today's large companies has already picked the winners. Here a stock can be bought only on the
days it really was in the S&P 500, companies later removed included. What Yahoo no longer has (mostly
takeovers and failures) is missing, so `coverage` says how much of the real index is there each year."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

MEMBERS = Path(__file__).parent / "data" / "sp500_members.csv"


# One or two of the oldest funds per asset class, chosen by class and not by result.
ASSET_CLASSES = {"SPY": "US large stocks", "IWM": "US small stocks", "EFA": "Developed markets", "EEM": "Emerging markets",
                 "VNQ": "US property", "RWX": "Property abroad", "TLT": "US Treasuries, long", "IEF": "US Treasuries, medium",
                 "LQD": "Corporate bonds", "HYG": "High yield bonds", "TIP": "Inflation-linked bonds",
                 "EMB": "Emerging market bonds", "BWX": "Government bonds abroad", "GLD": "Gold", "SLV": "Silver",
                 "DBC": "Commodities", "DBA": "Agriculture", "USO": "Oil", "UUP": "US dollar", "FXE": "Euro", "FXY": "Yen"}


def members() -> pd.DataFrame:
    m = pd.read_csv(MEMBERS, parse_dates=["start", "end"], keep_default_na=False, na_values=[""])
    return m.fillna({"symbol": "", "left": ""})


def download(symbols: list[str], start: str, chunk: int = 100, progress=None) -> dict[str, pd.DataFrame]:
    """Adjusted close, close and volume in the stock's own currency. A block that comes back mostly empty
    (Yahoo's rate limit) is asked again once, after a pause."""
    parts = {k: [] for k in ("Adj Close", "Close", "Volume")}
    blocks = [symbols[i:i + chunk] for i in range(0, len(symbols), chunk)]
    for i, b in enumerate(blocks):
        for attempt in range(2):
            d = yf.download(b, start=start, auto_adjust=False, progress=False, threads=True, group_by="column")
            got = d["Close"].notna().any().sum() if d is not None and not d.empty else 0
            if got >= len(b) * 0.3 or attempt:
                break
            time.sleep(15)
        if got:
            d = d[list(parts)].astype("float32")
            for k in parts:
                parts[k].append(d[k])
        if progress:
            progress((i + 1) / len(blocks))
    return {k: pd.concat(v, axis=1).sort_index() if v else pd.DataFrame() for k, v in parts.items()}


def assemble(m: pd.DataFrame, raw: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex) -> dict:
    """Prices, volumes, and for each day which symbols were members with a usable price."""
    close = raw["Close"].reindex(calendar)
    last = close.apply(lambda s: s.last_valid_index())
    m = m.copy()
    doubt = m["symbol"].str.startswith("?")
    m["symbol"] = m["symbol"].str.lstrip("?")
    # taken over or bankrupt, but Yahoo's series goes on: the ticker belongs to another company now
    alive = m["symbol"].map(last) > m["end"] + pd.Timedelta(days=30)
    m.loc[doubt & alive.fillna(False), "symbol"] = ""
    cols = [c for c in close.columns if c in set(m["symbol"])]
    ok = pd.DataFrame(False, index=calendar, columns=cols)
    n = pd.Series(0, index=calendar)
    for r in m.itertuples():
        days = (calendar >= r.start) & (calendar < (r.end if pd.notna(r.end) else pd.Timestamp.max))
        n += days
        if r.symbol in ok.columns:
            ok.loc[days, r.symbol] = True
    ok &= close[cols].notna()
    return {"adj": raw["Adj Close"].reindex(calendar)[cols], "volume": raw["Volume"].reindex(calendar)[cols],
            "eligible": ok, "coverage": (ok.sum(axis=1) / n.where(n > 0)).groupby(calendar.year).mean()}


def asset_classes(start: str = "2006-01-01") -> dict:
    raw = download(list(ASSET_CLASSES), start)
    if raw["Close"].empty or "SPY" not in raw["Close"].columns:
        raise ConnectionError("Yahoo Finance did not answer.")
    cal = raw["Close"].index[raw["Close"]["SPY"].notna()]
    adj = raw["Adj Close"].reindex(cal)
    return {"adj": adj, "volume": raw["Volume"].reindex(cal), "eligible": adj.notna(), "coverage": None,
            "reference": adj[["SPY"]]}


def sp500(start: str, progress=None) -> dict:
    """Everything the backtest needs for the historical S&P 500, plus SPY and RSP for reference."""
    m = members()
    m = m[m["end"].isna() | (m["end"] > pd.Timestamp(start))]
    sym = sorted(set(m["symbol"].str.lstrip("?")) - {""})
    # more than a year before the start, because the signals look back
    begin = str((pd.Timestamp(start) - pd.DateOffset(months=15)).date())
    raw = download(["SPY", "RSP"] + sym, begin, progress=progress)
    if raw["Close"].empty or "SPY" not in raw["Close"].columns:
        raise ConnectionError("Yahoo Finance did not answer.")
    cal = raw["Close"].index[raw["Close"]["SPY"].notna()]
    out = assemble(m, raw, cal)
    out["eligible"].loc[out["eligible"].index < pd.Timestamp(start)] = False
    used = out["eligible"].any()  # drop what can never be bought: a quarter of the symbols have no prices
    for k in ("adj", "volume", "eligible"):
        out[k] = out[k].loc[:, used]
    out["coverage"] = out["coverage"][out["coverage"].index >= pd.Timestamp(start).year]
    out["reference"] = raw["Adj Close"].reindex(cal)[[c for c in ("SPY", "RSP") if c in raw["Adj Close"].columns]]
    return out

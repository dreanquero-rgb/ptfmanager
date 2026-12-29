"""Build data/sp500_members.csv: who was in the S&P 500 on each day, and which Yahoo symbol holds its prices.

Source: github.com/fja05680/sp500 (MIT License), membership with the tickers of the time. Yahoo files a
company's whole history under its latest ticker and hands old tickers to new companies, so two steps are
needed: follow renames forward, and refuse symbols that today belong to somebody else.

Run:  python tools/build_sp500_members.py      (needs the internet, takes a few seconds)
"""
import sys
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/fja05680/sp500/master/"
OUT = Path(__file__).parent.parent / "data" / "sp500_members.csv"
FROM = pd.Timestamp("2004-01-01")

# Left by takeover or bankruptcy, yet the listed company really is the same one today.
SAME_COMPANY = {"AAP", "GT", "PCG"}
# Removed when it moved its legal seat; the ticker then went on as this Yahoo symbol.
MOVED_SEAT = {"ACE": "CB", "IR": "TT", "RIG": "RIG", "ESV": "", "NE": "", "TYC": "", "COV": ""}
# A symbol that answers with another company's prices, found by comparing names on Yahoo (Dec 2026).
WRONG = {"CPWR": "Ocean Thermal Energy, not Compuware", "MWV": "Smurfit Westrock", "WRK": "Smurfit Westrock",
         "BMS": "Amcor", "EQR": "AvalonBay, filed under the merged Vivmark"}
# Mergers in which Yahoo kept the other side's history.
RELINK = {"AVB": "VMRK"}
# Tickers that passed from one company or share class to another without leaving the index:
# ticker -> (day it changed hands, Yahoo symbol before that day)
HANDOVER = {"CB": ("2016-01-15", ""), "UA": ("2016-12-07", "UAA")}
# Second lines of a stock already in the list, and Tyco, whose history Yahoo does not keep.
SKIP = {"CMCSK", "UA.C", "TYC"}


def build() -> pd.DataFrame:
    iv = pd.read_csv(BASE + "S%26P%20500%20Ticker%20Intervals.csv", parse_dates=["start_date", "end_date"],
                     keep_default_na=False, na_values=[""])
    ch = pd.read_csv(BASE + "inputs/sp500_changes.csv", parse_dates=["date"], keep_default_na=False)
    out = ch[ch["action"] == "remove"].set_index(["ticker", "date"])
    reason = out["reason"].to_dict()
    renamed = out.loc[out["reason"] == "rename", "related"].to_dict()

    rows = []
    for r in iv.itertuples():
        t, end = r.ticker, r.end_date
        while pd.notna(end) and renamed.get((t, end)):
            t = renamed[(t, end)]
            nxt = iv[(iv["ticker"] == t) & (iv["start_date"] == end)]
            if nxt.empty:
                break
            end = nxt["end_date"].iloc[0]
        why = reason.get((t, end), "") if pd.notna(end) else ""
        symbol = t.replace(".", "-")
        if r.ticker in SKIP:
            symbol = ""
        elif r.ticker in WRONG and not (r.ticker == "EQR" and pd.isna(r.end_date)):
            symbol = ""
        elif r.ticker in RELINK:
            symbol = RELINK[r.ticker]
        elif why == "domicile":
            symbol = MOVED_SEAT.get(t, "")
        elif why in ("acquired", "bankruptcy") and t not in SAME_COMPANY:
            symbol = "?" + symbol  # usable only if Yahoo's series stops when the company did
        start = r.start_date
        if r.ticker in HANDOVER:
            day, before = pd.Timestamp(HANDOVER[r.ticker][0]), HANDOVER[r.ticker][1]
            rows.append({"start": start, "end": day, "ticker": r.ticker, "symbol": before, "left": "", "company": r.company})
            start = day
        rows.append({"start": start, "end": r.end_date, "ticker": r.ticker, "symbol": symbol,
                     "left": why, "company": r.company})
    d = pd.DataFrame(rows)
    return d[d["end"].isna() | (d["end"] > FROM)].sort_values(["start", "ticker"]).reset_index(drop=True)


def overlaps(d: pd.DataFrame) -> list[str]:
    """Symbols that would serve two companies on the same day."""
    bad = []
    for s, g in d[(d["symbol"] != "") & ~d["symbol"].str.startswith("?")].groupby("symbol"):
        g = g.sort_values("start")
        if (g["start"].iloc[1:].values < g["end"].fillna(pd.Timestamp.max).iloc[:-1].values).any():
            bad.append(s)
    return bad


if __name__ == "__main__":
    d = build()
    b = overlaps(d)
    if b:
        sys.exit(f"The same symbol serves two members at once: {b}")
    OUT.parent.mkdir(exist_ok=True)
    d.to_csv(OUT, index=False, date_format="%Y-%m-%d")
    now = d[d["end"].isna()]
    print(f"{len(d)} intervals, {len(now)} current members, {d['symbol'].str.strip('?').replace('', pd.NA).nunique()} symbols")

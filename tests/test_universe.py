import numpy as np
import pandas as pd
import pytest

import french as F
import universe as U


def test_the_shipped_list_is_sound():
    m = U.members()
    day = lambda d: m[(m["start"] <= d) & (m["end"].isna() | (m["end"] > d))]
    for d in ("2005-06-01", "2012-06-01", "2020-06-01", "2026-12-21"):
        assert 495 <= len(day(pd.Timestamp(d))) <= 512
    lehman = m[m["ticker"] == "LEH"].iloc[0]
    assert lehman["end"] == pd.Timestamp("2008-09-17") and lehman["left"] == "bankruptcy"
    tesla = m[m["ticker"] == "TSLA"].iloc[0]
    assert tesla["start"] >= pd.Timestamp("2020-12-01")  # not before it joined
    # no symbol may stand for two companies on the same day
    ok = m[(m["symbol"] != "") & ~m["symbol"].str.startswith("?")]
    for _, g in ok.sort_values("start").groupby("symbol"):
        assert (g["start"].iloc[1:].values >= g["end"].iloc[:-1].values).all()


def test_a_recycled_ticker_is_refused():
    cal = pd.bdate_range("2008-01-01", "2010-12-31")
    m = pd.DataFrame({"start": pd.Timestamp("2005-01-01"), "end": [pd.NaT, pd.Timestamp("2008-09-30"), pd.Timestamp("2009-06-01")],
                      "symbol": ["AAA", "?WM", "?GONE"]})
    px = pd.DataFrame(10.0, cal, ["AAA", "WM", "GONE"])
    px.loc[px.index > "2009-05-29", "GONE"] = np.nan          # stops with the company: it is the right one
    out = U.assemble(m, {"Close": px, "Adj Close": px, "Volume": px}, cal)
    e = out["eligible"]
    assert "WM" not in e.columns                               # goes on after the bankruptcy: another company
    assert e.loc["2009-05-01", "GONE"] and not e.loc["2009-07-01", "GONE"]
    assert out["coverage"][2010] == 1 and out["coverage"][2008] < 1


def test_french_files_are_read_up_to_the_first_table_only():
    text = """This file was created using the 202610 CRSP database.

  Value Weight Returns -- Monthly
,Lo PRIOR,PRIOR 2,Hi PRIOR
192701,   -3.31,   -4.19,    1.00
192702,    7.53,  -99.99,    2.00


  Equal Weight Returns -- Monthly
,Lo PRIOR,PRIOR 2,Hi PRIOR
192701,   50.00,   50.00,   50.00
"""
    d = F.parse(text)
    assert list(d.columns) == ["Lo PRIOR", "PRIOR 2", "Hi PRIOR"] and len(d) == 2
    assert d.index[0] == pd.Timestamp("1927-01-31") and d.iloc[0, 0] == pytest.approx(-0.0331)
    assert np.isnan(d.iloc[1, 1])

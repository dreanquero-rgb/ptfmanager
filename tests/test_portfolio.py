import numpy as np
import pandas as pd
import pytest
from conftest import make_data, make_pf

import analytics as A
import engine as E


def universe(pf, data):
    v = E.valuation(pf, data)
    return v, E.build_universe(v, data, 5)


# ---------------------------------------------------------------- prices
def test_empty_daily_bar_is_completed_with_the_last_trade():
    idx = pd.to_datetime(["2026-12-22", "2026-12-23", "2026-12-28"])
    close = pd.DataFrame({"ENI.MI": [24.0, 24.47, np.nan], "OLD.MI": [10.0, 11.0, np.nan]}, index=idx)
    adj = close * 0.5  # dividends: the ratio must be kept
    q = {"ENI.MI": {"price": 24.615, "time": pd.Timestamp("2026-12-28 17:35", tz="Europe/Rome"), "tz": "Europe/Rome"},
         "OLD.MI": {"price": 7.0, "time": pd.Timestamp("2025-09-26 17:35", tz="Europe/Rome"), "tz": "Europe/Rome"}}
    c, a, info = E.apply_quotes(close, adj, q)
    assert c.at[idx[2], "ENI.MI"] == 24.615 and a.at[idx[2], "ENI.MI"] == pytest.approx(24.615 / 2)
    assert info["ENI.MI"]["exact"]
    assert np.isnan(c.at[idx[2], "OLD.MI"]) and info["OLD.MI"]["price"] == 11.0  # a stale quote never replaces a newer bar


def test_price_without_quote_keeps_its_own_date(data, pf):
    data["close_eur"].loc[data["close_eur"].index[-3:], "CCC"] = np.nan
    data["quotes"]["CCC"] = {"price": 1.0, "time": data["close_eur"].index[-4], "exact": False}
    v = E.valuation(pf, data).set_index("ticker")
    assert v.at["CCC", "price_day"] == data["close_eur"].index[-4]
    assert np.isnan(v.at["CCC", "day_ret"]) and np.isfinite(v.at["AAA.MI", "day_ret"])


def test_bonds_are_per_100_nominal_and_gain_uses_cost(data):
    v = E.valuation(make_pf(AAA=50.0), data).set_index("ticker")
    assert v.at["BTP", "value_eur"] == pytest.approx(3000 * 0.99)
    assert v.at["AAA.MI", "gain_eur"] == pytest.approx(50 * (v.at["AAA.MI", "price_eur"] - 50))
    assert np.isnan(v.at["BBB.MI", "gain_eur"])


def test_old_italian_files_still_load():
    old = pd.DataFrame({"nome": ["Enel"], "ticker": ["enel.mi"], "quantita": [10], "tipo": ["azione"], "includi": [True]})
    p = E.clean_portfolio(old)
    assert p.at[0, "ticker"] == "ENEL.MI" and p.at[0, "type"] == "stock" and np.isnan(p.at[0, "avg_cost"])


def test_unfinished_week_is_left_out():
    s = pd.DataFrame({"x": 1.0}, index=pd.bdate_range("2026-12-01", "2026-12-28"))  # ends on a Monday
    assert E.weekly_prices(s).index[-1] == pd.Timestamp("2026-12-25")
    assert E.weekly_prices(s.loc[:"2026-12-25"]).index[-1] == pd.Timestamp("2026-12-25")


# ---------------------------------------------------------------- history, moves, stress
def test_history_equals_constant_quantities(data, pf):
    v = E.valuation(pf, data)
    r = A.holdings_history(data["adj_eur"], v)
    now = v.groupby("series")["value_eur"].sum()
    px = data["adj_eur"][now.index]
    worth = (px / px.iloc[-1] * now).sum(axis=1)
    assert np.allclose((1 + r).prod(), worth.iloc[-1] / worth.iloc[0])


def test_only_a_real_shock_is_flagged(data):
    m = A.unusual_moves(data["adj_eur"], "BENCH.MI")
    base = m["times"].max()
    d2 = make_data()
    d2["adj_eur"].iloc[-1, 0] = d2["adj_eur"].iloc[-2, 0] * 0.90
    m2 = A.unusual_moves(d2["adj_eur"], "BENCH.MI")
    assert m2.at["AAA.MI", "times"] > 10 > base and m2.at["BBB.MI", "times"] == pytest.approx(m.at["BBB.MI", "times"])


def test_a_fall_of_the_whole_market_is_not_an_unusual_move():
    d = make_data()
    a = d["adj_eur"]
    for t, b in zip(a.columns, (1.0, 0.5, 1.4, 1.0)):
        a.iloc[-1, a.columns.get_loc(t)] = a[t].iloc[-2] * (1 - 0.05 * b)
    assert A.unusual_moves(a, "BENCH.MI")["times"].max() < 3


def test_stress_uses_beta_when_the_asset_did_not_exist(monkeypatch, pf):
    d = make_data()
    idx = d["adj_eur"].index
    monkeypatch.setattr(A, "SCENARIOS", [("Old crash", str(idx[100].date()), str(idx[130].date()))])
    d["adj_eur"].iloc[:900, 2] = np.nan
    s, det = A.stress_tests(E.valuation(pf, d), d["adj_eur"], "BENCH.MI")
    x = det[det["scenario"] == "Old crash"].set_index("asset")
    own = d["adj_eur"]["AAA.MI"]
    assert x.at["Alpha", "return"] == pytest.approx(own.iloc[130] / own.iloc[100] - 1)
    assert x.at["Gamma", "from"] == "beta to benchmark" and x.at["Bond", "from"] == "proxy BBB.MI"
    b = d["adj_eur"]["BENCH.MI"]
    assert x.at["Gamma", "return"] == pytest.approx(1.4 * (b.iloc[130] / b.iloc[100] - 1), rel=0.25)


# ---------------------------------------------------------------- optimisation and orders
def test_independent_bets_see_through_duplicates():
    rng = np.random.default_rng(0)
    f = rng.normal(0, 0.02, 400)
    same = pd.DataFrame({i: f + rng.normal(0, 1e-4, 400) for i in range(10)})
    diff = pd.DataFrame(rng.normal(0, 0.02, (400, 10)))
    w = np.full(10, 0.1)
    assert E.metrics(w, w * 0, same.cov().values * 52, same, 0)["Independent bets"] == pytest.approx(1, abs=0.05)
    assert E.metrics(w, w * 0, np.diag(np.diag(diff.cov())) * 52, diff, 0)["Independent bets"] == pytest.approx(10, rel=0.03)


@pytest.mark.parametrize("cash,buy_only", [(0, False), (5000, False), (5000, True)])
def test_orders_never_cost_more_than_the_money_there_is(data, cash, buy_only):
    pf = make_pf(AAA=20.0, BBB=20.0)
    v, u = universe(pf, data)
    o, s = A.rebalance_plan(u, v, np.full(len(u.series), 1 / len(u.series)), cash, buy_only, 100, 5)
    assert s["cash_left"] >= -0.01
    assert s["bought"] + s["fees"] + s["tax"] + s["cash_left"] == pytest.approx(cash + s["sold"])
    whole = o["units"].dropna()
    assert (whole == whole.round()).all()
    if buy_only:
        assert (o["amount"] >= 0).all() and s["tax"] == 0


def test_tax_is_on_the_gain_only(data):
    v0 = E.valuation(make_pf(), data).set_index("ticker")
    px = v0.at["AAA.MI", "price_eur"]
    pf = make_pf(AAA=px / 2)  # doubled: half of every sale is gain
    v, u = universe(pf, data)
    t = np.array([0.0 if s == "AAA.MI" else 0.5 for s in u.series])
    t = t / t.sum()
    o, s = A.rebalance_plan(u, v, t, 0, False, 0, 0, tax=0.26)
    a = o.set_index("series").loc["AAA.MI"]
    assert a["units"] == -50 and a["tax"] == pytest.approx(50 * px * 0.5 * 0.26)


def test_unknown_cost_is_reported_not_guessed(data, pf):
    v, u = universe(pf, data)
    t = np.array([0.0 if s == "AAA.MI" else 0.5 for s in u.series])
    _, s = A.rebalance_plan(u, v, t / t.sum(), 0, False, 0, 0)
    assert "Alpha" in s["tax_unknown"]


# ---------------------------------------------------------------- luck
def fake_bt(edge, seed=1, weeks=520):
    rng = np.random.default_rng(seed)
    base = rng.normal(0.002, 0.02, weeks)
    return pd.DataFrame({"Equal weight": base, "Other": base + rng.normal(edge, 0.004, weeks)},
                        index=pd.date_range("2016-01-01", periods=weeks, freq="W-FRI"))


def test_noise_is_rarely_called_a_discovery():
    hits = sum(A.compare_with(fake_bt(0.0, s), "Equal weight", 0.02, B=600).at["Other", "p"] < 0.05 for s in range(60))
    assert hits <= 8  # 5% expected, 8 of 60 leaves room for chance


def test_a_real_difference_is_found():
    r = A.compare_with(fake_bt(0.0012), "Equal weight", 0.02, B=2000).loc["Other"]
    assert r["p"] < 0.01 and r["low"] > 0 and r["first half"] > 0 and r["second half"] > 0

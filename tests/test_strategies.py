"""The lab must fail on noise and succeed on a planted signal, and never look ahead."""
import numpy as np
import pandas as pd
import pytest

import strategies as S

COMMON = dict(side="long-only", q=0.2, min_names=3, weighting="equal", rebalance=21, lag=1, cost_bp=10, rf=0.02)


def market(seed=0, n=40, days=2600, persistence=0.0):
    """persistence > 0: each asset has a slow-moving mean, so past winners keep winning."""
    rng = np.random.default_rng(seed)
    mu = np.zeros((days, n))
    for t in range(1, days):
        mu[t] = 0.995 * mu[t - 1] + persistence * rng.normal(0, 1, n)
    r = 0.0003 + mu + rng.normal(0, 0.009, (days, 1)) + rng.normal(0, 0.014, (days, n))
    idx = pd.bdate_range("2014-01-01", periods=days)
    px = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=[f"A{i}" for i in range(n)])
    return S.prepare(px, px * 0 + 1e6)


def default(k):
    return {a: b.default for a, b in S.LIBRARY[k].params.items()}


def tstat(e):
    return S.stats(e, 0, False)["t-stat (monthly)"]


@pytest.mark.parametrize("k", list(S.LIBRARY))
def test_no_strategy_sees_the_future(k):
    px, vol, r = market()
    a = S.run(S.LIBRARY[k], px, vol, r, default(k), **COMMON).returns
    cut = 2000
    bad = px.copy()
    bad.iloc[cut:] = bad.iloc[cut:].values * np.random.default_rng(9).uniform(0.3, 3, bad.iloc[cut:].shape)
    p2, v2, r2 = S.prepare(bad, vol)
    b = S.run(S.LIBRARY[k], p2, v2, r2, default(k), **COMMON).returns
    known = a.index[a.index < px.index[cut]]
    pd.testing.assert_series_equal(a[known], b[known])


def test_noise_is_rejected():
    t = [tstat(S.run(S.LIBRARY["mom"], *market(s), default("mom"), **COMMON).edge) for s in range(12)]
    assert max(t) < 3


def test_planted_momentum_is_found_and_random_picks_do_not_match_it():
    px, vol, r = market(3, persistence=0.0001)
    res = S.run(S.LIBRARY["mom"], px, vol, r, default("mom"), **COMMON)
    assert S.alpha(res.returns, res.bench, 0.02)["t"] > 3
    c = {k: v for k, v in COMMON.items() if k not in ("rf", "cost_bp")}
    real, z = S.random_picks(S.LIBRARY["mom"], px, vol, default("mom"), px.index[-1], 0.02, n=12, eligible=px.notna(), **c)
    assert real > z.max() and abs(z.mean()) < 0.03


def test_alpha_takes_out_the_benchmark():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2010-01-01", periods=3000)
    b = pd.Series(rng.normal(0.0005, 0.01, 3000), idx)
    double = S.alpha(2 * b, b, 0.0)
    assert double["beta"] == pytest.approx(2, abs=0.1) and abs(double["alpha"]) < 0.02
    better = S.alpha(b * 0.5 + 0.0003 + rng.normal(0, 0.002, 3000), b, 0.0)
    assert better["alpha"] == pytest.approx(0.0003 * 252, abs=0.02) and better["t"] > 3


def test_only_members_are_bought_and_the_delisted_leave():
    px, vol, r = market(5, n=20, days=1500)
    ok = px.notna()
    ok.iloc[:, 10:] = False                    # half of the list was never in the index
    px.iloc[1000:, 0] = np.nan                 # and one member is delisted
    px, vol, r = S.prepare(px, vol)
    res = S.run(S.LIBRARY["lowvol"], px, vol, r, default("lowvol"), eligible=ok & px.notna(), **{**COMMON, "q": 0.5})
    assert (res.weights.iloc[:, 10:].abs().to_numpy() == 0).all()
    late = res.weights[res.weights.index > px.index[1030]]
    assert (late.iloc[:, 0] == 0).all() and np.allclose(late.sum(axis=1), 1)


def test_more_attempts_raise_the_bar():
    e = S.run(S.LIBRARY["mom"], *market(3, persistence=0.00003), default("mom"), **COMMON).edge
    sr = S.daily_sharpe(e)
    few = S.deflated_sharpe(e, [sr, 0.0])["DSR"]
    many = S.deflated_sharpe(e, [sr, *np.random.default_rng(0).normal(0, 0.03, 200)])["DSR"]
    assert many < few


def test_hidden_years_stay_hidden_until_opened():
    e = pd.Series(np.full(500, 0.001) + np.random.default_rng(0).normal(0, 0.001, 500))
    assert S.verdict(e, e.iloc[:0], 0.99, 4.0)[-1][1] is None
    assert S.verdict(e, -e, 0.99, 4.0)[-1][1] is False


def test_reference_is_invested_from_the_first_day():
    """The reference needs a year of prices. It used to sit in cash while short-window strategies were already trading."""
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2010-01-01", periods=900)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (900, 12)), axis=0)), index=days,
                      columns=[f"S{i}" for i in range(12)])
    p, v, r = S.prepare(px, px * 0 + 1e6)
    cash = 1.02 ** (1 / S.DAYS) - 1
    for key, s in S.LIBRARY.items():
        res = S.run(s, p, v, r, {k: x.default for k, x in s.params.items()}, rf=0.02)
        assert res.returns.index[0] == res.bench.index[0]
        assert (res.bench.iloc[:15] - cash).abs().max() > 1e-4, key

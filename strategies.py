"""Strategy library and backtest engine for the Strategy page.

Every strategy produces a score per asset and per day from data up to that day only
(shift / rolling windows ending on the day). The backtest trades on the score of `lag` days
earlier, so with lag >= 1 a signal is never traded on the close that produced it.

Testable here: strategies that need only daily prices and volumes (Yahoo Finance).
Strategies that need fundamentals, option prices or intraday data are listed in
NOT_TESTABLE with the data they require.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm

DAYS = 252  # trading days per year


# --------------------------------------------------------------------------- library
@dataclass
class Param:
    label: str
    default: float
    lo: float
    hi: float
    step: float
    help: str = ""


@dataclass
class Strategy:
    key: str
    name: str
    kind: str                      # "cross" (rank assets) or "ts" (each asset on its own)
    idea: str
    reference: str
    signal: Callable               # (px, vol, rets, p) -> DataFrame of scores, NaN = not eligible
    params: dict[str, Param] = field(default_factory=dict)
    caveat: str = ""


def _momentum_12_1(px, vol, rets, p):
    look, skip = int(p["lookback"]), int(p["skip"])
    return px.shift(skip) / px.shift(look) - 1


def _reversal(px, vol, rets, p):
    n = int(p["lookback"])
    return -(px / px.shift(n) - 1)


def _stmom_turnover(px, vol, rets, p):
    n, base = int(p["lookback"]), int(p["volume_base"])
    ret = px / px.shift(n) - 1
    dvol = (vol * px).where(vol > 0)
    abn = dvol.rolling(n, min_periods=int(n * 0.8)).mean() / dvol.rolling(base, min_periods=int(base * 0.8)).mean()
    abn = abn.where(ret.notna())
    cut = abn.quantile(1 - p["turnover_share"], axis=1)      # cross-sectional cut, same day only
    return ret.where(abn.ge(cut, axis=0))


def _high_52w(px, vol, rets, p):
    n = int(p["lookback"])
    return px / px.rolling(n, min_periods=n).max()


def _low_vol(px, vol, rets, p):
    n = int(p["lookback"])
    return -rets.rolling(n, min_periods=int(n * 0.9)).std()


def _tsmom(px, vol, rets, p):
    n = int(p["lookback"])
    return px / px.shift(n) - 1


LIBRARY: dict[str, Strategy] = {s.key: s for s in [
    Strategy(
        "mom", "Momentum 12-1", "cross",
        "Buy the assets with the highest return over the past 12 months, skipping the last month.",
        "Jegadeesh & Titman (1993, JF); Asness, Moskowitz & Pedersen (2013, JF)",
        _momentum_12_1,
        {"lookback": Param("Formation window (days)", 252, 63, 504, 21),
         "skip": Param("Days skipped at the end", 21, 0, 63, 1, "Skipping the last month avoids short-term reversal.")},
        "Prone to momentum crashes after sharp market rebounds (Daniel & Moskowitz 2016)."),
    Strategy(
        "rev", "Short-term reversal", "cross",
        "Buy last month's losers and sell last month's winners.",
        "Jegadeesh (1990, JF); Lehmann (1990, QJE)",
        _reversal,
        {"lookback": Param("Formation window (days)", 21, 5, 63, 1)},
        "High turnover: on large caps the profit is largely eaten by costs (Novy-Marx & Velikov 2016)."),
    Strategy(
        "stmom", "Short-term momentum (high turnover)", "cross",
        "Among the stocks with the highest trading activity, buy last month's winners and sell last month's losers.",
        "Medhat & Schmeling (2022, RFS)",
        _stmom_turnover,
        {"lookback": Param("Formation window (days)", 21, 10, 63, 1),
         "volume_base": Param("Normal volume window (days)", 252, 63, 504, 21),
         "turnover_share": Param("Share of assets kept as high turnover", 0.33, 0.1, 0.5, 0.01)},
        "Turnover is proxied by dollar volume relative to its own 1-year average: Yahoo has no history of "
        "shares outstanding, while the paper uses volume / shares. Needs a large universe (100+)."),
    Strategy(
        "h52", "52-week high", "cross",
        "Buy the assets trading closest to their 52-week high.",
        "George & Hwang (2004, JF)",
        _high_52w,
        {"lookback": Param("High window (days)", 252, 126, 504, 21)}),
    Strategy(
        "lowvol", "Low volatility", "cross",
        "Buy the assets with the lowest past volatility.",
        "Ang, Hodrick, Xing & Zhang (2006, JF); Frazzini & Pedersen (2014, JFE)",
        _low_vol,
        {"lookback": Param("Volatility window (days)", 252, 63, 504, 21)},
        "Long-only it mostly lowers risk; the anomaly is about risk-adjusted return, not raw return."),
    Strategy(
        "tsmom", "Trend (time-series momentum)", "ts",
        "Hold each asset only while its past 12-month return is positive, otherwise cash.",
        "Moskowitz, Ooi & Pedersen (2012, JFE); Hurst, Ooi & Pedersen (2017)",
        _tsmom,
        {"lookback": Param("Trend window (days)", 252, 21, 504, 21)},
        "Designed for diversified futures across asset classes; on equities alone it is mainly a drawdown filter."),
]}

NOT_TESTABLE = [
    {"name": "Fundamental value, event-driven",
     "idea": "Composite of EBIT/EV, E/P, FCF/P, intangible-adjusted B/M ranked within sector, quality filter, "
             "momentum overlay; entry 1-5 days after a 10-K / quarterly report, hold 1-3 months.",
     "reference": "Novy-Marx (2013); Asness, Frazzini & Pedersen (2019, QMJ); Eisfeldt, Kim & Papanikolaou (2022)",
     "data": "Fundamentals with filing dates. For US companies the free edgartools library reads them from the SEC, with a "
             "point-in-time mode; Compustat via WRDS covers more and includes failed companies. Yahoo only has the "
             "latest few years, restated, so any test would use data not known at the time."},
    {"name": "Monte Carlo DCF on r and g",
     "idea": "Share of (r, g) draws in which DCF equity value exceeds market cap, used as a relative ranking.",
     "reference": "Frankel & Lee (1998); Lee, Myers & Swaminathan (1999)",
     "data": "Point-in-time fundamentals and analyst forecasts (Compustat, I/B/E/S)."},
    {"name": "Pre-earnings long straddle",
     "idea": "Buy ATM straddles about 3 trading days before earnings on names whose historical earnings "
             "move exceeds the implied move.",
     "reference": "Gao, Xing & Zhang (2018, JFQA)",
     "data": "Historical option prices and implied volatility (OptionMetrics via WRDS)."},
    {"name": "Post-earnings announcement drift",
     "idea": "Buy positive earnings surprises, sell negative ones, hold about 60 days.",
     "reference": "Bernard & Thomas (1989); Martineau (2022)",
     "data": "Historical earnings surprises with announcement dates (I/B/E/S). Yahoo keeps only recent quarters."},
    {"name": "Intraday momentum",
     "idea": "The first half-hour return predicts the last half-hour return of the market.",
     "reference": "Gao, Han, Li & Zhou (2018, JFE)",
     "data": "Intraday bars (IBKR API, years of 30-minute data)."},
]


# --------------------------------------------------------------------------- data
def prepare(adj: pd.DataFrame, volume: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Daily total-return prices, volumes and returns on days with at least one price.

    Prices are carried forward for up to 5 days, so an exchange holiday gives a zero return that day
    and the full move the next day, instead of losing it (universes can mix exchanges)."""
    px = adj.sort_index()
    px = px[~px.index.duplicated()].dropna(how="all")
    px = px.loc[:, px.notna().sum() > 0].ffill(limit=5)
    vol = (volume.reindex(index=px.index, columns=px.columns) if volume is not None
           else pd.DataFrame(np.nan, index=px.index, columns=px.columns))
    rets = px.pct_change(fill_method=None)
    return px, vol, rets


# --------------------------------------------------------------------------- backtest
@dataclass
class Result:
    returns: pd.Series            # daily net return of the strategy
    bench: pd.Series              # daily net return of the equal-weight universe, same rules
    edge: pd.Series               # long-only: strategy - bench; long-short: strategy itself
    turnover: pd.Series           # traded fraction of capital at each rebalance (sum |Δw|)
    names: pd.Series              # number of positions after each rebalance
    weights: pd.DataFrame         # weights after each rebalance
    skipped: int                  # rebalances skipped for lack of eligible assets


def _target(score: pd.Series, kind: str, side: str, q: float, min_names: int, weighting: str,
            ivol: pd.Series) -> pd.Series | None:
    s = score.dropna()
    w = pd.Series(0.0, index=score.index)
    if kind == "bench":
        if s.empty:
            return None
        w[s.index] = 1.0 / len(s)
        return w
    if kind == "ts":
        if s.empty:
            return None
        base = ivol.reindex(s.index).fillna(0) if weighting == "inverse vol" else pd.Series(1.0, index=s.index)
        if base.sum() <= 0:
            return None
        base = base / base.sum()
        w[s.index] = np.where(s > 0, base, -base if side == "long-short" else 0.0)
        return w
    n = len(s)
    k = max(min_names, int(np.floor(q * n)))
    need = 2 * k if side == "long-short" else k
    if n < need or k == 0:
        return None
    ranked = s.sort_values(kind="mergesort")
    legs = [(ranked.index[-k:], 1.0)] + ([(ranked.index[:k], -1.0)] if side == "long-short" else [])
    for idx, sign in legs:
        base = ivol.reindex(idx).fillna(0) if weighting == "inverse vol" else pd.Series(1.0, index=idx)
        if base.sum() <= 0:
            base = pd.Series(1.0, index=idx)
        w[idx] = sign * base / base.sum()
    return w


def _simulate(rets: pd.DataFrame, has_px: np.ndarray, scores: pd.DataFrame, ivol: pd.DataFrame, kind: str, side: str,
              q: float, min_names: int, weighting: str, rebalance: int, lag: int, cost_bp: float,
              rf: float, start: int):
    T, n = rets.shape
    R = rets.fillna(0.0).values
    rf_d = (1 + rf) ** (1 / DAYS) - 1 if side == "long-only" else 0.0
    w = np.zeros(n)
    cash = 1.0 if side == "long-only" else 0.0
    out, turn, names, wlog = np.full(T, np.nan), {}, {}, {}
    skipped = 0
    for i in range(start, T - 1):
        cost = 0.0
        if (i - start) % rebalance == 0:
            j = i - lag
            tgt = _target(scores.iloc[j], kind, side, q, min_names, weighting, ivol.iloc[j]) if j >= 0 else None
            if tgt is None:
                skipped += 1
            else:
                # no price for more than 5 days: delisted. The position was closed at its last price, and the
                # money goes to the new list with everything else
                t = np.where(has_px[i], tgt.values, 0.0)
                gross = np.abs(tgt.values).sum()
                if side == "long-only" and 0 < t.sum() < gross:
                    t *= gross / t.sum()
                tv = np.abs(t - w).sum()
                cost = tv * cost_bp / 1e4
                turn[rets.index[i]] = tv
                names[rets.index[i]] = int((np.abs(t) > 1e-12).sum())
                wlog[rets.index[i]] = t
                w = t
                cash = (1.0 - w.sum()) if side == "long-only" else 0.0
        r = R[i + 1]
        pr = float(w @ r) + cash * rf_d - cost
        out[i + 1] = pr
        g = 1 + pr
        if g > 0:
            w = w * (1 + r) / g
            cash = cash * (1 + rf_d) / g
    idx = rets.index
    return (pd.Series(out, index=idx).dropna(), pd.Series(turn, dtype=float), pd.Series(names, dtype=float),
            pd.DataFrame(wlog, index=rets.columns).T, skipped)


def run(strategy: Strategy, px: pd.DataFrame, vol: pd.DataFrame, rets: pd.DataFrame, params: dict,
        side: str = "long-only", q: float = 0.2, min_names: int = 3, weighting: str = "equal",
        rebalance: int = 21, lag: int = 1, cost_bp: float = 10.0, rf: float = 0.02,
        eligible: pd.DataFrame | None = None, scores: pd.DataFrame | None = None) -> Result:
    """eligible: which assets may be bought on each day (index membership); scores: replaces the signal."""
    can = px.notna() if eligible is None else px.notna() & eligible.reindex(index=px.index, columns=px.columns).fillna(False)
    if scores is None:
        scores = strategy.signal(px, vol, rets, params)
    scores = scores.where(can)                              # no price today or not a member: not eligible
    ivol = 1.0 / rets.rolling(63, min_periods=50).std().replace(0, np.nan)
    first_valid = scores.notna().sum(axis=1)
    if (first_valid > 0).sum() == 0:
        raise ValueError("The signal is never available: history too short for the chosen windows.")
    # the reference needs a year of prices: both start on the same day, or it would sit in cash while the strategy trades
    bscore = pd.DataFrame(0.0, index=px.index, columns=px.columns).where(can & px.shift(DAYS).notna())
    ready = (first_valid.values > 0) & bscore.notna().any(axis=1).values
    start = (int(np.argmax(ready)) if ready.any() else len(rets)) + lag
    if start >= len(rets) - 2:
        raise ValueError("History too short for the chosen windows.")
    kind = strategy.kind
    has_px = px.notna().values
    r, turn, names, wlog, skipped = _simulate(rets, has_px, scores, ivol, kind, side, q, min_names, weighting,
                                              rebalance, lag, cost_bp, rf, start)
    b, *_ = _simulate(rets, has_px, bscore, ivol, "bench", "long-only", 1.0, 1, "equal", rebalance, lag,
                      cost_bp, rf, start)
    b = b.reindex(r.index).fillna(0.0)
    edge = r - b if side == "long-only" else r
    return Result(r, b, edge, turn, names, wlog, skipped)


# --------------------------------------------------------------------------- statistics
def stats(r: pd.Series, rf: float = 0.0, excess: bool = True) -> dict:
    """Annualised statistics of a daily return series. rf is subtracted only if excess=True."""
    r = r.dropna()
    if len(r) < 20:
        return {}
    years = len(r) / DAYS
    wealth = (1 + r).cumprod()
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(DAYS)
    rf_d = (1 + rf) ** (1 / DAYS) - 1 if excess else 0.0
    ex = r - rf_d
    sr = ex.mean() / r.std() * np.sqrt(DAYS) if r.std() > 0 else np.nan
    m = r.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    mex = m - ((1 + rf) ** (1 / 12) - 1 if excess else 0.0)
    t = mex.mean() / (mex.std() / np.sqrt(len(mex))) if len(mex) > 2 and mex.std() > 0 else np.nan
    return {"CAGR": cagr, "Volatility": vol, "Sharpe": sr,
            "Max drawdown": float((wealth / wealth.cummax() - 1).min()),
            "Positive months": float((m > 0).mean()), "t-stat (monthly)": t, "Years": years}


def monthly(r: pd.Series) -> pd.Series:
    return (1 + r).resample("ME").prod() - 1


def alpha(r: pd.Series, bench: pd.Series, rf: float = 0.0) -> dict:
    """Return not explained by simply owning more or less of the benchmark (Jensen's alpha), on months.

    rf is yearly. Gives alpha per year, beta, the t of alpha and its yearly information ratio."""
    m = pd.concat([monthly(r), monthly(bench)], axis=1, keys=["r", "b"]).dropna() - ((1 + rf) ** (1 / 12) - 1)
    return alpha_monthly(m["r"], m["b"])


def alpha_monthly(y: pd.Series, x: pd.Series) -> dict:
    n = len(y)
    if n < 24 or x.var() == 0:
        return {"alpha": np.nan, "beta": np.nan, "t": np.nan, "ir": np.nan}
    beta = float(np.cov(y, x)[0, 1] / x.var())
    a = float(y.mean() - beta * x.mean())
    e = y - a - beta * x
    s2 = float((e ** 2).sum() / (n - 2))
    se = np.sqrt(s2 * (1 / n + x.mean() ** 2 / ((x - x.mean()) ** 2).sum()))
    return {"alpha": a * 12, "beta": beta, "t": a / se if se > 0 else np.nan, "ir": a / np.sqrt(s2) * np.sqrt(12) if s2 > 0 else np.nan}


def hedged(r: pd.Series, bench: pd.Series, rf: float) -> pd.Series:
    """Daily return of the strategy with the benchmark's share taken out, for the Deflated Sharpe Ratio."""
    rf_d = (1 + rf) ** (1 / DAYS) - 1
    b = alpha(r, bench, rf)["beta"]
    return (r - rf_d) - (0.0 if np.isnan(b) else b) * (bench.reindex(r.index).fillna(0.0) - rf_d)


def deflated_sharpe(r: pd.Series, trial_srs: list[float]) -> dict:
    """Probabilistic and Deflated Sharpe Ratio (Bailey & López de Prado 2012, 2014).

    r: daily returns of the series being judged (here the edge). trial_srs: daily Sharpe ratios of
    every configuration tried, this one included. Returns the probability that the true Sharpe is
    above 0 (PSR) and above the best Sharpe expected by luck across the trials (DSR)."""
    r = r.dropna()
    T = len(r)
    if T < 60 or r.std() == 0:
        return {}
    sr = r.mean() / r.std()
    sk = float(((r - r.mean()) ** 3).mean() / r.std(ddof=0) ** 3)
    ku = float(((r - r.mean()) ** 4).mean() / r.std(ddof=0) ** 4)
    den = np.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-12))
    psr = norm.cdf(sr * np.sqrt(T - 1) / den)
    N = max(len(trial_srs), 1)
    if N > 1 and np.var(trial_srs, ddof=1) > 0:
        g = 0.5772156649
        sr0 = np.sqrt(np.var(trial_srs, ddof=1)) * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    else:
        sr0 = 0.0
    dsr = norm.cdf((sr - sr0) * np.sqrt(T - 1) / den)
    return {"PSR (SR > 0)": float(psr), "DSR": float(dsr), "Trials": N,
            "SR expected from luck (ann.)": float(sr0 * np.sqrt(DAYS))}


def daily_sharpe(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std()) if len(r) > 1 and r.std() > 0 else np.nan


# --------------------------------------------------------------------------- can it be fooled?
def random_picks(strategy: Strategy, px: pd.DataFrame, vol: pd.DataFrame, params: dict, until: pd.Timestamp, rf: float,
                 n: int = 30, seed: int = 3, progress=None, **common) -> tuple[float, np.ndarray]:
    """Alpha of the strategy, before costs, and of n copies that give each day's scores to random stocks.

    Same days, same members, same number of holdings: only the choice of the stocks is left to chance.
    Costs are out because random picks would trade far more."""
    common = {**common, "cost_bp": 0.0, "rf": rf}
    rets = px.pct_change(fill_method=None)
    can = px.notna() & common["eligible"].reindex(index=px.index, columns=px.columns).fillna(False)
    score = strategy.signal(px, vol, rets, params).where(can)

    def a(r: Result) -> float:
        k = r.returns.index < until
        return alpha(r.returns[k], r.bench[k], rf if common["side"] == "long-only" else 0.0)["alpha"]
    real = a(run(strategy, px, vol, rets, params, scores=score, **common))
    rng, v, out = np.random.default_rng(seed), score.values, []
    rows = np.flatnonzero(np.isfinite(v).any(axis=1))
    for i in range(n):
        m = np.full(v.shape, np.nan, dtype="float32")
        for j in rows:
            c = np.flatnonzero(np.isfinite(v[j]))
            m[j, c] = v[j, rng.permutation(c)]
        out.append(a(run(strategy, px, vol, rets, params, scores=pd.DataFrame(m, px.index, px.columns), **common)))
        if progress:
            progress((i + 1) / n)
    return real, np.array(out)


def verdict(edge_in: pd.Series, edge_out: pd.Series, dsr: float, t: float) -> list[tuple[str, bool | None, str]]:
    """The checks a strategy must pass, each as (name, passed or None if not looked at, detail).

    The series are hedged: what the benchmark explains is already out, so their mean is the alpha."""
    half = len(edge_in) // 2
    a, b = edge_in.iloc[:half].mean() * DAYS, edge_in.iloc[half:].mean() * DAYS
    checks = [("Alpha too large to be luck (t of 3 or more)", bool(t >= 3), f"t = {t:.1f}"),
              ("Beats the best of all trials by luck (DSR 95%)", bool(dsr >= 0.95), f"DSR = {dsr:.0%}"),
              ("Present in both halves", bool(a > 0 and b > 0), f"{a:+.1%} and {b:+.1%} a year")]
    if len(edge_out) > 60:
        h = edge_out.mean() * DAYS
        checks.append(("Holds on the years kept aside", bool(h >= edge_in.mean() * DAYS / 2 and h > 0), f"{h:+.1%} a year"))
    else:
        checks.append(("Holds on the years kept aside", None, "not opened"))
    return checks

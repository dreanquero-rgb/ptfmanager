"""Calculation engine: market data, conversion to EUR, risk and optimisation."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import RidgeCV

PERIODS_PER_YEAR = 52  # weekly returns

# avg_cost: average purchase price in EUR per unit (bonds: per 100 nominal). Optional: used for gains and tax.
PORTFOLIO_COLUMNS = ["name", "ticker", "quantity", "type", "avg_cost", "proxy", "history_proxy", "manual_price",
                     "include"]
TYPES = ["stock", "etf", "bond", "other"]

# Italian column names and values used by earlier versions: old CSVs keep loading
LEGACY_COLUMNS = {"nome": "name", "quantita": "quantity", "tipo": "type", "proxy_storia": "history_proxy",
                  "prezzo_manuale": "manual_price", "includi": "include", "prezzo_carico": "avg_cost"}
LEGACY_TYPES = {"azione": "stock", "azioni": "stock", "obbligazione": "bond", "obbligazioni": "bond",
                "altro": "other"}

SUFFIX_CCY = {
    ".MI": "EUR", ".PA": "EUR", ".DE": "EUR", ".AS": "EUR", ".F": "EUR", ".MC": "EUR",
    ".BR": "EUR", ".LS": "EUR", ".VI": "EUR", ".HE": "EUR", ".SG": "EUR", ".MU": "EUR",
    ".L": "GBp", ".SW": "CHF", ".T": "JPY", ".HK": "HKD", ".TO": "CAD", ".AX": "AUD",
    ".ST": "SEK", ".CO": "DKK", ".OL": "NOK", ".KS": "KRW", ".KQ": "KRW", ".TW": "TWD",
    ".TWO": "TWD", ".SS": "CNY", ".SZ": "CNY", ".NS": "INR", ".BO": "INR", ".SA": "BRL",
    ".MX": "MXN", ".TA": "ILA", ".JO": "ZAc", ".SI": "SGD", ".NZ": "NZD", ".WA": "PLN",
}


SUBUNITS = {"GBp": ("GBP", 100.0), "GBX": ("GBP", 100.0), "ILA": ("ILS", 100.0),
            "ZAc": ("ZAR", 100.0), "ZAC": ("ZAR", 100.0)}

# --------------------------------------------------------------------------- portfolio
def empty_portfolio() -> pd.DataFrame:
    return clean_portfolio(pd.DataFrame(columns=PORTFOLIO_COLUMNS))


QUOTE_TYPE = {"EQUITY": "stock", "ETF": "etf", "MUTUALFUND": "etf", "BOND": "bond"}


def clean_portfolio(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={k: v for k, v in LEGACY_COLUMNS.items() if k in df.columns})
    for c in PORTFOLIO_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[PORTFOLIO_COLUMNS].copy()
    for c in ["name", "ticker", "type", "proxy", "history_proxy"]:
        df[c] = df[c].astype(object).where(df[c].notna(), "").astype(str).str.strip()
    df["ticker"] = df["ticker"].str.upper()
    df["proxy"] = df["proxy"].str.upper()
    df["history_proxy"] = df["history_proxy"].str.upper().replace("NAN", "")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0.0).astype(float)
    for c in ["manual_price", "avg_cost"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    inc = df["include"].astype(object)
    df["include"] = ~inc.astype(str).str.strip().str.lower().isin(["0", "false", "no", "n", "nan", ""])
    df.loc[inc.isna(), "include"] = True
    df = df[(df["ticker"] != "") & (df["ticker"] != "NAN")].reset_index(drop=True)
    df["name"] = np.where(df["name"] == "", df["ticker"], df["name"])
    t = df["type"].str.lower().replace(LEGACY_TYPES)
    df["type"] = np.where(t.isin(TYPES), t, "other")
    df["series"] = np.where(df["proxy"] != "", df["proxy"], df["ticker"])
    return df


# --------------------------------------------------------------------------- download
def guess_currency(ticker: str) -> str:
    for suf, ccy in SUFFIX_CCY.items():
        if ticker.upper().endswith(suf):
            return ccy
    return "USD"


def _quote(ticker: str) -> dict:
    """Last traded price with its time and currency, from the metadata of Yahoo's chart data."""
    try:
        t = yf.Ticker(ticker)
        t.history(period="5d", auto_adjust=False)
        m = t.history_metadata or {}
        when = m.get("regularMarketTime")
        when = pd.Timestamp(when, unit="s", tz="UTC") if isinstance(when, (int, float)) else pd.Timestamp(when)
        when = when.tz_localize("UTC") if when.tzinfo is None else when
        return {"price": m.get("regularMarketPrice"), "time": when, "tz": m.get("exchangeTimezoneName") or "UTC",
                "currency": m.get("currency")}
    except Exception:
        return {}


def get_quotes(tickers: list[str]) -> dict[str, dict]:
    if not tickers:
        return {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(zip(tickers, ex.map(_quote, tickers)))


def apply_quotes(close: pd.DataFrame, adj: pd.DataFrame, quotes: dict[str, dict]):
    """Complete the daily bars with the last traded price, and record when each price was made.

    Yahoo often leaves today's daily bar empty for some exchanges while the last trade is already
    known, and for a few funds the last trade is older than the daily bars. The more recent of the
    two wins, and its time is kept so the app can show it next to the price."""
    close, adj, info = close.copy(), adj.copy(), {}
    for t in close.columns:
        s = close[t].dropna()
        bar_day = s.index[-1]
        info[t] = {"price": float(s.iloc[-1]), "time": pd.Timestamp(bar_day), "exact": False}
        q = quotes.get(t) or {}
        px, when = q.get("price"), q.get("time")
        if px is None or when is None or pd.isna(when) or not np.isfinite(px) or px <= 0:
            continue
        day = pd.Timestamp(when.tz_convert(q["tz"]).date())
        if day < bar_day:
            continue
        info[t] = {"price": float(px), "time": when, "exact": True}
        if day not in close.index:
            close.loc[day] = np.nan
            adj.loc[day] = np.nan
        if pd.isna(close.at[day, t]):
            close.at[day, t] = px
            adj.at[day, t] = px * float(adj[t].dropna().iloc[-1]) / float(s.iloc[-1])
    return close.sort_index(), adj.sort_index(), info


def _download(tickers: list[str], start: str) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, auto_adjust=False, progress=False,
                      group_by="column", threads=True)
    if raw is None or raw.empty:
        return pd.DataFrame()
    if not isinstance(raw.columns, pd.MultiIndex):
        raw.columns = pd.MultiIndex.from_product([raw.columns, tickers])
    return raw


def fix_splits(close: pd.DataFrame, adj: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Yahoo sometimes misses splits on European ETFs (e.g. ANX.MI in 2026).
    A daily jump close to an integer ratio >= 4 is treated as a split and earlier history is
    rescaled. Genuine moves that large do not happen on liquid instruments, but every correction
    is reported to the user anyway."""
    found = []
    for t in close.columns:
        s = close[t].dropna()
        ratio = s / s.shift()
        for d, x in ratio[(ratio < 0.25) | (ratio > 4)].items():
            k = 1 / x if x < 1 else x
            kr = round(k)
            if kr >= 4 and abs(k / kr - 1) < 0.05:
                f = (1 / kr) if x < 1 else kr
                before = close.index < d
                close.loc[before, t] *= f
                adj.loc[before, t] *= f
                found.append((t, d.date().isoformat(), f"{'1:' if x < 1 else ''}{kr}{'' if x < 1 else ':1'}"))
    return close, adj, found


def download_prices(tickers: list[str], start: str = "2015-01-01") -> dict:
    """Download daily Close and Adj Close and convert them to EUR. Returns a dict of DataFrames."""
    tickers = sorted(set(t for t in tickers if t))
    raw = _download(tickers, start)
    close = raw["Close"] if not raw.empty else pd.DataFrame()
    adj = raw["Adj Close"] if not raw.empty and "Adj Close" in raw.columns.levels[0] else close
    volume = raw["Volume"].copy() if not raw.empty and "Volume" in raw.columns.levels[0] else pd.DataFrame()
    missing = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
    if missing:  # second attempt, one at a time (Yahoo rate limits)
        time.sleep(2)
        for t in missing:
            r = _download([t], start)
            if not r.empty and not r["Close"][t].dropna().empty:
                close[t] = r["Close"][t]
                adj[t] = r["Adj Close"][t] if "Adj Close" in r.columns.levels[0] else r["Close"][t]
                if "Volume" in r.columns.levels[0]:
                    volume[t] = r["Volume"][t]
    failed = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
    ok = [t for t in tickers if t not in failed]
    close, adj = close[ok].sort_index().copy(), adj[ok].sort_index().copy()
    close, adj, splits = fix_splits(close, adj)

    quotes = get_quotes(ok)
    ccys = {t: (quotes.get(t) or {}).get("currency") or guess_currency(t) for t in ok}
    close, adj, quote_info = apply_quotes(close, adj, quotes)
    # subunits: Yahoo quotes some exchanges in cents (London, Tel Aviv, Johannesburg)
    def base_of(c):
        return SUBUNITS.get(c, (str(c).upper(), 1.0))
    fx_needed = sorted({base_of(c)[0] for c in ccys.values()} - {"EUR"})
    fx = pd.DataFrame(index=close.index)
    if fx_needed:
        fxr = _download([f"EUR{c}=X" for c in fx_needed], start)
        for c in fx_needed:
            col = f"EUR{c}=X"
            ok_fx = not fxr.empty and col in fxr["Close"].columns
            s = fxr["Close"][col].dropna() if ok_fx else pd.Series(dtype=float)
            if s.empty:
                continue
            fx[c] = s.reindex(close.index.union(s.index)).ffill().reindex(close.index)
    close_eur, adj_eur = close.copy(), adj.copy()
    for t, c in ccys.items():
        base, k = base_of(c)
        if base != "EUR":
            if base not in fx or fx[base].dropna().empty:
                failed.append(t)  # no FX rate: better to exclude than to use unconverted prices
                continue
            close_eur[t] = close[t] / k / fx[base]
            adj_eur[t] = adj[t] / k / fx[base]
        elif k != 1.0:
            close_eur[t] = close[t] / k
            adj_eur[t] = adj[t] / k
    keep = [t for t in ok if t not in failed]
    volume = volume.reindex(index=close.index, columns=keep)  # shares traded (used by the Strategy page)
    return {
        "close_eur": close_eur[keep], "adj_eur": adj_eur[keep], "close_local": close[keep], "volume": volume,
        "currency": {t: ccys[t] for t in keep}, "failed": sorted(set(failed)), "splits": splits,
        "quotes": {t: quote_info[t] for t in keep}, "downloaded": pd.Timestamp.now(tz="UTC"),
    }


def search_ticker(query: str) -> pd.DataFrame:
    try:
        q = yf.Search(query, max_results=10).quotes
    except Exception:
        return pd.DataFrame()
    return pd.DataFrame([{
        "ticker": x.get("symbol"), "exchange": x.get("exchange"),
        "name": x.get("longname") or x.get("shortname"), "type": x.get("quoteType"),
    } for x in q])


# --------------------------------------------------------------------------- valuation
def valuation(pf: pd.DataFrame, data: dict) -> pd.DataFrame:
    """Value every holding and say where its price comes from and when it was made.

    day_ret is the change against the previous close, only for prices made in the latest session:
    a price from an earlier day has not moved today as far as we know."""
    close = data["close_eur"]
    last_day = close.dropna(how="all").index.max() if not close.empty else None
    rows = []
    for _, r in pf.iterrows():
        px, src, when, exact, day_ret = np.nan, "missing", pd.NaT, False, np.nan
        s = close[r["ticker"]].dropna() if r["ticker"] in close.columns else pd.Series(dtype=float)
        if pd.notna(r["manual_price"]):
            px, src = r["manual_price"], "manual"
        elif not s.empty:
            px, src = float(s.iloc[-1]), "Yahoo"
            q = data.get("quotes", {}).get(r["ticker"], {})
            when, exact = q.get("time", s.index[-1]), q.get("exact", False)
            if s.index[-1] == last_day and len(s) > 1:
                day_ret = float(s.iloc[-1] / s.iloc[-2] - 1)
        mult = 0.01 if r["type"] == "bond" else 1.0  # bonds: price per 100 nominal
        value = r["quantity"] * px * mult
        cost = r["quantity"] * r["avg_cost"] * mult
        rows.append({**r.to_dict(), "price_eur": px, "price_source": src, "price_time": when, "time_exact": exact,
                     "price_day": s.index[-1] if src == "Yahoo" else pd.NaT, "day_ret": day_ret,
                     "value_eur": value, "gain_eur": value - cost, "gain_pct": px / r["avg_cost"] - 1
                     if pd.notna(r["avg_cost"]) and r["avg_cost"] > 0 else np.nan})
    v = pd.DataFrame(rows, columns=list(pf.columns) + ["price_eur", "price_source", "price_time", "time_exact",
                                                       "price_day", "day_ret", "value_eur", "gain_eur", "gain_pct"])
    tot = v["value_eur"].sum(skipna=True)
    v["weight"] = v["value_eur"] / tot if tot else np.nan
    v["day_eur"] = v["value_eur"] * v["day_ret"] / (1 + v["day_ret"])
    return v


# --------------------------------------------------------------------------- returns
@dataclass
class Universe:
    names: list[str]          # label per asset (positions grouped by price series)
    series: list[str]         # Yahoo ticker used for the price history
    returns: pd.DataFrame     # weekly returns, columns = series (reconstructed history included)
    weights_now: np.ndarray   # current weights (renormalised over the analysed assets)
    values_now: np.ndarray    # EUR market value per asset
    excluded: pd.DataFrame    # excluded positions and reason
    backfill: pd.DataFrame    # assets with reconstructed history: real/reconstructed weeks, method, R²
    synthetic: pd.DataFrame   # boolean mask: True where the return is reconstructed


def _backfill(y: pd.Series, X: pd.DataFrame, missing: pd.Index, seed: int = 7):
    """Reconstruct the missing returns of y by regressing y on X over the common period.

    Stambaugh (1997) style: the long history of the regressors is used to estimate the missing
    part. Reconstructed values are beta·X plus residuals resampled from the common period, so
    volatility and correlations are not understated. The intercept (alpha) is NOT extended into
    the past: the instrument is assumed to earn no excess return outside the observed period.
    Ridge with a cross-validated penalty avoids unstable betas when there are many regressors."""
    ov = y.dropna().index.intersection(X.dropna().index)
    Xo, yo = X.loc[ov].values, y.loc[ov].values
    model = RidgeCV(alphas=np.logspace(-6, 1, 30), fit_intercept=True).fit(Xo, yo)
    fitted = model.predict(Xo)
    resid = yo - fitted
    r2 = 1 - resid.var() / yo.var() if yo.var() > 0 else np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(resid - resid.mean(), size=len(missing), replace=True)
    filled = X.loc[missing].values @ model.coef_ + draws
    return pd.Series(filled, index=missing), float(r2), dict(zip(X.columns, model.coef_))


def weekly_prices(adj: pd.DataFrame | pd.Series):
    """Friday prices, without the current week until it is over: a two-day "week" would distort the estimates."""
    w = adj.resample("W-FRI").last()
    return w.iloc[:-1] if len(w) and w.index[-1] > adj.index.max() else w


def build_universe(val: pd.DataFrame, data: dict, years: float, short_mode: str = "reconstruct",
                   min_overlap: int = 26) -> Universe:
    adj = data["adj_eur"]
    weekly_px = weekly_prices(adj)
    end = weekly_px.index.max()
    start = end - pd.DateOffset(years=years)
    weekly = weekly_px.pct_change(fill_method=None).loc[start:].iloc[1:]
    excl, g = [], {}
    for _, r in val.iterrows():
        s = r["series"]
        if not r["include"]:
            excl.append((r["name"], "excluded by the user")); continue
        if s not in weekly.columns or weekly[s].dropna().empty:
            excl.append((r["name"], f"no data for {s} in the window")); continue
        if not np.isfinite(r["value_eur"]) or r["value_eur"] < 0:
            excl.append((r["name"], "missing market value")); continue
        e = g.setdefault(s, {"names": [], "value": 0.0, "history_proxy": ""})
        e["names"].append(r["name"]); e["value"] += r["value_eur"]
        if r.get("history_proxy"):
            e["history_proxy"] = r["history_proxy"]

    # assets with full history in the window define the common window
    full_len = len(weekly)
    long_ = [s for s in g if weekly[s].notna().sum() >= full_len - 2]
    short = [s for s in g if s not in long_]
    if not long_:  # nothing covers the whole window: start from the longest
        long_ = [max(g, key=lambda s: weekly[s].notna().sum())]
        short = [s for s in g if s not in long_]
    base = weekly[long_].dropna(how="any")
    rets = base.copy()
    synth = pd.DataFrame(False, index=base.index, columns=long_)
    info = []
    for s in short:
        y = weekly[s].reindex(base.index)
        real = y.notna().sum()
        label = " + ".join(g[s]["names"])
        if short_mode != "reconstruct":
            excl.append((label, f"only {real} weeks of history in the window (recent instruments excluded)"))
            g.pop(s); continue
        if real < min_overlap:
            excl.append((label, f"only {real} weeks of real data, at least {min_overlap} needed to reconstruct"))
            g.pop(s); continue
        missing = y.index[y.isna()]
        px_ = g[s]["history_proxy"]
        if px_ and px_ in weekly.columns and weekly[px_].reindex(missing).notna().all():
            X = weekly[[px_]].reindex(base.index)
            method = f"regression on proxy {px_}"
        else:
            X = base[long_]
            method = "ridge regression on the other assets"
        filled, r2, betas = _backfill(y, X, missing)
        y = y.copy(); y.loc[missing] = filled
        rets[s] = y
        synth[s] = False; synth.loc[missing, s] = True
        top = sorted(betas.items(), key=lambda kv: -abs(kv[1]))[:3]
        info.append({"asset": label, "real weeks": int(real), "reconstructed weeks": len(missing),
                     "method": method, "R² (common period)": r2,
                     "main betas": ", ".join(f"{k} {v:.2f}" for k, v in top)})
    series = [s for s in g if s in rets.columns]
    rets = rets[series]
    synth = synth.reindex(columns=series, fill_value=False)
    values = np.array([g[s]["value"] for s in series], dtype=float)
    w = values / values.sum() if values.sum() > 0 else np.full(len(series), 1 / max(len(series), 1))
    names = [" + ".join(g[s]["names"]) for s in series]
    return Universe(names, series, rets, w, values, pd.DataFrame(excl, columns=["position", "reason"]),
                    pd.DataFrame(info), synth)


def cov_matrix(rets: pd.DataFrame) -> np.ndarray:
    lw = LedoitWolf().fit(rets.values)
    return lw.covariance_ * PERIODS_PER_YEAR


def expected_returns(rets: pd.DataFrame, cov: np.ndarray, method: str, shrink: float,
                     w_ref: np.ndarray, rf: float, risk_aversion: float = 3.0) -> np.ndarray:
    if method == "implied":
        # reverse optimisation (Black-Litterman prior) from the reference weights
        return rf + risk_aversion * cov @ w_ref
    mu = rets.mean().values * PERIODS_PER_YEAR
    return (1 - shrink) * mu + shrink * mu.mean()


# --------------------------------------------------------------------------- optimisation
def _solve(obj, n, lo, hi, extra=None, x0=None):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}] + (extra or [])
    x0 = np.full(n, 1 / n) if x0 is None else x0
    res = minimize(obj, x0, method="SLSQP", bounds=[(lo, hi)] * n, constraints=cons,
                   options={"maxiter": 1000, "ftol": 1e-12})
    w = np.clip(res.x, lo, hi)
    return w / w.sum()


def min_variance(cov, lo, hi):
    return _solve(lambda w: w @ cov @ w, len(cov), lo, hi)


def max_sharpe(mu, cov, rf, lo, hi):
    def neg(w):
        v = np.sqrt(w @ cov @ w)
        return -(w @ mu - rf) / v if v > 0 else 0.0
    best = None
    for x0 in [np.full(len(mu), 1 / len(mu)), min_variance(cov, lo, hi)]:
        w = _solve(neg, len(mu), lo, hi, x0=x0)
        if best is None or neg(w) < neg(best):
            best = w
    return best


def risk_parity(cov, lo, hi):
    n = len(cov)
    def obj(w):
        rc = w * (cov @ w)
        rc = rc / rc.sum()
        return ((rc - 1 / n) ** 2).sum() * 1e4
    return _solve(obj, n, max(lo, 1e-6), hi)


def max_diversification(cov, lo, hi):
    sig = np.sqrt(np.diag(cov))
    return _solve(lambda w: -(w @ sig) / np.sqrt(w @ cov @ w), len(cov), lo, hi)


def frontier(mu, cov, lo, hi, points=30):
    wmin = min_variance(cov, lo, hi)
    r_lo = wmin @ mu
    r_hi = _solve(lambda w: -(w @ mu), len(mu), lo, hi) @ mu
    out = []
    for target in np.linspace(r_lo, r_hi, points):
        w = _solve(lambda w: w @ cov @ w, len(mu), lo, hi,
                   extra=[{"type": "ineq", "fun": lambda w, t=target: w @ mu - t}], x0=wmin)
        out.append((np.sqrt(w @ cov @ w), w @ mu))
    return pd.DataFrame(out, columns=["vol", "ret"])


# --------------------------------------------------------------------------- metrics
def metrics(w, mu, cov, rets: pd.DataFrame, rf, bench: pd.Series | None = None) -> dict:
    vol = float(np.sqrt(w @ cov @ w))
    er = float(w @ mu)
    sig = np.sqrt(np.diag(cov))
    port = rets.values @ w
    wealth = np.cumprod(1 + port)
    dd = wealth / np.maximum.accumulate(wealth) - 1
    out = {
        "Expected return": er, "Volatility": vol,
        "Sharpe": (er - rf) / vol if vol > 0 else np.nan,
        "Diversification ratio": float(w @ sig / vol) if vol > 0 else np.nan,
        "Effective N holdings (1/Σw²)": float(1 / (w ** 2).sum()),
        # squared diversification ratio: how many uncorrelated bets would diversify as much
        # (Choueifaty, Froidure & Reynier 2013). Unlike a count of risk contributions, it sees that
        # two world funds are the same bet.
        "Independent bets": float((w @ sig / vol) ** 2) if vol > 0 else np.nan,
        "Historical max drawdown": float(dd.min()) if len(dd) else np.nan,
        "Weekly VaR 95% (historical)": float(-np.percentile(port, 5)) if len(port) else np.nan,
    }
    if bench is not None:
        b = bench.reindex(rets.index).dropna()
        if len(b) > 20:
            p = pd.Series(port, index=rets.index).reindex(b.index)
            beta = np.cov(p, b)[0, 1] / b.var()
            out["Beta vs benchmark"] = float(beta)
            out["Tracking error"] = float((p - b).std() * np.sqrt(PERIODS_PER_YEAR))
    return out


def risk_contributions(w, cov) -> np.ndarray:
    v = w @ cov @ w
    return w * (cov @ w) / v if v > 0 else np.zeros_like(w)


# --------------------------------------------------------------------------- backtest
def walk_forward(rets: pd.DataFrame, w_now: np.ndarray, lookback: int, rebalance: int,
                 lo: float, hi: float, rf: float, mu_method: str, shrink: float,
                 cost_bp: float) -> pd.DataFrame:
    """Out-of-sample backtest: at each rebalance, estimates use past data only."""
    T, n = rets.shape
    if T <= lookback + rebalance:
        return pd.DataFrame()
    strategies = ["Current (fixed weights)", "Equal weight", "Minimum variance", "Max Sharpe", "Risk parity"]
    w_hold = {s: None for s in strategies}
    out = {s: [] for s in strategies}
    idx = []
    for t in range(lookback, T):
        if (t - lookback) % rebalance == 0:
            hist = rets.iloc[t - lookback:t]
            cov = cov_matrix(hist)
            mu = expected_returns(hist, cov, mu_method, shrink, w_now, rf)
            target = {
                "Current (fixed weights)": w_now, "Equal weight": np.full(n, 1 / n),
                "Minimum variance": min_variance(cov, lo, hi),
                "Max Sharpe": max_sharpe(mu, cov, rf, lo, hi),
                "Risk parity": risk_parity(cov, lo, hi),
            }
            cost = {}
            for s in strategies:
                prev = w_hold[s]
                turnover = np.abs(target[s] - prev).sum() if prev is not None else 0.0
                cost[s] = turnover * cost_bp / 1e4
                w_hold[s] = target[s].copy()
        else:
            cost = {s: 0.0 for s in strategies}
        r = rets.iloc[t].values
        for s in strategies:
            pr = float(w_hold[s] @ r) - cost[s]
            out[s].append(pr)
            w_hold[s] = w_hold[s] * (1 + r); w_hold[s] = w_hold[s] / w_hold[s].sum()
        idx.append(rets.index[t])
    return pd.DataFrame(out, index=idx)


def perf_stats(r: pd.DataFrame, rf: float) -> pd.DataFrame:
    ann = (1 + r).prod() ** (PERIODS_PER_YEAR / len(r)) - 1
    vol = r.std() * np.sqrt(PERIODS_PER_YEAR)
    wealth = (1 + r).cumprod()
    mdd = (wealth / wealth.cummax() - 1).min()
    return pd.DataFrame({"CAGR": ann, "Volatility": vol, "Sharpe": (ann - rf) / vol, "Max drawdown": mdd})

"""Motore di calcolo: dati di mercato, conversione in EUR, rischio e ottimizzazione."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

PERIODS_PER_YEAR = 52  # rendimenti settimanali

PORTFOLIO_COLUMNS = ["nome", "ticker", "quantita", "tipo", "proxy", "prezzo_manuale", "includi"]

SUFFIX_CCY = {
    ".MI": "EUR", ".PA": "EUR", ".DE": "EUR", ".AS": "EUR", ".F": "EUR", ".MC": "EUR",
    ".BR": "EUR", ".LS": "EUR", ".VI": "EUR", ".HE": "EUR", ".SG": "EUR", ".MU": "EUR",
    ".L": "GBp", ".SW": "CHF", ".T": "JPY", ".HK": "HKD", ".TO": "CAD", ".AX": "AUD",
    ".ST": "SEK", ".CO": "DKK", ".OL": "NOK",
}


# --------------------------------------------------------------------------- portafoglio
def clean_portfolio(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in PORTFOLIO_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[PORTFOLIO_COLUMNS]
    for c in ["nome", "ticker", "tipo", "proxy"]:
        df[c] = df[c].astype(object).where(df[c].notna(), "").astype(str).str.strip()
    df["ticker"] = df["ticker"].str.upper()
    df["proxy"] = df["proxy"].str.upper()
    df["quantita"] = pd.to_numeric(df["quantita"], errors="coerce").fillna(0.0)
    df["prezzo_manuale"] = pd.to_numeric(df["prezzo_manuale"], errors="coerce")
    inc = df["includi"].astype(object)
    df["includi"] = ~inc.astype(str).str.strip().str.lower().isin(["0", "false", "no", "n", "nan", ""])
    df.loc[inc.isna(), "includi"] = True
    df = df[(df["ticker"] != "") & (df["ticker"] != "NAN")].reset_index(drop=True)
    df["nome"] = np.where(df["nome"] == "", df["ticker"], df["nome"])
    df["tipo"] = np.where(df["tipo"] == "", "altro", df["tipo"].str.lower())
    df["serie"] = np.where(df["proxy"] != "", df["proxy"], df["ticker"])
    return df


# --------------------------------------------------------------------------- download
def guess_currency(ticker: str) -> str:
    for suf, ccy in SUFFIX_CCY.items():
        if ticker.upper().endswith(suf):
            return ccy
    return "USD"


def get_currencies(tickers: list[str]) -> dict[str, str]:
    out = {}
    for t in tickers:
        ccy = None
        try:
            ccy = yf.Ticker(t).fast_info.get("currency")
        except Exception:
            ccy = None
        out[t] = ccy or guess_currency(t)
    return out


def _download(tickers: list[str], start: str) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, auto_adjust=False, progress=False,
                      group_by="column", threads=True)
    if raw is None or raw.empty:
        return pd.DataFrame()
    if not isinstance(raw.columns, pd.MultiIndex):
        raw.columns = pd.MultiIndex.from_product([raw.columns, tickers])
    return raw


def fix_splits(close: pd.DataFrame, adj: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Yahoo a volte non rettifica i frazionamenti degli ETF europei (es. ANX.MI nel 2026).
    Un salto giornaliero vicino a un rapporto intero >= 4 viene trattato come split e la storia
    precedente viene riscalata. I movimenti di mercato veri di quella grandezza non esistono
    su titoli liquidi, ma ogni correzione viene comunque segnalata."""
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
    """Scarica Close e Adj Close giornalieri, li converte in EUR. Ritorna un dict di DataFrame."""
    tickers = sorted(set(t for t in tickers if t))
    raw = _download(tickers, start)
    close = raw["Close"] if not raw.empty else pd.DataFrame()
    adj = raw["Adj Close"] if not raw.empty and "Adj Close" in raw.columns.levels[0] else close
    missing = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
    if missing:  # secondo tentativo, uno alla volta (rate limit di Yahoo)
        time.sleep(2)
        for t in missing:
            r = _download([t], start)
            if not r.empty and not r["Close"][t].dropna().empty:
                close[t] = r["Close"][t]
                adj[t] = r["Adj Close"][t] if "Adj Close" in r.columns.levels[0] else r["Close"][t]
    failed = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
    ok = [t for t in tickers if t not in failed]
    close, adj = close[ok].sort_index().copy(), adj[ok].sort_index().copy()
    close, adj, splits = fix_splits(close, adj)

    ccys = get_currencies(ok)
    fx_needed = sorted({("GBP" if c == "GBp" else c) for c in ccys.values()} - {"EUR"})
    fx = pd.DataFrame(index=close.index)
    if fx_needed:
        fxr = _download([f"EUR{c}=X" for c in fx_needed], start)
        for c in fx_needed:
            s = fxr["Close"][f"EUR{c}=X"] if not fxr.empty else pd.Series(dtype=float)
            fx[c] = s.reindex(close.index.union(s.index)).ffill().reindex(close.index)
    close_eur, adj_eur = close.copy(), adj.copy()
    for t, c in ccys.items():
        k = 100.0 if c == "GBp" else 1.0
        base = "GBP" if c == "GBp" else c
        if base != "EUR":
            if base not in fx or fx[base].dropna().empty:
                failed.append(t)
                continue
            close_eur[t] = close[t] / k / fx[base]
            adj_eur[t] = adj[t] / k / fx[base]
        elif k != 1.0:
            close_eur[t] = close[t] / k
            adj_eur[t] = adj[t] / k
    keep = [t for t in ok if t not in failed]
    return {
        "close_eur": close_eur[keep], "adj_eur": adj_eur[keep], "close_local": close[keep],
        "currency": {t: ccys[t] for t in keep}, "failed": sorted(set(failed)), "splits": splits,
        "updated": pd.Timestamp.now(tz="Europe/London").strftime("%d/%m/%Y %H:%M"),
    }


def search_ticker(query: str) -> pd.DataFrame:
    try:
        q = yf.Search(query, max_results=10).quotes
    except Exception:
        return pd.DataFrame()
    return pd.DataFrame([{
        "ticker": x.get("symbol"), "borsa": x.get("exchange"),
        "nome": x.get("longname") or x.get("shortname"), "tipo": x.get("quoteType"),
    } for x in q])


# --------------------------------------------------------------------------- valutazione
def valuation(pf: pd.DataFrame, data: dict) -> pd.DataFrame:
    last = data["close_eur"].ffill().iloc[-1] if not data["close_eur"].empty else pd.Series(dtype=float)
    rows = []
    for _, r in pf.iterrows():
        if pd.notna(r["prezzo_manuale"]):
            px, fonte = r["prezzo_manuale"], "manuale"
        elif r["ticker"] in last.index:
            px, fonte = last[r["ticker"]], "Yahoo"
        else:
            px, fonte = np.nan, "mancante"
        mult = 0.01 if r["tipo"].startswith("obblig") else 1.0  # obbligazioni: prezzo su 100 nominale
        rows.append({**r.to_dict(), "prezzo_eur": px, "fonte_prezzo": fonte,
                     "valore_eur": r["quantita"] * px * mult})
    v = pd.DataFrame(rows)
    tot = v["valore_eur"].sum(skipna=True)
    v["peso"] = v["valore_eur"] / tot if tot else np.nan
    return v


# --------------------------------------------------------------------------- rendimenti
@dataclass
class Universe:
    names: list[str]          # etichetta per asset (posizioni raggruppate per serie)
    series: list[str]         # ticker Yahoo usato per la serie storica
    returns: pd.DataFrame     # rendimenti settimanali, colonne = series
    weights_now: np.ndarray   # pesi attuali (rinormalizzati sugli asset analizzati)
    values_now: np.ndarray    # controvalore EUR per asset
    excluded: pd.DataFrame    # posizioni escluse e motivo


def build_universe(val: pd.DataFrame, data: dict, years: float, min_years: float) -> Universe:
    adj = data["adj_eur"]
    weekly = adj.resample("W-FRI").last()
    end = weekly.index.max()
    start = end - pd.DateOffset(years=years) if end is not pd.NaT else None
    excl = []
    g = {}
    for _, r in val.iterrows():
        s = r["serie"]
        if not r["includi"]:
            excl.append((r["nome"], "escluso dall'utente")); continue
        if s not in weekly.columns:
            excl.append((r["nome"], f"nessun dato per {s}")); continue
        first = weekly[s].first_valid_index()
        hist_years = (end - first).days / 365.25 if first is not None else 0
        if hist_years < min_years:
            excl.append((r["nome"], f"storia di {hist_years:.1f} anni < minimo {min_years:.1f}")); continue
        if not np.isfinite(r["valore_eur"]) or r["valore_eur"] < 0:
            excl.append((r["nome"], "controvalore mancante")); continue
        e = g.setdefault(s, {"names": [], "value": 0.0})
        e["names"].append(r["nome"]); e["value"] += r["valore_eur"]
    series = list(g)
    rets = weekly[series].loc[start:].pct_change(fill_method=None).iloc[1:].dropna(how="any")
    values = np.array([g[s]["value"] for s in series], dtype=float)
    w = values / values.sum() if values.sum() > 0 else np.full(len(series), 1 / max(len(series), 1))
    names = [" + ".join(g[s]["names"]) for s in series]
    return Universe(names, series, rets, w, values, pd.DataFrame(excl, columns=["posizione", "motivo"]))


def cov_matrix(rets: pd.DataFrame) -> np.ndarray:
    lw = LedoitWolf().fit(rets.values)
    return lw.covariance_ * PERIODS_PER_YEAR


def expected_returns(rets: pd.DataFrame, cov: np.ndarray, method: str, shrink: float,
                     w_ref: np.ndarray, rf: float, risk_aversion: float = 3.0) -> np.ndarray:
    if method == "implicito":
        # reverse optimization (prior di Black-Litterman) rispetto ai pesi di riferimento
        return rf + risk_aversion * cov @ w_ref
    mu = rets.mean().values * PERIODS_PER_YEAR
    return (1 - shrink) * mu + shrink * mu.mean()


# --------------------------------------------------------------------------- ottimizzazione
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
    return pd.DataFrame(out, columns=["vol", "rend"])


# --------------------------------------------------------------------------- metriche
def metrics(w, mu, cov, rets: pd.DataFrame, rf, bench: pd.Series | None = None) -> dict:
    vol = float(np.sqrt(w @ cov @ w))
    er = float(w @ mu)
    sig = np.sqrt(np.diag(cov))
    rc = w * (cov @ w) / (vol ** 2) if vol > 0 else np.zeros_like(w)
    rcp = np.clip(rc, 1e-12, None); rcp = rcp / rcp.sum()
    port = rets.values @ w
    wealth = np.cumprod(1 + port)
    dd = wealth / np.maximum.accumulate(wealth) - 1
    out = {
        "Rendimento atteso": er, "Volatilità": vol,
        "Sharpe": (er - rf) / vol if vol > 0 else np.nan,
        "Diversification ratio": float(w @ sig / vol) if vol > 0 else np.nan,
        "N effettivo titoli (1/Σw²)": float(1 / (w ** 2).sum()),
        "N effettivo di rischio": float(np.exp(-(rcp * np.log(rcp)).sum())),
        "Max drawdown storico": float(dd.min()) if len(dd) else np.nan,
        "VaR 95% settimanale (storico)": float(-np.percentile(port, 5)) if len(port) else np.nan,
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
    """Backtest out-of-sample: a ogni ribilanciamento stima solo con i dati passati."""
    T, n = rets.shape
    if T <= lookback + rebalance:
        return pd.DataFrame()
    strategies = ["Attuale (pesi fissi)", "Equal weight", "Minimum variance", "Max Sharpe", "Risk parity"]
    w_hold = {s: None for s in strategies}
    out = {s: [] for s in strategies}
    idx = []
    for t in range(lookback, T):
        if (t - lookback) % rebalance == 0:
            hist = rets.iloc[t - lookback:t]
            cov = cov_matrix(hist)
            mu = expected_returns(hist, cov, mu_method, shrink, w_now, rf)
            target = {
                "Attuale (pesi fissi)": w_now, "Equal weight": np.full(n, 1 / n),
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
    return pd.DataFrame({"CAGR": ann, "Volatilità": vol, "Sharpe": (ann - rf) / vol, "Max drawdown": mdd})

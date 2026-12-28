"""Portfolio analysis built on top of engine.py: history, unusual moves, stress tests, rebalancing
plan, and checks on how much of a result is luck. No Streamlit here, so everything can be tested."""
from __future__ import annotations

import numpy as np
import pandas as pd

import engine as E

DAYS = 252

# Fixed windows, chosen because they stress different things: a crash, a slow slide in both stocks
# and bonds, short volatility spikes.
SCENARIOS = [
    ("China scare, 2015-16", "2015-08-10", "2016-02-11"),
    ("End of 2018", "2018-10-03", "2018-12-24"),
    ("Covid crash, 2020", "2020-02-19", "2020-03-23"),
    ("Inflation and rates, 2022", "2022-01-03", "2022-10-14"),
    ("Yen unwind, August 2024", "2024-07-16", "2024-08-05"),
    ("Tariffs, April 2025", "2025-02-19", "2025-04-08"),
]


# --------------------------------------------------------------------------- history
def holdings_history(adj: pd.DataFrame, val: pd.DataFrame) -> pd.Series:
    """Daily total return of today's quantities, held unchanged in the past.

    This is not the owner's track record: purchases and sales are unknown. Each day uses only the
    holdings that already had a price, so a recent fund joins when it starts trading."""
    v = val[(val["value_eur"] > 0) & val["series"].isin(adj.columns)]
    if v.empty:
        return pd.Series(dtype=float)
    now = v.groupby("series")["value_eur"].sum()
    px = adj[now.index].ffill()
    worth = px / px.iloc[-1] * now  # value of each holding in the past
    prev = worth.shift()
    both = worth.notna() & prev.notna()
    base = prev.where(both).sum(axis=1)
    r = (worth - prev).where(both).sum(axis=1) / base.where(base > 0)
    return r.dropna()


def since(r: pd.Series, period: str) -> pd.Series:
    end = r.index.max()
    start = {"1M": end - pd.DateOffset(months=1), "6M": end - pd.DateOffset(months=6),
             "YTD": pd.Timestamp(end.year - 1, 12, 31), "1Y": end - pd.DateOffset(years=1),
             "3Y": end - pd.DateOffset(years=3), "5Y": end - pd.DateOffset(years=5)}.get(period)
    return r if start is None else r[r.index > start]


def drawdown(r: pd.Series) -> pd.Series:
    w = pd.concat([pd.Series([1.0]), (1 + r).cumprod()])
    return (w / w.cummax() - 1).iloc[1:].set_axis(r.index)


def performance(r: pd.Series, rf: float, bench: pd.Series | None = None) -> dict:
    """Annualised only when there is at least one year, otherwise short periods produce absurd figures."""
    total = float((1 + r).prod() - 1)
    years = (r.index[-1] - r.index[0]).days / 365.25 if len(r) > 1 else 0
    vol = float(r.std() * np.sqrt(DAYS))
    ex = float(r.mean() * DAYS - np.log1p(rf))
    down = float(np.sqrt((np.minimum(r - np.log1p(rf) / DAYS, 0) ** 2).mean()) * np.sqrt(DAYS))
    out = {"Return": total, "Return per year": (1 + total) ** (1 / years) - 1 if years >= 0.99 else np.nan,
           "Volatility": vol, "Sharpe": ex / vol if vol > 0 else np.nan,
           "Sortino": ex / down if down > 0 else np.nan, "Worst fall": float(drawdown(r).min())}
    if bench is not None:
        # weekly, because markets that close at different hours look unrelated day by day
        w = pd.concat([r, bench], axis=1, keys=["p", "b"]).dropna()
        w = (1 + w).resample("W-FRI").prod() - 1
        if len(w) > 20 and w["b"].var() > 0:
            out["Beta"] = float(w.cov().loc["p", "b"] / w["b"].var())
            out["Tracking error"] = float((w["p"] - w["b"]).std() * np.sqrt(52))
    return out


def monthly_table(r: pd.Series) -> pd.DataFrame:
    m = (1 + r).resample("ME").prod() - 1
    t = pd.DataFrame({"y": m.index.year, "m": m.index.month, "r": m.values}).pivot(index="y", columns="m", values="r")
    t = t.reindex(columns=range(1, 13))
    t.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    t["Year"] = (1 + r).groupby(r.index.year).prod() - 1
    return t


# --------------------------------------------------------------------------- unusual moves
def unusual_moves(adj: pd.DataFrame, bench: str | None, window: int = 120) -> pd.DataFrame:
    """Latest daily move of each series, net of the market, against its own usual move.

    usual = median absolute net move of the previous `window` sessions; times = |net| / usual."""
    last_day = adj.dropna(how="all").index.max()
    b = adj[bench].dropna().pct_change() if bench in adj.columns else None
    rows = []
    for s in adj.columns:
        if s == bench:
            continue
        r = adj[s].dropna().pct_change().dropna()
        if len(r) < window // 2 + 1 or r.index[-1] != last_day:
            continue
        net, beta = r, np.nan
        if b is not None:
            m = b.reindex(r.index).fillna(0.0)
            past, mp = r.iloc[:-1].tail(250), m.iloc[:-1].tail(250)
            beta = float(np.cov(past, mp)[0, 1] / mp.var()) if mp.var() > 0 else 0.0
            net = r - beta * m
        hist = net.iloc[:-1].tail(window)
        hist = hist[hist != 0]
        usual = float(hist.abs().median()) if len(hist) else np.nan
        rows.append({"series": s, "move": float(r.iloc[-1]), "net": float(net.iloc[-1]), "usual": usual,
                     "times": abs(float(net.iloc[-1])) / usual if usual else np.nan, "beta": beta})
    return pd.DataFrame(rows, columns=["series", "move", "net", "usual", "times", "beta"]).set_index("series")


def attention(val: pd.DataFrame, moves: pd.DataFrame, risk: pd.DataFrame | None, threshold: float,
              max_weight: float) -> list[dict]:
    """What deserves a look today, most urgent first. Each item: kind, title, detail."""
    out = []
    names = val.groupby("series")["name"].agg(" + ".join)
    direct = set(val.loc[val["price_source"] == "Yahoo", "series"])
    for s, m in moves[moves["times"] >= threshold].sort_values("times", ascending=False).iterrows():
        if s in direct:
            out.append({"kind": "move", "title": f"{names[s]} moved {m['move']:+.1%}",
                        "detail": f"{m['net']:+.1%} net of the market, {m['times']:.0f} times its usual daily move."})
    for _, r in val[val["price_source"] == "missing"].iterrows():
        out.append({"kind": "price", "title": f"{r['name']} has no price",
                    "detail": "It counts as zero. Check the ticker or set a manual price."})
    y = val[val["price_source"] == "Yahoo"]
    if not y.empty:
        newest = y["price_day"].max()
        for _, r in y.iterrows():
            late = int(np.busday_count(r["price_day"].date(), newest.date()))
            if late >= 2:
                out.append({"kind": "price", "title": f"{r['name']} has an old price",
                            "detail": f"Last price {r['price_day']:%d %b}, {late} weekdays behind the others."})
    if risk is not None:
        big = risk[(risk["risk"] >= 2 * risk["weight"]) & (risk["risk"] >= 0.08)]
        for _, r in big.sort_values("risk", ascending=False).iterrows():
            out.append({"kind": "risk", "title": f"{r['asset']} carries {r['risk']:.0%} of the risk",
                        "detail": f"It is {r['weight']:.0%} of the money."})
    for _, r in val[val["weight"] > max_weight].iterrows():
        out.append({"kind": "risk", "title": f"{r['name']} is {r['weight']:.0%} of the portfolio",
                    "detail": f"Above the {max_weight:.0%} limit you set per asset."})
    manual = val[val["price_source"] == "manual"]
    if not manual.empty:
        k = len(manual)
        out.append({"kind": "note", "title": f"{k} manual price{'s' if k > 1 else ''} to keep updated",
                    "detail": ", ".join(manual["name"]) + "."})
    return out


# --------------------------------------------------------------------------- stress tests
def recent_worst_month(bench: pd.Series) -> tuple[str, str, str] | None:
    """The worst 21 sessions of the benchmark in the last 12 months, found in the data."""
    p = bench.dropna()
    p = p[p.index > p.index.max() - pd.DateOffset(years=1)]
    if len(p) < 60:
        return None
    r = p.pct_change(21)
    end = r.idxmin()
    start = p.index[p.index.get_loc(end) - 21]
    return "Worst month of the last year", str(start.date()), str(end.date())


def stress_tests(val: pd.DataFrame, adj: pd.DataFrame, bench: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Loss of today's holdings if past episodes repeated. Returns (summary, detail per holding).

    Each holding uses, in this order: its own price in that window, its history proxy, or its beta to
    the benchmark times the benchmark's return. `measured` is the share of value from own prices."""
    v = val[val["value_eur"] > 0]
    px = adj.ffill()
    has_b = bench in adj.columns
    scen = list(SCENARIOS)
    if has_b and (w := recent_worst_month(adj[bench])):
        scen.append(w)
    wk = E.weekly_prices(adj).pct_change(fill_method=None)

    def window(t, a, b):
        if t not in px.columns:
            return np.nan
        s = px[t]
        first = s.first_valid_index()
        if first is None or first > a or s.index[-1] < b:
            return np.nan
        return float(s.asof(b) / s.asof(a) - 1)

    def beta(t):
        if t not in wk.columns or not has_b:
            return np.nan
        d = wk[[t, bench]].dropna().tail(156) if t != bench else pd.DataFrame()
        return 1.0 if t == bench else (float(d.cov().iloc[0, 1] / d[bench].var()) if len(d) >= 26 else np.nan)

    betas = {t: beta(t) for t in v["series"].unique()}
    rows, det = [], []
    for name, a, b in scen:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        rb = window(bench, a, b) if has_b else np.nan
        tot = loss = own = covered = 0.0
        for _, r in v.iterrows():
            ret, how = window(r["series"], a, b), "own price"
            if r["proxy"] and np.isfinite(ret):
                how = f"proxy {r['proxy']}"
            if not np.isfinite(ret) and r["history_proxy"]:
                ret, how = window(r["history_proxy"], a, b), f"proxy {r['history_proxy']}"
            if not np.isfinite(ret):
                ret, how = betas[r["series"]] * rb, "beta to benchmark"
            tot += r["value_eur"]
            if np.isfinite(ret):
                covered += r["value_eur"]; loss += r["value_eur"] * ret
                own += r["value_eur"] if how == "own price" else 0.0
            det.append({"scenario": name, "asset": r["name"], "return": ret, "effect": r["value_eur"] * ret, "from": how})
        if covered / tot < 0.8:
            continue
        rows.append({"scenario": name, "from": a, "to": b, "portfolio": loss / covered, "effect": loss,
                     "benchmark": rb, "measured": own / tot})
    s = pd.DataFrame(rows, columns=["scenario", "from", "to", "portfolio", "effect", "benchmark", "measured"])
    d = pd.DataFrame(det, columns=["scenario", "asset", "return", "effect", "from"])
    return s, d[d["scenario"].isin(s["scenario"])]


# --------------------------------------------------------------------------- rebalancing
METHODS = {
    "Risk parity": "Every asset contributes the same risk. Does not use expected returns.",
    "Minimum variance": "The lowest volatility the limits allow. Does not use expected returns.",
    "Max diversification": "The highest ratio between average and portfolio volatility.",
    "Max Sharpe": "The best return per unit of risk, if the expected returns are right.",
    "Equal weight": "The same amount in every asset. The benchmark that is hard to beat.",
}


def target_weights(method: str, mu, cov, rf: float, lo: float, hi: float) -> np.ndarray:
    n = len(cov)
    if method == "Equal weight":
        return np.full(n, 1 / n)
    return {"Minimum variance": lambda: E.min_variance(cov, lo, hi),
            "Max Sharpe": lambda: E.max_sharpe(mu, cov, rf, lo, hi),
            "Risk parity": lambda: E.risk_parity(cov, lo, hi),
            "Max diversification": lambda: E.max_diversification(cov, lo, hi)}[method]()


def rebalance_plan(uni: E.Universe, val: pd.DataFrame, target: np.ndarray, cash: float = 0.0, buy_only: bool = False,
                   min_trade: float = 0.0, fee: float = 0.0, tax: float = 0.26, tax_bond: float = 0.125):
    """Orders that bring the analysed holdings to `target`, in whole units. Returns (orders, summary).

    buy_only spends the new cash on what is below target and sells nothing. Taxes are estimated on
    the sales in gain, when the average cost is known; losses are not offset."""
    now = uni.values_now
    total = now.sum() + cash
    want = target * total - now
    if buy_only:
        want = np.clip(want, 0, None)
        want = want / want.sum() * cash if want.sum() > 0 else want
    # fees and taxes come out of the same money: shrink the purchases until everything is paid for
    scale = 1.0
    for _ in range(12):
        o, s = _orders(uni, val, target, np.where(want > 0, want * scale, want), cash, min_trade, fee, tax, tax_bond)
        if s["cash_left"] >= -0.01 or s["bought"] == 0:
            break
        scale *= max(0.0, 1 + s["cash_left"] / s["bought"]) * 0.999
    return o, s


def _orders(uni, val, target, want, cash, min_trade, fee, tax, tax_bond):
    now = uni.values_now
    rows = []
    for i, s in enumerate(uni.series):
        pos = val[(val["series"] == s) & val["include"]]
        one = len(pos) == 1 and pos["price_source"].iloc[0] == "Yahoo" and pos["proxy"].iloc[0] == ""
        amount, units, px = want[i], np.nan, np.nan
        if one:
            px = float(pos["price_eur"].iloc[0]) * (0.01 if pos["type"].iloc[0] == "bond" else 1.0)
            units = np.floor(amount / px) if amount > 0 else np.round(amount / px)
            units = max(units, -float(pos["quantity"].iloc[0]))
            amount = units * px
        if abs(amount) < max(min_trade, 1e-6):
            amount, units = 0.0, 0.0 if one else np.nan
        known = pos["avg_cost"].notna().all()
        worth = pos["value_eur"].sum()
        share = float(pos["gain_eur"].sum() / worth) if known and worth > 0 else np.nan
        rate = tax_bond if (pos["type"] == "bond").all() else tax
        due = 0.0 if amount >= 0 else (-amount * max(share, 0.0) * rate if np.isfinite(share) else np.nan)
        rows.append({"asset": uni.names[i], "series": s, "action": "Buy" if amount > 0 else "Sell" if amount < 0 else "",
                     "units": units, "price": px, "amount": amount, "now": now[i] / now.sum(),
                     "after": now[i] + amount, "target": target[i], "tax": due})
    o = pd.DataFrame(rows)
    o["after"] = o["after"] / o["after"].sum()
    traded = o[o["amount"] != 0]
    fees = fee * len(traded)
    taxes = float(traded["tax"].sum(skipna=True))
    return o, {"orders": len(traded), "bought": float(traded.loc[traded["amount"] > 0, "amount"].sum()),
               "sold": float(abs(traded.loc[traded["amount"] < 0, "amount"].sum())), "fees": fees, "tax": taxes,
               "tax_unknown": list(traded.loc[traded["tax"].isna(), "asset"]),
               "cash_left": cash - float(traded["amount"].sum()) - fees - taxes}


# --------------------------------------------------------------------------- how much is luck
def _blocks(rng, T: int, B: int, block: int) -> np.ndarray:
    """B resamples of the row numbers 0..T-1 made of consecutive blocks (circular block bootstrap)."""
    k = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=(B, k))
    return ((starts[:, :, None] + np.arange(block)) % T).reshape(B, -1)[:, :T]


def weight_uncertainty(rets: pd.DataFrame, method: str, w_now, rf: float, lo: float, hi: float, mu_method: str,
                       shrink: float, B: int = 60, block: int = 4, seed: int = 11) -> pd.DataFrame:
    """Recompute the target on histories that could have happened just as well. Wide ranges mean the
    exact weights come from noise."""
    rng = np.random.default_rng(seed)
    W = []
    for idx in _blocks(rng, len(rets), B, block):
        x = rets.iloc[idx]
        cov = E.cov_matrix(x)
        mu = E.expected_returns(x, cov, mu_method, shrink, w_now, rf)
        W.append(target_weights(method, mu, cov, rf, lo, hi))
    W = np.array(W)
    return pd.DataFrame({"low": np.percentile(W, 10, axis=0), "median": np.median(W, axis=0),
                         "high": np.percentile(W, 90, axis=0)}, index=rets.columns)


def compare_with(bt: pd.DataFrame, reference: str, rf: float, B: int = 4000, block: int = 8,
                 seed: int = 5) -> pd.DataFrame:
    """Is each column's Sharpe ratio really different from the reference column's?

    Paired block bootstrap: the same weeks are resampled for both, so what they share cancels out.
    p is two-sided and corrected for the number of comparisons (Holm)."""
    P = E.PERIODS_PER_YEAR
    rf_w = (1 + rf) ** (1 / P) - 1
    idx = _blocks(np.random.default_rng(seed), len(bt), B, block)

    def sr(x, axis=0):
        return (x.mean(axis=axis) - rf_w) / x.std(axis=axis, ddof=1) * np.sqrt(P)

    ref = bt[reference].values
    half = len(bt) // 2
    rows = {}
    for c in bt.columns:
        if c == reference:
            continue
        x = bt[c].values
        d = float(sr(x) - sr(ref))
        boot = sr(x[idx], 1) - sr(ref[idx], 1)
        p = float((1 + (np.abs(boot - boot.mean()) >= abs(d)).sum()) / (B + 1))
        rows[c] = {"difference": d, "low": float(np.percentile(boot, 5)), "high": float(np.percentile(boot, 95)), "p": p,
                   "first half": float(sr(x[:half]) - sr(ref[:half])),
                   "second half": float(sr(x[half:]) - sr(ref[half:]))}
    t = pd.DataFrame(rows).T
    order = t["p"].sort_values().index
    m, run = len(t), 0.0
    for i, c in enumerate(order):
        run = max(run, min(1.0, (m - i) * t.at[c, "p"]))
        t.at[c, "p"] = run
    return t

"""What the pages read: the portfolio, its prices and everything computed once from them."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

import analytics as A
import engine as E


@dataclass
class Context:
    """Everything the pages need, computed once per run."""
    name: str
    pf: pd.DataFrame
    set_pf: Callable
    tz: str
    store: Any = None
    data: dict | None = None
    val: pd.DataFrame | None = None
    history: pd.Series | None = None
    moves: pd.DataFrame | None = None
    bench_ticker: str = ""
    bench_daily: pd.Series | None = None
    bench_weekly: pd.Series | None = None
    uni: Any = None
    cov: Any = None
    mu: Any = None
    risk: pd.DataFrame | None = None
    why_not: str = ""
    rf: float = 0.02
    lo: float = 0.0
    hi: float = 0.25
    mu_method: str = "historical"
    shrink: float = 0.5
    threshold: float = 5.0


def fill(ctx: Context, data: dict, years: float, short_mode: str, min_overlap: int) -> Context:
    adj, b = data["adj_eur"], ctx.bench_ticker
    ctx.data = data
    ctx.val = E.valuation(ctx.pf, data)
    ctx.history = A.holdings_history(adj, ctx.val)
    if b in adj.columns:
        ctx.bench_daily = adj[b].dropna().pct_change().dropna()
        ctx.bench_weekly = E.weekly_prices(adj[b]).pct_change(fill_method=None)
    ctx.moves = A.unusual_moves(adj, b)
    try:
        ctx.uni = E.build_universe(ctx.val, data, years, short_mode, min_overlap)
    except ValueError:  # nothing left to analyse
        ctx.uni = None
    u = ctx.uni
    if u is not None and len(u.series) >= 2 and len(u.returns) >= 30:
        ctx.cov = E.cov_matrix(u.returns)
        ctx.mu = E.expected_returns(u.returns, ctx.cov, ctx.mu_method, ctx.shrink, u.weights_now, ctx.rf)
        ctx.risk = pd.DataFrame({"asset": u.names, "weight": u.weights_now,
                                 "risk": E.risk_contributions(u.weights_now, ctx.cov)})
    else:
        ctx.why_not = "This page needs at least 2 assets with 30 weeks of prices in common."
    return ctx

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


def make_data(n_days=1500, seed=0, names=("AAA.MI", "BBB.MI", "CCC", "BENCH.MI"), beta=(1.0, 0.5, 1.4, 1.0)):
    """Made-up market: one common factor plus noise, last price on the last day."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-18", periods=n_days)  # a Friday
    m = rng.normal(0.0004, 0.009, n_days)
    r = pd.DataFrame({t: b * m + (0 if t.startswith("BENCH") else 1) * rng.normal(0, 0.008, n_days)
                      for t, b in zip(names, beta)}, index=idx)
    px = 100 * (1 + r).cumprod()
    when = pd.Timestamp("2026-12-18 17:35", tz="Europe/Rome")
    return {"close_eur": px, "adj_eur": px.copy(), "close_local": px.copy(), "volume": px * 0 + 1e5,
            "currency": {t: "EUR" for t in names}, "failed": [], "splits": [],
            "quotes": {t: {"price": float(px[t].iloc[-1]), "time": when, "exact": True} for t in names},
            "downloaded": pd.Timestamp("2026-12-19 09:00", tz="UTC")}


def make_pf(**cost):
    import engine as E
    return E.clean_portfolio(pd.DataFrame([
        {"name": "Alpha", "ticker": "AAA.MI", "quantity": 50, "type": "stock", "avg_cost": cost.get("AAA")},
        {"name": "Beta", "ticker": "BBB.MI", "quantity": 80, "type": "etf", "avg_cost": cost.get("BBB")},
        {"name": "Gamma", "ticker": "CCC", "quantity": 30, "type": "stock"},
        {"name": "Bond", "ticker": "BTP", "quantity": 3000, "type": "bond", "proxy": "BBB.MI", "manual_price": 99.0},
    ]))


@pytest.fixture
def data():
    return make_data()


@pytest.fixture
def pf():
    return make_pf()

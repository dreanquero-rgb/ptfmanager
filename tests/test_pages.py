"""Every page draws without errors on made-up prices, including the awkward portfolios."""
import pytest
from streamlit.testing.v1 import AppTest


def show(page, kind):
    import importlib
    import sys
    from pathlib import Path

    import pandas as pd
    sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tests")]
    from conftest import make_data, make_pf

    import context
    import engine as E
    pf = {"full": lambda: make_pf(AAA=50.0), "one": lambda: make_pf().iloc[:1],
          "no price": lambda: E.clean_portfolio(pd.concat([make_pf(), pd.DataFrame([{"ticker": "NOPE", "quantity": 1}])])),
          "manual only": lambda: make_pf().iloc[3:].assign(proxy="").pipe(E.clean_portfolio)}[kind]()
    ctx = context.Context("Test", pf, lambda *a: None, "Europe/Rome", bench_ticker="BENCH.MI", hi=0.6)
    context.fill(ctx, make_data(), 5, "reconstruct", 26)
    importlib.import_module(f"views.{page}").render(ctx)


@pytest.mark.parametrize("kind", ["full", "one", "no price", "manual only"])
@pytest.mark.parametrize("page", ["overview", "holdings", "performance", "risk", "rebalance", "backtest"])
def test_page(page, kind):
    at = AppTest.from_function(show, args=(page, kind), default_timeout=120).run()
    assert not at.exception, at.exception[0].value


def test_whole_app_signs_in(monkeypatch):
    from conftest import make_data

    import engine as E
    monkeypatch.setattr(E, "download_prices", lambda t, s: make_data(names=("VWCE.MI", "SPX.MI", "ENI.MI", "AAPL")))
    at = AppTest.from_file("../streamlit_app.py", default_timeout=120)
    at.secrets["APP_PASSWORD"] = "x"
    at.run()
    assert at.text_input[0].label == "Password"
    at.text_input[0].input("wrong").run()
    at.button[0].click().run()
    assert at.error
    at.text_input[0].input("x").run()
    at.button[0].click().run()
    assert not at.exception, at.exception[0].value


def lab():
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd
    sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "tests")]
    from conftest import make_data, make_pf

    import context
    from views import strategy

    class Memory:
        def read_json(self, name):
            return {}

        def write_json(self, name, obj):
            assert obj["trials"]

    def market(start):
        d = make_data(n_days=4500, names=[f"S{i}" for i in range(40)] + ["SPY", "RSP"], beta=(1.0,) * 42)["close_eur"]
        s = d[[c for c in d if c.startswith("S") and c != "SPY"]]
        return {"adj": s, "volume": s * 0 + 1e6, "eligible": s.notna(), "reference": d[["SPY", "RSP"]],
                "coverage": pd.Series([0.5, 1.0], index=[2010, 2026])}

    def century(key):
        idx = pd.date_range("1930-01-31", "2026-10-31", freq="ME")
        rng = np.random.default_rng(1)
        m = rng.normal(0.008, 0.05, len(idx))
        return pd.DataFrame({"cash": 0.003, "market": m, "all buy": m + rng.normal(0.004, 0.02, len(idx)), "all sell": m,
                             "big buy": m + rng.normal(0, 0.02, len(idx)), "big sell": m}, idx)
    strategy.load_sp500, strategy.load_century = market, century
    strategy.render(context.Context("Test", make_pf(), lambda *a: None, "Europe/Rome", Memory(), bench_ticker="SPY"))


@pytest.mark.parametrize("button,attempts", [("Run", 1), ("Compare all strategies", 6)])
def test_strategy_page_runs_and_records(button, attempts, monkeypatch):
    from views import strategy
    for f in ("load_sp500", "load_century"):
        monkeypatch.setattr(strategy, f, getattr(strategy, f))  # restored after the test
    at = AppTest.from_function(lab, default_timeout=180).run()
    assert not at.exception, at.exception[0].value
    next(b for b in at.button if b.label == button).click().run()
    assert not at.exception, at.exception[0].value
    assert len(at.session_state["lab_log"]["trials"]) == attempts
    assert any("Rejected" in m.value for m in at.markdown)  # made-up noise must not pass
    assert any("survivorship bias left" in c.value for c in at.caption)
    next(b for b in at.button if b.label == "Run the random copies").click().run()
    assert not at.exception, at.exception[0].value
    assert any("random copies did as well" in m.value for m in at.markdown)

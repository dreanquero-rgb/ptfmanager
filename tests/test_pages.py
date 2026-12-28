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

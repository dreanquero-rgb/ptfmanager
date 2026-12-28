"""Portfolio Manager: value, risk and rebalancing of a portfolio. Entry point: sign-in, data, navigation."""
import io
from pathlib import Path

import pandas as pd
import streamlit as st

import context
import engine as E
import storage
import ui
from views import backtest, holdings, overview, performance, rebalance, risk, strategy

ui.setup("Portfolio Manager")
if not ui.signed_in("Portfolio Manager"):
    st.stop()
ROOT = Path(__file__).parent


# --------------------------------------------------------------------------- portfolio in memory
def default_portfolio() -> pd.DataFrame:
    try:
        return pd.read_csv(io.StringIO(st.secrets["PORTFOLIO_CSV"]))
    except Exception:
        return pd.read_csv(ROOT / "example_portfolio.csv")


def set_pf(df: pd.DataFrame, name: str | None = None, saved: bool = False):
    st.session_state.pf = E.clean_portfolio(df)
    st.session_state.pf_dirty = not saved
    if name is not None:
        st.session_state.pf_name = name
    st.session_state.pf_ver = st.session_state.get("pf_ver", 0) + 1  # resets the editor


@st.cache_data(ttl=1800, show_spinner=False)
def load_data(tickers: tuple, start: str) -> dict:
    return E.download_prices(list(tickers), start)


store = storage.get_store(st.secrets, ROOT)
if "pf" not in st.session_state:
    set_pf(default_portfolio(), "Default", saved=True)


# --------------------------------------------------------------------------- sidebar
@st.dialog("Delete portfolio")
def confirm_delete(name: str):
    st.write(f"**{name}** will be removed from the saved portfolios.")
    if st.button("Delete", type="primary"):
        try:
            store.delete(name)
        except Exception as e:
            st.error(str(e))
            return
        set_pf(default_portfolio(), "Default", saved=True)
        st.rerun()


def sidebar() -> dict:
    s = st.session_state
    try:
        saved, err = store.list(), None
    except Exception as e:  # invalid token or repository
        saved, err = [], str(e)
    options = ["Default"] + saved
    if s.pf_name not in options:
        options.append(s.pf_name)
    pick = st.selectbox("Portfolio", options, index=options.index(s.pf_name), key=f"pick_{s.pf_ver}")
    if pick != s.pf_name:
        try:
            set_pf(default_portfolio() if pick == "Default" else store.load(pick), pick, saved=True)
            st.rerun()
        except Exception as e:
            st.error(str(e))
    if s.get("pf_dirty"):
        st.caption(":orange[Changes not saved]")
    c1, c2 = st.columns(2)
    with c1.popover("Save", width="stretch"):
        name = st.text_input("Name", value="" if s.pf_name in ("Default", "New") else s.pf_name, key=f"save_{s.pf_ver}")
        if st.button("Save portfolio", type="primary", disabled=not name.strip()):
            try:
                s.pf_name = store.save(name, s.pf[E.PORTFOLIO_COLUMNS])
                s.pf_dirty = False
                s.pf_ver += 1
                st.rerun()
            except Exception as e:
                st.error(f"Not saved: {e}")
        st.caption(f"Saved in: {store.label}.")
    with c2.popover("More", width="stretch"):
        if st.button("New, empty", width="stretch"):
            set_pf(E.empty_portfolio(), "New")
            st.rerun()
        if st.button("Delete this one", width="stretch", disabled=s.pf_name not in saved):
            confirm_delete(s.pf_name)
    if err:
        st.error(err)
    if st.button("Update prices", icon=":material/refresh:", width="stretch"):
        load_data.clear()

    with st.expander("Model settings"):
        o = {"bench": st.text_input("Benchmark", "VWCE.MI", help="Yahoo ticker.").strip().upper(),
             "years": st.slider("Years used for the estimates", 1.0, 10.0, 5.0, 0.5),
             "rf": st.number_input("Risk-free rate", 0.0, 0.10, 0.02, 0.0025, format="%.4f"),
             "lohi": st.slider("Weight allowed per asset", 0.0, 1.0, (0.0, 0.25), 0.01)}
        o["mu"] = st.radio("Expected returns", ["historical", "implied"], captions=[
            "Past average, pulled towards the group's average", "Those that would make your current weights optimal"])
        o["shrink"] = st.slider("Pull towards the average", 0.0, 1.0, 0.5, 0.05, disabled=o["mu"] != "historical",
                                help="0 trusts each asset's past fully, 1 gives every asset the same return.")
        o["short"] = st.radio("Instruments younger than the window", ["reconstruct", "exclude"],
                              captions=["Estimate the missing years from related assets", "Leave them out"])
        o["overlap"] = st.slider("Real weeks needed to estimate", 12, 104, 26, 2, disabled=o["short"] != "reconstruct")
        o["threshold"] = st.slider("Flag moves beyond, times the usual day", 2.0, 10.0, 5.0, 0.5,
                                   help="At 2 almost every day has a flag. At 5 it is about once a week for 20 holdings.")
        o["start"] = st.selectbox("Download prices from", ["2015-01-01", "2010-01-01", "2018-01-01"])
    return o


with st.sidebar:
    opt = sidebar()

# --------------------------------------------------------------------------- data
pf = st.session_state.pf
ctx = context.Context(st.session_state.pf_name, pf, set_pf, ui.timezone(), store, rf=opt["rf"], lo=opt["lohi"][0], hi=opt["lohi"][1],
              mu_method=opt["mu"], shrink=opt["shrink"], threshold=opt["threshold"], bench_ticker=opt["bench"])
problem = None
if not pf.empty:
    tickers = (set(pf.loc[pf.proxy == "", "ticker"]) | set(pf.loc[pf.proxy != "", "proxy"])
               | set(pf.loc[pf.history_proxy != "", "history_proxy"]) | {opt["bench"]}) - {""}
    with st.spinner("Downloading prices from Yahoo Finance"):
        data = load_data(tuple(sorted(tickers)), opt["start"])
    if data["close_eur"].empty:
        load_data.clear()  # do not keep an empty answer for half an hour
        problem = "Yahoo Finance did not answer. Wait a minute, then press Update prices."
    else:
        context.fill(ctx, data, opt["years"], opt["short"], opt["overlap"])


# --------------------------------------------------------------------------- pages
def page(module):
    def show():
        if module is strategy:  # has its own prices and does not depend on the portfolio
            module.render(ctx)
        elif problem:
            st.error(problem)
        elif ctx.val is None and module is not holdings:
            st.info("This portfolio is empty. Add the first holding on the Holdings page.")
        else:
            if ctx.data and ctx.data["failed"]:
                st.warning("Yahoo has no data for " + ", ".join(ctx.data["failed"]) + ".")
            module.render(ctx)
    return show


st.navigation([
    st.Page(page(overview), title="Overview", url_path="overview", icon=":material/donut_small:", default=True),
    st.Page(page(holdings), title="Holdings", url_path="holdings", icon=":material/list_alt:"),
    st.Page(page(performance), title="Performance", url_path="performance", icon=":material/show_chart:"),
    st.Page(page(risk), title="Risk", url_path="risk", icon=":material/balance:"),
    st.Page(page(rebalance), title="Rebalance", url_path="rebalance", icon=":material/tune:"),
    st.Page(page(backtest), title="Backtest", url_path="backtest", icon=":material/history:"),
    st.Page(page(strategy), title="Strategy", url_path="strategy", icon=":material/experiment:"),
], position="top").run()

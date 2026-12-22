"""Portfolio Manager: portfolio diversification and optimisation (Markowitz and alternatives)."""
import hmac
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import engine as E
import storage
import strategy_tab

st.set_page_config(page_title="Portfolio Manager", page_icon="▪", layout="wide")
ROOT = Path(__file__).parent

# --------------------------------------------------------------------------- style
ACCENT = "#E8A33D"
COLORS = ["#E8A33D", "#4C8DD6", "#5FB49C", "#C4566A", "#8E7CC3", "#9AA5B1", "#D98C5F", "#3F6E8C"]
st.markdown("""
<style>
  *, *::before, *::after { border-radius: 0 !important; }
  [data-testid="stMetricValue"], [data-testid="stDataFrame"], td, th { font-variant-numeric: tabular-nums; }
  [data-testid="stMetricLabel"] p { text-transform: uppercase; letter-spacing: .06em; font-size: .72rem; color: #8A94A3; }
  button[data-baseweb="tab"] p { text-transform: uppercase; letter-spacing: .08em; font-size: .78rem; font-weight: 600; }
  [data-testid="stSidebar"] h2 { text-transform: uppercase; letter-spacing: .08em; font-size: .8rem; color: #8A94A3;
       border-bottom: 1px solid #252C38; padding-bottom: .35rem; margin-top: .6rem; }
  .pm-header { display:flex; justify-content:space-between; align-items:baseline; border-bottom:2px solid #E8A33D;
       padding-bottom:.4rem; margin-bottom:.6rem; }
  .pm-title { font-size:1.35rem; font-weight:600; letter-spacing:.14em; text-transform:uppercase; }
  .pm-sub { font-family:'IBM Plex Mono', monospace; font-size:.78rem; color:#8A94A3; }
  .block-container { padding-top: 2.2rem; }
</style>
""", unsafe_allow_html=True)


PCT_METRICS = ("Expected return", "Volatility", "Historical max drawdown",
               "Weekly VaR 95% (historical)", "Tracking error")


def style_fig(fig, height=None, title=None):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", size=12, color="#D7DCE2"), colorway=COLORS,
        margin=dict(l=10, r=10, t=40 if (title or fig.layout.title.text) else 10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text="", font=dict(size=11)),
        hoverlabel=dict(font_family="IBM Plex Mono"),
    )
    if title:
        fig.update_layout(title=dict(text=title.upper(), font=dict(size=12, color="#8A94A3"), x=0))
    elif fig.layout.title.text:
        fig.update_layout(title=dict(text=fig.layout.title.text.upper(), font=dict(size=12, color="#8A94A3"), x=0))
    fig.update_xaxes(gridcolor="#1C222C", zerolinecolor="#2A3240", linecolor="#2A3240", showline=True)
    fig.update_yaxes(gridcolor="#1C222C", zerolinecolor="#2A3240", linecolor="#2A3240", showline=True)
    if height:
        fig.update_layout(height=height)
    return fig


# --------------------------------------------------------------------------- access
def check_password() -> bool:
    try:
        secret = st.secrets["APP_PASSWORD"]
    except Exception:
        secret = None
    if not secret:
        st.error("Password not configured. Add `APP_PASSWORD` to the app Secrets "
                 "(Streamlit Cloud: Settings > Secrets) or to `.streamlit/secrets.toml` locally.")
        return False
    if st.session_state.get("auth_ok"):
        return True
    st.markdown('<div class="pm-header"><span class="pm-title">Portfolio Manager</span>'
                '<span class="pm-sub">restricted access</span></div>', unsafe_allow_html=True)
    with st.form("login"):
        pwd = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in"):
            if hmac.compare_digest(str(pwd), str(secret)):
                st.session_state.auth_ok = True
                st.rerun()
            st.error("Wrong password")
    return False


if not check_password():
    st.stop()


# --------------------------------------------------------------------------- portfolio
def default_portfolio() -> pd.DataFrame:
    try:
        txt = st.secrets["PORTFOLIO_CSV"]
        return pd.read_csv(io.StringIO(txt))
    except Exception:
        return pd.read_csv(ROOT / "example_portfolio.csv")


store = storage.get_store(st.secrets, ROOT)


def set_pf(df: pd.DataFrame, name: str | None = None):
    st.session_state.pf = E.clean_portfolio(df)
    if name is not None:
        st.session_state.pf_name = name
    st.session_state.pf_ver = st.session_state.get("pf_ver", 0) + 1  # resets the editor state


if "pf" not in st.session_state:
    set_pf(default_portfolio(), "Default")


def portfolio_editor(pf: pd.DataFrame):
    st.caption("Add rows at the bottom of the table (or from the search in the sidebar), then press "
               "**Apply**. `proxy`: fully replaces an instrument that is not on Yahoo (e.g. Italian BTPs). "
               "`history_proxy`: used only to reconstruct the missing history of a recent instrument "
               "(e.g. QTUM for VanEck Quantum). `manual_price`: price used for the market value; for "
               "bonds it is per 100 nominal.")
    edited = st.data_editor(
        pf[E.PORTFOLIO_COLUMNS], num_rows="dynamic", use_container_width=True, hide_index=True,
        column_config={
            "type": st.column_config.SelectboxColumn(options=E.TYPES),
            "include": st.column_config.CheckboxColumn(default=True),
            "quantity": st.column_config.NumberColumn(format="%.4f", min_value=0.0),
            "manual_price": st.column_config.NumberColumn(format="%.4f"),
        }, key=f"editor_{st.session_state.get('pf_ver', 0)}")
    b1, b2, b3 = st.columns([1, 1, 2])
    if b1.button("Apply changes", type="primary"):
        set_pf(edited)
        st.rerun()
    b2.download_button("Download CSV", pf[E.PORTFOLIO_COLUMNS].to_csv(index=False).encode(),
                       "portfolio.csv", "text/csv")
    up = b3.file_uploader("Upload a portfolio (CSV)", type="csv", label_visibility="collapsed")
    if up is not None and st.session_state.get("last_upload") != up.file_id:
        st.session_state.last_upload = up.file_id
        set_pf(pd.read_csv(up), Path(up.name).stem)
        st.rerun()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_data(tickers: tuple, start: str) -> dict:
    return E.download_prices(list(tickers), start)


def fmt_eur(x):
    return f"€{x:,.2f}"


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Portfolio")
    try:
        saved = store.list()
        store_err = None
    except Exception as e:  # invalid token or repo
        saved, store_err = [], str(e)
    options = ["Default"] + saved
    cur = st.session_state.get("pf_name", "Default")
    choice = st.selectbox("Saved portfolios", options,
                          index=options.index(cur) if cur in options else 0)
    c_load, c_new, c_del = st.columns(3)
    if c_new.button("New", use_container_width=True, help="Empty portfolio, built from scratch"):
        set_pf(E.empty_portfolio(), "New")
        st.rerun()
    if c_load.button("Load", use_container_width=True):
        try:
            df = default_portfolio() if choice == "Default" else store.load(choice)
            set_pf(df, choice)
            st.rerun()
        except storage.StoreError as e:
            st.error(str(e))
    if c_del.button("Delete", use_container_width=True, disabled=choice == "Default"):
        try:
            store.delete(choice)
            st.session_state.pf_name = "Default"
            st.toast(f"Deleted: {choice}")
            st.rerun()
        except storage.StoreError as e:
            st.error(str(e))
    new_name = st.text_input("Save as", value="" if cur in ("Default", "New") else cur,
                             placeholder="portfolio name")
    if st.button("Save current portfolio", use_container_width=True, disabled=not new_name.strip()):
        try:
            nm = store.save(new_name, st.session_state.pf[E.PORTFOLIO_COLUMNS])
            st.session_state.pf_name = nm
            st.toast(f"Saved: {nm}")
            st.rerun()
        except Exception as e:
            st.error(f"Save failed: {e}")  # includes StoreError messages
    st.caption(f"Storage: {store.label}. Loaded: **{cur}**")
    if store_err:
        st.error(store_err)

    st.header("Data")
    if st.button("Update prices", use_container_width=True, type="primary"):
        load_data.clear()
        st.session_state.pop("data_key", None)
    start = st.selectbox("Download history from", ["2015-01-01", "2018-01-01", "2010-01-01"], index=0)

    st.header("Parameters")
    years = st.slider("Estimation window (years)", 1.0, 10.0, 5.0, 0.5)
    short_mode = st.radio("Instruments with less history than the window", ["reconstruct", "exclude"],
                          help="reconstruct: the missing part is estimated by regression on the "
                               "history_proxy (if set) or on the other assets, plus resampled residuals. "
                               "The window stays long for everything. exclude: the instrument is left "
                               "out of the analysis.")
    min_overlap = st.slider("Minimum real weeks to reconstruct", 12, 104, 26, 2,
                            disabled=short_mode != "reconstruct")
    rf = st.number_input("Annual risk-free rate", 0.0, 0.10, 0.02, 0.0025, format="%.4f")
    lo, hi = st.slider("Min / max weight per asset", 0.0, 1.0, (0.0, 0.25), 0.01)
    mu_method = st.radio("Expected returns", ["historical", "implied"],
                         help="historical: historical mean shrunk towards the cross-sectional mean. "
                              "implied: equilibrium returns that make the current portfolio optimal "
                              "(Black-Litterman prior, risk aversion 3).")
    shrink = st.slider("Shrinkage of historical returns", 0.0, 1.0, 0.5, 0.05,
                       disabled=mu_method != "historical",
                       help="0 = pure historical mean (very noisy), 1 = same return for every asset.")
    bench_ticker = st.text_input("Benchmark (Yahoo ticker)", "VWCE.MI").strip().upper()

    st.header("Search ticker")
    q = st.text_input("Name, ISIN or ticker", placeholder="e.g. Ferrari, IE00BK5BQT80")
    if q:
        res = E.search_ticker(q)
        if res.empty:
            st.caption("No results")
        else:
            st.dataframe(res, hide_index=True, use_container_width=True)
            labels_ = [f"{r.ticker} · {str(r.name)[:28]} · {r.exchange}" for r in res.itertuples()]
            pick = st.selectbox("Instrument to add", range(len(res)), format_func=lambda i: labels_[i])
            qty = st.number_input("Quantity", min_value=0.0, value=1.0, step=1.0)
            if st.button("Add to portfolio", use_container_width=True):
                r = res.iloc[pick]
                row = {"name": r["name"] or r["ticker"], "ticker": r["ticker"], "quantity": qty,
                       "type": E.QUOTE_TYPE.get(str(r["type"]).upper(), "other"), "include": True}
                set_pf(pd.concat([st.session_state.pf[E.PORTFOLIO_COLUMNS], pd.DataFrame([row])],
                                 ignore_index=True))
                st.toast(f"Added {r['ticker']}")
                st.rerun()

pf = st.session_state.pf
if pf.empty:
    st.markdown(f'<div class="pm-header"><span class="pm-title">Portfolio Manager</span>'
                f'<span class="pm-sub">{st.session_state.get("pf_name", "New")} · empty</span></div>',
                unsafe_allow_html=True)
    st.info("Empty portfolio. Search for an instrument in the sidebar and press **Add to portfolio**, "
            "or type ticker and quantity in the table and press **Apply changes**. The analysis needs "
            "at least 2 instruments.")
    portfolio_editor(pf)
    st.stop()
tickers = (set(pf.loc[pf.proxy == "", "ticker"]) | set(pf.loc[pf.proxy != "", "proxy"])
           | set(pf.loc[pf.history_proxy != "", "history_proxy"]))
if bench_ticker:
    tickers.add(bench_ticker)
key = (tuple(sorted(tickers)), start)
with st.spinner("Downloading prices from Yahoo Finance..."):
    data = load_data(*key)

st.markdown(f'<div class="pm-header"><span class="pm-title">Portfolio Manager</span>'
            f'<span class="pm-sub">{st.session_state.get("pf_name", "Default")} · prices as of '
            f'{data["close_eur"].index.max():%d %b %Y} · downloaded {data["updated"]} · EUR</span></div>',
            unsafe_allow_html=True)
if data["failed"]:
    st.warning("No data from Yahoo for: " + ", ".join(data["failed"]))
if data["splits"]:
    st.info("Splits corrected automatically: " +
            "; ".join(f"{t} on {d} ({r})" for t, d, r in data["splits"]))

val = E.valuation(pf, data)
uni = E.build_universe(val, data, years, short_mode, min_overlap)
bench = None
if bench_ticker in data["adj_eur"].columns:
    bench = data["adj_eur"][bench_ticker].resample("W-FRI").last().pct_change(fill_method=None)

tab_pf, tab_div, tab_opt, tab_bt, tab_strat, tab_dati = st.tabs(
    ["Portfolio", "Diversification", "Optimisation", "Backtest", "Strategy", "Data"])

# --------------------------------------------------------------------------- portfolio tab
with tab_pf:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Market value", fmt_eur(val["value_eur"].sum()), border=True)
    c2.metric("Positions", len(val), border=True)
    c3.metric("Assets analysed", len(uni.series), border=True)
    c4.metric("Without price", int((val["price_source"] == "missing").sum()), border=True)

    st.subheader("Positions")
    portfolio_editor(pf)

    show = val[["name", "ticker", "type", "quantity", "price_eur", "price_source", "value_eur", "weight"]]
    st.dataframe(show.style.format({"price_eur": "{:,.3f}", "value_eur": "€{:,.2f}",
                                    "weight": "{:.1%}", "quantity": "{:,.2f}"}),
                 hide_index=True, use_container_width=True)
    g1, g2 = st.columns([1, 2])
    by_type = val.groupby("type", as_index=False)["weight"].sum().sort_values("weight")
    fig = px.bar(by_type, x="weight", y="type", orientation="h", text_auto=".1%")
    fig.update_traces(marker_color=ACCENT)
    fig.update_layout(xaxis_tickformat=".0%", xaxis_title="", yaxis_title="")
    g1.plotly_chart(style_fig(fig, 60 + 45 * len(by_type), "Allocation by type"), use_container_width=True)
    by_pos = val.sort_values("weight")
    fig = px.bar(by_pos, x="weight", y="name", orientation="h", color="type", text_auto=".1%")
    fig.update_layout(xaxis_tickformat=".0%", xaxis_title="", yaxis_title="")
    g2.plotly_chart(style_fig(fig, 80 + 26 * len(by_pos), "Allocation by position"), use_container_width=True)

# --------------------------------------------------------------------------- strategy tab
# independent of the portfolio analysis, so it is drawn before the checks below
with tab_strat:
    strategy_tab.render(load_data, rf, pf, style_fig, COLORS)

if len(uni.series) < 2 or len(uni.returns) < 30:
    for t in (tab_div, tab_opt, tab_bt):
        t.warning("At least 2 assets with enough data are needed. Check tickers, window and history settings.")
    st.stop()

cov = E.cov_matrix(uni.returns)
mu = E.expected_returns(uni.returns, cov, mu_method, shrink, uni.weights_now, rf)
labels = uni.names

# --------------------------------------------------------------------------- diversification tab
with tab_div:
    st.caption(f"Common window: {uni.returns.index.min():%d %b %Y} to {uni.returns.index.max():%d %b %Y}, "
               f"{len(uni.returns)} weeks, {len(uni.series)} assets. Ledoit-Wolf covariance.")
    if not uni.backfill.empty:
        st.info(f"History reconstructed for {len(uni.backfill)} recent instrument(s): missing returns are "
                "estimated by regression over the common period, without extending the observed alpha "
                "into the past. R² is in-sample: the lower it is, the less certain the reconstructed part.")
        st.dataframe(uni.backfill.style.format({"R² (common period)": "{:.2f}"}),
                     hide_index=True, use_container_width=True)
    if not uni.excluded.empty:
        with st.expander(f"{len(uni.excluded)} position(s) excluded from the analysis"):
            st.dataframe(uni.excluded, hide_index=True, use_container_width=True)
    m = E.metrics(uni.weights_now, mu, cov, uni.returns, rf, bench)
    cols = st.columns(5)
    for i, (k, v) in enumerate(m.items()):
        pct = k in PCT_METRICS
        cols[i % 5].metric(k, f"{v:.1%}" if pct else f"{v:.2f}", border=True)
    st.caption("Diversification ratio = weighted average of volatilities / portfolio volatility. "
               "Effective N risk sources = exponential of the entropy of risk contributions: how many "
               "independent sources of risk you really have.")

    rc = E.risk_contributions(uni.weights_now, cov)
    dfrc = pd.DataFrame({"asset": labels, "Weight": uni.weights_now, "Risk contribution": rc})
    dfrc = dfrc.sort_values("Risk contribution", ascending=True)
    fig = go.Figure()
    fig.add_bar(y=dfrc["asset"], x=dfrc["Weight"], name="Weight", orientation="h", marker_color="#4C8DD6")
    fig.add_bar(y=dfrc["asset"], x=dfrc["Risk contribution"], name="Risk contribution",
                orientation="h", marker_color=ACCENT)
    fig.update_layout(barmode="group", xaxis_tickformat=".0%")
    st.plotly_chart(style_fig(fig, 80 + 30 * len(labels), "Weight vs risk contribution"),
                    use_container_width=True)

    corr = uni.returns.corr()
    corr.index = corr.columns = labels
    fig = px.imshow(corr, color_continuous_scale=[[0, "#4C8DD6"], [0.5, "#121722"], [1, "#C4566A"]],
                    zmin=-1, zmax=1, text_auto=".2f", aspect="auto")
    fig.update_traces(textfont_size=10)
    st.plotly_chart(style_fig(fig, 200 + 30 * len(labels), "Correlation of weekly returns"),
                    use_container_width=True)

# --------------------------------------------------------------------------- optimisation tab
with tab_opt:
    if hi * len(uni.series) < 1 - 1e-9:
        st.error(f"With {len(uni.series)} assets the maximum weight must be at least {1/len(uni.series):.1%}.")
        st.stop()
    ports = {
        "Current": uni.weights_now,
        "Minimum variance": E.min_variance(cov, lo, hi),
        "Max Sharpe": E.max_sharpe(mu, cov, rf, lo, hi),
        "Risk parity": E.risk_parity(cov, lo, hi),
        "Max diversification": E.max_diversification(cov, lo, hi),
        "Equal weight": np.full(len(uni.series), 1 / len(uni.series)),
    }
    fr = E.frontier(mu, cov, lo, hi)
    fig = go.Figure()
    fig.add_scatter(x=fr["vol"], y=fr["ret"], mode="lines", name="Efficient frontier",
                    line=dict(color="#D7DCE2", width=1.5))
    sig = np.sqrt(np.diag(cov))
    fig.add_scatter(x=sig, y=mu, mode="markers", name="Individual assets", text=labels,
                    hovertemplate="%{text}<br>vol %{x:.1%}<br>ret %{y:.1%}<extra></extra>",
                    marker=dict(size=7, symbol="square", color="#5A6475"))
    for i, (n, w) in enumerate(ports.items()):
        fig.add_scatter(x=[np.sqrt(w @ cov @ w)], y=[w @ mu], mode="markers", name=n,
                        marker=dict(size=13, symbol="square" if n != "Current" else "x",
                                    color=COLORS[i % len(COLORS)], line=dict(width=1, color="#0B0E13")))
    fig.update_layout(xaxis_title="Annual volatility", yaxis_title="Expected annual return",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(style_fig(fig, 520, "Efficient frontier (in-sample)"), use_container_width=True)
    st.caption("⚠️ The frontier is in-sample: built on returns estimated from past data, it always "
               "looks better than what will actually happen. The honest comparison is in the Backtest tab.")

    mt = pd.DataFrame({n: E.metrics(w, mu, cov, uni.returns, rf, bench) for n, w in ports.items()}).T
    pct_cols = [c for c in mt.columns if c in PCT_METRICS]
    st.dataframe(mt.style.format({c: "{:.1%}" for c in pct_cols} |
                                 {c: "{:.2f}" for c in mt.columns if c not in pct_cols}),
                 use_container_width=True)

    target_name = st.selectbox("Target portfolio", [n for n in ports if n != "Current"], index=1)
    wt = ports[target_name]
    total = uni.values_now.sum()
    last = data["close_eur"].ffill().iloc[-1]
    direct = set(pf.loc[pf.proxy == "", "ticker"])  # units can only be computed without a proxy
    rows = []
    for i, s in enumerate(uni.series):
        delta = (wt[i] - uni.weights_now[i]) * total
        px_ = last.get(s, np.nan)
        rows.append({"asset": labels[i], "series": s, "current weight": uni.weights_now[i],
                     "target weight": wt[i], "difference €": delta,
                     "approx. units": delta / px_ if s in direct and px_ else np.nan})
    trades = pd.DataFrame(rows).sort_values("difference €")
    st.dataframe(trades.style.format({"current weight": "{:.1%}", "target weight": "{:.1%}",
                                      "difference €": "€{:,.0f}", "approx. units": "{:,.1f}"}),
                 hide_index=True, use_container_width=True)
    st.caption(f"Computed on the {fmt_eur(total)} of analysed assets. Ignores costs, capital gains tax "
               "and minimum lot sizes. Not investment advice.")

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(ports, index=labels).to_excel(xw, sheet_name="Weights")
        mt.to_excel(xw, sheet_name="Metrics")
        trades.to_excel(xw, sheet_name="Rebalancing", index=False)
        val.drop(columns=["series"]).to_excel(xw, sheet_name="Portfolio", index=False)
    st.download_button("Download Excel (weights, metrics, rebalancing)", buf.getvalue(),
                       "optimisation.xlsx")

# --------------------------------------------------------------------------- backtest tab
with tab_bt:
    st.caption("Walk-forward out-of-sample: at each rebalance the weights are estimated using only the "
               "data available up to that point, then applied to the following weeks.")
    c1, c2, c3 = st.columns(3)
    lookback = c1.slider("Estimation window (weeks)", 26, 260, 104, 13)
    reb = c2.slider("Rebalance every (weeks)", 1, 26, 4)
    cost = c3.number_input("Transaction costs (bp on turnover)", 0.0, 100.0, 10.0, 1.0)
    bt = E.walk_forward(uni.returns, uni.weights_now, lookback, reb, lo, hi, rf, mu_method, shrink, cost)
    if bt.empty:
        st.warning("History too short for this estimation window: widen the estimation window in the "
                   "sidebar or reduce the weeks above.")
    else:
        wealth = (1 + bt).cumprod() * 100
        fig = px.line(wealth)
        fig.update_traces(line=dict(width=1.6))
        fig.update_layout(yaxis_title="", xaxis_title="")
        st.plotly_chart(style_fig(fig, 460, "Value of €100 invested (out-of-sample)"),
                        use_container_width=True)
        st.dataframe(E.perf_stats(bt, rf).style.format(
            {"CAGR": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}", "Max drawdown": "{:.1%}"}),
            use_container_width=True)
        if not uni.backfill.empty:
            st.caption("Note: for instruments with reconstructed history the past is estimated using "
                       "relationships observed later, so on that stretch the backtest is not fully "
                       "out-of-sample.")
        st.caption("'Current (fixed weights)' applies today's weights to the past: it carries an implicit "
                   "look-ahead, because those weights reflect choices made knowing the history. Over "
                   "short windows the differences between strategies are often within statistical noise.")

# --------------------------------------------------------------------------- data tab
with tab_dati:
    cov_df = pd.DataFrame({
        "currency": pd.Series(data["currency"]),
        "first date": data["close_eur"].apply(lambda s: s.first_valid_index()),
        "last date": data["close_eur"].apply(lambda s: s.last_valid_index()),
        "last price EUR": data["close_eur"].ffill().iloc[-1],
    })
    st.dataframe(cov_df, use_container_width=True)
    st.download_button("Download daily prices in EUR (CSV)",
                       data["close_eur"].to_csv().encode(), "prices_eur.csv", "text/csv")
    st.download_button("Download total-return adjusted prices in EUR (CSV)",
                       data["adj_eur"].to_csv().encode(), "prices_adj_eur.csv", "text/csv")

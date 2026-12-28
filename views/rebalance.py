"""Rebalance: choose a target, see how sure it is, get the orders."""
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as A
import engine as E
import ui


@st.cache_data(show_spinner=False)
def targets(mu, cov, rf, lo, hi):
    return {m: A.target_weights(m, mu, cov, rf, lo, hi) for m in A.METHODS}


@st.cache_data(show_spinner=False)
def frontier(mu, cov, lo, hi):
    return E.frontier(mu, cov, lo, hi)


@st.cache_data(show_spinner=False)
def uncertainty(rets, method, w_now, rf, lo, hi, mu_method, shrink):
    return A.weight_uncertainty(rets, method, w_now, rf, lo, hi, mu_method, shrink)


def render(ctx):
    st.header("Rebalance")
    if ctx.risk is None:
        st.info(ctx.why_not)
        return
    uni, n = ctx.uni, len(ctx.uni.series)
    if ctx.hi * n < 1 - 1e-9:
        st.error(f"With {n} assets the maximum weight must be at least {1 / n:.0%}. Change it under Model settings.")
        return
    names = [ui.short(x) for x in uni.names]
    ports = targets(ctx.mu, ctx.cov, ctx.rf, ctx.lo, ctx.hi)

    a, b = st.columns([1, 1.5], gap="large")
    with a:
        method = st.radio("Target", list(A.METHODS), captions=list(A.METHODS.values()), key="reb_method")
    wt = ports[method]
    with b:
        fr = frontier(ctx.mu, ctx.cov, ctx.lo, ctx.hi)
        fig = go.Figure()
        fig.add_scatter(x=np.sqrt(np.diag(ctx.cov)), y=ctx.mu, mode="markers", name="Single assets", text=names,
                        marker=dict(size=8, color=ui.FAINT), hovertemplate="%{text}<br>volatility %{x:.1%}, return %{y:.1%}<extra></extra>")
        fig.add_scatter(x=fr["vol"], y=fr["ret"], mode="lines", name="Best possible mixes", line=dict(color=ui.MUTED, width=2),
                        hoverinfo="skip")
        for lab, w, col, sym in [("Today", uni.weights_now, ui.INK, "circle"), (method, wt, ui.MONEY, "diamond")]:
            fig.add_scatter(x=[np.sqrt(w @ ctx.cov @ w)], y=[w @ ctx.mu], mode="markers+text", name=lab, text=[f"<b>{lab}</b>"],
                            textposition="middle left" if lab == "Today" else "bottom right", textfont=dict(color=ui.INK, size=13),
                            marker=dict(size=14, color=col, symbol=sym, line=dict(width=2, color=ui.PAGE)),
                            hovertemplate=lab + "<br>volatility %{x:.1%}, return %{y:.1%}<extra></extra>")
        fig.update_xaxes(title="Volatility", tickformat=".0%", rangemode="tozero")
        fig.update_yaxes(title="Expected return", tickformat=".0%")
        ui.chart(fig, 400, key="reb_frontier")
    st.caption("Expected returns come from the past and are the weakest number on this page. The line shows the best mixes for "
               "that past, not for the future. The methods do not look inside funds: a world fund counts as one asset, like a single stock.")

    st.subheader("How it changes")
    now, new = (E.metrics(w, ctx.mu, ctx.cov, uni.returns, ctx.rf, ctx.bench_weekly) for w in (uni.weights_now, wt))
    c = st.columns(4)
    for col, (k, lab, p) in zip(c, [("Volatility", "Volatility", True), ("Independent bets", "Independent bets", False),
                                    ("Historical max drawdown", "Worst fall in the window", True), ("Expected return", "Expected return", True)]):
        f = (lambda z: ui.pct(z)) if p else (lambda z: f"{z:.1f}")
        col.metric(lab, f(new[k]))
        col.caption(f"Today {f(now[k])}")

    with st.expander("How sure are these weights?"):
        st.markdown("The target is recomputed on 60 versions of the past that could have happened just as well. The bar covers the "
                    "middle 80% of the answers. **Where the bar is long, the exact weight comes from noise**: getting close is as good "
                    "as hitting it.")
        if method == "Equal weight":
            st.caption("Equal weight does not depend on estimates, so there is nothing to test.")
        elif st.toggle("Run the test", key="reb_unc"):
            with st.spinner("Recomputing the target 60 times"):
                u = uncertainty(uni.returns, method, uni.weights_now, ctx.rf, ctx.lo, ctx.hi, ctx.mu_method, ctx.shrink)
            o = np.argsort(wt)
            y = [names[i] + "\u200b" * k for k, i in enumerate(o)]
            fig = go.Figure()
            fig.add_bar(y=y, x=(u["high"] - u["low"]).values[o], base=u["low"].values[o], orientation="h", name="80% of the answers",
                        marker_color="#1B4C86", hovertemplate="%{base:.1%} to %{x:.1%}<extra></extra>")
            fig.add_scatter(y=y, x=uni.weights_now[o], mode="markers", name="Today", marker=dict(size=9, color=ui.INK),
                            hovertemplate="today %{x:.1%}<extra></extra>")
            fig.add_scatter(y=y, x=wt[o], mode="markers", name="Target", marker=dict(size=10, color=ui.MONEY, symbol="diamond"),
                            hovertemplate="target %{x:.1%}<extra></extra>")
            fig.update_xaxes(tickformat=".0%")
            fig.update_yaxes(showgrid=False, tickfont=dict(color=ui.INK))
            ui.chart(fig, 80 + 26 * n, key="reb_unc_chart")
            inside = int(((uni.weights_now >= u["low"].values - 1e-9) & (uni.weights_now <= u["high"].values + 1e-9)).sum())
            st.caption(f"{inside} of your {n} current weights are already inside the range.")

    st.subheader("Orders")
    c = st.columns([1, 1, 1, 1])
    cash = c[0].number_input("New money, EUR", 0.0, value=0.0, step=500.0)
    min_trade = c[1].number_input("Skip orders below, EUR", 0.0, value=250.0, step=50.0)
    fee = c[2].number_input("Commission per order, EUR", 0.0, value=5.0, step=0.5)
    buy_only = c[3].toggle("Only buy, never sell", value=False, disabled=cash <= 0,
                           help="Spends the new money on what is below target. No sales, so no tax.")
    with st.expander("Tax rates"):
        t1, t2 = st.columns(2)
        tax = t1.number_input("Stocks and funds", 0.0, 0.5, 0.26, 0.005, format="%.3f")
        tax_b = t2.number_input("Bonds", 0.0, 0.5, 0.125, 0.005, format="%.3f",
                                help="12.5% is the Italian rate for government bonds. Corporate bonds pay 26%.")
        st.caption("Italian rates in 2026. The estimate ignores past losses you could use and the government bonds inside a fund.")
    orders, s = A.rebalance_plan(uni, ctx.val, wt, cash, buy_only and cash > 0, min_trade, fee, tax, tax_b)
    m = st.columns(5)
    m[0].metric("Orders", s["orders"])
    m[1].metric("Buy", ui.eur(s["bought"]))
    m[2].metric("Sell", ui.eur(s["sold"]))
    m[3].metric("Commissions and tax", ui.eur(s["fees"] + s["tax"]))
    m[4].metric("Cash left", ui.eur(s["cash_left"]))
    if s["tax_unknown"]:
        st.warning(f"The tax is missing for {len(s['tax_unknown'])} sales, because their average cost is not set. Add it under "
                   "Holdings, Edit. The real cost of this plan is higher than shown.", icon=":material/receipt_long:")
    act = orders[orders["amount"] != 0].sort_values("amount")
    if act.empty:
        st.success("No orders needed with these settings.")
    else:
        st.dataframe(pd.DataFrame({
            "Order": act["action"], "Asset": act["asset"], "Units": act["units"].abs(), "Amount": act["amount"].abs(),
            "Weight now": act["now"] * 100, "After": act["after"] * 100, "Target": act["target"] * 100,
            "Tax": ["" if a >= 0 else "not known" if pd.isna(t) else ui.eur(t) for a, t in zip(act["amount"], act["tax"])]}),
            hide_index=True, width="stretch", height="content", placeholder="", column_config={
                "Asset": st.column_config.TextColumn(width="large"), "Units": st.column_config.NumberColumn(format="localized"),
                "Amount": st.column_config.NumberColumn(format="euro"),
                **{k: st.column_config.NumberColumn(format="%.1f%%") for k in ("Weight now", "After", "Target")}})
    if act["units"].isna().any():
        st.caption("No units for assets valued with a manual price or a proxy: the amount is in EUR.")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        orders.drop(columns=["series"]).to_excel(xw, sheet_name="Orders", index=False)
        pd.DataFrame({"Today": uni.weights_now, **ports}, index=uni.names).to_excel(xw, sheet_name="Weights")
        pd.DataFrame({k: E.metrics(w, ctx.mu, ctx.cov, uni.returns, ctx.rf, ctx.bench_weekly)
                      for k, w in {"Today": uni.weights_now, **ports}.items()}).to_excel(xw, sheet_name="Metrics")
    st.download_button("Download the plan (Excel)", buf.getvalue(), "rebalancing.xlsx", icon=":material/download:")
    st.caption("An estimate to think with, not investment or tax advice. The app never sends orders.")

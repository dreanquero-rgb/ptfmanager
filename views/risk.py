"""Risk: how much, where it comes from, and what past crises would do today."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as A
import engine as E
import ui
from views.overview import ledger


def render(ctx):
    st.header("Risk")
    if ctx.risk is None:
        st.info(ctx.why_not)
        return
    uni = ctx.uni
    m = E.metrics(uni.weights_now, ctx.mu, ctx.cov, uni.returns, ctx.rf, ctx.bench_weekly)
    c = st.columns(5)
    c[0].metric("Volatility", ui.pct(m["Volatility"]), help="Expected yearly swing, from weekly returns.")
    c[1].metric("Bad week", ui.pct(-m["Weekly VaR 95% (historical)"]),
                help="One week in twenty was worse than this (historical VaR 95%).")
    c[2].metric("In euro", ui.eur(-m["Weekly VaR 95% (historical)"] * uni.values_now.sum()))
    c[3].metric("Independent bets", f"{m['Independent bets']:.1f}",
                help=f"You hold {len(uni.series)} assets, but many move together. They diversify as much as this many "
                     "unrelated ones would (squared diversification ratio).")
    if "Beta vs benchmark" in m:
        c[4].metric(f"Beta to {ctx.bench_ticker}", f"{m['Beta vs benchmark']:.2f}")
    st.caption(f"Estimated on {len(uni.returns)} weeks, {uni.returns.index.min():%b %Y} to {uni.returns.index.max():%b %Y}, "
               "with a Ledoit-Wolf covariance.")

    st.subheader("If it happened again")
    s, d = A.stress_tests(ctx.val, ctx.data["adj_eur"], ctx.bench_ticker)
    if s.empty:
        st.info("Not enough price history to replay past crises.")
    else:
        s = s.iloc[::-1]
        lab = [f"{n}<br><span style='color:{ui.MUTED};font-size:12px'>{a:%d %b %Y} to {b:%d %b %Y}</span>"
               for n, a, b in zip(s["scenario"], s["from"], s["to"])]
        fig = go.Figure()
        fig.add_bar(y=lab, x=s["benchmark"], orientation="h", name=ctx.bench_ticker, marker_color=ui.FAINT,
                    text=[ui.pct(x) for x in s["benchmark"]], textposition="outside", cliponaxis=False,
                    hovertemplate="%{x:.1%}<extra></extra>")
        fig.add_bar(y=lab, x=s["portfolio"], orientation="h", name="Your holdings today", marker_color=ui.RISK,
                    text=[f"<b>{ui.pct(x)}</b>, {ui.eur(e)}" for x, e in zip(s["portfolio"], s["effect"])],
                    textposition="outside", textfont_color=ui.INK, cliponaxis=False, hovertemplate="%{x:.1%}<extra></extra>")
        low = min(s["portfolio"].min(), s["benchmark"].min())
        fig.update_layout(barmode="group", bargroupgap=0.12)
        fig.update_layout(legend_traceorder="reversed")
        fig.update_xaxes(range=[low * 1.45, max(0.01, s[["portfolio", "benchmark"]].max().max() * 1.3)],
                         showticklabels=False, showgrid=False)
        fig.update_yaxes(showgrid=False, tickfont=dict(color=ui.INK))
        ui.chart(fig, 50 + 62 * len(s), key="risk_stress")
        st.caption(f"Each holding falls as it did then. Holdings that did not exist use their proxy, or their sensitivity to "
                   f"{ctx.bench_ticker}: {ui.pct(1 - s['measured'].min(), 0)} of the value at most.")
        with st.expander("Holding by holding"):
            pick = st.selectbox("Episode", list(s["scenario"])[::-1])
            x = d[d["scenario"] == pick].sort_values("effect")
            st.dataframe(pd.DataFrame({"Holding": x["asset"], "Return": x["return"] * 100, "Effect": x["effect"],
                                       "Based on": x["from"]}), hide_index=True, width="stretch",
                         column_config={"Return": st.column_config.NumberColumn(format="%+.1f%%"),
                                        "Effect": st.column_config.NumberColumn(format="euro")}, height="content")

    st.subheader("Money and risk, asset by asset")
    ledger(list(ctx.risk["asset"]), list(ctx.risk["weight"]), list(ctx.risk["risk"]))

    st.subheader("What moves together")
    corr = uni.returns.corr().values
    order = ctx.risk["weight"].values.argsort()[::-1]
    names = [ui.short(uni.names[i], 26) for i in order]
    fig = go.Figure(go.Heatmap(
        z=corr[order][:, order], x=names, y=names, zmin=-1, zmax=1, xgap=1, ygap=1, showscale=False,
        colorscale=[[0, "#2370CD"], [0.5, "#2B343E"], [1, "#C94B4C"]], texttemplate="%{z:.1f}",
        textfont=dict(size=11, color=ui.INK), hovertemplate="%{y}<br>%{x}<br>correlation %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, tickangle=-45)
    ui.chart(fig, 220 + 26 * len(names), legend=False, key="risk_corr")
    st.caption("Correlation of weekly returns. Red moves together, blue moves apart, grey is unrelated.")

    if not uni.backfill.empty or not uni.excluded.empty:
        with st.expander("Data behind these numbers"):
            if not uni.backfill.empty:
                st.markdown("**History filled in.** These instruments are younger than the estimation window. The missing "
                            "weeks are estimated from related assets, without assuming the recent extra return also held "
                            "before. A low R² means the filled part is uncertain.")
                st.dataframe(uni.backfill.style.format({"R² (common period)": "{:.2f}"}), hide_index=True, width="stretch")
            if not uni.excluded.empty:
                st.markdown("**Left out**")
                st.dataframe(uni.excluded, hide_index=True, width="stretch")

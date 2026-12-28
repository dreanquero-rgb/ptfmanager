"""Performance: how today's holdings would have behaved, against the benchmark."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as A
import ui

PCT = {"Return", "Return per year", "Volatility", "Worst fall", "Tracking error"}


def render(ctx):
    st.header("Performance")
    st.caption("Today's quantities held unchanged in the past, dividends included, before costs and tax. Today's holdings "
               "were partly chosen because they did well, so expect the future to look less good than this.")
    if len(ctx.history) < 40:
        st.info("At least two months of prices are needed.")
        return
    period = st.segmented_control("Period", ["6M", "YTD", "1Y", "3Y", "5Y", "All"], default="3Y",
                                  label_visibility="collapsed", key="perf_period") or "3Y"
    r = A.since(ctx.history, period)
    b = ctx.bench_daily.reindex(r.index).fillna(0) if ctx.bench_daily is not None else None
    rows = {"Your holdings": A.performance(r, ctx.rf, b)}
    if b is not None:
        rows[ctx.bench_ticker] = A.performance(b, ctx.rf)
    t = pd.DataFrame(rows)
    cols = st.columns(6)
    for c, k in zip(cols, ["Return", "Return per year", "Volatility", "Sharpe", "Worst fall", "Beta"]):
        x = t.at[k, "Your holdings"] if k in t.index else np.nan
        ref = t.at[k, ctx.bench_ticker] if b is not None and k in t.index else np.nan
        show = (lambda z: ui.pct(z)) if k in PCT else (lambda z: "n/a" if pd.isna(z) else f"{z:.2f}")
        c.metric(k, show(x))
        if pd.notna(ref):
            c.caption(f"{ctx.bench_ticker} {show(ref)}")

    st.subheader("Growth of €100")
    fig = go.Figure()
    if b is not None:
        fig.add_scatter(x=b.index, y=(1 + b).cumprod() * 100, name=ctx.bench_ticker, mode="lines",
                        line=dict(color=ui.FAINT, width=1.6), hovertemplate="€%{y:.0f}")
    fig.add_scatter(x=r.index, y=(1 + r).cumprod() * 100, name="Your holdings", mode="lines",
                    line=dict(color=ui.MONEY, width=2.2), hovertemplate="€%{y:.0f}")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    ui.chart(fig, 340, key="perf_growth")

    st.subheader("Falls from the previous peak")
    fig = go.Figure()
    if b is not None:
        d = A.drawdown(b)
        fig.add_scatter(x=d.index, y=d, name=ctx.bench_ticker, mode="lines", line=dict(color=ui.FAINT, width=1.4),
                        hovertemplate="%{y:.1%}")
    d = A.drawdown(r)
    fig.add_scatter(x=d.index, y=d, name="Your holdings", mode="lines", line=dict(color=ui.RISK, width=1.8),
                    fill="tozeroy", fillcolor="rgba(231,102,36,.14)", hovertemplate="%{y:.1%}")
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(showgrid=False)
    ui.chart(fig, 240, key="perf_dd")

    st.subheader("Month by month")
    m = A.monthly_table(ctx.history).tail(8)
    z = m.drop(columns="Year")
    lim = float(np.nanquantile(np.abs(z.values), 0.97)) or 0.01
    rows = list(range(len(m)))  # positions, because Plotly would read "2026" as a number
    fig = go.Figure(go.Heatmap(
        z=z.values, x=list(range(12)), y=rows, zmin=-lim, zmax=lim, showscale=False, xgap=2, ygap=2,
        colorscale=[[0, "#C94B4C"], [0.5, "#2B343E"], [1, "#2370CD"]],
        text=[["" if pd.isna(x) else ui.num(x * 100, 1) for x in row] for row in z.values],
        customdata=[[f"{c} {y}" for c in z.columns] for y in m.index],
        texttemplate="%{text}", textfont=dict(color=ui.INK, size=13), hovertemplate="%{customdata}: %{z:.1%}<extra></extra>"))
    for i, x in zip(rows, m["Year"]):
        fig.add_annotation(x=12.4, y=i, text=f"<b>{ui.pct(x, 1, True)}</b>", showarrow=False, font=dict(color=ui.INK, size=13))
    fig.update_xaxes(side="top", showgrid=False, zeroline=False, range=[-0.5, 13], tickvals=[*range(12), 12.4],
                     ticktext=[*z.columns, "Year"])
    fig.update_yaxes(range=[len(m) - 0.5, -0.5], showgrid=False, zeroline=False, tickvals=rows, ticktext=[str(y) for y in m.index])
    ui.chart(fig, 50 + 36 * len(m), legend=False, key="perf_months")
    st.caption("In percent. The first and the current year may be partial.")

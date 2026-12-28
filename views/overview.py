"""Overview: what it is worth, what changed, what deserves a look."""
import html

import plotly.graph_objects as go
import streamlit as st

import analytics as A
import ui

ICON = {"move": ("swap_vert", ui.WARN), "price": ("schedule", ui.WARN), "risk": ("balance", ui.RISK),
        "note": ("edit_note", ui.MUTED)}
TYPE_NAME = {"stock": "Stocks", "etf": "Funds (ETF)", "bond": "Bonds", "other": "Other"}
TYPE_COLOR = {"etf": "#338CED", "stock": "#84B9F3", "bond": "#1B64BE", "other": "#5C6874"}


def header(ctx):
    v = ctx.val
    total, day = v["value_eur"].sum(), v["day_eur"].sum(min_count=1)
    moved = v["day_ret"].notna().sum()
    line = ""
    if moved:
        cls = "pm-up" if day >= 0 else "pm-down"
        rest = "" if moved == len(v) else f" <span style='color:{ui.MUTED}'>from {moved} of {len(v)} holdings</span>"
        line = (f"<div class='pm-change'><span class='{cls}'>{ui.eur_change(day)} ({ui.pct(day / (total - day), 2, True)})"
                f"</span> in the last session{rest}</div>")
    y = v[v["time_exact"]]
    last = f"Latest price {ui.when(y['price_time'].max(), True, ctx.tz)}" if not y.empty else "No live prices"
    st.html(f"<div class='pm-head'><div><div class='pm-name'>{html.escape(ctx.name)}</div>"
            f"<div class='pm-value'>{ui.eur(total)}</div>{line}</div>"
            f"<div class='pm-side'>{last}<br>Downloaded {ctx.data['downloaded'].tz_convert(ctx.tz):%d %b %H:%M}, "
            "Yahoo Finance</div></div>")


def ledger(names, weight, risk):
    """The same holdings read twice from a common spine: money to the left, risk to the right."""
    top = max(max(weight), max(risk)) or 1
    rows = "".join(
        f"<div class='pm-row' title='{html.escape(names[i], quote=True)}'><span class='n'>{html.escape(names[i])}</span>"
        f"<span class='l'><i style='--w:{max(weight[i], 0) / top:.4f}'></i>{ui.pct(weight[i])}</span>"
        f"<span class='r'><i style='--w:{max(risk[i], 0) / top:.4f}'></i>{ui.pct(risk[i])}</span></div>"
        for i in sorted(range(len(names)), key=lambda i: -weight[i]))
    st.html("<div class='pm-ledger'><div class='pm-row h'><span class='n'></span><span class='l'>Share of the money</span>"
            f"<span class='r'>Share of the risk</span></div>{rows}</div>")


def performance_chart(ctx):
    r = ctx.history
    if r.empty:
        st.info("No price history for these holdings yet.")
        return
    c1, c2 = st.columns([1.05, 1], vertical_alignment="center")
    period = c1.segmented_control("Period", ["1M", "6M", "YTD", "1Y", "3Y", "5Y"], default="1Y",
                                  label_visibility="collapsed", key="ov_period") or "1Y"
    r = A.since(r, period)
    w = (1 + r).cumprod() - 1
    ref = ""
    if ctx.bench_daily is not None:
        rb = (1 + ctx.bench_daily.reindex(r.index).fillna(0)).prod() - 1
        ref = f" against {ui.pct(rb, 1, True)}"
    c2.markdown(f"**{ui.pct(w.iloc[-1], 1, True)}**{ref}", text_alignment="right")
    fig = go.Figure()
    if ctx.bench_daily is not None:
        b = (1 + ctx.bench_daily.reindex(r.index).fillna(0)).cumprod() - 1
        fig.add_scatter(x=b.index, y=b, name=ctx.bench_ticker, mode="lines", line=dict(color=ui.FAINT, width=1.6),
                        hovertemplate="%{y:+.1%}")
    fig.add_scatter(x=w.index, y=w, name="Your holdings", mode="lines", line=dict(color=ui.MONEY, width=2.2),
                    hovertemplate="%{y:+.1%}")
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(showgrid=False)
    ui.chart(fig, 330, key="ov_perf")
    st.caption("Today's quantities at past prices, dividends included. It is not your track record, because the app "
               "does not know when you bought and sold.")


def split(ctx):
    v = ctx.val.groupby("type")["value_eur"].sum().sort_values(ascending=False)
    v = v[v > 0]
    tot = v.sum()
    bars = "".join(f"<div style='flex:{x / tot:.4f};background:{TYPE_COLOR[t]}' title='{TYPE_NAME[t]}'></div>"
                   for t, x in v.items())
    key = "".join(f"<span><i style='background:{TYPE_COLOR[t]}'></i>{TYPE_NAME[t]} {ui.pct(x / tot)} "
                  f"<em>{ui.eur(x)}</em></span>" for t, x in v.items())
    st.html(f"<div class='pm-split'>{bars}</div><div class='pm-key'>{key}</div>")


def render(ctx):
    header(ctx)
    left, right = st.columns([1.75, 1], gap="large")
    with left:
        performance_chart(ctx)
    with right:
        st.subheader("Worth a look")
        items = A.attention(ctx.val, ctx.moves, ctx.risk, ctx.threshold, ctx.hi)
        if items:
            st.html("".join(
                f"<div class='pm-item'><span class='ico' style='color:{ICON[i['kind']][1]}'>{ICON[i['kind']][0]}</span>"
                f"<b>{html.escape(i['title'])}</b><span class='d'>{html.escape(i['detail'])}</span></div>" for i in items[:7]))
            if len(items) > 7:
                st.caption(f"And {len(items) - 7} more, lower priority.")
        if not any(i["kind"] == "move" for i in items):
            st.caption(f"No unusual moves: nothing went beyond {ctx.threshold:g} times its usual day, net of the market.")

    if ctx.risk is not None:
        st.subheader("Where the money is, where the risk is")
        st.caption("A bar longer on the right means the holding shakes the portfolio more than its size suggests.")
        ledger(list(ctx.risk["asset"]), list(ctx.risk["weight"]), list(ctx.risk["risk"]))
    st.subheader("By type")
    split(ctx)

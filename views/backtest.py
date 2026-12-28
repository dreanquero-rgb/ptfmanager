"""Backtest: would following a method have paid, and is the difference more than luck?"""
import plotly.graph_objects as go
import streamlit as st

import analytics as A
import engine as E
import ui

REF = "Equal weight"


@st.cache_data(show_spinner=False)
def walk(rets, w_now, lookback, reb, lo, hi, rf, mu_method, shrink, cost):
    return E.walk_forward(rets, w_now, lookback, reb, lo, hi, rf, mu_method, shrink, cost)


@st.cache_data(show_spinner=False)
def compare(bt, rf):
    return A.compare_with(bt, REF, rf)


def verdict(row, double) -> tuple[str, str]:
    """One plain sentence. "Better" needs every check: significant, both halves, costs doubled."""
    d = row["difference"]
    if row["p"] < 0.05 and d > 0 and row["first half"] > 0 and row["second half"] > 0 and double > 0:
        return "Better", ui.UP
    if row["p"] < 0.05 and d < 0:
        return "Worse", ui.DOWN
    return "No clear difference", ui.MUTED


def render(ctx):
    st.header("Backtest")
    st.caption("Every few weeks each method picks its weights using only the prices known at that moment, then lives with them. "
               "Assets are the ones you hold today.")
    if ctx.risk is None:
        st.info(ctx.why_not)
        return
    c = st.columns(3)
    look = c[0].slider("Weeks used to estimate", 26, 260, 104, 13)
    reb = c[1].slider("Weeks between rebalances", 1, 26, 4)
    cost = c[2].number_input("Trading cost, basis points", 0.0, 100.0, 10.0, 1.0, help="On the amount traded. 10 = 0.10%.")
    uni = ctx.uni
    args = (uni.returns, uni.weights_now, look, reb, ctx.lo, ctx.hi, ctx.rf, ctx.mu_method, ctx.shrink)
    with st.spinner("Running the backtest"):
        bt = walk(*args, cost)
        if len(bt) < 60:
            st.warning("Fewer than 60 weeks left to test. Use fewer weeks to estimate, or a longer window under Model settings.")
            return
        cmp_, dbl = compare(bt, ctx.rf), compare(walk(*args, cost * 2), ctx.rf)

    fig = go.Figure()
    w = (1 + bt).cumprod() * 100
    for k in ["Equal weight", "Minimum variance", "Max Sharpe", "Risk parity", "Current (fixed weights)"]:
        fig.add_scatter(x=w.index, y=w[k], name=k, mode="lines", hovertemplate="€%{y:.0f}",
                        line=dict(color=ui.METHOD[k], width=2, dash="dot" if k == REF else None))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    st.subheader(f"€100 from {bt.index[0]:%b %Y}, after costs")
    ui.chart(fig, 420, key="bt_chart")
    st.dataframe(E.perf_stats(bt, ctx.rf).style.format({"CAGR": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}",
                                                         "Max drawdown": "{:.1%}"}), width="stretch",
                 column_config={"CAGR": "Return per year", "Max drawdown": "Worst fall"})

    st.subheader("Is it more than luck?")
    st.markdown(f"Each method against **{REF.lower()}**, on the Sharpe ratio. To count as better it must pass every check: "
                "a difference too large for chance, present in both halves of the period, and still there with double costs.")
    rows = ""
    for k, r in cmp_.iterrows():
        word, col = verdict(r, dbl.at[k, "difference"])
        luck = "over 99%" if r["p"] > 0.99 else f"{r['p']:.0%}"
        rows += (f"<tr><td>{k}</td><td style='color:{col};font-weight:600'>{word}</td><td>{ui.num(r['difference'])}</td>"
                 f"<td>{ui.num(r['low'])} to {ui.num(r['high'])}</td><td>{luck}</td><td>{ui.num(r['first half'])}</td>"
                 f"<td>{ui.num(r['second half'])}</td><td>{ui.num(dbl.at[k, 'difference'])}</td></tr>")
    st.html(f"""<style>.pm-t{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
      .pm-t th{{text-align:left;color:{ui.MUTED};font-weight:500;font-size:.88rem;padding:.4rem .8rem .5rem 0;vertical-align:bottom}}
      .pm-t td{{padding:.6rem .8rem .6rem 0;border-top:1px solid {ui.LINE}}} .pm-w{{overflow-x:auto}}</style>
      <div class='pm-w'><table class='pm-t'><tr><th>Method</th><th>Verdict</th><th>Sharpe difference</th><th>90% range</th>
      <th>Chance of seeing this by luck</th><th>First half</th><th>Second half</th><th>Double costs</th></tr>{rows}</table></div>""")
    yrs = len(bt) / 52
    st.caption(f"{yrs:.1f} years of weekly returns, block bootstrap, probabilities corrected for the number of methods compared. With so "
               "little history only very large differences can be told apart from luck: no clear difference does not mean equal.")
    st.caption("\"Current\" applies today's weights to the past, so it already knows which holdings did well. Read it as a description, "
               "not as a method you could have followed."
               + (" Some recent instruments have an estimated past, which makes that stretch less reliable." if not uni.backfill.empty else ""))

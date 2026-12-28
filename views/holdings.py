"""Holdings: the list, with price source and time, and everything needed to change it."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import engine as E
import ui


def editor(ctx):
    st.caption("Change any cell, add rows at the bottom, then press **Apply changes**. Hover over a column title to see "
               "what it is for.")
    edited = st.data_editor(
        ctx.pf[E.PORTFOLIO_COLUMNS], num_rows="dynamic", width="stretch", hide_index=True,
        column_config={
            "name": st.column_config.TextColumn("Name", width="medium"),
            "ticker": st.column_config.TextColumn("Ticker", help="As written on Yahoo Finance, for example ENI.MI."),
            "quantity": st.column_config.NumberColumn("Quantity", format="%.4g", min_value=0.0,
                                                      help="Bonds: nominal amount."),
            "type": st.column_config.SelectboxColumn("Type", options=E.TYPES),
            "avg_cost": st.column_config.NumberColumn("Average cost", format="%.4f", min_value=0.0,
                                                      help="What you paid on average, in EUR per unit (bonds: per 100 "
                                                           "nominal). Needed for gains and for the tax estimate."),
            "proxy": st.column_config.TextColumn("Proxy", help="Ticker that stands in for the whole price history when "
                                                               "the instrument is not on Yahoo, like Italian BTPs."),
            "history_proxy": st.column_config.TextColumn("History proxy", help="Ticker used only for the years before a "
                                                                               "recent fund existed."),
            "manual_price": st.column_config.NumberColumn("Manual price", format="%.4f",
                                                          help="Used instead of Yahoo. Bonds: per 100 nominal."),
            "include": st.column_config.CheckboxColumn("Analyse", default=True,
                                                       help="Off: counted in the value, left out of the analysis."),
        }, key=f"editor_{st.session_state.get('pf_ver', 0)}")
    if st.button("Apply changes", type="primary"):
        ctx.set_pf(edited)
        st.rerun()


def add(ctx):
    q = st.text_input("Search by name, ISIN or ticker", placeholder="Ferrari, IE00BK5BQT80, ENEL.MI")
    if not q:
        return
    res = E.search_ticker(q)
    if res.empty:
        st.info("Nothing found on Yahoo. Try the ISIN, or add the row by hand under Edit.")
        return
    c1, c2, c3 = st.columns([3, 1, 1])
    pick = c1.selectbox("Result", range(len(res)),
                        format_func=lambda i: f"{res.ticker[i]}, {str(res.name[i])[:46]} ({res.exchange[i]})")
    qty = c2.number_input("Quantity", min_value=0.0, value=1.0, step=1.0)
    cost = c3.number_input("Average cost, EUR", min_value=0.0, value=None, placeholder="optional")
    if st.button("Add to portfolio", type="primary"):
        r = res.iloc[pick]
        row = {"name": r["name"] or r["ticker"], "ticker": r["ticker"], "quantity": qty, "avg_cost": cost,
               "type": E.QUOTE_TYPE.get(str(r["type"]).upper(), "other"), "include": True}
        ctx.set_pf(pd.concat([ctx.pf[E.PORTFOLIO_COLUMNS], pd.DataFrame([row])], ignore_index=True))
        st.toast(f"Added {r['ticker']}")
        st.rerun()


def files(ctx):
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Import**")
        up = st.file_uploader("Portfolio (CSV)", type="csv")
        if up is not None and st.session_state.get("last_upload") != up.file_id:
            st.session_state.last_upload = up.file_id
            ctx.set_pf(pd.read_csv(up), Path(up.name).stem)
            st.rerun()
    with c2:
        st.markdown("**Export**")
        st.download_button("Portfolio (CSV)", ctx.pf[E.PORTFOLIO_COLUMNS].to_csv(index=False).encode(),
                           "portfolio.csv", "text/csv", width="stretch")
        if ctx.data is not None:
            st.download_button("Daily prices in EUR (CSV)", ctx.data["close_eur"].to_csv().encode(), "prices_eur.csv",
                               "text/csv", width="stretch")
            st.download_button("Daily prices in EUR, dividends included (CSV)", ctx.data["adj_eur"].to_csv().encode(),
                               "prices_adj_eur.csv", "text/csv", width="stretch")


def table(ctx):
    v = ctx.val.sort_values("value_eur", ascending=False)
    has_cost = v["avg_cost"].notna().any()
    if has_cost:
        k = v[v["avg_cost"].notna()]
        gain, cost = k["gain_eur"].sum(), (k["value_eur"] - k["gain_eur"]).sum()
        c = st.columns(4)
        c[0].metric("Value", ui.eur(v["value_eur"].sum()))
        c[1].metric("Gain since purchase", ui.eur_change(gain), help="Holdings with an average cost, before tax.")
        c[2].metric("Gain, %", ui.pct(gain / cost if cost else np.nan, 1, True))
        c[3].metric("Holdings with a cost", f"{len(k)} of {len(v)}")
    adj = ctx.data["adj_eur"]
    year = adj[adj.index > adj.index.max() - pd.DateOffset(years=1)].ffill()

    def spark(s):
        if s not in year.columns:
            return None
        x = year[s].dropna()
        return (x / x.iloc[0] * 100).iloc[::5].round(1).tolist() if len(x) > 10 else None

    src = np.where(v["price_source"] == "manual", "Typed by you",
                   np.where(v["price_source"] == "missing", "Missing",
                            [f"Yahoo, {ui.when(t, e, ctx.tz)}" for t, e in zip(v["price_time"], v["time_exact"])]))
    t = pd.DataFrame({"Name": v["name"], "Ticker": v["ticker"], "Quantity": v["quantity"], "Price": v["price_eur"],
                      "Source and time": src, "Day": v["day_ret"] * 100, "Value": v["value_eur"], "Weight": v["weight"] * 100,
                      "Last year": [spark(s) for s in v["series"]]})
    if has_cost:
        t.insert(8, "Gain", v["gain_eur"].values)
        t.insert(9, "Gain %", v["gain_pct"].values * 100)
    st.dataframe(t, hide_index=True, width="stretch", height="content", placeholder="", column_config={
        "Name": st.column_config.TextColumn(width=235),
        "Quantity": st.column_config.NumberColumn(format="localized"),
        "Price": st.column_config.NumberColumn("Price, EUR", format="%.3f", help="Bonds: per 100 nominal."),
        "Day": st.column_config.NumberColumn("Day", format="%+.2f%%",
                                             help="Against the previous close. Empty when the price is not from the latest session."),
        "Value": st.column_config.NumberColumn(format="euro"),
        "Weight": st.column_config.ProgressColumn(width=135, format="%.1f%%", min_value=0, max_value=max(float(t["Weight"].max()), 1.0)),
        "Gain": st.column_config.NumberColumn(format="euro"), "Gain %": st.column_config.NumberColumn(format="%+.1f%%"),
        "Last year": st.column_config.LineChartColumn(width=110, help="Total return in EUR. For instruments with a proxy, the proxy."),
    })
    if not has_cost:
        st.caption("Add the average cost under Edit to see gains here and a tax estimate on the Rebalance page.")
    if ctx.data["splits"]:
        st.caption("Splits that Yahoo missed and the app corrected: "
                   + "; ".join(f"{t} on {d} ({r})" for t, d, r in ctx.data["splits"]) + ".")


def render(ctx):
    st.header("Holdings")
    if ctx.val is None:
        st.info("This portfolio is empty. Search for an instrument to add the first holding.")
        add(ctx)
        with st.expander("Type the holdings by hand"):
            editor(ctx)
        with st.expander("Import a file"):
            files(ctx)
        return
    a, b, c, d = st.tabs(["List", "Edit", "Add", "Import and export"])
    with a:
        table(ctx)
    with b:
        editor(ctx)
    with c:
        add(ctx)
    with d:
        files(ctx)

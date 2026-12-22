"""Strategy tab: library of strategies to backtest on daily data, with honest out-of-sample checks."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import strategies as S

US_LARGE = ("AAPL MSFT AMZN GOOGL META NVDA AVGO ORCL CSCO INTC IBM ADBE CRM TXN QCOM AMD "
            "JPM BAC WFC C GS MS AXP BLK V MA "
            "JNJ PFE MRK LLY UNH ABT TMO AMGN BMY MDT "
            "XOM CVX COP SLB "
            "PG KO PEP WMT COST HD LOW MCD NKE SBUX TGT "
            "DIS NFLX CMCSA T VZ "
            "CAT DE HON GE BA MMM UPS LMT RTX "
            "NEE DUK SO LIN").split()
EU_LARGE = ("ASML.AS SAP.DE MC.PA OR.PA SIE.DE TTE.PA SAN.PA ALV.DE AIR.PA SU.PA BNP.PA DTE.DE "
            "ENEL.MI ISP.MI UCG.MI ENI.MI RACE.MI G.MI IBE.MC ITX.MC SAN.MC BBVA.MC "
            "AI.PA CS.PA BAS.DE BAYN.DE BMW.DE MBG.DE ADS.DE MUV2.DE DB1.DE IFX.DE "
            "DG.PA EL.PA RMS.PA KER.PA SAF.PA ABI.BR INGA.AS AD.AS PHIA.AS "
            "NOVO-B.CO NESN.SW ROG.SW NOVN.SW").split()

PCT = ["CAGR", "Volatility", "Max drawdown", "Positive months"]


def _fmt(df: pd.DataFrame):
    f = {c: "{:.1%}" for c in PCT if c in df.columns}
    f |= {c: "{:.2f}" for c in df.columns if c not in PCT}
    return df.style.format(f, na_rep="")


def _config_key(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, default=str)


def _log_trial(cfg: dict, sr_daily: float):
    log = st.session_state.setdefault("strategy_trials", {})
    log[_config_key(cfg)] = {**cfg, "SR edge (daily)": sr_daily}


def _trial_srs() -> list[float]:
    log = st.session_state.get("strategy_trials", {})
    return [v["SR edge (daily)"] for v in log.values() if np.isfinite(v["SR edge (daily)"])]


def _split(r: pd.Series, cut: pd.Timestamp | None):
    if cut is None:
        return r, r.iloc[0:0]
    return r[r.index <= cut], r[r.index > cut]


def render(load_data, rf: float, pf: pd.DataFrame, style_fig, colors: list[str]):
    st.caption("Backtests of published strategies on daily Yahoo prices, converted to EUR. Signals use "
               "only data available before the trade. The universe is today's list of tickers, so "
               "companies that failed or were delisted are missing (survivorship bias): results on "
               "large caps are flattered, especially for momentum and low volatility.")

    with st.expander(f"Strategies that cannot be tested with Yahoo data ({len(S.NOT_TESTABLE)})"):
        for s in S.NOT_TESTABLE:
            st.markdown(f"**{s['name']}** · {s['reference']}  \n{s['idea']}  \n*Data needed:* {s['data']}")

    # ------------------------------------------------------------------ choice of strategy
    c1, c2 = st.columns([1, 2])
    key = c1.selectbox("Strategy", list(S.LIBRARY), format_func=lambda k: S.LIBRARY[k].name)
    strat = S.LIBRARY[key]
    c2.markdown(f"**{strat.name}** · {strat.reference}  \n{strat.idea}"
                + (f"  \n*Caveat:* {strat.caveat}" if strat.caveat else ""))

    with st.form(f"strategy_form_{key}"):
        st.markdown("**Universe**")
        u1, u2 = st.columns([1, 2])
        uni_choice = u1.radio("Universe", ["US large caps", "Europe large caps", "Current portfolio", "Custom"],
                              label_visibility="collapsed")
        custom = u2.text_area("Custom tickers (Yahoo, separated by spaces or commas)",
                              placeholder="AAPL MSFT ENEL.MI ...", height=90)
        start = u2.selectbox("Prices from", ["2010-01-01", "2015-01-01", "2005-01-01"])

        st.markdown("**Signal**")
        pcols = st.columns(max(len(strat.params), 1))
        params = {}
        for (pk, p), col in zip(strat.params.items(), pcols):
            if isinstance(p.default, float) and p.step < 1:
                params[pk] = col.slider(p.label, float(p.lo), float(p.hi), float(p.default), float(p.step), help=p.help)
            else:
                params[pk] = col.slider(p.label, int(p.lo), int(p.hi), int(p.default), int(p.step), help=p.help)

        st.markdown("**Portfolio**")
        a1, a2, a3, a4 = st.columns(4)
        side = a1.radio("Positions", ["long-only", "long-short"],
                        help="long-only: compared with the equal-weight universe. long-short: winners minus "
                             "losers, dollar neutral, returns in excess of cash.")
        q = a2.slider("Share of assets per leg", 0.05, 0.5, 0.2, 0.05, disabled=strat.kind == "ts")
        min_names = a2.number_input("Minimum assets per leg", 1, 20, 3, disabled=strat.kind == "ts")
        weighting = a3.radio("Weights", ["equal", "inverse vol"])
        rebalance = a4.slider("Rebalance every (trading days)", 1, 63, 21)
        b1, b2, b3 = st.columns(3)
        lag = b1.slider("Execution lag (days)", 0, 5, 1,
                        help="1 = the signal computed at today's close is traded at tomorrow's close. "
                             "0 assumes you trade on the same close that produced the signal.")
        cost = b2.number_input("Costs (bp per unit traded)", 0.0, 100.0, 10.0, 1.0)
        holdout = b3.slider("Hold-out: last years kept aside", 0.0, 5.0, 3.0, 0.5,
                            help="Tune on the earlier years only. Look at the hold-out once, at the end.")
        go_one, go_all = st.columns(2)
        run_one = go_one.form_submit_button("Run backtest", type="primary", width="stretch")
        run_all = go_all.form_submit_button("Compare all strategies (default settings)", width="stretch")

    if run_one or run_all:
        if uni_choice == "US large caps":
            tickers = US_LARGE
        elif uni_choice == "Europe large caps":
            tickers = EU_LARGE
        elif uni_choice == "Current portfolio":
            tickers = sorted(set(np.where(pf["proxy"] != "", pf["proxy"], pf["ticker"])))
        else:
            tickers = [t.strip().upper() for t in custom.replace(",", " ").split() if t.strip()]
        if len(tickers) < 2:
            st.warning("At least 2 tickers are needed.")
            return
        with st.spinner(f"Downloading {len(tickers)} tickers..."):
            data = load_data(tuple(sorted(set(tickers))), start)
        px, vol, rets = S.prepare(data["adj_eur"], data.get("volume"))
        if data["failed"]:
            st.warning("No data from Yahoo for: " + ", ".join(data["failed"]))
        common = dict(side=side, q=q, min_names=int(min_names), weighting=weighting, rebalance=rebalance,
                      lag=lag, cost_bp=cost, rf=rf)
        cut = px.index.max() - pd.DateOffset(years=holdout) if holdout > 0 else None
        runs = {}
        todo = list(S.LIBRARY) if run_all else [key]
        for k in todo:
            s = S.LIBRARY[k]
            p = {pk: pp.default for pk, pp in s.params.items()} if run_all else params
            try:
                res = S.run(s, px, vol, rets, p, **common)
            except ValueError as e:
                st.warning(f"{s.name}: {e}")
                continue
            cfg = {"strategy": s.name, "params": p, "universe": uni_choice if uni_choice != "Custom"
                   else ",".join(sorted(tickers)), "from": start, **{k2: v for k2, v in common.items() if k2 != "rf"}}
            _log_trial(cfg, S.daily_sharpe(_split(res.edge, cut)[0]))
            runs[s.name] = res
        st.session_state.strategy_last = {"runs": runs, "cut": cut, "side": side, "rf": rf,
                                          "n_assets": px.shape[1], "universe": uni_choice}

    last = st.session_state.get("strategy_last")
    if not last or not last["runs"]:
        return
    _results(last, style_fig, colors)


def _results(last: dict, style_fig, colors):
    runs, cut, side, rf = last["runs"], last["cut"], last["side"], last["rf"]
    excess = side == "long-only"
    st.divider()
    show_ho = False
    if cut is not None:
        show_ho = st.checkbox(f"Show hold-out results (after {cut:%d %b %Y})", value=False,
                              help="Every look at the hold-out turns it into in-sample. Keep it closed while "
                                   "tuning and open it once for the final settings.")
    period = "full period" if cut is None or show_ho else f"in-sample, until {cut:%d %b %Y}"
    st.markdown(f"**Results** · {last['universe']}, {last['n_assets']} assets with data · {period}")

    first = next(iter(runs.values()))
    rows = {}
    for name, res in runs.items():
        rows[name] = S.stats(_split(res.returns, cut)[0], rf, excess)
    rows["Equal weight universe (benchmark)"] = S.stats(_split(first.bench, cut)[0], rf, True)
    st.dataframe(_fmt(pd.DataFrame(rows).T.drop(columns="Years", errors="ignore")), width="stretch")

    edge_label = "edge vs equal weight" if excess else "long-short return"
    erows, drows = {}, {}
    trials = _trial_srs()
    for name, res in runs.items():
        e_is, e_ho = _split(res.edge, cut)
        st_is = S.stats(e_is, 0.0, False)
        tv = res.turnover[res.turnover.index <= cut] if cut is not None else res.turnover
        years = st_is.get("Years", np.nan)
        erows[name] = {"Edge per year": e_is.mean() * S.DAYS, "Edge vol": st_is.get("Volatility"),
                       "Information ratio": st_is.get("Sharpe"), "t-stat (monthly)": st_is.get("t-stat (monthly)"),
                       "Turnover per year": tv.sum() / years if years else np.nan,
                       "Avg positions": res.names.mean(), "Skipped rebalances": res.skipped}
        drows[name] = S.deflated_sharpe(e_is, trials)
        if show_ho and len(e_ho) > 20:
            h = S.stats(e_ho, 0.0, False)
            erows[name] |= {"Hold-out edge per year": e_ho.mean() * S.DAYS, "Hold-out IR": h.get("Sharpe")}
    st.markdown(f"**The {edge_label}**, in-sample")
    ed = pd.DataFrame(erows).T
    st.dataframe(ed.style.format({"Edge per year": "{:.1%}", "Edge vol": "{:.1%}", "Hold-out edge per year": "{:.1%}",
                                  "Turnover per year": "{:.1f}x", "Avg positions": "{:.1f}",
                                  "Skipped rebalances": "{:.0f}"} |
                                 {c: "{:.2f}" for c in ("Information ratio", "t-stat (monthly)", "Hold-out IR")},
                                 na_rep=""), width="stretch")
    st.caption("Information ratio = annualised edge / its volatility. A t-stat below 2 is compatible with "
               "luck; with many strategies tried, Harvey, Liu & Zhu (2016) suggest 3.")

    dd = pd.DataFrame(drows).T
    if not dd.empty:
        st.markdown("**Deflated Sharpe Ratio** of the edge (Bailey & López de Prado 2014)")
        st.dataframe(dd.style.format({"PSR (SR > 0)": "{:.0%}", "DSR": "{:.0%}", "Trials": "{:.0f}",
                                      "SR expected from luck (ann.)": "{:.2f}"}, na_rep=""),
                     width="stretch")
        st.caption("PSR: probability that the true Sharpe of the edge is above zero, given its length, skew "
                   "and fat tails. DSR: the same against the best Sharpe you would expect by luck after the "
                   f"{len(trials)} different configuration(s) run in this session. Above 95% is a strong "
                   "result; trials from earlier sessions are not counted, so the real number is higher.")

    # wealth chart
    fig = go.Figure()
    for i, (name, res) in enumerate(runs.items()):
        r = res.returns if show_ho or cut is None else _split(res.returns, cut)[0]
        fig.add_scatter(x=r.index, y=(1 + r).cumprod() * 100, name=name, mode="lines",
                        line=dict(width=1.6, color=colors[i % len(colors)]))
    b = first.bench if show_ho or cut is None else _split(first.bench, cut)[0]
    fig.add_scatter(x=b.index, y=(1 + b).cumprod() * 100, name="Equal weight universe", mode="lines",
                    line=dict(width=1.4, color="#9AA5B1", dash="dot"))
    if show_ho and cut is not None:
        fig.add_vrect(x0=cut, x1=b.index.max(), fillcolor="#E8A33D", opacity=0.07, line_width=0,
                      annotation_text="hold-out", annotation_position="top left")
    fig.update_layout(yaxis_type="log", yaxis_title="", xaxis_title="")
    st.plotly_chart(style_fig(fig, 440, "Value of €100 (log scale, after costs)"), width="stretch")

    # yearly edge
    ye = {}
    for name, res in runs.items():
        e = res.edge if show_ho or cut is None else _split(res.edge, cut)[0]
        ye[name] = e.groupby(e.index.year).apply(lambda x: (1 + x).prod() - 1)
    ye = pd.DataFrame(ye)
    if not ye.empty:
        fig = go.Figure()
        for i, c in enumerate(ye.columns):
            fig.add_bar(x=ye.index.astype(str), y=ye[c], name=c, marker_color=colors[i % len(colors)])
        fig.update_layout(barmode="group", yaxis_tickformat=".0%", xaxis_title="", yaxis_title="")
        st.plotly_chart(style_fig(fig, 320, f"Yearly {edge_label}"), width="stretch")
        st.caption("A strategy that earns its edge in one or two years only is fragile, whatever its average.")

    if len(runs) == 1:
        res = first
        with st.expander("Latest positions"):
            if not res.weights.empty:
                w = res.weights.iloc[-1]
                w = w[w.abs() > 1e-9].sort_values(ascending=False)
                st.caption(f"After the rebalance of {res.weights.index[-1]:%d %b %Y}")
                st.dataframe(w.rename("weight").to_frame().style.format("{:.1%}"), width="stretch")

    log = st.session_state.get("strategy_trials", {})
    with st.expander(f"Trials in this session ({len(log)})"):
        if log:
            t = pd.DataFrame(log.values())
            t["SR edge (ann.)"] = t.pop("SR edge (daily)") * np.sqrt(S.DAYS)
            t["params"] = t["params"].apply(lambda d: ", ".join(f"{k}={v}" for k, v in d.items()))
            st.dataframe(t, hide_index=True, width="stretch")
        if st.button("Reset trial count"):
            st.session_state.strategy_trials = {}
            st.rerun()

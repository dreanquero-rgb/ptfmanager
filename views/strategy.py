"""Strategy: published strategies tested on daily prices, with a permanent record of every attempt."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine as E
import strategies as S
import ui

LOG = "strategy_trials"
LISTS = ["US large caps", "Europe large caps", "Your holdings", "Your own list"]
MARKET = {"US large caps": "SPY", "Europe large caps": "EXSA.DE"}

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


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_data(tickers: tuple, start: str) -> dict:
    return E.download_prices(list(tickers), start)


# --------------------------------------------------------------------------- record of attempts
def record(store) -> dict:
    """{"trials": {config: {...}}, "opened": {config: date}}. Kept next to the saved portfolios."""
    if "lab_log" not in st.session_state:
        try:
            log, st.session_state.lab_err = store.read_json(LOG), None
        except Exception as e:
            log, st.session_state.lab_err = {}, str(e)
        st.session_state.lab_log = {"trials": log.get("trials", {}), "opened": log.get("opened", {})}
    return st.session_state.lab_log


def save_record(store):
    if st.session_state.get("lab_err"):
        return  # never overwrite a record that could not be read
    try:
        store.write_json(LOG, st.session_state.lab_log)
    except Exception as e:
        st.warning(f"This attempt is counted now but could not be saved: {e}")


def cut_at(r: pd.Series, day: pd.Timestamp):
    return r[r.index < day], r[r.index >= day]


# --------------------------------------------------------------------------- page
def render(ctx):
    store = ctx.store
    log = record(store)
    st.header("Strategy")
    st.caption("Published strategies on daily Yahoo prices in EUR. Signals use only what was known before each trade. The lists are "
               "today's companies, so those that failed are missing and every result is flattered, the benchmark included.")
    if st.session_state.get("lab_err"):
        st.error(f"The record of past attempts could not be read, so new ones will not be saved. {st.session_state.lab_err}")

    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1:
        key = st.selectbox("Strategy", list(S.LIBRARY), format_func=lambda k: S.LIBRARY[k].name)
        strat = S.LIBRARY[key]
        uni = st.selectbox("Universe", LISTS)
        own = st.text_area("Tickers", placeholder="AAPL MSFT ENEL.MI") if uni == "Your own list" else ""
        side = st.segmented_control("Positions", ["long-only", "long-short"], default="long-only",
                                    help="Long-only is compared with owning the whole list in equal parts.") or "long-only"
        holdout = st.date_input("Years kept aside start on", dt.date(2024, 1, 1), min_value=dt.date(2012, 1, 1),
                                help="A fixed day. If it moved with each update, old attempts would look new and the hidden years "
                                     "would leak into the tuning.")
    with c2:
        st.markdown(f"**{strat.idea}**")
        st.caption(strat.reference + (f". {strat.caveat}" if strat.caveat else "."))
        params = {}
        for (k, p), col in zip(strat.params.items(), st.columns(max(len(strat.params), 1))):
            kind = float if isinstance(p.default, float) and p.step < 1 else int
            params[k] = col.slider(p.label, kind(p.lo), kind(p.hi), kind(p.default), kind(p.step), help=p.help or None, key=f"{key}_{k}")
        with st.expander("Trading rules"):
            a = st.columns(2)
            q = a[0].slider("Share of the list held", 0.05, 0.5, 0.2, 0.05, disabled=strat.kind == "ts")
            reb = a[1].slider("Trading days between rebalances", 1, 63, 21)
            cost = a[0].number_input("Trading cost, basis points", 0.0, 100.0, 10.0, 1.0)
            lag = a[1].slider("Days between signal and trade", 0, 5, 1)
            wgt = a[0].radio("Weights", ["equal", "inverse vol"])
        n = len(log["trials"])
        st.markdown(f"{n} attempt{'' if n == 1 else 's'} on record. Each new configuration raises the bar for all the others.")
        b1, b2, _ = st.columns([1, 1.6, 1.4])
        one = b1.button("Run", type="primary", width="stretch")
        every = b2.button("Compare all strategies", width="stretch", help="Runs the six strategies with their published settings.")

    if one or every:
        if uni == "Your holdings":
            names = sorted(set(ctx.pf["series"]))
        else:
            names = {"US large caps": US_LARGE, "Europe large caps": EU_LARGE}.get(uni) or [
                t.strip().upper() for t in own.replace(",", " ").split() if t.strip()]
        if len(names) < 5:
            st.warning("At least 5 instruments are needed to rank them.")
            return
        mk = MARKET.get(uni, ctx.bench_ticker)
        with st.spinner(f"Downloading {len(names)} instruments"):
            data = load_data(tuple(sorted(set(names) | {mk} - {""})), "2010-01-01")
        cols = [c for c in data["adj_eur"].columns if c in names]
        if len(cols) < 5:
            st.error("Yahoo Finance did not send enough prices. Wait a minute and try again.")
            load_data.clear()
            return
        px, vol, rets = S.prepare(data["adj_eur"][cols], data["volume"][cols])
        common = dict(side=side, q=q, min_names=3, weighting=wgt, rebalance=reb, lag=lag, cost_bp=cost, rf=ctx.rf)
        label = uni if uni in MARKET else ",".join(sorted(set(names)))
        runs, day = {}, pd.Timestamp(holdout)
        for k in (list(S.LIBRARY) if every else [key]):
            t = S.LIBRARY[k]
            p = {a: b.default for a, b in t.params.items()} if every else params
            try:
                res = S.run(t, px, vol, rets, p, **common)
            except ValueError as e:
                st.warning(f"{t.name}: {e}")
                continue
            if len(cut_at(res.edge, day)[0]) < 250:
                st.warning(f"{t.name}: less than a year of results before {day:%d %b %Y}. Move that day later or use older instruments.")
                continue
            cfg = {"strategy": t.name, "universe": label, "holdout": str(holdout), **p,
                   **{a: b for a, b in common.items() if a not in ("rf", "min_names")}}
            cid = json.dumps(cfg, sort_keys=True)
            log["trials"][cid] = {**cfg, "sr": S.daily_sharpe(cut_at(res.edge, day)[0]),
                                  "first_run": log["trials"].get(cid, {}).get("first_run", str(dt.date.today()))}
            runs[k] = dict(res=res, cid=cid, name=t.name, params=p)
        if not runs:
            return
        save_record(store)
        market = data["adj_eur"][mk].dropna().pct_change() if mk in data["adj_eur"].columns else None
        st.session_state.lab_last = dict(runs=runs, day=day, side=side, rf=ctx.rf, mk=mk, market=market, common=common, px=px, vol=vol,
                                         failed=data["failed"], universe=uni)
        st.session_state.pop("lab_noise", None)
        st.session_state.pop("lab_pick", None)
        st.rerun()
    last = st.session_state.get("lab_last")
    if last:
        st.divider()
        runs = last["runs"]
        pick = next(iter(runs))
        if len(runs) > 1:
            compare(last, log)
            pick = st.selectbox("Look closer at", list(runs), format_func=lambda k: runs[k]["name"], key="lab_pick")
            if st.session_state.get("lab_noise", {}).get("key") != pick:
                st.session_state.pop("lab_noise", None)
        results({**last, **runs[pick], "key": pick}, log, store)
    footer(log)


def sharpes(log) -> list[float]:
    return [t["sr"] for t in log["trials"].values() if t.get("sr") is not None and np.isfinite(t["sr"])]


def compare(last, log):
    day, rows = last["day"], {}
    bench = None
    for r in last["runs"].values():
        e, x = cut_at(r["res"].edge, day)[0], cut_at(r["res"].returns, day)[0]
        s, t = S.stats(x, last["rf"], last["side"] == "long-only"), S.stats(e, 0.0, False)
        dsr = S.deflated_sharpe(e, sharpes(log)).get("DSR", np.nan)
        ok = all(c[1] is not False for c in S.verdict(e, e.iloc[:0], dsr, t.get("t-stat (monthly)", np.nan)))
        rows[r["name"]] = {"Verdict": "Promising" if ok else "Rejected", "Return per year": s["CAGR"], "Sharpe": s["Sharpe"],
                           "Worst fall": s["Max drawdown"], "Edge a year": e.mean() * S.DAYS, "t": t.get("t-stat (monthly)"), "DSR": dsr}
        bench = bench or S.stats(cut_at(r["res"].bench, day)[0], last["rf"], True)
    rows["Whole list, equal parts"] = {"Verdict": "Reference", "Return per year": bench["CAGR"], "Sharpe": bench["Sharpe"],
                                       "Worst fall": bench["Max drawdown"]}
    st.subheader(f"All strategies on {last['universe'][0].lower() + last['universe'][1:] if last['universe'].startswith('Your') else last['universe']}")
    st.dataframe(pd.DataFrame(rows).T.style.format({c: "{:.1%}" for c in ("Return per year", "Worst fall", "Edge a year")}
                                                    | {"Sharpe": "{:.2f}", "t": "{:.1f}", "DSR": "{:.0%}"}, na_rep=""), width="stretch", placeholder="",
                 column_config={"Edge a year": st.column_config.Column(help="Against the whole list in equal parts when long-only."),
                                "t": st.column_config.Column(help="3 or more to be taken seriously."),
                                "DSR": st.column_config.Column(help="Probability that the edge is better than the best that luck alone would give across all recorded attempts. 95% or more.")})
    st.caption(f"Before {day:%d %b %Y}, after costs. A strategy can earn more than the list and still be rejected, when the difference is no "
               "larger than what luck produces.")


def results(L, log, store):
    res, day = L["res"], L["day"]
    st.subheader(L["name"])
    if L["failed"]:
        st.caption("No data from Yahoo for " + ", ".join(L["failed"]) + ".")
    opened = L["cid"] in log["opened"]
    e_in, e_out = cut_at(res.edge, day)
    trials = sharpes(log)
    s_in = S.stats(e_in, 0.0, False)
    dsr = S.deflated_sharpe(e_in, trials).get("DSR", np.nan)
    checks = S.verdict(e_in, e_out if opened else e_out.iloc[:0], dsr, s_in.get("t-stat (monthly)", np.nan))

    left, right = st.columns([1.7, 1], gap="large")
    with right:
        failed, open_ = [c for c in checks if c[1] is False], any(c[1] is None for c in checks)
        word = "Rejected" if failed else "Promising, not proven" if open_ else "Passed every check"
        st.markdown(f"### {word}")
        icon = {True: ("check_circle", ui.UP), False: ("cancel", ui.DOWN), None: ("lock", ui.MUTED)}
        st.html("".join(f"<div class='pm-item'><span class='ico' style='color:{icon[ok][1]}'>{icon[ok][0]}</span><b>{n}</b>"
                        f"<span class='d'>{d}</span></div>" for n, ok, d in checks))
        if not opened:
            if st.button("Open the years kept aside", disabled=bool(failed), icon=":material/lock_open:",
                         help="Once per configuration, and only if everything else passes. It is written in the record."):
                log["opened"][L["cid"]] = str(dt.date.today())
                save_record(store)
                st.rerun()
            if failed:
                st.caption("They stay closed: there is no point in spending them on a strategy that already failed.")
    with left:
        fig = go.Figure()
        lines = [("Whole list, equal parts", res.bench, ui.MUTED, "dot"), (L["name"], res.returns, ui.MONEY, "solid")]
        if L["market"] is not None:
            lines.insert(0, (L["mk"], L["market"].reindex(res.returns.index).fillna(0), ui.FAINT, "solid"))
        table = {}
        for n, r, col, dash in lines:
            r = r if opened else cut_at(r, day)[0]
            fig.add_scatter(x=r.index, y=(1 + r).cumprod() * 100, name=n, mode="lines", line=dict(color=col, width=2, dash=dash),
                            hovertemplate="€%{y:.0f}")
            x = S.stats(cut_at(r, day)[0], L["rf"], n != L["name"] or L["side"] == "long-only")
            table[n] = {"Return per year": x["CAGR"], "Volatility": x["Volatility"], "Sharpe": x["Sharpe"], "Worst fall": x["Max drawdown"]}
        if opened:
            fig.add_vline(x=day, line=dict(color=ui.WARN, width=1, dash="dash"))
        fig.update_layout(hovermode="x unified", yaxis_type="log")
        fig.update_yaxes(tickvals=[k * 10 ** e for e in range(0, 6) for k in (1, 2, 5)], tickformat=",.0f")
        fig.update_xaxes(showgrid=False)
        ui.chart(fig, 380, key="lab_chart")
        st.dataframe(pd.DataFrame(table).T.iloc[::-1].style.format({"Return per year": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}",
                                                                    "Worst fall": "{:.1%}"}), width="stretch")
        gap = ""
        if L["market"] is not None and L["side"] == "long-only":
            d = table["Whole list, equal parts"]["Return per year"] - table[L["mk"]]["Return per year"]
            gap = (f" The list alone beats {L['mk']} by {ui.pct(d)} a year, largely because it holds companies already known to have won: "
                   "beating the market here proves nothing, the fair comparison is the list.") if d > 0.005 else ""
        tv = cut_at(res.turnover, day)[0].sum() / max(s_in.get("Years", 1), 1e-9)
        st.caption(f"Before {day:%d %b %Y}, after costs. Edge {ui.pct(e_in.mean() * S.DAYS, 1, True)} a year, turnover {tv:.1f} times a year.{gap}")

    with st.expander("Try to prove it is fake"):
        st.markdown("The same strategy runs on 30 shuffled versions of these prices, where the past cannot predict anything. If the real "
                    "edge looks like the shuffled ones, it was never a signal.")
        if st.button("Run on shuffled prices"):
            bar = st.progress(0.0)
            st.session_state.lab_noise = {"key": L["key"], "edge": S.noise_test(
                S.LIBRARY[L["key"]], L["px"], L["vol"], L["params"], day - pd.Timedelta(days=1), progress=bar.progress, **L["common"])}
            bar.empty()
        z = st.session_state.get("lab_noise", {}).get("edge")
        if z is not None:
            real = e_in.mean() * S.DAYS
            above = float((z >= real).mean())
            fig = go.Figure(go.Histogram(x=z, nbinsx=15, marker_color=ui.FAINT, hovertemplate="%{x}: %{y}<extra></extra>"))
            fig.add_vline(x=real, line=dict(color=ui.MONEY, width=3), annotation_text="<b>Real prices</b>", annotation_font_color=ui.INK)
            fig.update_xaxes(tickformat="+.0%", title="Edge a year")
            ui.chart(fig, 240, legend=False, key="lab_noise_chart")
            st.markdown(f"**{above:.0%} of the shuffled histories did as well or better.** "
                        + ("That is what chance looks like." if above > 0.05 else "The order of events matters here: worth more study."))


def footer(log):
    with st.expander(f"Record of attempts ({len(log['trials'])})"):
        if log["trials"]:
            t = pd.DataFrame(log["trials"].values())
            t["Sharpe of the edge"] = t.pop("sr").astype(float) * np.sqrt(S.DAYS)
            t["opened"] = [log["opened"].get(k, "") for k in log["trials"]]
            st.dataframe(t, hide_index=True, width="stretch")
        else:
            st.caption("Empty. Every configuration you run is written here and kept between sessions.")
    with st.expander(f"Strategies that need other data ({len(S.NOT_TESTABLE)})"):
        for s in S.NOT_TESTABLE:
            st.markdown(f"**{s['name']}**  \n{s['idea']}  \n*Data needed:* {s['data']}")


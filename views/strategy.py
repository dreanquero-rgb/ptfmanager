"""Strategy: published strategies on lists that do not know the future, and on a century of US stocks."""
from __future__ import annotations

import ctypes
import datetime as dt
import gc
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine as E
import french as F
import strategies as S
import ui
import universe as U

LOG = "strategy_trials"
SP, AC, EU, MINE, OWN = ("S&P 500, members of the time", "Asset classes, 21 funds", "Europe large caps, today's list",
                         "Your holdings", "Your own list")
ABOUT = {
    SP: "Every day only the companies that were in the index that day can be bought, including those removed later.",
    AC: "Stocks, bonds, property, commodities and currencies through old, broad funds. The natural ground for trend.",
    EU: "Today's large companies: the winners are already picked, so every result here is flattered.",
    MINE: "You own these because they did well, so every result here is flattered.",
    OWN: "If you choose the names knowing how they did, every result here is flattered.",
}
EU_LARGE = ("ASML.AS SAP.DE MC.PA OR.PA SIE.DE TTE.PA SAN.PA ALV.DE AIR.PA SU.PA BNP.PA DTE.DE "
            "ENEL.MI ISP.MI UCG.MI ENI.MI RACE.MI G.MI IBE.MC ITX.MC SAN.MC BBVA.MC "
            "AI.PA CS.PA BAS.DE BAYN.DE BMW.DE MBG.DE ADS.DE MUV2.DE DB1.DE IFX.DE "
            "DG.PA EL.PA RMS.PA KER.PA SAF.PA ABI.BR INGA.AS AD.AS PHIA.AS "
            "NOVO-B.CO NESN.SW ROG.SW NOVN.SW").split()


# --------------------------------------------------------------------------- data
# a shared object and not a copy per visitor: it is the largest thing in the app, and nothing changes it
@st.cache_resource(ttl=24 * 3600, max_entries=1, show_spinner=False)
def load_sp500(start: str) -> dict:
    return U.sp500(start)


@st.cache_data(ttl=24 * 3600, max_entries=1, show_spinner=False)
def load_assets() -> dict:
    return U.asset_classes()


@st.cache_data(ttl=24 * 3600, max_entries=3, show_spinner=False)
def load_list(tickers: tuple, bench: str) -> dict:
    d = E.download_prices(sorted(set(tickers) | ({bench} - {""})), "2005-01-01")
    adj = d["adj_eur"]
    cols = [c for c in adj.columns if c in tickers]
    return {"adj": adj[cols], "volume": d["volume"][cols], "eligible": adj[cols].notna(), "coverage": None,
            "reference": adj[[bench]] if bench in adj.columns else pd.DataFrame(index=adj.index)}


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def load_century(key: str) -> pd.DataFrame:
    return F.load(key)


def release_memory():
    """Give the memory of finished calculations back to the system. Python keeps it otherwise, and the free
    Streamlit servers slow down apps above about 690 MB."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not Linux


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


def sharpes(log) -> list[float]:
    return [t["sr"] for t in log["trials"].values() if t.get("sr") is not None and np.isfinite(t["sr"])]


def before(r: pd.Series, day: pd.Timestamp) -> pd.Series:
    return r[r.index < day]


# --------------------------------------------------------------------------- page
def render(ctx):
    st.header("Strategy")
    test, century = st.tabs(["Test on real lists", "A century of US stocks"])
    with test:
        testing(ctx)
    with century:
        history()


def testing(ctx):
    store, log = ctx.store, record(ctx.store)
    if st.session_state.get("lab_err"):
        st.error(f"The record of past attempts could not be read, so new ones will not be saved. {st.session_state.lab_err}")
    c1, c2 = st.columns([1, 1.6], gap="large")
    with c1:
        uni = st.selectbox("Universe", list(ABOUT))
        st.caption(ABOUT[uni])
        own = st.text_area("Tickers", placeholder="AAPL MSFT ENEL.MI") if uni == OWN else ""
        start = st.segmented_control("Prices from", ["2005", "2010", "2015"], default="2005",
                                     help="Earlier means more crises to learn from, but more companies are missing.") or "2005" \
            if uni == SP else "2006" if uni == AC else "2005"
        key = st.selectbox("Strategy", list(S.LIBRARY), format_func=lambda k: S.LIBRARY[k].name)
        strat = S.LIBRARY[key]
        side = st.segmented_control("Positions", ["long-only", "long-short"], default="long-only",
                                    help="Long-only buys the best. Long-short also bets against the worst.") or "long-only"
        holdout = st.date_input("Years kept aside start on", dt.date(2024, 1, 1), min_value=dt.date(2012, 1, 1),
                                help="A fixed day. If it moved with each update, the hidden years would leak into the tuning.")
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
        if uni == SP:
            st.caption("The first run of the day downloads about 900 companies and takes two minutes or so. Then it is ready until tomorrow.")

    if one or every:
        names = tuple(sorted(set(ctx.pf["series"]))) if uni == MINE else tuple(EU_LARGE) if uni == EU else tuple(
            sorted({t.strip().upper() for t in own.replace(",", " ").split() if t.strip()}))
        if uni in (MINE, OWN) and len(names) < 5:
            st.warning("At least 5 instruments are needed to rank them.")
            return
        try:
            with st.spinner("Downloading prices"):
                d = (load_sp500(f"{start}-01-01") if uni == SP else load_assets() if uni == AC
                     else load_list(names, "EXSA.DE" if uni == EU else ctx.bench_ticker))
            if d["adj"].shape[1] < 5:
                raise ConnectionError("Yahoo Finance did not send enough prices.")
        except Exception as e:
            for f in (load_sp500, load_assets, load_list):
                f.clear()
            st.error(f"{e} Wait a few minutes and try again.")
            return
        px, vol, rets = S.prepare(d["adj"], d["volume"])
        common = dict(side=side, q=q, min_names=3, weighting=wgt, rebalance=reb, lag=lag, cost_bp=cost, rf=ctx.rf,
                      eligible=d["eligible"].reindex(px.index))
        rf_b = ctx.rf if side == "long-only" else 0.0
        runs, day = {}, pd.Timestamp(holdout)
        with st.spinner("Running"):
            for k in (list(S.LIBRARY) if every else [key]):
                t = S.LIBRARY[k]
                p = {a: b.default for a, b in t.params.items()} if every else params
                try:
                    res = S.run(t, px, vol, rets, p, **common)
                except ValueError as e:
                    st.warning(f"{t.name}: {e}")
                    continue
                r, b = before(res.returns, day), before(res.bench, day)
                if len(r) < 500:
                    st.warning(f"{t.name}: less than two years of results before {day:%d %b %Y}. Move that day later.")
                    continue
                cfg = {"strategy": t.name, "universe": uni if uni in (SP, AC, EU) else ",".join(names), "from": start,
                       "holdout": str(holdout), **p, **{a: b for a, b in common.items() if a not in ("rf", "min_names", "eligible")}}
                cid = json.dumps(cfg, sort_keys=True)
                hedge = S.hedged(r, b, rf_b)
                log["trials"][cid] = {**cfg, "sr": S.daily_sharpe(hedge),
                                      "first_run": log["trials"].get(cid, {}).get("first_run", str(dt.date.today()))}
                runs[k] = dict(res=res, cid=cid, name=t.name, params=p)
        if not runs:
            return
        save_record(store)
        st.session_state.lab_last = dict(runs=runs, day=day, side=side, rf=ctx.rf, rf_b=rf_b, common=common, px=px, vol=vol,
                                         reference=d["reference"], coverage=d["coverage"], universe=uni)
        for k in ("lab_noise", "lab_pick"):
            st.session_state.pop(k, None)
        del rets
        release_memory()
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


def judge(L, log):
    """Alpha before the hidden years, its Deflated Sharpe Ratio, and the hidden years hedged with the same beta."""
    res, day, rf_b = L["res"], L["day"], L["rf_b"]
    r, b = before(res.returns, day), before(res.bench, day)
    a = S.alpha(r, b, rf_b)
    inside = S.hedged(r, b, rf_b)
    rf_d = (1 + rf_b) ** (1 / S.DAYS) - 1
    ho, hb = res.returns[res.returns.index >= day], res.bench[res.bench.index >= day]
    outside = (ho - rf_d) - a["beta"] * (hb - rf_d)
    return a, inside, outside, S.deflated_sharpe(inside, sharpes(log)).get("DSR", np.nan)


def compare(last, log):
    day, rows, bench = last["day"], {}, None
    for r in last["runs"].values():
        a, inside, _, dsr = judge({**last, **r}, log)
        s = S.stats(before(r["res"].returns, day), last["rf"], last["side"] == "long-only")
        ok = all(c[1] is not False for c in S.verdict(inside, inside.iloc[:0], dsr, a["t"]))
        rows[r["name"]] = {"Verdict": "Promising" if ok else "Rejected", "Return per year": s["CAGR"], "Sharpe": s["Sharpe"],
                           "Worst fall": s["Max drawdown"], "Beta": a["beta"], "Alpha a year": a["alpha"], "t": a["t"], "DSR": dsr}
        bench = bench or S.stats(before(r["res"].bench, day), last["rf"], True)
    rows["Whole list, equal parts"] = {"Verdict": "Reference", "Return per year": bench["CAGR"], "Sharpe": bench["Sharpe"],
                                       "Worst fall": bench["Max drawdown"], "Beta": 1.0}
    st.subheader("All strategies")
    st.dataframe(pd.DataFrame(rows).T.style.format({c: "{:.1%}" for c in ("Return per year", "Worst fall", "Alpha a year")}
                                                    | {"Sharpe": "{:.2f}", "Beta": "{:.2f}", "t": "{:.1f}", "DSR": "{:.0%}"}, na_rep=""),
                 width="stretch", placeholder="", column_config={
                     "Alpha a year": st.column_config.Column(help="Return that owning more or less of the whole list does not explain."),
                     "t": st.column_config.Column(help="How sure the alpha is. 3 or more to be taken seriously."),
                     "DSR": st.column_config.Column(help="Probability that the alpha is better than the best that luck alone would give "
                                                         "across all recorded attempts. 95% or more.")})
    st.caption(f"{last['universe']}. Before {day:%d %b %Y}, after costs. The verdict looks at alpha and not at the return, because a strategy "
               "that holds calmer stocks should not be blamed for earning less in a rising market.")


def bias_note(L) -> str:
    """How far the list is from the real index, measured and not guessed."""
    if L["coverage"] is None:
        return ""
    b, ref = before(L["res"].bench, L["day"]), L["reference"]
    out = (f" Yahoo still has {L['coverage'].iloc[0]:.0%} of the index of {L['coverage'].index[0]} and {L['coverage'].iloc[-1]:.0%} of "
           "today's: what is missing are takeovers and failures.")
    if "RSP" in ref.columns:
        r = ref["RSP"].pct_change().reindex(b.index).fillna(0)
        gap = (1 + b).prod() ** (S.DAYS / len(b)) - (1 + r).prod() ** (S.DAYS / len(r))
        out += (f" Because of them the list earns {ui.pct(gap)} a year more than RSP, the real fund that owns the index in equal parts. "
                "That is the survivorship bias left.")
    return out


def results(L, log, store):
    res, day = L["res"], L["day"]
    st.subheader(L["name"])
    opened = L["cid"] in log["opened"]
    a, inside, outside, dsr = judge(L, log)
    checks = S.verdict(inside, outside if opened else outside.iloc[:0], dsr, a["t"])

    left, right = st.columns([1.7, 1], gap="large")
    with right:
        failed, open_ = [c for c in checks if c[1] is False], any(c[1] is None for c in checks)
        st.markdown(f"### {'Rejected' if failed else 'Promising, not proven' if open_ else 'Passed every check'}")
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
        lines = [(c, L["reference"][c].dropna().pct_change().reindex(res.returns.index).fillna(0), ui.FAINT, "solid")
                 for c in L["reference"].columns if c != "RSP"]
        lines += [("Whole list, equal parts", res.bench, ui.MUTED, "dot"), (L["name"], res.returns, ui.MONEY, "solid")]
        fig, table = go.Figure(), {}
        for n, r, col, dash in lines:
            shown = r if opened else before(r, day)
            fig.add_scatter(x=shown.index, y=(1 + shown).cumprod() * 100, name=n, mode="lines", line=dict(color=col, width=2, dash=dash),
                            hovertemplate="€%{y:.0f}" if L["universe"] not in (SP, AC) else "$%{y:.0f}")
            x = S.stats(before(r, day), L["rf"], n != L["name"] or L["side"] == "long-only")
            table[n] = {"Return per year": x["CAGR"], "Volatility": x["Volatility"], "Sharpe": x["Sharpe"], "Worst fall": x["Max drawdown"]}
        if opened:
            fig.add_vline(x=day, line=dict(color=ui.WARN, width=1, dash="dash"))
        fig.update_layout(hovermode="x unified", yaxis_type="log")
        fig.update_yaxes(tickvals=[k * 10 ** e for e in range(0, 6) for k in (1, 2, 5)], tickformat=",.0f")
        fig.update_xaxes(showgrid=False)
        ui.chart(fig, 380, key="lab_chart")
        st.dataframe(pd.DataFrame(table).T.iloc[::-1].style.format({"Return per year": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}",
                                                                    "Worst fall": "{:.1%}"}), width="stretch")
        years = max(len(before(res.returns, day)) / S.DAYS, 1e-9)
        st.caption(f"Before {day:%d %b %Y}, after costs. {res.names.mean():.0f} holdings on average, turnover "
                   f"{before(res.turnover, day).sum() / years:.1f} times a year.{bias_note(L)}")

    with st.expander("Try to prove it is luck"):
        st.markdown("Thirty copies of the strategy trade on the same days, among the same stocks, with as many holdings, but choose the stocks "
                    "at random. If the real one does not stand out, the signal is not choosing anything. Before costs.")
        if st.button("Run the random copies"):
            bar = st.progress(0.0)
            c = {k: v for k, v in L["common"].items() if k not in ("rf", "cost_bp")}
            real, z = S.random_picks(S.LIBRARY[L["key"]], L["px"], L["vol"], L["params"], day, L["rf"], progress=bar.progress, **c)
            st.session_state.lab_noise = {"key": L["key"], "real": real, "random": z}
            release_memory()
            bar.empty()
        z = st.session_state.get("lab_noise")
        if z:
            above = float((z["random"] >= z["real"]).mean())
            fig = go.Figure(go.Histogram(x=z["random"], nbinsx=15, marker_color=ui.FAINT, hovertemplate="%{x}: %{y}<extra></extra>"))
            fig.add_vline(x=z["real"], line=dict(color=ui.MONEY, width=3), annotation_text="<b>The strategy</b>", annotation_font_color=ui.INK)
            fig.update_xaxes(tickformat="+.1%", title="Alpha a year, before costs")
            ui.chart(fig, 240, legend=False, key="lab_noise_chart")
            st.markdown(f"**{above:.0%} of the random copies did as well or better.** "
                        + ("That is what chance looks like." if above > 0.05 else "The signal does choose something here. The verdict above "
                           "says whether it is enough after costs."))
    if L["key"] in F.SETS:
        st.caption(f"The same idea on every US stock since {1927 if L['key'] == 'mom' else 1926 if L['key'] == 'rev' else 1963} is in the "
                   "tab **A century of US stocks**.")


def footer(log):
    with st.expander(f"Record of attempts ({len(log['trials'])})"):
        if log["trials"]:
            t = pd.DataFrame(log["trials"].values())
            t["Sharpe of the alpha"] = t.pop("sr").astype(float) * np.sqrt(S.DAYS)
            t["opened"] = [log["opened"].get(k, "") for k in log["trials"]]
            st.dataframe(t, hide_index=True, width="stretch")
        else:
            st.caption("Empty. Every configuration you run is written here and kept between sessions.")
    with st.expander(f"Strategies that need other data ({len(S.NOT_TESTABLE)})"):
        for s in S.NOT_TESTABLE:
            st.markdown(f"**{s['name']}**  \n{s['idea']}  \n*Data needed:* {s['data']}")


# --------------------------------------------------------------------------- a century
def history():
    st.markdown("Every stock listed in New York and on NASDAQ, including those that failed: **no survivorship bias**. Ready-made monthly "
                "portfolios from Ken French's library, weighted by size, **before trading costs**.")
    c = st.columns([1.3, 1, 1.4], vertical_alignment="bottom")
    key = c[0].selectbox("Strategy", list(F.SETS), format_func=lambda k: S.LIBRARY[k].name, key="fr_key")
    size = c[1].segmented_control("Stocks", ["all", "large"], default="all", key="fr_size",
                                  help="Large: the bigger half of the New York exchange, or the top fifth for low volatility.") or "all"
    try:
        with st.spinner("Reading Ken French's library"):
            d = load_century(key)
    except Exception as e:
        st.error(f"Ken French's library did not answer. Try again later. ({type(e).__name__})")
        return
    info, col = F.SETS[key], "all buy" if size == "all" else "big buy"
    d = d.dropna(subset=[col])
    excess, edge = d[col] - d["cash"], d[col] - d["market"]
    mk, paper = d["market"] - d["cash"], info["paper"]
    st.caption(f"Bought: {info['what']}{'' if size == 'all' else ', among large companies, in wider groups'}. {d.index[0]:%b %Y} to "
               f"{d.index[-1]:%b %Y}. Compared with the whole market.")

    rows = {}
    for n, x in {"Everything": d.index, f"Up to the paper ({paper})": d.index[d.index.year <= paper],
                 "After the paper": d.index[d.index.year > paper], "Last 15 years": d.index[d.index > d.index[-1] - pd.DateOffset(years=15)]}.items():
        a = S.alpha_monthly(excess[x], mk[x])
        rows[n] = {"Years": len(x) / 12, "More than the market": edge[x].mean() * 12, "Alpha a year": a["alpha"], "t": a["t"], "Beta": a["beta"]}
    t = pd.DataFrame(rows).T
    old, new = t.iloc[1], t.iloc[2]
    if old["t"] >= 3 and 0 <= new["t"] < 2:
        say = (f"It worked for {old['Years']:.0f} years, with an alpha of {ui.pct(old['Alpha a year'])}. Since it was published in {paper} the alpha is "
               f"{ui.pct(new['Alpha a year'])}, which cannot be told apart from luck.")
    elif new["Alpha a year"] < 0:
        say = (f"The alpha was {ui.pct(old['Alpha a year'])} up to {paper}. Since it was published it has turned negative: "
               f"{ui.pct(new['Alpha a year'])} a year.")
    elif new["t"] >= 2:
        say = f"It has kept an alpha of {ui.pct(new['Alpha a year'])} since it was published in {paper}, before costs."
    else:
        say = (f"The alpha was {ui.pct(old['Alpha a year'])} up to {paper} and {ui.pct(new['Alpha a year'])} since. Neither is large enough to be "
               "called certain (t of 3).")
    st.markdown(f"#### {say}")
    dec = edge.groupby(edge.index.year // 10 * 10)
    y = dec.mean()[dec.size() >= 36] * 12
    fig = go.Figure(go.Bar(x=[f"{i}s" for i in y.index], y=y.values, text=[ui.pct(v, 1, True) for v in y], textposition="outside", cliponaxis=False,
                           textfont_color=ui.INK, marker_color=[ui.MONEY if i + 9 <= paper else ui.FAINT for i in y.index],
                           hovertemplate="%{x}: %{y:.1%} a year<extra></extra>"))
    fig.update_yaxes(tickformat=".0%", range=[min(0, y.min()) * 1.35, max(0.01, y.max() * 1.25)])
    fig.update_xaxes(showgrid=False, type="category")
    st.subheader("Return above the market, by decade")
    ui.chart(fig, 320, legend=False, key="fr_chart")
    st.caption(f"Yearly average. Blue: decades before the paper of {paper}. Grey: the decade of the paper and those after it. Decades with less "
               "than three years of data are left out.")
    st.dataframe(t.style.format({"Years": "{:.0f}", "More than the market": "{:+.1%}", "Alpha a year": "{:+.1%}", "t": "{:.1f}", "Beta": "{:.2f}"}),
                 width="stretch")
    st.caption("Trading costs would take away more: these portfolios change every month. The other strategies are not in the library in a "
               "comparable form. Source: Kenneth R. French, Data Library.")

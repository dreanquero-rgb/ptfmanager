"""Portfolio Manager: diversificazione e ottimizzazione di portafoglio (Markowitz e alternative)."""
import hmac
import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import engine as E

st.set_page_config(page_title="Portfolio Manager", page_icon="📈", layout="wide")
ROOT = Path(__file__).parent


# --------------------------------------------------------------------------- accesso
def check_password() -> bool:
    try:
        secret = st.secrets["APP_PASSWORD"]
    except Exception:
        secret = None
    if not secret:
        st.error("Password non configurata. Aggiungi `APP_PASSWORD` nei Secrets dell'app "
                 "(Streamlit Cloud: Settings > Secrets) o in `.streamlit/secrets.toml` in locale.")
        return False
    if st.session_state.get("auth_ok"):
        return True
    st.title("📈 Portfolio Manager")
    with st.form("login"):
        pwd = st.text_input("Password", type="password")
        if st.form_submit_button("Entra"):
            if hmac.compare_digest(str(pwd), str(secret)):
                st.session_state.auth_ok = True
                st.rerun()
            st.error("Password errata")
    return False


if not check_password():
    st.stop()


# --------------------------------------------------------------------------- portafoglio
def default_portfolio() -> pd.DataFrame:
    try:
        txt = st.secrets["PORTFOLIO_CSV"]
        return pd.read_csv(io.StringIO(txt))
    except Exception:
        return pd.read_csv(ROOT / "portafoglio_esempio.csv")


if "pf" not in st.session_state:
    st.session_state.pf = E.clean_portfolio(default_portfolio())


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_data(tickers: tuple, start: str) -> dict:
    return E.download_prices(list(tickers), start)


def fmt_eur(x):
    return f"€ {x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Dati")
    if st.button("🔄 Aggiorna prezzi", use_container_width=True, type="primary"):
        load_data.clear()
        st.session_state.pop("data_key", None)
    start = st.selectbox("Storico da scaricare dal", ["2015-01-01", "2018-01-01", "2010-01-01"], index=0)

    st.header("Parametri")
    years = st.slider("Finestra di stima (anni)", 1.0, 10.0, 5.0, 0.5)
    min_years = st.slider("Storia minima per includere un titolo (anni)", 0.0, 5.0, 2.0, 0.5,
                          help="I titoli con meno storia vengono esclusi dall'ottimizzazione, "
                               "altrimenti accorcerebbero la finestra comune per tutti.")
    rf = st.number_input("Tasso risk-free annuo", 0.0, 0.10, 0.02, 0.0025, format="%.4f")
    lo, hi = st.slider("Peso minimo / massimo per titolo", 0.0, 1.0, (0.0, 0.25), 0.01)
    mu_method = st.radio("Rendimenti attesi", ["storico", "implicito"],
                         help="storico: media storica ridotta verso la media comune (shrinkage). "
                              "implicito: rendimenti di equilibrio che rendono ottimo il portafoglio "
                              "attuale (prior di Black-Litterman, avversione al rischio 3).")
    shrink = st.slider("Shrinkage dei rendimenti storici", 0.0, 1.0, 0.5, 0.05,
                       disabled=mu_method != "storico",
                       help="0 = media storica pura (molto rumorosa), 1 = stesso rendimento per tutti.")
    bench_ticker = st.text_input("Benchmark (ticker Yahoo)", "VWCE.MI").strip().upper()

    st.header("Cerca ticker")
    q = st.text_input("Nome, ISIN o ticker", placeholder="es. Ferrari, IE00BK5BQT80")
    if q:
        res = E.search_ticker(q)
        if res.empty:
            st.caption("Nessun risultato")
        else:
            st.dataframe(res, hide_index=True, use_container_width=True)

pf = st.session_state.pf
tickers = set(pf.loc[pf.proxy == "", "ticker"]) | set(pf.loc[pf.proxy != "", "proxy"])
if bench_ticker:
    tickers.add(bench_ticker)
key = (tuple(sorted(tickers)), start)
with st.spinner("Scarico i prezzi da Yahoo Finance..."):
    data = load_data(*key)

st.title("📈 Portfolio Manager")
st.caption(f"Prezzi aggiornati al {data['close_eur'].index.max():%d/%m/%Y} "
           f"(download: {data['updated']}). Tutti i valori in EUR, rendimenti settimanali total return.")
if data["failed"]:
    st.warning("Nessun dato da Yahoo per: " + ", ".join(data["failed"]))
if data["splits"]:
    st.info("Frazionamenti corretti automaticamente: " +
            "; ".join(f"{t} il {d} ({r})" for t, d, r in data["splits"]))

val = E.valuation(pf, data)
uni = E.build_universe(val, data, years, min_years)
bench = None
if bench_ticker in data["adj_eur"].columns:
    bench = data["adj_eur"][bench_ticker].resample("W-FRI").last().pct_change(fill_method=None)

tab_pf, tab_div, tab_opt, tab_bt, tab_dati = st.tabs(
    ["Portafoglio", "Diversificazione", "Ottimizzazione", "Backtest", "Dati"])

# --------------------------------------------------------------------------- tab portafoglio
with tab_pf:
    c1, c2, c3 = st.columns(3)
    c1.metric("Controvalore", fmt_eur(val["valore_eur"].sum()))
    c2.metric("Posizioni", len(val))
    c3.metric("Asset analizzati", len(uni.series))

    st.subheader("Posizioni")
    st.caption("Modifica la tabella e premi **Applica**. `proxy`: ticker usato per la storia dei "
               "prezzi quando lo strumento non è su Yahoo (es. BTP). `prezzo_manuale`: prezzo usato "
               "per il controvalore; per le obbligazioni è su 100 di nominale.")
    edited = st.data_editor(
        pf[E.PORTFOLIO_COLUMNS], num_rows="dynamic", use_container_width=True, hide_index=True,
        column_config={
            "tipo": st.column_config.SelectboxColumn(options=["azione", "etf", "obbligazione", "altro"]),
            "includi": st.column_config.CheckboxColumn(),
            "quantita": st.column_config.NumberColumn(format="%.4f"),
        }, key="editor")
    b1, b2, b3 = st.columns([1, 1, 2])
    if b1.button("Applica modifiche", type="primary"):
        st.session_state.pf = E.clean_portfolio(edited)
        st.rerun()
    b2.download_button("Scarica CSV", pf[E.PORTFOLIO_COLUMNS].to_csv(index=False).encode(),
                       "portafoglio.csv", "text/csv")
    up = b3.file_uploader("Carica un portafoglio (CSV)", type="csv", label_visibility="collapsed")
    if up is not None and st.session_state.get("last_upload") != up.file_id:
        st.session_state.last_upload = up.file_id
        st.session_state.pf = E.clean_portfolio(pd.read_csv(up))
        st.rerun()

    show = val[["nome", "ticker", "tipo", "quantita", "prezzo_eur", "fonte_prezzo", "valore_eur", "peso"]]
    st.dataframe(show.style.format({"prezzo_eur": "{:,.3f}", "valore_eur": "€ {:,.2f}",
                                    "peso": "{:.1%}", "quantita": "{:,.2f}"}),
                 hide_index=True, use_container_width=True)
    g1, g2 = st.columns(2)
    g1.plotly_chart(px.pie(val, names="tipo", values="valore_eur", title="Per tipo", hole=0.45),
                    use_container_width=True)
    g2.plotly_chart(px.pie(val, names="nome", values="valore_eur", title="Per posizione", hole=0.45),
                    use_container_width=True)

if len(uni.series) < 2 or len(uni.returns) < 30:
    for t in (tab_div, tab_opt, tab_bt):
        t.warning("Servono almeno 2 asset con dati sufficienti. Controlla ticker, finestra e storia minima.")
    st.stop()

cov = E.cov_matrix(uni.returns)
mu = E.expected_returns(uni.returns, cov, mu_method, shrink, uni.weights_now, rf)
labels = uni.names

# --------------------------------------------------------------------------- tab diversificazione
with tab_div:
    st.caption(f"Finestra comune: {uni.returns.index.min():%d/%m/%Y} - {uni.returns.index.max():%d/%m/%Y}, "
               f"{len(uni.returns)} settimane, {len(uni.series)} asset. Covarianza Ledoit-Wolf.")
    if not uni.excluded.empty:
        with st.expander(f"{len(uni.excluded)} posizioni escluse dall'analisi"):
            st.dataframe(uni.excluded, hide_index=True, use_container_width=True)
    m = E.metrics(uni.weights_now, mu, cov, uni.returns, rf, bench)
    cols = st.columns(4)
    for i, (k, v) in enumerate(m.items()):
        pct = k in ("Rendimento atteso", "Volatilità", "Max drawdown storico",
                    "VaR 95% settimanale (storico)", "Tracking error")
        cols[i % 4].metric(k, f"{v:.1%}" if pct else f"{v:.2f}")
    st.caption("Diversification ratio = media ponderata delle volatilità / volatilità del portafoglio. "
               "N effettivo di rischio = esponenziale dell'entropia dei contributi al rischio: indica "
               "quante fonti di rischio indipendenti hai davvero.")

    rc = E.risk_contributions(uni.weights_now, cov)
    dfrc = pd.DataFrame({"asset": labels, "Peso": uni.weights_now, "Contributo al rischio": rc})
    dfrc = dfrc.sort_values("Contributo al rischio", ascending=True)
    fig = go.Figure()
    fig.add_bar(y=dfrc["asset"], x=dfrc["Peso"], name="Peso", orientation="h")
    fig.add_bar(y=dfrc["asset"], x=dfrc["Contributo al rischio"], name="Contributo al rischio", orientation="h")
    fig.update_layout(barmode="group", height=40 + 28 * len(labels), xaxis_tickformat=".0%",
                      title="Peso vs contributo al rischio", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

    corr = uni.returns.corr()
    corr.index = corr.columns = labels
    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f",
                    title="Correlazioni dei rendimenti settimanali")
    fig.update_layout(height=200 + 30 * len(labels))
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------- tab ottimizzazione
with tab_opt:
    if hi * len(uni.series) < 1 - 1e-9:
        st.error(f"Con {len(uni.series)} asset il peso massimo deve essere almeno {1/len(uni.series):.1%}.")
        st.stop()
    ports = {
        "Attuale": uni.weights_now,
        "Minimum variance": E.min_variance(cov, lo, hi),
        "Max Sharpe": E.max_sharpe(mu, cov, rf, lo, hi),
        "Risk parity": E.risk_parity(cov, lo, hi),
        "Max diversification": E.max_diversification(cov, lo, hi),
        "Equal weight": np.full(len(uni.series), 1 / len(uni.series)),
    }
    fr = E.frontier(mu, cov, lo, hi)
    fig = go.Figure()
    fig.add_scatter(x=fr["vol"], y=fr["rend"], mode="lines", name="Frontiera efficiente")
    sig = np.sqrt(np.diag(cov))
    fig.add_scatter(x=sig, y=mu, mode="markers", name="Singoli asset", text=labels,
                    marker=dict(size=7, opacity=0.5))
    for n, w in ports.items():
        fig.add_scatter(x=[np.sqrt(w @ cov @ w)], y=[w @ mu], mode="markers", name=n,
                        marker=dict(size=14, symbol="star" if n == "Attuale" else "diamond"))
    fig.update_layout(xaxis_title="Volatilità annua", yaxis_title="Rendimento atteso annuo",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=520)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("⚠️ La frontiera è in-sample: con rendimenti stimati sui dati passati sembra sempre "
               "migliore di quello che sarà. Il confronto onesto è nella scheda Backtest.")

    mt = pd.DataFrame({n: E.metrics(w, mu, cov, uni.returns, rf, bench) for n, w in ports.items()}).T
    pct_cols = [c for c in mt.columns if c in ("Rendimento atteso", "Volatilità", "Max drawdown storico",
                                                "VaR 95% settimanale (storico)", "Tracking error")]
    st.dataframe(mt.style.format({c: "{:.1%}" for c in pct_cols} |
                                 {c: "{:.2f}" for c in mt.columns if c not in pct_cols}),
                 use_container_width=True)

    target_name = st.selectbox("Portafoglio obiettivo", [n for n in ports if n != "Attuale"], index=1)
    wt = ports[target_name]
    total = uni.values_now.sum()
    last = data["close_eur"].ffill().iloc[-1]
    direct = set(pf.loc[pf.proxy == "", "ticker"])  # quote calcolabili solo senza proxy
    rows = []
    for i, s in enumerate(uni.series):
        delta = (wt[i] - uni.weights_now[i]) * total
        px_ = last.get(s, np.nan)
        rows.append({"asset": labels[i], "serie": s, "peso attuale": uni.weights_now[i],
                     "peso obiettivo": wt[i], "differenza €": delta,
                     "quote circa": delta / px_ if s in direct and px_ else np.nan})
    trades = pd.DataFrame(rows).sort_values("differenza €")
    st.dataframe(trades.style.format({"peso attuale": "{:.1%}", "peso obiettivo": "{:.1%}",
                                      "differenza €": "€ {:,.0f}", "quote circa": "{:,.1f}"}),
                 hide_index=True, use_container_width=True)
    st.caption(f"Calcolato sui {fmt_eur(total)} degli asset analizzati. Non considera costi, tasse "
               "sulle plusvalenze né lotti minimi. Non è una raccomandazione di investimento.")

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(ports, index=labels).to_excel(xw, sheet_name="Pesi")
        mt.to_excel(xw, sheet_name="Metriche")
        trades.to_excel(xw, sheet_name="Ribilanciamento", index=False)
        val.drop(columns=["serie"]).to_excel(xw, sheet_name="Portafoglio", index=False)
    st.download_button("Scarica Excel (pesi, metriche, ribilanciamento)", buf.getvalue(),
                       "ottimizzazione.xlsx")

# --------------------------------------------------------------------------- tab backtest
with tab_bt:
    st.caption("Walk-forward out-of-sample: a ogni ribilanciamento i pesi sono stimati solo con i dati "
               "disponibili fino a quel momento, poi applicati alle settimane successive.")
    c1, c2, c3 = st.columns(3)
    lookback = c1.slider("Finestra di stima (settimane)", 26, 260, 104, 13)
    reb = c2.slider("Ribilanciamento ogni (settimane)", 1, 26, 4)
    cost = c3.number_input("Costi di transazione (bp sul turnover)", 0.0, 100.0, 10.0, 1.0)
    bt = E.walk_forward(uni.returns, uni.weights_now, lookback, reb, lo, hi, rf, mu_method, shrink, cost)
    if bt.empty:
        st.warning("Storia troppo corta per questa finestra di stima: allarga la finestra di stima "
                   "nella barra laterale o riduci le settimane qui sopra.")
    else:
        wealth = (1 + bt).cumprod() * 100
        fig = px.line(wealth, title="Valore di 100 € investiti (out-of-sample)")
        fig.update_layout(yaxis_title="", xaxis_title="", legend_title="")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(E.perf_stats(bt, rf).style.format(
            {"CAGR": "{:.1%}", "Volatilità": "{:.1%}", "Sharpe": "{:.2f}", "Max drawdown": "{:.1%}"}),
            use_container_width=True)
        st.caption("'Attuale (pesi fissi)' usa i pesi di oggi anche nel passato: contiene un "
                   "look-ahead implicito, perché i pesi riflettono scelte fatte conoscendo la storia. "
                   "Su finestre brevi le differenze tra strategie sono spesso dentro il rumore statistico.")

# --------------------------------------------------------------------------- tab dati
with tab_dati:
    cov_df = pd.DataFrame({
        "valuta": pd.Series(data["currency"]),
        "primo dato": data["close_eur"].apply(lambda s: s.first_valid_index()),
        "ultimo dato": data["close_eur"].apply(lambda s: s.last_valid_index()),
        "ultimo prezzo EUR": data["close_eur"].ffill().iloc[-1],
    })
    st.dataframe(cov_df, use_container_width=True)
    st.download_button("Scarica prezzi giornalieri in EUR (CSV)",
                       data["close_eur"].to_csv().encode(), "prezzi_eur.csv", "text/csv")
    st.download_button("Scarica prezzi rettificati total return in EUR (CSV)",
                       data["adj_eur"].to_csv().encode(), "prezzi_adj_eur.csv", "text/csv")

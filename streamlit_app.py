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
import storage

st.set_page_config(page_title="Portfolio Manager", page_icon="▪", layout="wide")
ROOT = Path(__file__).parent

# --------------------------------------------------------------------------- stile
ACCENT = "#E8A33D"
COLORS = ["#E8A33D", "#4C8DD6", "#5FB49C", "#C4566A", "#8E7CC3", "#9AA5B1", "#D98C5F", "#3F6E8C"]
st.markdown("""
<style>
  *, *::before, *::after { border-radius: 0 !important; }
  [data-testid="stMetricValue"], [data-testid="stDataFrame"], td, th { font-variant-numeric: tabular-nums; }
  [data-testid="stMetricLabel"] p { text-transform: uppercase; letter-spacing: .06em; font-size: .72rem; color: #8A94A3; }
  button[data-baseweb="tab"] p { text-transform: uppercase; letter-spacing: .08em; font-size: .78rem; font-weight: 600; }
  [data-testid="stSidebar"] h2 { text-transform: uppercase; letter-spacing: .08em; font-size: .8rem; color: #8A94A3;
       border-bottom: 1px solid #252C38; padding-bottom: .35rem; margin-top: .6rem; }
  .pm-header { display:flex; justify-content:space-between; align-items:baseline; border-bottom:2px solid #E8A33D;
       padding-bottom:.4rem; margin-bottom:.6rem; }
  .pm-title { font-size:1.35rem; font-weight:600; letter-spacing:.14em; text-transform:uppercase; }
  .pm-sub { font-family:'IBM Plex Mono', monospace; font-size:.78rem; color:#8A94A3; }
  .block-container { padding-top: 2.2rem; }
</style>
""", unsafe_allow_html=True)


def style_fig(fig, height=None, title=None):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", size=12, color="#D7DCE2"), colorway=COLORS,
        margin=dict(l=10, r=10, t=40 if (title or fig.layout.title.text) else 10, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text="", font=dict(size=11)),
        hoverlabel=dict(font_family="IBM Plex Mono"),
    )
    if title:
        fig.update_layout(title=dict(text=title.upper(), font=dict(size=12, color="#8A94A3"), x=0))
    elif fig.layout.title.text:
        fig.update_layout(title=dict(text=fig.layout.title.text.upper(), font=dict(size=12, color="#8A94A3"), x=0))
    fig.update_xaxes(gridcolor="#1C222C", zerolinecolor="#2A3240", linecolor="#2A3240", showline=True)
    fig.update_yaxes(gridcolor="#1C222C", zerolinecolor="#2A3240", linecolor="#2A3240", showline=True)
    if height:
        fig.update_layout(height=height)
    return fig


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
    st.markdown('<div class="pm-header"><span class="pm-title">Portfolio Manager</span>'
                '<span class="pm-sub">accesso riservato</span></div>', unsafe_allow_html=True)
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


store = storage.get_store(st.secrets, ROOT)


def set_pf(df: pd.DataFrame, name: str | None = None):
    st.session_state.pf = E.clean_portfolio(df)
    if name is not None:
        st.session_state.pf_name = name
    st.session_state.pf_ver = st.session_state.get("pf_ver", 0) + 1  # azzera lo stato dell'editor


if "pf" not in st.session_state:
    set_pf(default_portfolio(), "Default")


def portfolio_editor(pf: pd.DataFrame):
    st.caption("Aggiungi righe in fondo alla tabella (o dalla ricerca nella barra laterale), poi premi "
               "**Applica**. `proxy`: sostituisce del tutto lo strumento quando non è su Yahoo (es. BTP). "
               "`proxy_storia`: usato solo per ricostruire la storia che manca a uno strumento recente "
               "(es. QTUM per VanEck Quantum). `prezzo_manuale`: prezzo per il controvalore; per le "
               "obbligazioni è su 100 di nominale.")
    edited = st.data_editor(
        pf[E.PORTFOLIO_COLUMNS], num_rows="dynamic", use_container_width=True, hide_index=True,
        column_config={
            "tipo": st.column_config.SelectboxColumn(options=["azione", "etf", "obbligazione", "altro"]),
            "includi": st.column_config.CheckboxColumn(default=True),
            "quantita": st.column_config.NumberColumn(format="%.4f", min_value=0.0),
            "prezzo_manuale": st.column_config.NumberColumn(format="%.4f"),
        }, key=f"editor_{st.session_state.get('pf_ver', 0)}")
    b1, b2, b3 = st.columns([1, 1, 2])
    if b1.button("Applica modifiche", type="primary"):
        set_pf(edited)
        st.rerun()
    b2.download_button("Scarica CSV", pf[E.PORTFOLIO_COLUMNS].to_csv(index=False).encode(),
                       "portafoglio.csv", "text/csv")
    up = b3.file_uploader("Carica un portafoglio (CSV)", type="csv", label_visibility="collapsed")
    if up is not None and st.session_state.get("last_upload") != up.file_id:
        st.session_state.last_upload = up.file_id
        set_pf(pd.read_csv(up), Path(up.name).stem)
        st.rerun()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_data(tickers: tuple, start: str) -> dict:
    return E.download_prices(list(tickers), start)


def fmt_eur(x):
    return f"€ {x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Portafoglio")
    try:
        saved = store.list()
        store_err = None
    except Exception as e:  # token o repo non validi
        saved, store_err = [], str(e)
    options = ["Default"] + saved
    cur = st.session_state.get("pf_name", "Default")
    choice = st.selectbox("Portafogli salvati", options,
                          index=options.index(cur) if cur in options else 0)
    c_load, c_new, c_del = st.columns(3)
    if c_new.button("Nuovo", use_container_width=True, help="Portafoglio vuoto, da costruire da zero"):
        set_pf(E.empty_portfolio(), "Nuovo")
        st.rerun()
    if c_load.button("Carica", use_container_width=True):
        try:
            df = default_portfolio() if choice == "Default" else store.load(choice)
            set_pf(df, choice)
            st.rerun()
        except storage.StoreError as e:
            st.error(str(e))
    if c_del.button("Elimina", use_container_width=True, disabled=choice == "Default"):
        try:
            store.delete(choice)
            st.session_state.pf_name = "Default"
            st.toast(f"Eliminato: {choice}")
            st.rerun()
        except storage.StoreError as e:
            st.error(str(e))
    new_name = st.text_input("Salva come", value="" if cur in ("Default", "Nuovo") else cur,
                             placeholder="nome del portafoglio")
    if st.button("Salva portafoglio corrente", use_container_width=True, disabled=not new_name.strip()):
        try:
            nm = store.save(new_name, st.session_state.pf[E.PORTFOLIO_COLUMNS])
            st.session_state.pf_name = nm
            st.toast(f"Salvato: {nm}")
            st.rerun()
        except Exception as e:
            st.error(f"Salvataggio non riuscito: {e}")  # include i messaggi di StoreError
    st.caption(f"Archivio: {store.label}. In uso: **{cur}**")
    if store_err:
        st.error(store_err)

    st.header("Dati")
    if st.button("Aggiorna prezzi", use_container_width=True, type="primary"):
        load_data.clear()
        st.session_state.pop("data_key", None)
    start = st.selectbox("Storico da scaricare dal", ["2015-01-01", "2018-01-01", "2010-01-01"], index=0)

    st.header("Parametri")
    years = st.slider("Finestra di stima (anni)", 1.0, 10.0, 5.0, 0.5)
    short_mode = st.radio("Titoli con storia più corta della finestra", ["ricostruisci", "escludi"],
                          help="ricostruisci: la parte mancante viene stimata con una regressione sul "
                               "proxy_storia (se indicato) o sugli altri asset, più residui ricampionati. "
                               "La finestra resta lunga per tutti. escludi: il titolo non entra nell'analisi.")
    min_overlap = st.slider("Settimane reali minime per ricostruire", 12, 104, 26, 2,
                            disabled=short_mode != "ricostruisci")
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
            labels_ = [f"{r.ticker} · {str(r.nome)[:28]} · {r.borsa}" for r in res.itertuples()]
            pick = st.selectbox("Titolo da aggiungere", range(len(res)), format_func=lambda i: labels_[i])
            qty = st.number_input("Quantità", min_value=0.0, value=1.0, step=1.0)
            if st.button("Aggiungi al portafoglio", use_container_width=True):
                r = res.iloc[pick]
                row = {"nome": r["nome"] or r["ticker"], "ticker": r["ticker"], "quantita": qty,
                       "tipo": E.QUOTE_TYPE.get(str(r["tipo"]).upper(), "altro"), "includi": True}
                set_pf(pd.concat([st.session_state.pf[E.PORTFOLIO_COLUMNS], pd.DataFrame([row])],
                                 ignore_index=True))
                st.toast(f"Aggiunto {r['ticker']}")
                st.rerun()

pf = st.session_state.pf
if pf.empty:
    st.markdown(f'<div class="pm-header"><span class="pm-title">Portfolio Manager</span>'
                f'<span class="pm-sub">{st.session_state.get("pf_name", "Nuovo")} · vuoto</span></div>',
                unsafe_allow_html=True)
    st.info("Portafoglio vuoto. Cerca un titolo nella barra laterale e premi **Aggiungi al portafoglio**, "
            "oppure scrivi ticker e quantità nella tabella e premi **Applica**. Per l'analisi servono "
            "almeno 2 titoli.")
    portfolio_editor(pf)
    st.stop()
tickers = (set(pf.loc[pf.proxy == "", "ticker"]) | set(pf.loc[pf.proxy != "", "proxy"])
           | set(pf.loc[pf.proxy_storia != "", "proxy_storia"]))
if bench_ticker:
    tickers.add(bench_ticker)
key = (tuple(sorted(tickers)), start)
with st.spinner("Scarico i prezzi da Yahoo Finance..."):
    data = load_data(*key)

st.markdown(f'<div class="pm-header"><span class="pm-title">Portfolio Manager</span>'
            f'<span class="pm-sub">{st.session_state.get("pf_name", "Default")} · prezzi al '
            f'{data["close_eur"].index.max():%d/%m/%Y} · download {data["updated"]} · EUR</span></div>',
            unsafe_allow_html=True)
if data["failed"]:
    st.warning("Nessun dato da Yahoo per: " + ", ".join(data["failed"]))
if data["splits"]:
    st.info("Frazionamenti corretti automaticamente: " +
            "; ".join(f"{t} il {d} ({r})" for t, d, r in data["splits"]))

val = E.valuation(pf, data)
uni = E.build_universe(val, data, years, short_mode, min_overlap)
bench = None
if bench_ticker in data["adj_eur"].columns:
    bench = data["adj_eur"][bench_ticker].resample("W-FRI").last().pct_change(fill_method=None)

tab_pf, tab_div, tab_opt, tab_bt, tab_dati = st.tabs(
    ["Portafoglio", "Diversificazione", "Ottimizzazione", "Backtest", "Dati"])

# --------------------------------------------------------------------------- tab portafoglio
with tab_pf:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Controvalore", fmt_eur(val["valore_eur"].sum()), border=True)
    c2.metric("Posizioni", len(val), border=True)
    c3.metric("Asset analizzati", len(uni.series), border=True)
    c4.metric("Senza prezzo", int((val["fonte_prezzo"] == "mancante").sum()), border=True)

    st.subheader("Posizioni")
    portfolio_editor(pf)

    show = val[["nome", "ticker", "tipo", "quantita", "prezzo_eur", "fonte_prezzo", "valore_eur", "peso"]]
    st.dataframe(show.style.format({"prezzo_eur": "{:,.3f}", "valore_eur": "€ {:,.2f}",
                                    "peso": "{:.1%}", "quantita": "{:,.2f}"}),
                 hide_index=True, use_container_width=True)
    g1, g2 = st.columns([1, 2])
    by_type = val.groupby("tipo", as_index=False)["peso"].sum().sort_values("peso")
    fig = px.bar(by_type, x="peso", y="tipo", orientation="h", text_auto=".1%")
    fig.update_traces(marker_color=ACCENT)
    fig.update_layout(xaxis_tickformat=".0%", xaxis_title="", yaxis_title="")
    g1.plotly_chart(style_fig(fig, 60 + 45 * len(by_type), "Allocazione per tipo"), use_container_width=True)
    by_pos = val.sort_values("peso")
    fig = px.bar(by_pos, x="peso", y="nome", orientation="h", color="tipo", text_auto=".1%")
    fig.update_layout(xaxis_tickformat=".0%", xaxis_title="", yaxis_title="")
    g2.plotly_chart(style_fig(fig, 80 + 26 * len(by_pos), "Allocazione per posizione"), use_container_width=True)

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
    if not uni.backfill.empty:
        st.info(f"Storia ricostruita per {len(uni.backfill)} strumento/i recente/i: i rendimenti mancanti "
                "sono stimati per regressione nel periodo comune, senza estendere al passato l'alpha "
                "osservato. Il R² è in-sample: più è basso, più la parte ricostruita è incerta.")
        st.dataframe(uni.backfill.style.format({"R² nel periodo comune": "{:.2f}"}),
                     hide_index=True, use_container_width=True)
    if not uni.excluded.empty:
        with st.expander(f"{len(uni.excluded)} posizioni escluse dall'analisi"):
            st.dataframe(uni.excluded, hide_index=True, use_container_width=True)
    m = E.metrics(uni.weights_now, mu, cov, uni.returns, rf, bench)
    cols = st.columns(5)
    for i, (k, v) in enumerate(m.items()):
        pct = k in ("Rendimento atteso", "Volatilità", "Max drawdown storico",
                    "VaR 95% settimanale (storico)", "Tracking error")
        cols[i % 5].metric(k, f"{v:.1%}" if pct else f"{v:.2f}", border=True)
    st.caption("Diversification ratio = media ponderata delle volatilità / volatilità del portafoglio. "
               "N effettivo di rischio = esponenziale dell'entropia dei contributi al rischio: indica "
               "quante fonti di rischio indipendenti hai davvero.")

    rc = E.risk_contributions(uni.weights_now, cov)
    dfrc = pd.DataFrame({"asset": labels, "Peso": uni.weights_now, "Contributo al rischio": rc})
    dfrc = dfrc.sort_values("Contributo al rischio", ascending=True)
    fig = go.Figure()
    fig.add_bar(y=dfrc["asset"], x=dfrc["Peso"], name="Peso", orientation="h", marker_color="#4C8DD6")
    fig.add_bar(y=dfrc["asset"], x=dfrc["Contributo al rischio"], name="Contributo al rischio",
                orientation="h", marker_color=ACCENT)
    fig.update_layout(barmode="group", xaxis_tickformat=".0%")
    st.plotly_chart(style_fig(fig, 80 + 30 * len(labels), "Peso vs contributo al rischio"),
                    use_container_width=True)

    corr = uni.returns.corr()
    corr.index = corr.columns = labels
    fig = px.imshow(corr, color_continuous_scale=[[0, "#4C8DD6"], [0.5, "#121722"], [1, "#C4566A"]],
                    zmin=-1, zmax=1, text_auto=".2f", aspect="auto")
    fig.update_traces(textfont_size=10)
    st.plotly_chart(style_fig(fig, 200 + 30 * len(labels), "Correlazioni dei rendimenti settimanali"),
                    use_container_width=True)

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
    fig.add_scatter(x=fr["vol"], y=fr["rend"], mode="lines", name="Frontiera efficiente",
                    line=dict(color="#D7DCE2", width=1.5))
    sig = np.sqrt(np.diag(cov))
    fig.add_scatter(x=sig, y=mu, mode="markers", name="Singoli asset", text=labels,
                    hovertemplate="%{text}<br>vol %{x:.1%}<br>rend %{y:.1%}<extra></extra>",
                    marker=dict(size=7, symbol="square", color="#5A6475"))
    for i, (n, w) in enumerate(ports.items()):
        fig.add_scatter(x=[np.sqrt(w @ cov @ w)], y=[w @ mu], mode="markers", name=n,
                        marker=dict(size=13, symbol="square" if n != "Attuale" else "x",
                                    color=COLORS[i % len(COLORS)], line=dict(width=1, color="#0B0E13")))
    fig.update_layout(xaxis_title="Volatilità annua", yaxis_title="Rendimento atteso annuo",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    st.plotly_chart(style_fig(fig, 520, "Frontiera efficiente (in-sample)"), use_container_width=True)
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
        fig = px.line(wealth)
        fig.update_traces(line=dict(width=1.6))
        fig.update_layout(yaxis_title="", xaxis_title="")
        st.plotly_chart(style_fig(fig, 460, "Valore di 100 € investiti (out-of-sample)"),
                        use_container_width=True)
        st.dataframe(E.perf_stats(bt, rf).style.format(
            {"CAGR": "{:.1%}", "Volatilità": "{:.1%}", "Sharpe": "{:.2f}", "Max drawdown": "{:.1%}"}),
            use_container_width=True)
        if not uni.backfill.empty:
            st.caption("Attenzione: per gli strumenti con storia ricostruita il passato è stimato con "
                       "relazioni osservate dopo, quindi su quel tratto il backtest non è del tutto "
                       "out-of-sample.")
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

# Portfolio Manager

App Streamlit per analizzare diversificazione e composizione ottima di un portafoglio.

- Prezzi giornalieri da Yahoo Finance (`yfinance`), convertiti in EUR, con correzione automatica dei frazionamenti non rettificati.
- Rendimenti settimanali total return, covarianza Ledoit-Wolf.
- Diversificazione: contributi al rischio, correlazioni, diversification ratio, numero effettivo di fonti di rischio, beta e tracking error.
- Ottimizzazione con vincoli di peso: minimum variance, max Sharpe, risk parity, max diversification, frontiera efficiente.
- Backtest walk-forward out-of-sample con costi di transazione.
- Ticker liberi: si aggiungono dalla tabella; gli strumenti non presenti su Yahoo (es. BTP) usano un `proxy` per la storia e un `prezzo_manuale` per il controvalore.
- Strumenti recenti: la storia mancante viene ricostruita (regressione alla Stambaugh sul `proxy_storia` o, se assente, ridge sugli altri asset, più residui ricampionati, senza estendere l'alpha al passato). La finestra di stima resta lunga per tutti.

## Configurazione

Secrets (Streamlit Cloud: Settings > Secrets, in locale `.streamlit/secrets.toml`):

```toml
APP_PASSWORD = "..."
PORTFOLIO_CSV = """
nome,ticker,quantita,tipo,proxy,prezzo_manuale,includi
...
"""
```

Senza `PORTFOLIO_CSV` l'app parte da `portafoglio_esempio.csv`.

### Portafogli salvati

In locale vengono salvati nella cartella `portafogli/` (esclusa da git). Su Streamlit Cloud il disco non è
permanente, quindi si usa una repo GitHub **privata** separata:

```toml
GITHUB_TOKEN = "github_pat_..."   # fine-grained, solo quella repo, permesso Contents: Read and write
DATA_REPO = "utente/ptfmanager-data"
```

## Avvio in locale

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Non è una consulenza finanziaria: i risultati dipendono da stime sui dati passati.

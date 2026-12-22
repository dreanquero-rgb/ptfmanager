# Portfolio Manager

Streamlit app to analyse the diversification and optimal composition of a portfolio.

- Daily prices from Yahoo Finance (`yfinance`), converted to EUR, with automatic correction of splits Yahoo misses. Currency subunits (GBp, ILA, ZAc) are handled.
- Weekly total-return returns, Ledoit-Wolf covariance.
- Diversification: risk contributions, correlations, diversification ratio, effective number of risk sources, beta and tracking error.
- Optimisation with weight bounds: minimum variance, max Sharpe, risk parity, max diversification, efficient frontier.
- Walk-forward out-of-sample backtest with transaction costs.
- Strategy tab: library of published strategies (momentum 12-1, short-term reversal, short-term momentum on high turnover, 52-week high, low volatility, trend) backtested on daily prices over a preset or custom universe. Signals use only past data, with an execution lag; costs on turnover; comparison with the equal-weight universe; hold-out period kept aside; t-stat, Probabilistic and Deflated Sharpe Ratio counting the configurations tried in the session. Strategies that need fundamentals, option prices or intraday data are listed with the data they require. Universes are today's tickers, so results carry survivorship bias.
- Any ticker: add it from the table or from the search. Instruments not on Yahoo (e.g. Italian BTPs) use a `proxy` for the history and a `manual_price` for the market value.
- Recent instruments: missing history is reconstructed (Stambaugh-style regression on the `history_proxy` or, if empty, ridge on the other assets, plus resampled residuals; alpha is not extended into the past), so the estimation window stays long for everything.
- Saved portfolios: new, load, save, delete.

## Portfolio CSV

```
name,ticker,quantity,type,proxy,history_proxy,manual_price,include
Vanguard FTSE All-World Acc,VWCE.MI,50,etf,,,,True
```

`type` is one of `stock`, `etf`, `bond`, `other`. CSVs with the Italian column names used by earlier versions still load.

## Configuration

Secrets (Streamlit Cloud: Settings > Secrets, locally `.streamlit/secrets.toml`):

```toml
APP_PASSWORD = "..."
PORTFOLIO_CSV = """
name,ticker,quantity,type,proxy,history_proxy,manual_price,include
...
"""
```

Without `PORTFOLIO_CSV` the app starts from `example_portfolio.csv`.

### Saved portfolios

Locally they are saved in the `portafogli/` folder. On Streamlit Cloud the disk is not persistent, so they are stored on GitHub:

```toml
GITHUB_TOKEN = "github_pat_..."   # fine-grained, Contents: Read and write on that repo only
DATA_REPO = "user/repo"
DATA_BRANCH = "data"              # optional; keeps saves off the branch Streamlit deploys from
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Not financial advice: results depend on estimates from past data.

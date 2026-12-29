# Portfolio Manager

Streamlit app to follow a portfolio: what it is worth, how much risk it carries, and which orders would bring it to a target.

| Page | What it answers |
|---|---|
| **Overview** | Value, last session, what deserves a look today, and where the money and the risk are |
| **Holdings** | Every position with the source and time of its price, gains, editing, search, import and export |
| **Performance** | Today's holdings against the benchmark: growth, falls, month by month |
| **Risk** | Volatility, bad week, independent bets, past crises replayed on today's holdings, correlations |
| **Rebalance** | Five targets, how uncertain each one is, and orders in whole units with commissions and tax |
| **Backtest** | The same methods out of sample, and whether the difference is more than luck |
| **Strategy** | Six published signals on the S&P 500 as it was each day, on asset classes, and on every US stock since 1926 |

## How the numbers are made

- **Prices.** Yahoo Finance, converted to EUR, with splits Yahoo misses corrected. When today's daily bar is empty the last trade is used, and each price keeps its own time. Currency subunits (GBp, ILA, ZAc) are handled.
- **History.** Today's quantities at past prices. It is not a track record: purchases and sales are not known.
- **Estimates.** Weekly total returns, finished weeks only, Ledoit-Wolf covariance. Recent instruments get the missing years from a regression on their `history_proxy` or on the other assets, without extending their recent extra return into the past.
- **Independent bets.** Squared diversification ratio (Choueifaty, Froidure & Reynier 2013). It replaced a count of risk contributions that ignored correlation and looked far too good.
- **Unusual moves.** A move is flagged when, net of the market, it is 5 times the median daily move of the last 120 sessions. On a 19-position portfolio this gave about one flag a week over three years; twice the median gave one almost every day.
- **Orders.** Purchases shrink until fees and tax fit in the money available. Tax applies to gains only and needs the average cost; 26% and 12.5% (government bonds) are the Italian rates in 2026.
- **More than luck.** Paired block bootstrap of the Sharpe difference against equal weight, Holm correction, both halves of the period, double costs.

## Portfolio file

```
name,ticker,quantity,type,avg_cost,proxy,history_proxy,manual_price,include
Vanguard FTSE All-World Acc,VWCE.MI,50,etf,120.5,,,,True
```

Only `ticker` and `quantity` are required. `type` is `stock`, `etf`, `bond` or `other`; for bonds the quantity is the nominal and prices are per 100. `proxy` stands in for an instrument that is not on Yahoo. Files from earlier versions, Italian column names included, still load.

## Secrets

Streamlit Cloud: Settings, then Secrets. Locally: `.streamlit/secrets.toml`.

```toml
APP_PASSWORD = "..."
# where portfolios are saved: Streamlit Cloud does not keep files
GITHUB_TOKEN = "github_pat_..."   # fine-grained, Contents: read and write, on that repository only
DATA_REPO = "user/repo"
DATA_BRANCH = "data"              # keeps saves off the branch Streamlit deploys from
```

The password protects the app, not the repository. **If `DATA_REPO` is public, anyone can read the saved portfolios.**

## Strategy page

**Lists that do not know the future.** The main universe is the S&P 500 with its members of each day, from `data/sp500_members.csv`. A stock can be bought only while it is a member; a delisted one is closed at its last price. Yahoo no longer has every company that left, so the page shows how much of the index is covered each year and measures the bias that remains against RSP, the fund that owns the index in equal parts. From 2006 to 2023 it was about 1.7% a year.

**A century of US stocks.** Momentum, reversal and low volatility on all NYSE, AMEX and NASDAQ stocks, delisted included, from Ken French's Data Library. Read at run time, not stored here.

**Verdict.** A strategy is promising only if its alpha against the list has a t of 3 or more, a Deflated Sharpe Ratio of at least 95% counting every attempt ever recorded, and shows up in both halves of the period. Then the years after a fixed day, hidden until that moment, can be opened once. Attempts are saved in `strategy_trials.json` next to the portfolios. "Try to prove it is luck" compares the strategy with copies that pick stocks at random.

To refresh the membership list: `python tools/build_sp500_members.py`. It starts from [fja05680/sp500](https://github.com/fja05680/sp500) (MIT License), follows ticker changes, and refuses tickers that now belong to another company: Yahoo answers `WM` with Waste Management, not with Washington Mutual.

## Development

```bash
pip install -r requirements.txt pytest
streamlit run streamlit_app.py
pytest
```

`engine.py` holds prices, estimates and optimisation; `analytics.py` everything built on them; `strategies.py`, `universe.py` and `french.py` the Strategy page; `views/` one file per page. Typeface: Archivo, SIL Open Font License (`static/`).

Not investment or tax advice.

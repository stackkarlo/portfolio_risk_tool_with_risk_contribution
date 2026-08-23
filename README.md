# Portfolio Risk & Optimization Tool

An interactive Python tool for analyzing and optimizing investment portfolios,
built on Modern Portfolio Theory (Markowitz, 1952). Enter your own tickers
and weights, and get back risk/return metrics, a correlation matrix, and an
interactive efficient frontier chart showing where your portfolio sits
relative to the optimal risk/return trade-off.

## Status

This is the **foundation** of a larger project. Currently implemented:

- ✅ Data fetching from Yahoo Finance (`yfinance`)
- ✅ Risk & return metrics: annualized return, CAGR, volatility, Sharpe ratio,
  Sortino ratio, maximum drawdown
- ✅ Correlation matrix
- ✅ Portfolio optimization: max Sharpe ratio, min volatility, max return
- ✅ Efficient frontier calculation & interactive Plotly visualization
- ✅ Risk contribution analysis (which holdings actually drive portfolio risk)
- ✅ Ledoit-Wolf covariance shrinkage (more stable risk estimates)
- ✅ Black-Litterman expected returns (market-implied returns + optional views)

**Planned next:**

- ⬜ Sector / issuer concentration analysis
- ⬜ Weight-change scenario analysis
- ⬜ Streamlit dashboard (live sliders, no more editing Python to change weights)

## Why this project

Most "portfolio tracker" tutorials stop at plotting returns. This one
implements the actual math a quant/analyst would use: mean-variance
optimization solved with `scipy.optimize`, proper annualization of returns
and covariance, downside-only risk (Sortino), and a numerically traced
efficient frontier — not a canned formula.

## Project structure

```
portfolio_risk_tool/
├── data_loader.py      # Fetches prices from Yahoo Finance, computes returns
├── metrics.py           # Return/risk metrics (Sharpe, Sortino, drawdown, correlation)
├── optimization.py      # Mean-variance optimization + efficient frontier
├── risk_contribution.py # Decomposes total portfolio risk by holding
├── covariance_shrinkage.py  # Ledoit-Wolf shrinkage for a more stable covariance matrix
├── black_litterman.py       # Market-implied returns + investor views
├── visualization.py     # Interactive Plotly charts
├── example.py            # End-to-end demo script
└── requirements.txt
```

Each module is independent and reusable — `optimization.py` doesn't know or
care where `mean_returns` and `cov_matrix` came from, so it will plug
straight into a Streamlit app later without changes.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Edit the tickers/weights at the top of `example.py`, then run:

```bash
python example.py
```

This prints your portfolio's metrics to the console and saves two
interactive charts you can open in a browser:
- `efficient_frontier.html`
- `correlation_matrix.html`

### Using the modules directly

```python
from data_loader import PortfolioDataLoader
from metrics import annualized_mean_returns, annualized_covariance, portfolio_summary
from optimization import max_sharpe_portfolio, efficient_frontier
from visualization import plot_efficient_frontier
import pandas as pd

# 1. Get data
loader = PortfolioDataLoader(["AAPL", "MSFT", "GOOGL"], start="2020-01-01")
returns = loader.compute_returns()

# 2. Metrics
mean_returns = annualized_mean_returns(returns)
cov_matrix = annualized_covariance(returns)

my_weights = pd.Series([0.5, 0.3, 0.2], index=["AAPL", "MSFT", "GOOGL"])
print(portfolio_summary(returns, my_weights, risk_free_rate=0.03))

# 3. Optimize
best = max_sharpe_portfolio(mean_returns, cov_matrix, risk_free_rate=0.03)
print(best["weights"])

# 4. Visualize
frontier = efficient_frontier(mean_returns, cov_matrix)
fig = plot_efficient_frontier(frontier, max_sharpe=best)
fig.show()
```

## Weight vs. risk contribution

A holding's share of *risk* is not the same as its share of *weight*. Two
25%-weighted holdings can contribute very different amounts of risk to the
portfolio, depending on how correlated they are with everything else.
`risk_contribution.py` decomposes total portfolio volatility exactly
(component contributions sum precisely to total volatility — this follows
from Euler's homogeneous function theorem, not an approximation):

```python
from risk_contribution import risk_contribution_summary

summary = risk_contribution_summary(my_weights, cov_matrix)
print(summary)
#            weight  pct_risk_contribution  risk_to_weight_ratio
# WRT1V.HE     0.25                   0.304                  1.21
# NDA-FI.HE    0.25                   0.269                  1.08
# NOKIA.HE     0.25                   0.248                  0.99
# NESTE.HE     0.25                   0.179                  0.72
```

A ratio above 1 means that holding is punching above its weight in terms of
risk — usually because it's highly correlated with the rest of the
portfolio. Below 1 means it's genuinely diversifying.

## Why naive optimization inputs are dangerous

`max_sharpe_portfolio()` fed with the raw historical mean and sample
covariance is extremely sensitive to estimation noise — a common failure
mode is putting close to 100% of the portfolio into whichever one or two
assets happened to have the best historical average return over the
specific window used, even if that average is mostly noise. Two
industry-standard fixes are included:

**Ledoit-Wolf covariance shrinkage** (`covariance_shrinkage.py`) blends
the noisy sample covariance matrix with a simpler, low-noise target,
using the asymptotically optimal blend ratio derived by Ledoit & Wolf
(2004):

```python
from covariance_shrinkage import shrink_covariance_matrix

cov_matrix_shrunk = shrink_covariance_matrix(returns)
```

**Black-Litterman expected returns** (`black_litterman.py`) replaces the
noisy historical mean with the return implied by current market-cap
weights (assumed to already be roughly optimal), optionally blended with
your own views:

```python
from black_litterman import market_cap_weights, black_litterman_returns

market_caps = loader.fetch_market_caps()
mkt_weights = market_cap_weights(market_caps)

views = [{"assets": {"NDA-FI.HE": 1.0, "SAMPO.HE": -1.0}, "return": 0.03}]
confidences = [0.6]  # 60% confident

bl_returns = black_litterman_returns(cov_matrix_shrunk, mkt_weights, views, confidences)
```

Both are drop-in replacements: feed `cov_matrix_shrunk` and `bl_returns`
into `optimization.py` exactly where you'd use
`annualized_covariance()`/`annualized_mean_returns()`. `example.py` runs
both versions side by side so you can see how much the weights change.

**Currency note:** if your tickers are listed in different currencies
(e.g. Nordic stocks on both Nasdaq Helsinki in EUR and Nasdaq Stockholm in
SEK), `fetch_market_caps()` automatically detects this and converts every
market cap into a single common currency (using a live FX rate from
Yahoo Finance) before computing weights. Without this, a SEK-denominated
company would look ~11x larger than an equally-sized EUR company purely
from the currency units, badly distorting the Black-Litterman results.

## The math, briefly

- **Returns, not prices**: all statistics are computed on simple daily
  returns, since portfolio return is an exact weighted sum of asset
  returns only for simple (not log) returns.
- **Sharpe ratio** = (return − risk-free rate) / volatility — reward per
  unit of *total* risk.
- **Sortino ratio** = (return − risk-free rate) / downside deviation —
  reward per unit of *downside-only* risk; doesn't penalize upside swings.
- **Efficient frontier**: for each target return, `scipy.optimize.minimize`
  (SLSQP) finds the weights that minimize `sqrt(wᵀ · Cov · w)` subject to
  `Σw = 1` and the return target — the textbook Markowitz problem.

## Disclaimer

This tool is for educational and analytical purposes. It is not financial
advice. Past performance (which is all historical price data can show you)
does not guarantee future results.

## License

MIT

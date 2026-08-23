"""
example.py
===========
End-to-end demo of the toolkit:
  1) fetch price data for your tickers from Yahoo Finance,
  2) compute risk/return metrics and the correlation matrix,
  3) run portfolio optimization (max Sharpe, min volatility),
  4) trace the efficient frontier and plot it with your own portfolio
     marked on it.

Run this file directly:
    python example.py

It will print metrics to the console and save two interactive HTML charts
(efficient_frontier.html, correlation_matrix.html) that you can open in
any browser.
"""

import numpy as np
import pandas as pd

from data_loader import PortfolioDataLoader
from metrics import (
    annualized_mean_returns,
    annualized_covariance,
    correlation_matrix,
    portfolio_summary,
)
from optimization import (
    max_sharpe_portfolio,
    min_volatility_portfolio,
    efficient_frontier,
    portfolio_performance,
)
from risk_contribution import risk_contribution_summary
from covariance_shrinkage import shrink_covariance_matrix, shrinkage_intensity
from black_litterman import market_cap_weights, market_implied_returns, black_litterman_returns
from visualization import (
    plot_efficient_frontier,
    plot_correlation_heatmap,
    plot_risk_contribution,
)


# ---------------------------------------------------------------------------
# 1) DEFINE YOUR PORTFOLIO -- edit this section with your own tickers/weights
# ---------------------------------------------------------------------------
TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"]
WEIGHTS = pd.Series([0.30, 0.25, 0.20, 0.15, 0.10], index=TICKERS)  # must sum to 1.0
START_DATE = "2020-01-01"
RISK_FREE_RATE = 0.03  # annualized -- e.g. current ~3-month T-bill / euribor yield

assert abs(WEIGHTS.sum() - 1.0) < 1e-6, "Weights must sum to 1.0"

# ---------------------------------------------------------------------------
# 2) FETCH DATA
# ---------------------------------------------------------------------------
loader = PortfolioDataLoader(TICKERS, start=START_DATE)
prices = loader.fetch_prices()
returns = loader.compute_returns()
print(f"Loaded {len(returns)} trading days of data for {list(returns.columns)}\n")

# ---------------------------------------------------------------------------
# 3) RISK & RETURN METRICS
# ---------------------------------------------------------------------------
mean_returns = annualized_mean_returns(returns)
cov_matrix = annualized_covariance(returns)
corr = correlation_matrix(returns)

print("Annualized expected return per asset:")
print(mean_returns.round(3), "\n")

print("Correlation matrix:")
print(corr.round(2), "\n")

summary = portfolio_summary(returns, WEIGHTS, risk_free_rate=RISK_FREE_RATE)
print("Your portfolio's metrics:")
for key, value in summary.items():
    print(f"  {key:20s}: {value:.2%}" if key != "sharpe_ratio" and key != "sortino_ratio" else f"  {key:20s}: {value:.2f}")

# ---------------------------------------------------------------------------
# 4) RISK CONTRIBUTION -- where does your portfolio's risk actually come from?
# ---------------------------------------------------------------------------
risk_summary = risk_contribution_summary(WEIGHTS, cov_matrix)
print("\nRisk contribution (weight vs. share of total portfolio risk):")
print(risk_summary.round(3))
print(
    "  -> risk_to_weight_ratio > 1 means that holding drives MORE risk than "
    "its weight suggests (usually high correlation with the rest);\n"
    "     < 1 means it's diversifying the portfolio."
)

risk_fig = plot_risk_contribution(risk_summary)
risk_fig.write_html("risk_contribution.html")
print("Saved interactive chart -> risk_contribution.html")

# ---------------------------------------------------------------------------
# 5) OPTIMIZATION
# ---------------------------------------------------------------------------
best_sharpe = max_sharpe_portfolio(mean_returns, cov_matrix, RISK_FREE_RATE)
lowest_vol = min_volatility_portfolio(mean_returns, cov_matrix)

print("\nMax-Sharpe portfolio weights:")
print(best_sharpe["weights"].round(3))

print("\nMin-volatility portfolio weights:")
print(lowest_vol["weights"].round(3))

# ---------------------------------------------------------------------------
# 6) EFFICIENT FRONTIER + VISUALIZATION
# ---------------------------------------------------------------------------
frontier = efficient_frontier(mean_returns, cov_matrix, n_points=50)

current_return, current_vol = portfolio_performance(WEIGHTS.values, mean_returns, cov_matrix)
current_portfolio = {"return": current_return, "volatility": current_vol}

asset_points = pd.DataFrame({
    "return": mean_returns,
    "volatility": np.sqrt(np.diag(cov_matrix)),
})

fig = plot_efficient_frontier(
    frontier,
    current_portfolio=current_portfolio,
    max_sharpe=best_sharpe,
    min_vol=lowest_vol,
    asset_points=asset_points,
)
fig.write_html("efficient_frontier.html")
print("\nSaved interactive chart -> efficient_frontier.html")

heatmap = plot_correlation_heatmap(corr)
heatmap.write_html("correlation_matrix.html")
print("Saved interactive chart -> correlation_matrix.html")

# Uncomment to pop the charts open directly instead of / as well as saving them:
# fig.show()
# heatmap.show()

# ---------------------------------------------------------------------------
# 7) BETTER INPUTS: shrinkage covariance + Black-Litterman expected returns
# ---------------------------------------------------------------------------
# The naive optimization above uses the raw historical mean/covariance as
# inputs -- both are noisy estimates, and the optimizer over-fits to that
# noise (that's usually why max-Sharpe piles almost everything into 1-2
# assets). This section swaps in more robust estimates and re-runs
# max-Sharpe to compare, without changing anything above.

# 7a) Shrinkage covariance -- pulls the noisy sample covariance toward a
# simpler, more stable target (see covariance_shrinkage.py for the math).
cov_matrix_shrunk = shrink_covariance_matrix(returns)
print(f"\nLedoit-Wolf shrinkage intensity: {shrinkage_intensity(returns):.3f} "
      f"(0 = sample covariance was already reliable, 1 = fully shrunk to "
      f"the simple target)")

# 7b) Black-Litterman expected returns -- replaces the noisy historical
# mean with the market-implied prior (optionally blended with your own
# views). Needs each ticker's market cap, fetched live from Yahoo Finance.
market_caps = loader.fetch_market_caps()
if len(market_caps) == len(TICKERS):
    mkt_weights = market_cap_weights(market_caps)

    # EDIT THIS: add your own views here, or leave both lists empty to use
    # the pure market-implied returns with no personal opinions mixed in.
    #   Absolute view:  {"assets": {"TICKER": 1.0}, "return": 0.15}
    #   Relative view:  {"assets": {"TICKER_A": 1.0, "TICKER_B": -1.0}, "return": 0.03}
    my_views = []
    my_confidences = []  # one confidence in (0, 1] per view, same order

    bl_returns = black_litterman_returns(
        cov_matrix_shrunk, mkt_weights, my_views, my_confidences
    )

    print("\nExpected returns: naive historical mean vs. Black-Litterman:")
    comparison = pd.DataFrame({
        "historical_mean": mean_returns,
        "black_litterman": bl_returns,
    })
    print(comparison.round(3))

    # 7c) Re-run max-Sharpe with the improved inputs and compare side by side.
    best_sharpe_improved = max_sharpe_portfolio(
        bl_returns, cov_matrix_shrunk, RISK_FREE_RATE
    )
    print("\nMax-Sharpe weights -- naive historical inputs:")
    print(best_sharpe["weights"].round(3))
    print("Max-Sharpe weights -- shrinkage covariance + Black-Litterman returns:")
    print(best_sharpe_improved["weights"].round(3))
    print(
        "\nIf the two weight sets look wildly different, that gap IS the "
        "estimation noise the naive version was overfitting to."
    )
else:
    print(
        "\nSkipped Black-Litterman: could not fetch market cap for every "
        "ticker (see warnings above)."
    )

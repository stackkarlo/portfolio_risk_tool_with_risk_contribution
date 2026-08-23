"""
optimization.py
=================
Implements Modern Portfolio Theory (Markowitz, 1952) optimization:
finding portfolio weights that either

  - maximize the Sharpe ratio (the best risk-adjusted return),
  - minimize volatility (the "safest" possible portfolio), or
  - maximize expected return (ignoring risk),

and tracing out the "efficient frontier" -- the curve of portfolios that
deliver the lowest possible risk for every attainable level of return. Any
portfolio NOT on this curve is, by definition, inefficient: you could get
more return for the same risk, or less risk for the same return, by
reallocating.

All optimizations use scipy.optimize.minimize with the SLSQP algorithm,
which supports both equality constraints (weights must sum to 1) and
per-asset bounds (e.g. no short-selling: each weight between 0% and 100%).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def portfolio_performance(
    weights: np.ndarray, mean_returns: pd.Series, cov_matrix: pd.DataFrame
) -> tuple[float, float]:
    """
    Returns (expected annual return, annual volatility) for a given weight
    vector. mean_returns and cov_matrix must already be ANNUALIZED
    (see metrics.annualized_mean_returns / annualized_covariance).

    The volatility formula sqrt(w^T . Cov . w) is the whole reason
    covariance -- not just each asset's own volatility -- matters: it's
    where the diversification benefit (or penalty) between correlated
    assets enters the math.
    """
    weights = np.asarray(weights)
    port_return = float(np.dot(weights, mean_returns))
    port_vol = float(np.sqrt(weights.T @ cov_matrix @ weights))
    return port_return, port_vol


# ---------------------------------------------------------------------------
# Objective functions (scipy.optimize.minimize only MINIMIZES, so
# "maximize Sharpe" becomes "minimize negative Sharpe", etc.)
# ---------------------------------------------------------------------------

def _neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
    port_return, port_vol = portfolio_performance(weights, mean_returns, cov_matrix)
    return -(port_return - risk_free_rate) / port_vol


def _portfolio_vol(weights, mean_returns, cov_matrix):
    return portfolio_performance(weights, mean_returns, cov_matrix)[1]


def _negative_return(weights, mean_returns, cov_matrix):
    return -portfolio_performance(weights, mean_returns, cov_matrix)[0]


def _default_bounds(n_assets: int, allow_short: bool = False):
    """Per-asset weight bounds. Long-only (0% to 100%) by default -- set allow_short=True to permit short positions."""
    if allow_short:
        return tuple((-1.0, 1.0) for _ in range(n_assets))
    return tuple((0.0, 1.0) for _ in range(n_assets))


def _weights_sum_to_one() -> dict:
    """Equality constraint used by every optimization: weights sum to 1 (fully invested, no leverage, no idle cash)."""
    return {"type": "eq", "fun": lambda w: np.sum(w) - 1}


# ---------------------------------------------------------------------------
# Individual optimization targets
# ---------------------------------------------------------------------------

def max_sharpe_portfolio(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.0,
    allow_short: bool = False,
) -> dict:
    """Finds the portfolio weights that maximize the Sharpe ratio -- the 'best risk-adjusted' portfolio."""
    n = len(mean_returns)
    init_guess = np.repeat(1 / n, n)  # start from an equal-weight guess

    result = minimize(
        _neg_sharpe_ratio,
        init_guess,
        args=(mean_returns, cov_matrix, risk_free_rate),
        method="SLSQP",
        bounds=_default_bounds(n, allow_short),
        constraints=[_weights_sum_to_one()],
    )
    return _package_result(result, mean_returns, cov_matrix, risk_free_rate)


def min_volatility_portfolio(
    mean_returns: pd.Series, cov_matrix: pd.DataFrame, allow_short: bool = False
) -> dict:
    """Finds the portfolio weights with the lowest possible volatility -- the 'safest' portfolio."""
    n = len(mean_returns)
    init_guess = np.repeat(1 / n, n)

    result = minimize(
        _portfolio_vol,
        init_guess,
        args=(mean_returns, cov_matrix),
        method="SLSQP",
        bounds=_default_bounds(n, allow_short),
        constraints=[_weights_sum_to_one()],
    )
    return _package_result(result, mean_returns, cov_matrix, risk_free_rate=0.0)


def max_return_portfolio(
    mean_returns: pd.Series, cov_matrix: pd.DataFrame, allow_short: bool = False
) -> dict:
    """
    Finds the portfolio weights with the highest expected return.

    Note: with no penalty for risk, a long-only optimizer will simply put
    100% into whichever single asset has the highest expected return. It's
    included mainly to anchor the top end of the efficient frontier.
    """
    n = len(mean_returns)
    init_guess = np.repeat(1 / n, n)

    result = minimize(
        _negative_return,
        init_guess,
        args=(mean_returns, cov_matrix),
        method="SLSQP",
        bounds=_default_bounds(n, allow_short),
        constraints=[_weights_sum_to_one()],
    )
    return _package_result(result, mean_returns, cov_matrix, risk_free_rate=0.0)


def _package_result(result, mean_returns, cov_matrix, risk_free_rate) -> dict:
    """Shared helper: turns a scipy OptimizeResult into a clean, readable dict."""
    weights = result.x
    ret, vol = portfolio_performance(weights, mean_returns, cov_matrix)
    return {
        "weights": pd.Series(weights, index=mean_returns.index),
        "return": ret,
        "volatility": vol,
        "sharpe": (ret - risk_free_rate) / vol if vol > 0 else np.nan,
        "success": result.success,
    }


# ---------------------------------------------------------------------------
# Efficient frontier
# ---------------------------------------------------------------------------

def efficient_frontier(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    n_points: int = 50,
    allow_short: bool = False,
) -> pd.DataFrame:
    """
    Traces the efficient frontier: for a range of target returns (from the
    minimum-volatility portfolio's return up to the single best asset's
    return), finds the MINIMUM-volatility portfolio that hits each target.

    Returns a DataFrame with columns [target_return, volatility, sharpe]
    plus one weight column per asset (w_TICKER), one row per frontier point.
    """
    n = len(mean_returns)
    bounds = _default_bounds(n, allow_short)
    init_guess = np.repeat(1 / n, n)

    lowest_return = min_volatility_portfolio(mean_returns, cov_matrix, allow_short)["return"]
    highest_return = float(mean_returns.max())
    target_returns = np.linspace(lowest_return, highest_return, n_points)

    rows = []
    for target in target_returns:
        constraints = [
            _weights_sum_to_one(),
            {
                # Note the target=target default-argument trick: without it,
                # every constraint in the loop would end up referencing the
                # SAME (final) value of `target` due to late binding.
                "type": "eq",
                "fun": lambda w, target=target: portfolio_performance(w, mean_returns, cov_matrix)[0] - target,
            },
        ]
        result = minimize(
            _portfolio_vol,
            init_guess,
            args=(mean_returns, cov_matrix),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        if result.success:
            ret, vol = portfolio_performance(result.x, mean_returns, cov_matrix)
            row = {"target_return": ret, "volatility": vol, "sharpe": ret / vol if vol > 0 else np.nan}
            row.update({f"w_{ticker}": w for ticker, w in zip(mean_returns.index, result.x)})
            rows.append(row)

    return pd.DataFrame(rows)

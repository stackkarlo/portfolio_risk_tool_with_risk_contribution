"""
metrics.py
===========
Core risk & return metrics, computed both at the individual-asset level
and at the whole-portfolio level (given a set of weights).

A quick map of the finance concepts used here:

- Annualized return   : how much you'd expect to earn in a year, scaled up
                         from the average daily return.
- CAGR                 : the actual realized annual growth rate, accounting
                         for compounding (this is what your money really did).
- Volatility           : standard deviation of returns, the classic proxy
                         for "risk" in Modern Portfolio Theory.
- Sharpe ratio         : return earned per unit of TOTAL risk taken.
- Sortino ratio        : like Sharpe, but only penalizes DOWNSIDE risk --
                         upside swings don't count against you.
- Max drawdown         : the worst peak-to-trough loss you'd have lived
                         through -- a "how bad did it feel" metric that
                         volatility alone doesn't capture.
- Correlation matrix   : how assets move relative to each other -- the
                         basis of diversification.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Single return-series metrics (works for one asset OR a portfolio's
# combined return series -- see portfolio_return_series() below)
# ---------------------------------------------------------------------------

def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """
    Arithmetic annualized return: mean per-period return scaled up to a year.

    This (not CAGR) is the standard "expected return" input for
    mean-variance optimization, which assumes i.i.d. returns and works
    with arithmetic means.
    """
    return float(returns.mean() * periods_per_year)


def cagr(returns: pd.Series, periods_per_year: int = 252) -> float:
    """
    Compound Annual Growth Rate: the actual realized geometric growth rate.

    Because of "volatility drag", CAGR is always <= the arithmetic
    annualized return for any series with variance. It answers "how much did
    I actually end up making", which is a better number to show as a
    headline result than the arithmetic mean.
    """
    cumulative_growth = float((1 + returns).prod())
    years = len(returns) / periods_per_year
    if years <= 0 or cumulative_growth <= 0:
        return np.nan
    return cumulative_growth ** (1 / years) - 1


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """
    Annualized standard deviation of returns.

    The sqrt(T) scaling assumes returns are independent and identically
    distributed period to period -- a simplification, but the standard one
    used throughout Modern Portfolio Theory.
    """
    return float(returns.std() * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252
) -> float:
    """
    Sharpe ratio = (return - risk-free rate) / volatility.

    Interpretation: how much extra return you're getting per unit of total
    risk taken, versus just holding a risk-free asset. risk_free_rate must
    be given as an ANNUAL rate (e.g. 0.03 for 3%).
    """
    ann_return = annualized_return(returns, periods_per_year)
    ann_vol = annualized_volatility(returns, periods_per_year)
    if ann_vol == 0:
        return np.nan
    return (ann_return - risk_free_rate) / ann_vol


def downside_deviation(
    returns: pd.Series, mar: float = 0.0, periods_per_year: int = 252
) -> float:
    """
    Downside deviation: like standard deviation, but only counts returns
    that fall short of a Minimum Acceptable Return (MAR, annual rate).

    The idea behind Sortino's original critique of Sharpe: investors don't
    mind upside volatility (unexpectedly great returns), so only downside
    swings should count as "risk".
    """
    mar_per_period = mar / periods_per_year
    downside_diff = np.minimum(returns - mar_per_period, 0)
    return float(np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    mar: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Sortino ratio = (return - risk-free rate) / downside deviation.

    Two portfolios can have identical Sharpe ratios but very different
    Sortino ratios if one of them earns its volatility mostly on the upside
    -- Sortino rewards that shape of return distribution.
    """
    ann_return = annualized_return(returns, periods_per_year)
    dd = downside_deviation(returns, mar=mar, periods_per_year=periods_per_year)
    if dd == 0:
        return np.nan
    return (ann_return - risk_free_rate) / dd


def max_drawdown(returns: pd.Series) -> float:
    """
    Maximum drawdown: the largest peak-to-trough decline in cumulative
    value over the period, as a negative fraction (e.g. -0.35 = -35%).

    This captures something volatility misses: two return series can have
    identical standard deviation but very different "worst case pain" --
    e.g. one large sustained crash vs. many small daily wiggles.
    """
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    return float(drawdown.min())


# ---------------------------------------------------------------------------
# Multi-asset (whole return table) metrics
# ---------------------------------------------------------------------------

def annualized_mean_returns(returns_df: pd.DataFrame, periods_per_year: int = 252) -> pd.Series:
    """Per-asset annualized arithmetic mean returns -- the 'expected return' vector used by the optimizer."""
    return returns_df.mean() * periods_per_year


def annualized_covariance(returns_df: pd.DataFrame, periods_per_year: int = 252) -> pd.DataFrame:
    """Annualized covariance matrix -- the risk input used by the optimizer."""
    return returns_df.cov() * periods_per_year


def correlation_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
    """
    Correlation matrix: how assets move together, independent of scale
    (unlike covariance, correlation is always between -1 and +1).

    This is the heart of diversification: two individually volatile assets
    can combine into a much less volatile portfolio if their correlation is
    low or negative, because their swings partly cancel out.
    """
    return returns_df.corr()


# ---------------------------------------------------------------------------
# Portfolio-level metrics (combine the return table with a weight vector)
# ---------------------------------------------------------------------------

def portfolio_return_series(returns_df: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """
    Combines individual asset returns into a single portfolio return time
    series: on each day, portfolio_return = sum(weight_i * asset_return_i).

    This only holds exactly for SIMPLE returns (see data_loader.py), which
    is why compute_returns() defaults to simple, not log, returns.
    """
    aligned_weights = weights.reindex(returns_df.columns)
    return returns_df.dot(aligned_weights)


def portfolio_summary(
    returns_df: pd.DataFrame,
    weights: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> dict:
    """
    One-stop function: computes all the key headline metrics for a given
    portfolio (weights) built from a table of individual asset returns.
    """
    port_returns = portfolio_return_series(returns_df, weights)
    return {
        "annual_return": annualized_return(port_returns, periods_per_year),
        "cagr": cagr(port_returns, periods_per_year),
        "annual_volatility": annualized_volatility(port_returns, periods_per_year),
        "sharpe_ratio": sharpe_ratio(port_returns, risk_free_rate, periods_per_year),
        "sortino_ratio": sortino_ratio(port_returns, risk_free_rate, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(port_returns),
    }

"""
risk_contribution.py
======================
Decomposes total portfolio risk (volatility) into how much each individual
holding actually contributes -- which is NOT the same thing as its weight.

The insight most beginner portfolio trackers miss: a holding's contribution
to total portfolio risk depends not just on its own volatility, but on how
it CO-MOVES with everything else in the portfolio (its covariance with the
rest). A highly-correlated holding can drive a much larger share of
portfolio risk than its weight suggests. A holding that's volatile on its
own but poorly correlated with the rest can contribute LESS risk than its
weight suggests, because it's actually diversifying the portfolio.

The math (this is Euler's homogeneous function theorem applied to
volatility, which is homogeneous of degree 1 in the weights):

    portfolio volatility:  sigma_p = sqrt(w^T . Cov . w)

    Marginal Contribution to Risk (MCTR) for asset i:
        MCTR_i = d(sigma_p) / d(w_i) = (Cov . w)_i / sigma_p
        "If I nudge this weight up by a tiny amount, how much does total
         portfolio risk change?"

    Component Contribution to Risk (CCTR) for asset i:
        CCTR_i = w_i * MCTR_i
        Convenient property: the CCTR values across all assets sum EXACTLY
        to sigma_p (Euler's theorem). So this is a genuine, additive
        decomposition of total risk -- not an approximation.

    Percent Contribution to Risk:
        %CCTR_i = CCTR_i / sigma_p
        Sums to 100% across assets -- "of all the risk in this portfolio,
        what fraction came from holding i".

This is the same underlying math used by risk-parity strategies and by
institutional risk teams to answer "where is our risk actually coming
from" -- a very different question from "how much did we allocate".
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def marginal_contribution_to_risk(weights: pd.Series, cov_matrix: pd.DataFrame) -> pd.Series:
    """
    Marginal Contribution to Risk (MCTR) per asset: the (instantaneous)
    change in total portfolio volatility per unit change in that asset's
    weight. cov_matrix must be ANNUALIZED (see metrics.annualized_covariance),
    so the result is in the same annualized-volatility units.
    """
    w = weights.values
    cov = cov_matrix.values
    port_vol = float(np.sqrt(w @ cov @ w))
    if port_vol == 0:
        return pd.Series(0.0, index=weights.index)
    mctr = (cov @ w) / port_vol
    return pd.Series(mctr, index=weights.index)


def component_contribution_to_risk(weights: pd.Series, cov_matrix: pd.DataFrame) -> pd.Series:
    """
    Component Contribution to Risk (CCTR) per asset, in the same units as
    portfolio volatility. These values sum EXACTLY to total portfolio
    volatility -- a true additive decomposition, not an approximation.
    """
    mctr = marginal_contribution_to_risk(weights, cov_matrix)
    return weights * mctr


def percent_contribution_to_risk(weights: pd.Series, cov_matrix: pd.DataFrame) -> pd.Series:
    """
    Each asset's share of TOTAL portfolio risk, as a fraction that sums to
    1.0 (100%) across all holdings -- directly comparable to the asset's
    portfolio weight, which also sums to 1.0.
    """
    cctr = component_contribution_to_risk(weights, cov_matrix)
    total = cctr.sum()
    if total == 0:
        return pd.Series(0.0, index=weights.index)
    return cctr / total


def risk_contribution_summary(weights: pd.Series, cov_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    One-stop table: for each asset, portfolio WEIGHT next to its share of
    total RISK, plus a risk/weight ratio that makes concentration obvious:

        ratio > 1  ->  this holding contributes MORE risk than its weight
                       suggests -- usually because it's highly correlated
                       with the rest of the portfolio and/or more volatile
                       than the portfolio average.
        ratio < 1  ->  this holding contributes LESS risk than its weight
                       suggests -- it's diversifying the portfolio.
        ratio = 1  ->  contributes exactly proportional to its weight.

    Sorted by risk contribution, highest first, so the biggest risk drivers
    are immediately visible at the top.
    """
    pct_risk = percent_contribution_to_risk(weights, cov_matrix)
    df = pd.DataFrame({
        "weight": weights,
        "pct_risk_contribution": pct_risk,
    })
    df["risk_to_weight_ratio"] = df["pct_risk_contribution"] / df["weight"]
    return df.sort_values("pct_risk_contribution", ascending=False)

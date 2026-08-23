"""
black_litterman.py
====================
Addresses a different weakness of naive mean-variance optimization: using
raw historical average returns as the "expected return" input. A sample
mean over even several years of daily data is a very noisy estimate of an
asset's TRUE future expected return -- small differences between the
measured mean and the true mean can swing the optimizer's output wildly.
This is a big part of what causes the "corner solution" behaviour you may
have seen from max_sharpe_portfolio() (piling almost the entire portfolio
into whichever one or two assets happened to have the highest sample mean
over the specific historical window used).

The Black-Litterman model (Black & Litterman, 1992) fixes this by
replacing the historical-mean starting point with a much more stable one:
the expected returns IMPLIED by current market prices, under the
assumption that the market-cap-weighted portfolio is (roughly) already
mean-variance efficient. This is called "reverse optimization" -- instead
of solving for weights given returns, it solves for the returns that
would justify the weights the market has already chosen. These implied
returns are far less noisy than a historical sample mean, because they
reflect the aggregated view of the entire market, not one investor's
specific sample period.

On top of this stable starting point ("prior"), the investor can blend in
their own opinions ("views") -- e.g. "I believe Nordea will outperform
Sampo by 3% over the next year, and I'm 60% confident in that" -- and the
model combines the market prior with these views using Bayesian updating,
weighted by how confident the investor is in each one.

The math, in three steps:

    1) Reverse-optimize the market-implied ("equilibrium") returns:
           Pi = risk_aversion * Sigma * w_mkt
       where Sigma is the covariance matrix and w_mkt are market-cap
       weights (see market_cap_weights() below).

    2) Express views with three objects:
           P (picking matrix): which assets each view involves
           Q (view vector):    the return each view predicts
           Omega (uncertainty): how confident the investor is in each view
                                 (smaller Omega = more confident)

    3) Combine the market prior with the views via Bayesian updating:
           E[R] = [(tau*Sigma)^-1 + P'.Omega^-1.P]^-1
                  . [(tau*Sigma)^-1.Pi + P'.Omega^-1.Q]

       tau is a small scalar controlling how much weight the market prior
       carries relative to the views; smaller tau = more trust in the
       market prior, requiring more confident views to move it much.

The result is a full vector of expected returns for ALL assets -- views
only need to be given for the assets the investor actually has an opinion
on, and the model propagates the effect to the rest through the
covariance structure -- ready to feed straight into optimization.py in
place of metrics.annualized_mean_returns().
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def market_cap_weights(market_caps: pd.Series) -> pd.Series:
    """Normalizes raw market capitalizations (e.g. from data_loader.fetch_market_caps()) into weights that sum to 1.0."""
    return market_caps / market_caps.sum()


def market_implied_returns(
    cov_matrix: pd.DataFrame,
    market_weights: pd.Series,
    risk_aversion: float = 2.5,
) -> pd.Series:
    """
    Reverse-optimization: derives the expected returns that would make
    market_weights the mean-variance-OPTIMAL portfolio, given the
    covariance matrix. This is the Black-Litterman "prior" (Pi) -- what
    the market as a whole currently seems to believe about future returns.

    risk_aversion defaults to 2.5, a commonly cited value in the
    Black-Litterman literature (roughly corresponding to a market Sharpe
    ratio of about 0.5 at typical equity market volatility). Raising it
    scales all implied returns up proportionally; it doesn't change their
    RELATIVE ordering.
    """
    w = market_weights.reindex(cov_matrix.index).fillna(0).values
    pi = risk_aversion * (cov_matrix.values @ w)
    return pd.Series(pi, index=cov_matrix.index)


def _build_view_matrices(views: list[dict], confidences: list[float], assets: pd.Index):
    """
    Converts a human-friendly list of views into the matrix form (P, Q,
    confidence array) the Black-Litterman formula needs.

    Each view is a dict: {"assets": {ticker: weight, ...}, "return": x}
        - Absolute view ("I think Nordea returns 20% next year"):
              {"assets": {"NDA-FI.HE": 1.0}, "return": 0.20}
        - Relative view ("Nordea will outperform Sampo by 3%"):
              {"assets": {"NDA-FI.HE": 1.0, "SAMPO.HE": -1.0}, "return": 0.03}

    confidences: one value per view, in the range (0, 1]. 1.0 means fully
    certain (the view will essentially override the market prior for the
    assets involved); values closer to 0 let the view influence the
    result only slightly.
    """
    if len(confidences) != len(views):
        raise ValueError("confidences must have exactly one entry per view")
    for c in confidences:
        if not (0 < c <= 1):
            raise ValueError("each confidence must be in the range (0, 1]")

    n_assets = len(assets)
    n_views = len(views)
    P = np.zeros((n_views, n_assets))
    Q = np.zeros(n_views)

    for i, view in enumerate(views):
        for ticker, weight in view["assets"].items():
            if ticker not in assets:
                raise ValueError(f"View references unknown ticker: {ticker}")
            P[i, assets.get_loc(ticker)] = weight
        Q[i] = view["return"]

    return P, Q, np.array(confidences)


def black_litterman_returns(
    cov_matrix: pd.DataFrame,
    market_weights: pd.Series,
    views: list[dict],
    confidences: list[float],
    risk_aversion: float = 2.5,
    tau: float = 0.05,
) -> pd.Series:
    """
    Full Black-Litterman posterior expected returns: blends the
    market-implied prior with the investor's views.

    Parameters
    ----------
    cov_matrix : annualized covariance matrix (see metrics.annualized_covariance
                 or covariance_shrinkage.shrink_covariance_matrix -- the
                 latter is recommended here, since Black-Litterman's own
                 math already assumes Sigma is a reasonably well-behaved
                 estimate).
    market_weights : market-cap weights (see market_cap_weights()).
    views, confidences : see _build_view_matrices() docstring for the
                          expected format. Pass empty lists to get the
                          pure market-implied returns with no personal
                          views mixed in (equivalent to calling
                          market_implied_returns() directly).
    tau : scales how much uncertainty is assumed in the market prior
          relative to the views. Small values (0.01-0.05) are standard --
          they reflect that the market-implied prior is usually fairly
          reliable on its own, so views need reasonably strong confidence
          to move the result much.

    Returns
    -------
    pd.Series of posterior expected returns, one per asset in cov_matrix,
    ready to use as the `mean_returns` input to optimization.py.
    """
    assets = cov_matrix.index
    sigma = cov_matrix.values
    pi = market_implied_returns(cov_matrix, market_weights, risk_aversion).values

    if not views:
        return pd.Series(pi, index=assets)

    P, Q, confidence_arr = _build_view_matrices(views, confidences, assets)

    # Omega: view uncertainty. As confidence_i -> 1, omega_i -> 0 (a fully
    # trusted view dominates the prior for the assets it involves). As
    # confidence_i -> 0, omega_i -> infinity (the view is effectively
    # ignored and the posterior falls back to the market prior).
    view_variances = np.array([p @ sigma @ p.T for p in P]) * tau
    omega_diag = view_variances * (1.0 / confidence_arr - 1.0)
    omega_diag = np.maximum(omega_diag, 1e-12)  # avoid divide-by-zero at confidence=1
    omega_inv = np.diag(1.0 / omega_diag)

    tau_sigma_inv = np.linalg.inv(tau * sigma)

    posterior_precision = tau_sigma_inv + P.T @ omega_inv @ P
    posterior_cov = np.linalg.inv(posterior_precision)
    posterior_mean = posterior_cov @ (tau_sigma_inv @ pi + P.T @ omega_inv @ Q)

    return pd.Series(posterior_mean, index=assets)

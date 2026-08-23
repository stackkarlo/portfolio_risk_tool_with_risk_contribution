"""
covariance_shrinkage.py
=========================
Addresses a specific weakness of using the raw sample covariance matrix
(returns_df.cov()) as an input to mean-variance optimization: with a
limited number of return observations relative to the number of assets,
the sample covariance matrix is a NOISY estimate. Correlations that look
unusually high or low in the data can be partly (or entirely) sampling
noise rather than a persistent relationship -- and the optimizer, unaware
of this, treats every entry in the matrix as if it were known with
certainty. This noise is a big part of what drives "corner solution"
portfolios (piling almost everything into 2-3 assets) from
max_sharpe_portfolio() and min_volatility_portfolio() -- the optimizer is
over-fitting to estimation error, not finding a genuinely better trade-off.

The fix, from Ledoit & Wolf (2004), is SHRINKAGE: blend the noisy sample
covariance matrix with a much simpler, more stable "target" matrix. The
target has almost no estimation error (because it's simple/structured),
but on its own is also a worse description of reality -- shrinkage finds
a mathematically optimal middle ground between the two:

    Sigma_shrunk = delta * Target + (1 - delta) * Sigma_sample

where delta (the "shrinkage intensity", between 0 and 1) is chosen to
minimize the expected estimation error of Sigma_shrunk against the
(unknown) true covariance matrix. Ledoit & Wolf derived a closed-form
formula for the asymptotically optimal delta -- rather than re-deriving
that formula by hand, this module uses scikit-learn's implementation of
it (sklearn.covariance.LedoitWolf), which shrinks the sample covariance
towards a scaled identity matrix (equivalently: a target that assumes
every asset has the same variance and zero correlation with every other
asset -- about as simple/low-noise a target as you can construct).
"""

from __future__ import annotations

import pandas as pd
from sklearn.covariance import LedoitWolf


def shrink_covariance_matrix(
    returns_df: pd.DataFrame, periods_per_year: int = 252
) -> pd.DataFrame:
    """
    Computes the Ledoit-Wolf shrinkage estimate of the covariance matrix
    from a table of asset returns, annualized to match
    metrics.annualized_covariance()'s output units -- so it's a drop-in
    replacement for that function anywhere in optimization.py or
    risk_contribution.py.
    """
    lw = LedoitWolf()
    lw.fit(returns_df.values)
    annual_cov_shrunk = lw.covariance_ * periods_per_year
    return pd.DataFrame(
        annual_cov_shrunk, index=returns_df.columns, columns=returns_df.columns
    )


def shrinkage_intensity(returns_df: pd.DataFrame) -> float:
    """
    Returns just the estimated shrinkage intensity (delta), as a
    diagnostic you can print/log: closer to 0 means the sample covariance
    was already fairly reliable (little shrinkage applied, low estimation
    noise relative to the number of observations); closer to 1 means the
    sample covariance was noisy and the estimate leans heavily on the
    simple target instead.
    """
    lw = LedoitWolf()
    lw.fit(returns_df.values)
    return float(lw.shrinkage_)

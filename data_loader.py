"""
data_loader.py
===============
Downloads historical price data from Yahoo Finance (via yfinance) and
converts it into daily return series, which the rest of the toolkit
(metrics.py, optimization.py) operates on.

Why returns instead of raw prices?
-----------------------------------
- Prices are not stationary (their statistical properties drift over time),
  while returns are much closer to stationary -- which is what the
  statistics we compute later (mean, covariance, Sharpe ratio, ...) assume.
- Returns are comparable across assets trading at very different price
  levels (a $5 stock vs. a $500 stock) -- prices are not.
- A portfolio's return is a weighted sum of its assets' simple returns,
  which is exactly the property the optimizer in optimization.py relies on.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import yfinance as yf


class PortfolioDataLoader:
    """
    Fetches and prepares price/return data for a list of tickers.

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols, e.g. ["AAPL", "MSFT", "GOOGL"].
    start : str
        Start date, "YYYY-MM-DD".
    end : str, optional
        End date, "YYYY-MM-DD". Defaults to "today" if omitted.
    """

    def __init__(self, tickers: list[str], start: str, end: str | None = None):
        self.tickers = tickers
        self.start = start
        self.end = end
        self.prices: pd.DataFrame | None = None
        self.returns: pd.DataFrame | None = None

    def fetch_prices(self) -> pd.DataFrame:
        """
        Downloads adjusted close prices for all tickers into one DataFrame
        (one column per ticker).

        We use auto_adjust=True, which makes yfinance return prices already
        adjusted for dividends and stock splits. This matters a lot: raw
        ("unadjusted") close prices would understate the real return of a
        dividend-paying stock and would show fake price crashes on split
        dates.
        """
        raw = yf.download(
            self.tickers,
            start=self.start,
            end=self.end,
            auto_adjust=True,
            progress=False,
            # threads=False avoids a known yfinance issue where downloading
            # several tickers in parallel threads can cause a "database is
            # locked" error against its internal SQLite timezone cache.
            # Slightly slower, but reliable.
            threads=False,
        )

        # When several tickers are requested, yfinance returns a DataFrame
        # with a MultiIndex on the columns: ("Close", "AAPL"), ("Close", "MSFT"), ...
        # With a single ticker, columns are flat instead, so we normalize
        # both cases into one simple [date x ticker] price table.
        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"]
        else:
            prices = raw[["Close"]]
            prices.columns = self.tickers

        # Flag tickers that came back with no data at all (typo, delisted,
        # wrong exchange suffix, etc.) instead of failing silently.
        missing = [
            t for t in self.tickers
            if t not in prices.columns or prices[t].isna().all()
        ]
        if missing:
            print(f"Warning: no price data returned for {missing}. "
                  f"Double-check these ticker symbols.")

        self.prices = prices.dropna(how="all")
        return self.prices

    def compute_returns(self, log_returns: bool = False) -> pd.DataFrame:
        """
        Converts the price table into a return table.

        Parameters
        ----------
        log_returns : bool
            If True, computes log returns ln(P_t / P_t-1). Log returns are
            time-additive, which is convenient for multi-period compounding
            math, but they are NOT exactly weight-additive across assets.
            If False (default), computes simple returns (P_t / P_t-1) - 1.
            Simple returns ARE exactly weight-additive across assets --
            portfolio_return = sum(weight_i * simple_return_i) holds
            precisely -- which is what the optimizer assumes, so this is
            the right default for portfolio construction.
        """
        if self.prices is None:
            self.fetch_prices()

        if log_returns:
            returns = np.log(self.prices / self.prices.shift(1))
        else:
            returns = self.prices.pct_change()

        # The first row is always NaN (nothing to compare it to). Beyond
        # that, if different assets started trading on different dates or
        # have occasional gaps, we keep only the dates where ALL assets
        # have a value -- an optimizer needs a fully aligned return matrix
        # to compute a valid covariance matrix.
        returns = returns.dropna(how="all")
        self.returns = returns.dropna(how="any")
        return self.returns

    def fetch_market_caps(self, target_currency: str | None = None) -> pd.Series:
        """
        Fetches each ticker's current market capitalization via yfinance's
        per-ticker .info lookup. Used as the basis for Black-Litterman's
        market-implied ("equilibrium") returns (see black_litterman.py) --
        the model treats the market-cap-weighted portfolio as the market's
        current best collective estimate of the optimal portfolio, before
        folding in any of the investor's own views.

        IMPORTANT -- currency conversion: if your tickers are listed in
        different currencies (e.g. some in EUR, some in SEK), their raw
        market cap numbers are NOT directly comparable: 1 SEK is a much
        smaller unit of value than 1 EUR (roughly 11x smaller), so without
        conversion, SEK-denominated companies would look artificially much
        larger than same-sized EUR companies, badly distorting the
        market-cap weights (and therefore the Black-Litterman returns
        derived from them). This method detects each ticker's listing
        currency and, if they differ, converts every market cap into a
        single common currency using a live FX rate from Yahoo Finance
        before returning them.

        Parameters
        ----------
        target_currency : str, optional
            Currency code (e.g. "EUR") to convert all market caps into.
            If omitted, defaults to whichever currency most of your
            tickers are already listed in.

        Note: unlike fetch_prices(), this needs one network request PER
        ticker (yfinance has no bulk endpoint for company info), so it's
        noticeably slower for large ticker lists.
        """
        caps = {}
        currencies = {}
        for ticker in self.tickers:
            try:
                info = yf.Ticker(ticker).info
                cap = info.get("marketCap")
                currency = info.get("currency")
                if cap and currency:
                    caps[ticker] = cap
                    currencies[ticker] = currency
                else:
                    print(f"Warning: no market cap/currency found for {ticker} -- "
                          f"it will be excluded from market-cap weights.")
            except Exception as e:
                print(f"Warning: could not fetch market cap for {ticker}: {e}")

        if not caps:
            return pd.Series(dtype=float)

        caps = pd.Series(caps, dtype=float)
        currencies = pd.Series(currencies)
        unique_currencies = sorted(currencies.unique())

        if len(unique_currencies) > 1:
            if target_currency is None:
                # Default to whichever currency most tickers already use,
                # to minimize the number of FX conversions needed.
                target_currency = currencies.value_counts().idxmax()
            print(f"Note: tickers span multiple currencies {unique_currencies} -- "
                  f"converting all market caps to {target_currency} for a fair comparison.")

            for ticker in caps.index:
                native_currency = currencies[ticker]
                if native_currency == target_currency:
                    continue
                fx_pair = f"{native_currency}{target_currency}=X"
                try:
                    fx_history = yf.Ticker(fx_pair).history(period="5d")["Close"].dropna()
                    fx_rate = float(fx_history.iloc[-1])
                    caps[ticker] = caps[ticker] * fx_rate
                except Exception as e:
                    print(f"Warning: could not fetch FX rate {fx_pair} for {ticker} -- "
                          f"leaving its market cap unconverted, which will distort its "
                          f"weight: {e}")

        return caps

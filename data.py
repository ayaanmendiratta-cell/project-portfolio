"""Market-data retrieval and return estimation."""
from __future__ import annotations

import pandas as pd
import yfinance as yf


def download_adjusted_prices(tickers: list[str], period: str = "5y") -> pd.DataFrame:
    """Download adjusted historical close prices for the supplied Yahoo Finance tickers."""
    raw = yf.download(
        tickers=tickers,
        period=period,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )

    if raw.empty:
        raise RuntimeError("No market data returned. Check internet access and ticker symbols.")

    # yfinance returns a MultiIndex for multiple tickers and a flat frame for one ticker.
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(-1):
            prices = raw.xs("Close", axis=1, level=-1).copy()
        else:
            raise RuntimeError("Could not locate adjusted Close prices in the downloaded data.")
    else:
        close_col = "Close" if "Close" in raw.columns else None
        if close_col is None:
            raise RuntimeError("Could not locate Close prices in the downloaded data.")
        prices = raw[[close_col]].copy()
        prices.columns = tickers[:1]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.reindex(columns=tickers)
    prices = prices.dropna(how="all").ffill().dropna()

    # Remove assets that have no usable observations, then align common dates.
    prices = prices.dropna(axis=1, how="any")
    if prices.shape[1] < 2:
        raise RuntimeError(
            "Fewer than two tickers have complete price histories. "
            "Check ticker symbols or use a shorter lookback period."
        )
    return prices


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate simple daily percentage returns and remove the first missing row."""
    returns = prices.pct_change().replace([float("inf"), float("-inf")], pd.NA)
    returns = returns.dropna(how="any")
    if returns.empty:
        raise RuntimeError("Not enough price observations to calculate returns.")
    return returns

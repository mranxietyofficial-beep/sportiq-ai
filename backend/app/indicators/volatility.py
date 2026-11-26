"""Volatility indicators, computed from the candle series only.

ATR uses the Stage 1 Wilder implementation (see ``_core.atr``). All
series are aligned to the input candles and NaN (reported as null)
where undefined for lack of bars.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import atr, ema


def bollinger_bands(close: pd.Series, period: int = 20, std_mult: float = 2.0):
    """Bollinger Bands (20, 2 standard deviations).

    Middle = SMA(``period``); upper/lower = middle +/- ``std_mult`` *
    population standard deviation (ddof=0) of close over ``period`` —
    the textbook Bollinger definition. Bandwidth = (upper - lower) /
    middle. Undefined for the first ``period - 1`` bars.
    """
    middle = close.rolling(period).mean()
    std = close.rolling(period).std(ddof=0)
    upper = middle + std_mult * std
    lower = middle - std_mult * std
    bandwidth = (upper - lower) / middle
    return upper, middle, lower, bandwidth


def keltner_channels(df: pd.DataFrame, period: int = 20, atr_period: int = 10,
                     mult: float = 2.0):
    """Keltner Channels (20-period EMA, 2 x ATR 10).

    Middle = EMA(``period``) of close (gated: undefined until ``period``
    bars); upper/lower = middle +/- ``mult`` * ATR(``atr_period``)
    (Wilder ATR). Undefined for the first ``period - 1`` bars.
    """
    from .trend import ema_gated

    middle = ema_gated(df["close"], period)
    atr_s = atr(df, atr_period)
    upper = middle + mult * atr_s
    lower = middle - mult * atr_s
    return upper, middle, lower


def historical_volatility(close: pd.Series, period: int = 20, trading_days: int = 252) -> pd.Series:
    """Historical (realised) volatility, annualised.

    Std of log returns ``ln(close / prev close)`` over the last
    ``period`` returns (sample standard deviation, ddof=1), multiplied
    by ``sqrt(trading_days)``. Annualisation assumes 252 trading days
    per year AS IF the bars were daily returns. Applied to intraday
    bars the result is only a comparability aid (per-bar return
    volatility scaled by sqrt(252)); it is NOT a calendar-accurate
    annual volatility and understates it for sub-daily bars. It is
    documented as such so it is never read as a true annual figure.
    Undefined until ``period`` returns exist (first defined at index
    ``period``, i.e. 21 closes for the default).
    """
    log_returns = np.log(close / close.shift(1))
    return log_returns.rolling(period).std(ddof=1) * np.sqrt(trading_days)


def stddev(close: pd.Series, period: int = 20) -> pd.Series:
    """Standard deviation of close (20): population std (ddof=0) over ``period``.

    Undefined for the first ``period - 1`` bars. Same dispersion
    measure as the Bollinger band width uses, reported on its own.
    """
    return close.rolling(period).std(ddof=0)

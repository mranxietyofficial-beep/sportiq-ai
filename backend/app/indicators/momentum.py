"""Momentum indicators, computed from the candle series only.

RSI uses the Stage 1 Wilder implementation (see ``_core.rsi``) so the
edge cases (all-gain = 100, all-loss = 0, flat = 50) are identical.
All other series are NaN (reported as null) where undefined for lack
of bars. Each function's formula and parameters are in its docstring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import ema, rsi


def stochastic(df: pd.DataFrame, period: int = 14, smooth_k: int = 3, smooth_d: int = 3):
    """Stochastic oscillator (14, 3, 3).

    %K = 100 * (close - lowest low over ``period``) /
         (highest high over ``period`` - lowest low over ``period``),
    smoothed with an SMA of ``smooth_k``; %D = SMA of %K over
    ``smooth_d``. A zero high/low range (flat window) yields %K = 50
    (neutral) rather than a division error. %K is undefined for the
    first ``period - 1`` bars, first defined after ``smooth_k - 1``
    further bars (index 15 for the defaults); %D after ``smooth_d - 1``
    more (index 17 for the defaults).
    """
    low_min = df["low"].rolling(period).min()
    high_max = df["high"].rolling(period).max()
    rng = high_max - low_min
    raw_k = 100 * (df["close"] - low_min) / rng
    raw_k = raw_k.where(rng != 0, 50.0)
    k = raw_k.rolling(smooth_k).mean()
    d = k.rolling(smooth_d).mean()
    return k, d


def stoch_rsi(close: pd.Series, rsi_period: int = 14, stoch_period: int = 14,
              smooth_k: int = 3, smooth_d: int = 3):
    """Stochastic RSI (14, 14, 3, 3).

    StochRSI = 100 * (RSI - lowest RSI over ``stoch_period``) /
    (highest RSI over ``stoch_period`` - lowest RSI over
    ``stoch_period``), where RSI is the Wilder RSI(``rsi_period``).
    %K = SMA(``smooth_k``) of StochRSI, %D = SMA(``smooth_d``) of %K.
    A zero RSI range yields 50 (neutral). First defined at index
    ``stoch_period - 1 + smooth_k - 1`` for %K and two bars later for %D
    (indices 15 and 17 for the defaults).
    """
    rsi_s = rsi(close, rsi_period)
    rsi_min = rsi_s.rolling(stoch_period).min()
    rsi_max = rsi_s.rolling(stoch_period).max()
    rng = rsi_max - rsi_min
    raw = 100 * (rsi_s - rsi_min) / rng
    raw = raw.where(rng != 0, 50.0)
    k = raw.rolling(smooth_k).mean()
    d = k.rolling(smooth_d).mean()
    return k, d


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal_period: int = 9):
    """MACD (12, 26, 9).

    MACD line = EMA(``fast``) - EMA(``slow``) (standard EMAs seeded with
    the first close, as in ``_core.ema``); signal line = EMA of the MACD
    line over ``signal_period``; histogram = MACD line - signal line.
    The MACD line is reported once ``slow`` bars exist, the signal line
    and histogram once ``slow + signal_period - 1`` bars exist (34 for
    the defaults), so the signal average is never computed from a
    partially seeded MACD line.
    """
    macd_line = ema(close, fast) - ema(close, slow)
    signal = ema(macd_line, signal_period)
    hist = macd_line - signal
    macd_gated = macd_line.copy()
    macd_gated.iloc[: slow - 1] = np.nan
    signal_gated = signal.copy()
    signal_gated.iloc[: slow + signal_period - 2] = np.nan
    hist_gated = hist.copy()
    hist_gated.iloc[: slow + signal_period - 2] = np.nan
    return macd_gated, signal_gated, hist_gated


def cci(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Commodity Channel Index (20).

    Typical price TP = (high + low + close) / 3; CCI = (TP - SMA(TP)) /
    (0.015 * mean deviation of TP over ``period``). A zero mean
    deviation (flat window) yields 0. Undefined for the first
    ``period - 1`` bars.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3
    sma_tp = tp.rolling(period).mean()
    mean_dev = tp.rolling(period).apply(
        lambda w: float(np.mean(np.abs(w - np.mean(w)))), raw=True
    )
    out = (tp - sma_tp) / (0.015 * mean_dev)
    return out.where(mean_dev != 0, 0.0)


def williams_r(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Williams %R (14): -100 * (highest high - close) / (highest high - lowest low).

    Range is 0 (overbought) to -100 (oversold). A zero high/low range
    yields -50 (neutral). Undefined for the first ``period - 1`` bars.
    """
    high_max = df["high"].rolling(period).max()
    low_min = df["low"].rolling(period).min()
    rng = high_max - low_min
    out = -100 * (high_max - df["close"]) / rng
    return out.where(rng != 0, -50.0)


def roc(close: pd.Series, period: int = 12) -> pd.Series:
    """Rate of Change (12): 100 * (close - close ``period`` bars ago) / close ``period`` bars ago.

    Undefined for the first ``period`` bars.
    """
    prev = close.shift(period)
    return 100 * (close - prev) / prev


def tsi(close: pd.Series, long_period: int = 25, short_period: int = 13) -> pd.Series:
    """True Strength Index (25, 13).

    TSI = 100 * EMA(``short_period``, EMA(``long_period``, momentum)) /
    EMA(``short_period``, EMA(``long_period``, |momentum|)), where
    momentum = close - previous close and the EMAs are standard
    ``adjust=False`` EMAs. A zero denominator yields 0. Reported once
    ``long_period`` bars exist; the double smoothing is EMA-seeded, so
    early values carry the usual EMA warm-up and are not treated as
    fully settled — this is the standard EMA-based TSI approximation
    and is documented as such.
    """
    momentum = close.diff()
    abs_momentum = momentum.abs()
    num = ema(ema(momentum, long_period), short_period)
    den = ema(ema(abs_momentum, long_period), short_period)
    out = 100 * num / den
    out = out.where(den != 0, 0.0)
    out.iloc[: long_period - 1] = np.nan
    out.iloc[0] = np.nan
    return out

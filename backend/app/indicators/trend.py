"""Trend indicators, computed from the candle series only.

All series are aligned to the input candles; values are NaN (reported as
null) where the indicator is undefined for lack of bars. EMA/SMA/WMA/HMA
use the standard textbook definitions documented on each function.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import atr, ema


def ema_gated(close: pd.Series, period: int) -> pd.Series:
    """EMA that is undefined (NaN) until ``period`` bars are present.

    The raw EMA (see ``_core.ema``) is seeded with the first close, so
    without gating it would report a value on bar 0. Stage 2 latest
    values must never invent a value from too few bars (e.g. EMA200 with
    fewer than 200 candles -> null), so the first ``period - 1`` values
    are masked to NaN here.
    """
    out = ema(close, period)
    if len(out) >= 1:
        out.iloc[: period - 1] = np.nan
    return out


def sma(close: pd.Series, period: int) -> pd.Series:
    """Simple moving average: mean of the last ``period`` closes.

    Undefined (NaN) for the first ``period - 1`` bars.
    """
    return close.rolling(period).mean()


def wma(series: pd.Series, period: int) -> pd.Series:
    """Weighted moving average: weights 1..``period`` (most recent = ``period``).

    WMA = sum(weight_i * price_i) / sum(weights) over the window.
    Undefined (NaN) for the first ``period - 1`` bars.
    """
    weights = np.arange(1, period + 1, dtype=float)
    total = weights.sum()
    return series.rolling(period).apply(
        lambda window: float(np.dot(window, weights) / total), raw=True
    )


def hma(close: pd.Series, period: int = 16) -> pd.Series:
    """Hull moving average: WMA(2 * WMA(period/2) - WMA(period), sqrt(period)).

    For period 16: 2 * WMA(8) - WMA(16), smoothed with WMA(4). Undefined
    until enough bars exist for every nested window (first defined at
    index ``period - 1 + int(sqrt(period)) - 1`` = 18 for period 16).
    """
    half = max(1, period // 2)
    root = max(1, int(round(period ** 0.5)))
    diff = 2 * wma(close, half) - wma(close, period)
    return wma(diff, root)


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0):
    """Supertrend (period 10, multiplier 3).

    Basic bands from the median price HL2 = (high + low) / 2 plus/minus
    ``multiplier`` * ATR(period) (Wilder ATR, see ``_core.atr``). Final
    bands never move against the trend: the final upper band only falls
    (or stays) while in an uptrend, the final lower band only rises
    while in a downtrend. Direction flips when the close crosses the
    opposing final band.

    Returns ``(direction, upper, lower)`` series. Direction is 1.0
    (bullish) / -1.0 (bearish), NaN for the first ``period - 1`` bars.
    ``upper``/``lower`` are the final bands; the band that is not
    currently active still carries its last final value.
    """
    n = len(df)
    hl2 = (df["high"] + df["low"]) / 2
    atr_s = atr(df, period)
    basic_upper = hl2 + multiplier * atr_s
    basic_lower = hl2 - multiplier * atr_s
    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    direction = np.full(n, np.nan)
    close = df["close"].to_numpy(dtype=float)
    bu = basic_upper.to_numpy(dtype=float)
    bl = basic_lower.to_numpy(dtype=float)
    for i in range(n):
        if i == 0:
            final_upper[i] = bu[i]
            final_lower[i] = bl[i]
            direction[i] = 1.0 if close[i] >= hl2.iloc[i] else -1.0
            continue
        if bu[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = bu[i]
        else:
            final_upper[i] = final_upper[i - 1]
        if bl[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = bl[i]
        else:
            final_lower[i] = final_lower[i - 1]
        if direction[i - 1] == 1.0 and close[i] <= final_lower[i]:
            direction[i] = -1.0
        elif direction[i - 1] == -1.0 and close[i] >= final_upper[i]:
            direction[i] = 1.0
        else:
            direction[i] = direction[i - 1]
    idx = df.index
    direction_s = pd.Series(direction, index=idx, dtype=float)
    upper_s = pd.Series(final_upper, index=idx, dtype=float)
    lower_s = pd.Series(final_lower, index=idx, dtype=float)
    if n:
        direction_s.iloc[: period - 1] = np.nan
        upper_s.iloc[: period - 1] = np.nan
        lower_s.iloc[: period - 1] = np.nan
    return direction_s, upper_s, lower_s


def ichimoku(df: pd.DataFrame, tenkan: int = 9, kijun: int = 26, senkou_b_period: int = 52,
             displacement: int = 26):
    """Ichimoku Kinko Hyo (Tenkan 9, Kijun 26, Senkou B 52, displacement 26).

    Tenkan-sen = (highest high + lowest low over 9) / 2.
    Kijun-sen  = (highest high + lowest low over 26) / 2.
    Senkou Span A = (Tenkan + Kijun) / 2, displaced 26 bars FORWARD: the
    value reported for the current bar is the raw span from 26 bars ago.
    Senkou Span B = (highest high + lowest low over 52) / 2, likewise
    displaced 26 bars forward. Chikou Span = the close displaced 26 bars
    BACK: the value reported aligned to the current bar is the close
    from 26 bars ago (``close.shift(26)``). Chikou is therefore NEVER a
    current-bar value and is never used as one (e.g. it plays no part
    in family votes).

    Returns a dict of series/values aligned as documented: tenkan and
    kijun are full series (NaN until their windows fill); senkou_a,
    senkou_b and chikou are the displaced CURRENT-bar values (scalars
    in the dict are handled by the caller via the ``*_current`` entries,
    but the raw displaced series are also returned). Concretely the
    returned series are the values as they would be plotted at each bar:
    senkou series are the raw spans shifted +26, chikou is the close
    shifted +26 as well (the close from 26 bars ago, aligned to the
    current bar). The "latest" senkou/chikou readings for the last bar
    are therefore the raw span from 26 bars ago / the close from 26 bars
    ago, and are null when the window is too short (Senkou A needs 52
    bars, Senkou B 78, Chikou 27).
    """
    high, low, close = df["high"], df["low"], df["close"]
    tenkan_s = (high.rolling(tenkan).max() + low.rolling(tenkan).min()) / 2
    kijun_s = (high.rolling(kijun).max() + low.rolling(kijun).min()) / 2
    senkou_a_raw = (tenkan_s + kijun_s) / 2
    senkou_b_raw = (high.rolling(senkou_b_period).max()
                    + low.rolling(senkou_b_period).min()) / 2
    senkou_a = senkou_a_raw.shift(displacement)
    senkou_b = senkou_b_raw.shift(displacement)
    chikou = close.shift(displacement)
    return {
        "tenkan": tenkan_s,
        "kijun": kijun_s,
        "senkou_a": senkou_a,
        "senkou_b": senkou_b,
        "chikou": chikou,
        "displacement": displacement,
    }

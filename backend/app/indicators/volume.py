"""Volume indicators.

IMPORTANT — VOLUME PROXY: spot Forex has no central exchange and no
true traded volume. The ``volume`` field in the demo candles is
SYNTHETIC (generated alongside the synthetic prices). Every
volume-family output in this module is therefore a PROXY computed from
that synthetic field, never a measure of real market volume. Callers
must surface ``volume_proxy=true`` alongside these values (see
``indicators.compute_all``), and volume-based outputs must never be
presented as real volume evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def tick_volume(df: pd.DataFrame):
    """Tick volume proxy: the series' ``volume`` field, latest + 20-bar average.

    Returns ``(latest, avg20)``. The average is undefined (NaN) until
    20 bars exist. On simulated FX data both are proxies (see module
    docstring).
    """
    vol = pd.to_numeric(df["volume"])
    latest = float(vol.iloc[-1]) if len(vol) else np.nan
    avg20 = vol.rolling(20).mean()
    return latest, avg20


def obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume (proxy on simulated FX data).

    Cumulative: add the bar's volume when close > previous close,
    subtract it when close < previous close, unchanged on a flat bar.
    Starts at 0 on the first bar.
    """
    close = df["close"].to_numpy(dtype=float)
    vol = pd.to_numeric(df["volume"]).to_numpy(dtype=float)
    out = np.zeros(len(df), dtype=float)
    for i in range(1, len(df)):
        if close[i] > close[i - 1]:
            out[i] = out[i - 1] + vol[i]
        elif close[i] < close[i - 1]:
            out[i] = out[i - 1] - vol[i]
        else:
            out[i] = out[i - 1]
    return pd.Series(out, index=df.index, dtype=float)


def mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Money Flow Index (14) — proxy on simulated FX data.

    Typical price TP = (high + low + close) / 3; raw money flow =
    TP * volume. Positive flow when TP rises vs the previous bar,
    negative when it falls. MFI = 100 - 100 / (1 + positive flow /
    negative flow) over ``period`` bars. No negative flow -> 100, no
    positive flow -> 0, neither -> 50. Undefined until ``period``
    flows exist (first defined at index ``period``).
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3
    vol = pd.to_numeric(df["volume"])
    raw_flow = tp * vol
    tp_diff = tp.diff()
    pos_flow = raw_flow.where(tp_diff > 0, 0.0)
    neg_flow = raw_flow.where(tp_diff < 0, 0.0)
    pos_sum = pos_flow.rolling(period).sum()
    neg_sum = neg_flow.rolling(period).sum()
    ratio = pos_sum / neg_sum
    out = 100 - (100 / (1 + ratio))
    out = out.where(neg_sum != 0, 100.0)
    out = out.where(pos_sum != 0, 0.0)
    out = out.where((pos_sum != 0) | (neg_sum != 0), 50.0)
    out.iloc[:period] = np.nan
    return out


def cmf(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Chaikin Money Flow (20) — proxy on simulated FX data.

    Money flow multiplier = ((close - low) - (high - close)) /
    (high - low), 0 when high == low; money flow volume = multiplier *
    volume; CMF = sum of money flow volume over ``period`` / sum of
    volume over ``period``. Undefined for the first ``period - 1`` bars.
    """
    high, low, close = df["high"], df["low"], df["close"]
    vol = pd.to_numeric(df["volume"])
    rng = high - low
    multiplier = ((close - low) - (high - close)) / rng
    multiplier = multiplier.where(rng != 0, 0.0)
    mfv = multiplier * vol
    return mfv.rolling(period).sum() / vol.rolling(period).sum()


def vwap(df: pd.DataFrame) -> pd.Series:
    """Volume-Weighted Average Price, anchored at the first candle.

    The "session" is the whole loaded window: cumulative
    sum(TP * volume) / cumulative sum(volume), TP = (high + low +
    close) / 3, anchored at the first candle in the window. This is a
    window VWAP, not a daily-session VWAP; documented so the anchor
    is never mistaken for a trading session. Proxy on simulated FX
    data (see module docstring). Undefined (NaN) only while cumulative
    volume is zero.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3
    vol = pd.to_numeric(df["volume"])
    cum_pv = (tp * vol).cumsum()
    cum_v = vol.cumsum()
    out = cum_pv / cum_v
    return out.where(cum_v != 0, np.nan)


def volume_profile(df: pd.DataFrame, value_area_pct: float = 0.70):
    """Volume Profile over the loaded window (approximation, proxy data).

    Price range (lowest low to highest high) is split into
    ``max(10, n // 20)`` equal-width bins. Each candle's whole volume
    is assigned to the bin containing its CLOSE — an approximation:
    a true profile distributes volume across the price levels traded
    within each bar, which the candle data cannot reconstruct. POC =
    centre of the highest-volume bin; the value area expands outward
    from the POC, always adding the higher-volume adjacent bin, until
    it holds at least ``value_area_pct`` (70%) of total volume; VAH =
    top edge of the value area, VAL = bottom edge. A zero price range
    yields POC = VAH = VAL = that price. Returns
    ``(poc, vah, val)`` as floats, or ``(nan, nan, nan)`` for an empty
    window. Proxy on simulated FX data (see module docstring).
    """
    n = len(df)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    low = float(df["low"].min())
    high = float(df["high"].max())
    if high <= low:
        price = float(df["close"].iloc[-1])
        return price, price, price
    bins = max(10, n // 20)
    width = (high - low) / bins
    volumes = np.zeros(bins, dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    vols = pd.to_numeric(df["volume"]).to_numpy(dtype=float)
    for c, v in zip(closes, vols):
        idx = int((c - low) / width)
        if idx >= bins:
            idx = bins - 1
        if idx < 0:
            idx = 0
        volumes[idx] += v
    total = volumes.sum()
    if total <= 0:
        mid = (high + low) / 2
        return mid, high, low
    poc_idx = int(np.argmax(volumes))
    poc = low + (poc_idx + 0.5) * width
    left = right = poc_idx
    area_vol = volumes[poc_idx]
    target = value_area_pct * total
    while area_vol < target and (left > 0 or right < bins - 1):
        left_vol = volumes[left - 1] if left > 0 else -1.0
        right_vol = volumes[right + 1] if right < bins - 1 else -1.0
        if left_vol >= right_vol and left > 0:
            left -= 1
            area_vol += volumes[left]
        elif right < bins - 1:
            right += 1
            area_vol += volumes[right]
        else:
            left -= 1
            area_vol += volumes[left]
    vah = low + (right + 1) * width
    val = low + left * width
    return float(poc), float(vah), float(val)

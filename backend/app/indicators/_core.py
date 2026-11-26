"""Stage 1 primitives + shared helpers: the ONE implementation.

Moved verbatim from the former ``backend/app/indicators.py`` (Stage 1):
``ema``, ``rsi`` and ``atr`` keep their exact Stage 1 behaviour, including
the RSI edge cases (all-gain = 100, all-loss = 0, flat = 50) and the
Wilder-smoothed ATR. ``compute_indicators`` / ``stage1_signal`` are also
kept byte-for-byte in behaviour so the Stage 1 ``/api/signal`` rule and
its response shape never change. Stage 2 modules import from here; no
other copy of these primitives exists.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd


def parse_ts(value: str) -> datetime:
    """Parse an ISO-8601 candle timestamp to an aware UTC datetime."""
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)


def candles_to_frame(candles: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(candles)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col])
    return df.sort_values("timestamp").reset_index(drop=True)


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average, ``alpha = 2 / (period + 1)``.

    Pandas ``ewm(span=period, adjust=False)``: seeded with the first
    value, so the series is defined from the first bar. Callers that
    need a "not defined until ``period`` bars" rule gate the result
    themselves (see ``trend.ema_gated``).
    """
    return series.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI: 100 - 100 / (1 + RS), RS = Wilder-smoothed avg gain/loss.

    Edge cases Wilder's formula leaves undefined: no losses -> 100,
    no gains -> 0, no movement at all -> 50 (neutral). Undefined early
    values are filled with 50.0, exactly as in Stage 1.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss
    out = 100 - (100 / (1 + rs))
    out = out.where(avg_loss != 0, 100.0)
    out = out.where(avg_gain != 0, 0.0)
    out = out.where((avg_gain != 0) | (avg_loss != 0), 50.0)
    return out.fillna(50.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder ATR: Wilder-smoothed average of the True Range.

    True Range = max(high - low, |high - prev close|, |low - prev close|),
    smoothed with ``alpha = 1 / period`` (``adjust=False``). Defined from
    the first bar; callers gate on ``period`` bars when they need that.
    """
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def round6(value) -> float | None:
    """Round a scalar to at most 6 decimals; NaN/None -> None."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(f):
        return None
    return round(f, 6)


def series_to_list(series: pd.Series) -> list:
    """Aligned series as a list, NaN -> None, values rounded to 6 decimals."""
    return [round6(v) for v in series]


def compute_indicators(candles: list[dict]) -> dict:
    """Latest Stage 1 indicator values + EMA series aligned to the candles.

    Behaviour identical to Stage 1. Do not change: ``/api/signal`` and
    the backward-compatible ``/api/indicators`` fields depend on it.
    """
    df = candles_to_frame(candles)
    df["ema9"] = ema(df["close"], 9)
    df["ema21"] = ema(df["close"], 21)
    df["rsi14"] = rsi(df["close"], 14)
    df["atr14"] = atr(df, 14)
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else last
    ema9, ema21 = float(last["ema9"]), float(last["ema21"])
    if ema9 > ema21 and float(prev["ema9"]) <= float(prev["ema21"]):
        trend = "bullish"
    elif ema9 < ema21 and float(prev["ema9"]) >= float(prev["ema21"]):
        trend = "bearish"
    elif ema9 > ema21:
        trend = "uptrend"
    elif ema9 < ema21:
        trend = "downtrend"
    else:
        trend = "sideways"
    return {
        "ema9": ema9,
        "ema21": ema21,
        "rsi14": float(last["rsi14"]),
        "atr14": float(last["atr14"]),
        "trend": trend,
        "ema9_series": [None if pd.isna(v) else round(float(v), 6) for v in df["ema9"]],
        "ema21_series": [None if pd.isna(v) else round(float(v), 6) for v in df["ema21"]],
    }


def stage1_signal(candles: list[dict]) -> dict:
    """Documented Stage 1 demo rule — NOT the RED TEAM engine (Stage 3).

    BUY:  EMA9 > EMA21 and RSI14 > 55.
    SELL: EMA9 < EMA21 and RSI14 < 45.
    Otherwise NO TRADE.

    Confidence is a deterministic 0–100 score from EMA separation (scaled
    by ATR) and RSI distance from 50. It is NOT a win probability and is
    never presented as one.
    """
    ind = compute_indicators(candles)
    ema9, ema21, rsi14, atr14 = ind["ema9"], ind["ema21"], ind["rsi14"], ind["atr14"]
    separation = abs(ema9 - ema21) / atr14 if atr14 > 0 else 0.0
    sep_score = min(separation / 1.5, 1.0)  # 1.5 ATRs of separation = full score
    rsi_dist = abs(rsi14 - 50.0) / 50.0
    confidence = round(100 * (0.6 * sep_score + 0.4 * rsi_dist), 1)
    passed, failed = [], []
    if ema9 > ema21:
        passed.append("EMA 9 above EMA 21 (uptrend bias)")
    elif ema9 < ema21:
        passed.append("EMA 9 below EMA 21 (downtrend bias)")
    else:
        failed.append("EMA 9 equals EMA 21 (no trend bias)")
    if rsi14 > 55:
        passed.append("RSI 14 above 55 (bullish momentum)")
    elif rsi14 < 45:
        passed.append("RSI 14 below 45 (bearish momentum)")
    else:
        failed.append("RSI 14 in neutral 45–55 zone")
    if ema9 > ema21 and rsi14 > 55:
        direction = "BUY"
    elif ema9 < ema21 and rsi14 < 45:
        direction = "SELL"
    else:
        direction = "NO TRADE"
        failed.append("Both Stage 1 confirmations did not align — NO TRADE is the safe default")
    return {
        "direction": direction,
        "confidence": confidence if direction != "NO TRADE" else round(confidence, 1),
        "rule": "stage1-ema-rsi-demo",
        "trend": ind["trend"],
        "indicators": {"ema9": ema9, "ema21": ema21, "rsi14": rsi14, "atr14": atr14},
        "confirmations_passed": passed,
        "confirmations_failed": failed,
        "risks": [
            "Demo data only — this signal is computed from synthetic prices.",
            "Stage 1 rule uses two confirmations only; RED TEAM (Stage 3) requires more.",
            "No stop-loss or take-profit is suggested; never trade on this signal alone.",
        ],
    }

"""Candle validation and missing-candle (gap) detection.

Invalid candles are rejected and logged, never served by the API.
"""

from __future__ import annotations

from datetime import datetime, timezone

from .demo_data import timeframe_minutes


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def validate_candles(candles: list[dict]) -> list[str]:
    """Return a list of validation errors; empty means the series is valid."""
    errors: list[str] = []
    prev_ts: datetime | None = None
    for i, c in enumerate(candles):
        try:
            ts = parse_ts(str(c["timestamp"]))
        except (KeyError, ValueError, TypeError):
            errors.append(f"candle {i}: bad timestamp {c.get('timestamp')!r}")
            continue
        if prev_ts is not None and ts <= prev_ts:
            errors.append(f"candle {i}: timestamp not strictly increasing")
        prev_ts = ts
        try:
            o, h, l, cl = float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])
            v = float(c["volume"])
        except (KeyError, ValueError, TypeError):
            errors.append(f"candle {i}: non-numeric OHLCV")
            continue
        if min(o, h, l, cl) <= 0:
            errors.append(f"candle {i}: non-positive price")
        if v < 0:
            errors.append(f"candle {i}: negative volume")
        if h < max(o, cl) - 1e-12:
            errors.append(f"candle {i}: high below open/close")
        if l > min(o, cl) + 1e-12:
            errors.append(f"candle {i}: low above open/close")
        if h < l - 1e-12:
            errors.append(f"candle {i}: high below low")
    return errors


def detect_gaps(candles: list[dict], timeframe: str) -> list[dict]:
    """Return the list of gaps: {after, expected, missing_count}."""
    step = timeframe_minutes(timeframe)
    gaps: list[dict] = []
    for prev, cur in zip(candles, candles[1:]):
        delta_min = (parse_ts(str(cur["timestamp"])) - parse_ts(str(prev["timestamp"]))).total_seconds() / 60
        if delta_min > step:
            missing = int(round(delta_min / step)) - 1
            gaps.append({
                "after": prev["timestamp"],
                "expected_next": (parse_ts(str(prev["timestamp"]))).isoformat(),
                "missing_count": missing,
            })
    return gaps

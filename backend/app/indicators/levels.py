"""Price levels: previous day/week, equal highs/lows, sessions, pivots.

All grouping uses UTC calendar boundaries from the candle timestamps.
"Previous" always means the last COMPLETED period before the period
containing the final candle: if the loaded window spans fewer than two
days (or weeks), the previous-day (or previous-week) values are null
and the reason is recorded in ``notes`` — no value is invented from a
partial period.
"""

from __future__ import annotations

from datetime import timedelta

from ._core import parse_ts


def _group_by_day(candles: list[dict]):
    """Group sorted candles by UTC calendar date -> list of (date, candles)."""
    groups: dict[object, list[dict]] = {}
    for c in candles:
        groups.setdefault(parse_ts(c["timestamp"]).date(), []).append(c)
    return [(d, groups[d]) for d in sorted(groups)]


def _group_by_week(candles: list[dict]):
    """Group sorted candles by UTC Monday-start week -> (monday, candles)."""
    groups: dict[object, list[dict]] = {}
    for c in candles:
        d = parse_ts(c["timestamp"]).date()
        monday = d - timedelta(days=d.weekday())
        groups.setdefault(monday, []).append(c)
    return [(d, groups[d]) for d in sorted(groups)]


def previous_day_levels(candles: list[dict]):
    """Previous completed UTC day's high/low, or (None, None, note)."""
    days = _group_by_day(candles)
    if len(days) < 2:
        return None, None, "previous day high/low unavailable: fewer than 2 UTC days in the window"
    prev = days[-2][1]
    return float(max(c["high"] for c in prev)), float(min(c["low"] for c in prev)), None


def previous_week_levels(candles: list[dict]):
    """Previous completed UTC (Monday-start) week's high/low, or (None, None, note)."""
    weeks = _group_by_week(candles)
    if len(weeks) < 2:
        return None, None, "previous week high/low unavailable: fewer than 2 UTC weeks in the window"
    prev = weeks[-2][1]
    return float(max(c["high"] for c in prev)), float(min(c["low"] for c in prev)), None


def equal_highs_lows(swings: list[dict], tolerance_pct: float = 0.05):
    """Equal highs/lows from confirmed swings.

    Two CONSECUTIVE swings of the same kind (in index order) are an
    equal high/low pair when their prices differ by at most
    ``tolerance_pct`` percent (0.05%) of their mean price. Each pair
    reports the mean price, both swing indices and both timestamps.
    A swing participates in at most one pair (the first qualifying
    neighbour), so a run of near-equal swings yields non-overlapping
    pairs. Tolerance is relative to price, so the same rule works for
    USD/JPY (~155) and BTC/USD (~97,000).
    """
    tol = tolerance_pct / 100.0
    highs = [s for s in swings if s["kind"] == "high"]
    lows = [s for s in swings if s["kind"] == "low"]

    def _pairs(items):
        out, i = [], 0
        while i + 1 < len(items):
            a, b = items[i], items[i + 1]
            mean = (a["price"] + b["price"]) / 2
            if mean and abs(a["price"] - b["price"]) <= tol * mean:
                out.append({
                    "price": round(mean, 6),
                    "indices": [a["index"], b["index"]],
                    "timestamps": [a["timestamp"], b["timestamp"]],
                    "tolerance_pct": tolerance_pct,
                })
                i += 2
            else:
                i += 1
        return out

    return _pairs(highs), _pairs(lows)


SESSIONS = [
    # (name, start_hour_inclusive, end_hour_exclusive) in UTC.
    # London and New York overlap 13:00-16:00; the later session wins
    # for the "session containing the last candle" rule below.
    ("Asia", 0, 8),
    ("London", 8, 16),
    ("New York", 13, 21),
]


def session_levels(candles: list[dict]):
    """High/low of the session containing the last candle (UTC, conventional approximations).

    Sessions: Asia 00:00-08:00, London 08:00-16:00, New York 13:00-21:00
    UTC. These are CONVENTIONAL approximations, not exchange calendars:
    daylight-saving shifts, holidays and the 13:00-16:00 London/New
    York overlap are not modelled. On overlap the New York session
    wins; after 21:00 UTC the New York session of the same UTC day is
    used (the day's last session). Only candles from the last candle's
    UTC date inside the session window count. Returns
    ``(high, low, session_name, note)``; high/low are None with a note
    when no candle of that date falls in the window.
    """
    last_ts = parse_ts(candles[-1]["timestamp"])
    hour = last_ts.hour + last_ts.minute / 60
    if hour >= 21:
        name, start, end = "New York", 13, 21
    elif hour >= 13:
        name, start, end = "New York", 13, 21
    elif hour >= 8:
        name, start, end = "London", 8, 16
    else:
        name, start, end = "Asia", 0, 8
    day = last_ts.date()
    in_session = []
    for c in candles:
        ts = parse_ts(c["timestamp"])
        h = ts.hour + ts.minute / 60
        if ts.date() == day and start <= h < end:
            in_session.append(c)
    if not in_session:
        return None, None, name, f"session {name}: no candles in the session window on the last UTC day"
    return (float(max(c["high"] for c in in_session)),
            float(min(c["low"] for c in in_session)), name, None)


def pivot_points(candles: list[dict]):
    """Standard pivot points from the previous completed UTC day.

    P = (prev day high + prev day low + prev day close) / 3, where the
    close is the last candle of that previous day. R1 = 2P - L,
    S1 = 2P - H, R2 = P + (H - L), S2 = P - (H - L). Null (with a
    note) when fewer than 2 UTC days are in the window.
    Returns ``(dict_of_levels, note_or_None)``.
    """
    days = _group_by_day(candles)
    if len(days) < 2:
        return None, "pivot points unavailable: fewer than 2 UTC days in the window"
    prev = days[-2][1]
    high = float(max(c["high"] for c in prev))
    low = float(min(c["low"] for c in prev))
    close = float(prev[-1]["close"])
    p = (high + low + close) / 3
    return {
        "pivot": p,
        "pivot_r1": 2 * p - low,
        "pivot_r2": p + (high - low),
        "pivot_s1": 2 * p - high,
        "pivot_s2": p - (high - low),
    }, None


def compute_levels(candles: list[dict]) -> dict:
    """All level values for the loaded window, plus explanatory notes.

    Input candles are sorted by timestamp first. Notes explain every
    null (too few days/weeks, empty session window) and record which
    session the session high/low came from.
    """
    ordered = sorted(candles, key=lambda c: parse_ts(c["timestamp"]))
    notes: list[str] = []
    pdh, pdl, note = previous_day_levels(ordered)
    if note:
        notes.append(note)
    pwh, pwl, note = previous_week_levels(ordered)
    if note:
        notes.append(note)
    sess_high, sess_low, sess_name, note = session_levels(ordered)
    if note:
        notes.append(note)
    else:
        notes.append(f"session high/low from the {sess_name} session (UTC, conventional approximation)")
    pivots, note = pivot_points(ordered)
    if note:
        notes.append(note)
    return {
        "previous_day_high": pdh,
        "previous_day_low": pdl,
        "previous_week_high": pwh,
        "previous_week_low": pwl,
        "session_high": sess_high,
        "session_low": sess_low,
        "pivot": pivots["pivot"] if pivots else None,
        "pivot_r1": pivots["pivot_r1"] if pivots else None,
        "pivot_r2": pivots["pivot_r2"] if pivots else None,
        "pivot_s1": pivots["pivot_s1"] if pivots else None,
        "pivot_s2": pivots["pivot_s2"] if pivots else None,
        "notes": notes,
    }

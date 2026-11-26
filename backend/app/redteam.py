"""RED TEAM analysis engine (Stage 3) — deterministic rules only, no ML.

Sequence (master prompt), in order:

  A. Higher-timeframe analysis — 15m + 1H candles taken from the stored
     per-timeframe series in SQLite (never invented, never resampled
     from 1m in the API path). Direction, session highs/lows, liquidity
     zones and FVG/structure state per timeframe. A 1m signal must be
     confirmed against HTF direction; a conflicting HTF is a hard gate
     (NO TRADE). ``aggregate_candles`` exists only so unit tests can
     build HTF series from a crafted 1m series; the API never uses it.
  B. Market conditions — ATR/volatility regime, spread (unavailable in
     demo data: always reported, always a standing risk, never assumed
     tight), choppy/sideways detection (Choppiness Index, computed from
     candles only), low-liquidity avoidance (UTC-hour heuristic,
     documented approximation), and a high-impact news filter that is
     UNAVAILABLE: no reliable free machine-readable source exists
     without a key or scraping, so it is deferred to Stage 6 and always
     reported as a standing risk. No news calendar is faked.
  C. Entry confirmations — at least 3 of 4, each computed from real
     data with a documented rule (see each ``_confirm_*`` docstring),
     evaluated on CLOSED candles only. Volume/momentum evidence is
     supplementary only: demo volume is a proxy and can never alone
     pass a confirmation.
  D. Final decision — BUY / SELL / NO TRADE. Default is NO TRADE.
     Incomplete, conflicting or risky setups return NO TRADE.

NO-REPAINT RULE: every decision input is computed from closed candles
only — the last candle in the window is treated as still forming and
is dropped before any check runs. Appending one forming candle therefore
cannot change the decision or the confirmations. Confirmed structure
events come from ``structure.detect_structure`` which has the same
closed-candle guarantee.

NO PRICE LEVELS ARE GENERATED: the output contains no entry, stop-loss
or take-profit fields of any kind. ``confidence`` is a deterministic
rule score (0-100), never a win probability. No accuracy or
profitability is claimed anywhere. All data is DEMO MODE unless the
caller supplies live candles.
"""

from __future__ import annotations

import math

import pandas as pd

from .indicators._core import atr, candles_to_frame, ema, parse_ts, round6, rsi
from .indicators.levels import compute_levels
from .indicators.trend import ema_gated
from .structure import detect_structure

RULE = "redteam-v1"

# --- thresholds (all documented where used) ---------------------------------
_CHOP_PERIOD = 14
_CHOP_THRESHOLD = 61.8  # classic Choppiness Index chop threshold
_BREAK_RECENCY = 20     # a structure break counts only within 20 closed bars
_PULLBACK_WINDOW = 20
_EMA_SLOPE_MIN_ATR = 0.05  # EMA9 must move >= 5% of ATR over 5 closed bars
_VOLATILITY_EXTREME_RATIO = 2.0  # ATR14 > 2x its 20-bar average = extreme
_LOW_LIQUIDITY_HOURS = (21, 22, 23)  # UTC hours after New York, before Asia
_MIN_BARS = 30

_SPREAD_UNAVAILABLE = (
    "spread data unavailable in demo data: no bid/ask feed exists, "
    "so no spread can be measured and a tight spread must never be assumed"
)
_NEWS_UNAVAILABLE = (
    "news filter unavailable: no reliable free machine-readable "
    "high-impact USD/JPY news source exists without a key or scraping; "
    "the filter is deferred to Stage 6 and high-impact news remains a "
    "standing risk for every decision"
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _closed(candles: list[dict]) -> list[dict]:
    """Candles sorted by time, last (still-forming) candle dropped."""
    ordered = sorted(candles, key=lambda c: parse_ts(c["timestamp"]))
    return ordered[:-1] if ordered else []


def _f(value) -> float | None:
    return round6(value)


def aggregate_candles(candles: list[dict], bucket_minutes: int) -> list[dict]:
    """Aggregate candles into larger buckets (tests / fallback only).

    Buckets are aligned to UTC epoch boundaries: open = first open,
    high = max high, low = min low, close = last close, volume = sum.
    The API path never calls this — it reads the stored per-timeframe
    series from SQLite instead, so HTF data is never invented there.
    """
    from datetime import timedelta

    ordered = sorted(candles, key=lambda c: parse_ts(c["timestamp"]))
    buckets: dict[int, list[dict]] = {}
    for c in ordered:
        ts = parse_ts(c["timestamp"])
        epoch_min = int(ts.timestamp() // 60)
        key = (epoch_min // bucket_minutes) * bucket_minutes
        buckets.setdefault(key, []).append(c)
    out = []
    for key in sorted(buckets):
        group = buckets[key]
        ts = pd.Timestamp(key * 60, unit="s", tz="UTC")
        out.append({
            "timestamp": ts.isoformat().replace("+00:00", "Z"),
            "open": float(group[0]["open"]),
            "high": float(max(float(g["high"]) for g in group)),
            "low": float(min(float(g["low"]) for g in group)),
            "close": float(group[-1]["close"]),
            "volume": int(sum(int(g["volume"]) for g in group)),
        })
    return out


def _psych_step(symbol: str, price: float) -> float:
    """Round-number spacing for psychological levels.

    USD/JPY (and other JPY pairs): whole and half yen (0.5). Other
    symbols use a magnitude-scaled step so the rule stays meaningful
    from EUR/USD (~1.08) to BTC/USD (~97,000).
    """
    if "JPY" in symbol.upper():
        return 0.5
    if price >= 1000:
        return 100.0
    if price >= 100:
        return 1.0
    if price >= 10:
        return 0.5
    if price >= 1:
        return 0.05
    return 0.005


def _nearest_psych_level(symbol: str, price: float) -> float:
    step = _psych_step(symbol, price)
    return round(price / step) * step


def choppiness_index(candles: list[dict], period: int = _CHOP_PERIOD) -> float | None:
    """Choppiness Index over the last ``period`` closed candles.

    CHOP = 100 * log10(sum of 1-bar True Range / (highest high -
    lowest low)) / log10(period). Values above 61.8 indicate a
    choppy/sideways market; below 38.2 a trending one. Computed from
    candles only (no Stage 2 indicator is an ADX), so it is the
    documented chop test for Stage 3. Returns None with < period bars.
    """
    closed = _closed(candles)
    if len(closed) < period:
        return None
    window = closed[-period:]
    tr_sum = 0.0
    prev_close = float(closed[-period - 1]["close"]) if len(closed) > period else float(window[0]["open"])
    for c in window:
        high, low, close = float(c["high"]), float(c["low"]), float(c["close"])
        tr_sum += max(high - low, abs(high - prev_close), abs(low - prev_close))
        prev_close = close
    price_range = max(float(c["high"]) for c in window) - min(float(c["low"]) for c in window)
    if price_range <= 0 or tr_sum <= 0:
        return 100.0
    return round(100 * math.log10(tr_sum / price_range) / math.log10(period), 2)


def _htf_direction(closed: list[dict]) -> dict:
    """One timeframe's direction from EMA 9/21 + latest structure break.

    Bullish: EMA9 > EMA21 and the latest confirmed break is not
    bearish. Bearish: symmetric. Otherwise neutral. Returns the
    measured values so the caller can explain the call.
    """
    if len(closed) < 21:
        return {"direction": "neutral", "ema9": None, "ema21": None,
                "structure_direction": None, "latest_break": None,
                "reason": "fewer than 21 closed candles: EMA 9/21 undefined"}
    df = candles_to_frame(closed)
    e9 = ema_gated(df["close"], 9).iloc[-1]
    e21 = ema_gated(df["close"], 21).iloc[-1]
    ema_dir = None
    if not pd.isna(e9) and not pd.isna(e21):
        ema_dir = "bullish" if float(e9) > float(e21) else (
            "bearish" if float(e9) < float(e21) else None)
    structure = detect_structure(closed)
    breaks = [e for e in structure["events"] if e["type"] in ("BOS", "CHoCH", "MSS")]
    latest_break = breaks[-1] if breaks else None
    struct_dir = latest_break["direction"] if latest_break else None
    if ema_dir == "bullish" and struct_dir != "bearish":
        direction = "bullish"
    elif ema_dir == "bearish" and struct_dir != "bullish":
        direction = "bearish"
    elif struct_dir in ("bullish", "bearish") and ema_dir is None:
        direction = struct_dir
    else:
        direction = "neutral"
    return {"direction": direction, "ema9": _f(e9), "ema21": _f(e21),
            "structure_direction": struct_dir,
            "latest_break": latest_break,
            "reason": f"EMA9/EMA21 {ema_dir}, latest confirmed break {struct_dir}"}


def analyze_htf(htf_candles: dict[str, list[dict]]) -> dict:
    """Higher-timeframe analysis per stored timeframe.

    Returns per-timeframe direction, session highs/lows, liquidity
    zones (equal highs/lows + sweep extremes + session extremes) and
    FVG/structure state, plus the combined HTF direction: the shared
    direction when every non-neutral timeframe agrees, ``conflicting``
    when they disagree, ``neutral`` when none is directional, and
    ``unavailable`` when no HTF series was supplied.
    """
    per_timeframe: dict[str, dict] = {}
    directions = []
    for tf in sorted(htf_candles, key=lambda t: {"15m": 15, "1h": 60}.get(t, 0)):
        series = htf_candles[tf]
        closed = _closed(series)
        if len(closed) < 21:
            per_timeframe[tf] = {"direction": "neutral", "candles": len(series),
                                 "reason": "fewer than 21 closed candles",
                                 "session_high": None, "session_low": None,
                                 "previous_day_high": None, "previous_day_low": None,
                                 "liquidity_zones": [], "open_fvgs": 0,
                                 "total_fvgs": 0, "latest_break": None}
            continue
        direction_info = _htf_direction(closed)
        levels = compute_levels(closed)
        structure = detect_structure(closed)
        zones = []
        for p in structure["equal_highs"]:
            zones.append({"type": "equal_high", "price": p["price"]})
        for p in structure["equal_lows"]:
            zones.append({"type": "equal_low", "price": p["price"]})
        for e in structure["events"]:
            if e["type"] == "LIQUIDITY_SWEEP":
                zones.append({"type": "liquidity_sweep", "price": e["price"],
                              "direction": e["direction"]})
        if levels["session_high"] is not None:
            zones.append({"type": "session_high", "price": round6(levels["session_high"])})
        if levels["session_low"] is not None:
            zones.append({"type": "session_low", "price": round6(levels["session_low"])})
        per_timeframe[tf] = {
            "direction": direction_info["direction"],
            "candles": len(series), "closed_candles": len(closed),
            "ema9": direction_info["ema9"], "ema21": direction_info["ema21"],
            "structure_direction": direction_info["structure_direction"],
            "latest_break": direction_info["latest_break"],
            "reason": direction_info["reason"],
            "session_high": round6(levels["session_high"]),
            "session_low": round6(levels["session_low"]),
            "previous_day_high": round6(levels["previous_day_high"]),
            "previous_day_low": round6(levels["previous_day_low"]),
            "liquidity_zones": zones,
            "open_fvgs": sum(1 for f in structure["fvgs"] if not f["filled"]),
            "total_fvgs": len(structure["fvgs"]),
            "premium_discount_zone": structure["premium_discount"]["zone"],
        }
        if direction_info["direction"] in ("bullish", "bearish"):
            directions.append(direction_info["direction"])
    if not per_timeframe:
        combined, status = "unavailable", "unavailable"
    elif not directions:
        combined, status = "neutral", "neutral"
    elif all(d == directions[0] for d in directions):
        combined, status = directions[0], "aligned"
    else:
        combined, status = "conflicting", "conflicting"
    return {"per_timeframe": per_timeframe, "direction": combined,
            "status": status,
            "timeframes": sorted(per_timeframe)}


# --------------------------------------------------------------------------
# RSI divergence
# --------------------------------------------------------------------------

def detect_rsi_divergence(closed: list[dict], direction: str) -> dict:
    """RSI swing divergence on closed candles.

    Bullish divergence: price makes a LOWER low while RSI makes a
    HIGHER low (RSI at the second trough at least 2 points above RSI
    at the first). Bearish: symmetric with highs. Troughs/peaks come
    from confirmed structure swings when at least two exist in the
    last 40 closed bars; otherwise from the minima/maxima of the two
    halves of the last 40 bars (documented fallback — swings need a
    5-bar fractal, which short crafted series may not form). RSI is
    the Stage 1 Wilder RSI 14, aligned to the closed candles.
    """
    if len(closed) < 20:
        return {"found": False, "method": None, "reason": "fewer than 20 closed candles"}
    df = candles_to_frame(closed)
    rsi_series = rsi(df["close"], 14)
    closes = [float(c["close"]) for c in closed]
    swings = [s for s in detect_structure(closed)["swings"] if s["index"] >= len(closed) - 40]
    kind = "low" if direction == "bullish" else "high"
    pairs = [s for s in swings if s["kind"] == kind]
    candidates = []
    if len(pairs) >= 2:
        a, b = pairs[-2], pairs[-1]
        candidates.append(("swing", a, b))
    # Fallback: extremes of the two halves of the last 40 bars.
    window = 40 if len(closed) >= 40 else len(closed)
    half = window // 2
    first, second = closed[-window:-half], closed[-half:]
    if direction == "bullish":
        a_idx = len(closed) - window + min(range(len(first)), key=lambda i: closes[len(closed) - window + i])
        b_idx = len(closed) - half + min(range(len(second)), key=lambda i: closes[len(closed) - half + i])
    else:
        a_idx = len(closed) - window + max(range(len(first)), key=lambda i: closes[len(closed) - window + i])
        b_idx = len(closed) - half + max(range(len(second)), key=lambda i: closes[len(closed) - half + i])
    candidates.append(("window_extremes",
                       {"index": a_idx, "price": closes[a_idx]},
                       {"index": b_idx, "price": closes[b_idx]}))
    for method, a, b in candidates:
        if b["index"] <= a["index"]:
            continue
        rsi_a, rsi_b = float(rsi_series.iloc[a["index"]]), float(rsi_series.iloc[b["index"]])
        if direction == "bullish" and b["price"] < a["price"] and rsi_b >= rsi_a + 2:
            return {"found": True, "method": method,
                    "price_first": _f(a["price"]), "price_second": _f(b["price"]),
                    "rsi_first": round(rsi_a, 2), "rsi_second": round(rsi_b, 2),
                    "indices": [a["index"], b["index"]],
                    "reason": f"price lower low {a['price']} -> {b['price']} "
                              f"while RSI higher low {rsi_a:.1f} -> {rsi_b:.1f}"}
        if direction == "bearish" and b["price"] > a["price"] and rsi_b <= rsi_a - 2:
            return {"found": True, "method": method,
                    "price_first": _f(a["price"]), "price_second": _f(b["price"]),
                    "rsi_first": round(rsi_a, 2), "rsi_second": round(rsi_b, 2),
                    "indices": [a["index"], b["index"]],
                    "reason": f"price higher high {a['price']} -> {b['price']} "
                              f"while RSI lower high {rsi_a:.1f} -> {rsi_b:.1f}"}
    return {"found": False, "method": candidates[0][0] if candidates else None,
            "reason": "no qualifying price/RSI divergence in the last 40 closed bars"}


def _rsi_fifty(candles_closed: list[dict], direction: str) -> dict:
    """RSI 50 reclaim (cross through 50) or 50 rejection, last 10 bars.

    Reclaim (BUY): RSI crossed from below 50 to >= 50 within the last
    10 closed bars. Rejection (BUY): RSI never fell below 48, dipped
    to at most 56, and recovered at least 3 points to >= 50 — the 50
    level held as support. SELL is symmetric (cross down through 50,
    or 50 held as resistance).
    """
    df = candles_to_frame(candles_closed)
    series = [float(v) for v in rsi(df["close"], 14).iloc[-10:]]
    if direction in ("BUY", "bullish"):
        reclaim = any(series[i - 1] < 50 <= series[i] for i in range(1, len(series)))
        low = min(series)
        rejection = low >= 48 and low <= 56 and series[-1] >= low + 3 and series[-1] >= 50
        path = "reclaim" if reclaim else ("rejection" if rejection else None)
        return {"passed": reclaim or rejection, "path": path,
                "rsi_last": round(series[-1], 2), "rsi_min_10": round(low, 2),
                "rsi_series_last10": [round(v, 2) for v in series],
                "reason": f"RSI last {series[-1]:.1f}, 10-bar low {low:.1f}, "
                          f"{'50 reclaim' if reclaim else ('50 rejection' if rejection else 'no 50 reclaim/rejection')}"}
    reclaim = any(series[i - 1] > 50 >= series[i] for i in range(1, len(series)))
    high = max(series)
    rejection = high <= 52 and high >= 44 and series[-1] <= high - 3 and series[-1] <= 50
    path = "reclaim" if reclaim else ("rejection" if rejection else None)
    return {"passed": reclaim or rejection, "path": path,
            "rsi_last": round(series[-1], 2), "rsi_max_10": round(high, 2),
            "rsi_series_last10": [round(v, 2) for v in series],
            "reason": f"RSI last {series[-1]:.1f}, 10-bar high {high:.1f}, "
                      f"{'50 reclaim' if reclaim else ('50 rejection' if rejection else 'no 50 reclaim/rejection')}"}


# --------------------------------------------------------------------------
# Confirmations
# --------------------------------------------------------------------------

def _confirm_structure(closed: list[dict], structure: dict, direction: str) -> dict:
    """Confirmation 1 — confirmed BOS/CHoCH with candle body close.

    Passes when the latest confirmed BOS/CHoCH/MSS event is in the
    candidate direction, its break candle closed beyond the swing
    extreme (guaranteed by ``structure.detect_structure``), and it
    occurred within the last 20 closed bars.
    """
    breaks = [e for e in structure["events"] if e["type"] in ("BOS", "CHoCH", "MSS")]
    want = "bullish" if direction == "BUY" else "bearish"
    latest = breaks[-1] if breaks else None
    bars_ago = (len(closed) - 1 - latest["index"]) if latest else None
    passed = bool(latest and latest["direction"] == want and bars_ago is not None
                  and bars_ago <= _BREAK_RECENCY)
    if latest is None:
        reason = "no confirmed BOS/CHoCH/MSS in the window"
    elif latest["direction"] != want:
        reason = (f"latest confirmed break is {latest['type']} {latest['direction']} "
                  f"at index {latest['index']} — against the {direction} setup")
    elif bars_ago > _BREAK_RECENCY:
        reason = (f"latest {latest['type']} {latest['direction']} break at index "
                  f"{latest['index']} is {bars_ago} bars old — older than the "
                  f"{_BREAK_RECENCY}-bar recency window")
    else:
        reason = (f"{latest['type']} {latest['direction']}: close {latest['price']} "
                  f"broke the swing extreme {bars_ago} bar(s) ago")
    return {"id": "structure_break", "name": "Confirmed BOS/CHoCH with body close",
            "passed": passed, "direction": direction,
            "values": {"latest_break_type": latest["type"] if latest else None,
                       "latest_break_direction": latest["direction"] if latest else None,
                       "latest_break_index": latest["index"] if latest else None,
                       "latest_break_price": latest["price"] if latest else None,
                       "bars_ago": bars_ago, "recency_window": _BREAK_RECENCY},
            "detail": reason}


def _confirm_ema(closed: list[dict], direction: str, atr14: float) -> dict:
    """Confirmation 2 — EMA 9/21 direction, slope, and pullback.

    Direction: EMA9 above EMA21 (BUY) / below (SELL), gated EMAs on
    closed candles. Slope: EMA9 moved at least 5% of ATR14 in the
    trend direction over the last 5 closed bars. Pullback: within the
    last 20 closed bars some low/high came within 0.5 x ATR14 of
    EMA21, the last close is back on the trend side of EMA9, and no
    closed candle in the window closed against the trend (below EMA21
    for BUY / above EMA21 for SELL).
    """
    df = candles_to_frame(closed)
    e9 = ema_gated(df["close"], 9)
    e21 = ema_gated(df["close"], 21)
    e9_last, e21_last = float(e9.iloc[-1]), float(e21.iloc[-1])
    slope = float(e9.iloc[-1] - e9.iloc[-6]) if len(e9) >= 6 else 0.0
    want_bull = direction == "BUY"
    direction_ok = (e9_last > e21_last) if want_bull else (e9_last < e21_last)
    slope_ok = (slope >= _EMA_SLOPE_MIN_ATR * atr14) if want_bull else \
        (slope <= -_EMA_SLOPE_MIN_ATR * atr14)
    window = closed[-_PULLBACK_WINDOW:]
    e21_win = [float(v) for v in e21.iloc[-_PULLBACK_WINDOW:]]
    if want_bull:
        touched = any(float(c["low"]) <= e + 0.5 * atr14 for c, e in zip(window, e21_win))
        closed_against = any(float(c["close"]) < e for c, e in zip(window, e21_win))
        recovered = float(closed[-1]["close"]) > e9_last
    else:
        touched = any(float(c["high"]) >= e - 0.5 * atr14 for c, e in zip(window, e21_win))
        closed_against = any(float(c["close"]) > e for c, e in zip(window, e21_win))
        recovered = float(closed[-1]["close"]) < e9_last
    pullback_ok = touched and recovered and not closed_against
    passed = direction_ok and slope_ok and pullback_ok
    return {"id": "ema_trend_pullback", "name": "EMA 9/21 direction, slope and pullback",
            "passed": passed, "direction": direction,
            "values": {"ema9": _f(e9_last), "ema21": _f(e21_last),
                       "ema_separation": _f(e9_last - e21_last),
                       "ema9_slope_5bar": _f(slope),
                       "ema9_slope_min": _f(_EMA_SLOPE_MIN_ATR * atr14),
                       "direction_ok": direction_ok, "slope_ok": slope_ok,
                       "pullback_touched_ema21": touched,
                       "pullback_no_close_against_trend": not closed_against,
                       "pullback_recovered_past_ema9": recovered,
                       "pullback_window": _PULLBACK_WINDOW,
                       "pullback_ok": pullback_ok, "atr14": _f(atr14)},
            "detail": ("EMA9/EMA21 direction, slope and pullback all hold"
                       if passed else
                       "EMA check failed: " + ", ".join(
                           n for n, ok in (("direction", direction_ok),
                                           ("slope", slope_ok),
                                           ("pullback", pullback_ok)) if not ok))}


def _confirm_rsi(closed: list[dict], direction: str) -> dict:
    """Confirmation 3 — RSI divergence OR RSI 50 reclaim/rejection.

    Either path passes. Divergence is swing divergence on closed
    candles (see ``detect_rsi_divergence``); the 50 path is a cross
    through 50 in the last 10 closed bars, or 50 holding as
    support/resistance with a recovery (see ``_rsi_fifty``).
    """
    want = "bullish" if direction == "BUY" else "bearish"
    divergence = detect_rsi_divergence(closed, want)
    fifty = _rsi_fifty(closed, direction)
    passed = divergence["found"] or fifty["passed"]
    path = "divergence" if divergence["found"] else (fifty["path"] if fifty["passed"] else None)
    return {"id": "rsi_divergence_or_50", "name": "RSI divergence or RSI 50 reclaim/rejection",
            "passed": passed, "direction": direction,
            "values": {"path": path,
                       "divergence_found": divergence["found"],
                       "divergence": divergence,
                       "rsi_50": fifty},
            "detail": (f"passed via {path}: {divergence['reason'] if divergence['found'] else fifty['reason']}"
                       if passed else
                       f"no divergence ({divergence['reason']}) and {fifty['reason']}")}


def _confirm_levels(closed: list[dict], structure: dict, symbol: str,
                    direction: str, atr14: float) -> dict:
    """Confirmation 4 — psychological level OR swing/order-block.

    Psychological level: the last close is within 0.75 x ATR14 of a
    round-number level (whole/half yen for JPY pairs, magnitude-scaled
    otherwise), a wick in the last 5 closed bars came within
    0.35 x ATR14 of the level, and the last close is on the candidate
    side of it (above for BUY support, below for SELL resistance).
    Order-block path: an unbroken ORDER_BLOCK / BREAKER_BLOCK, or an
    unfilled FVG, in the candidate direction within the last 20
    closed bars, whose zone lies within 2.5 x ATR14 of the last close
    on the supporting side. Either path passes.
    """
    last_close = float(closed[-1]["close"])
    level = _nearest_psych_level(symbol, last_close)
    step = _psych_step(symbol, last_close)
    distance_atr = abs(last_close - level) / atr14 if atr14 > 0 else None
    recent = closed[-5:]
    if direction == "BUY":
        wick_near = any(float(c["low"]) <= level + 0.35 * atr14 for c in recent)
        side_ok = last_close >= level
    else:
        wick_near = any(float(c["high"]) >= level - 0.35 * atr14 for c in recent)
        side_ok = last_close <= level
    psych_ok = bool(distance_atr is not None and distance_atr <= 0.75 and wick_near and side_ok)
    want = "bullish" if direction == "BUY" else "bearish"
    ob_events = [e for e in structure["events"]
                 if e["type"] in ("ORDER_BLOCK", "BREAKER_BLOCK")
                 and e["direction"] == want
                 and len(closed) - 1 - e["index"] <= 20]
    ob_ok, ob_event = False, None
    for e in ob_events:
        if abs(e["price"] - last_close) <= 2.5 * atr14:
            ob_ok, ob_event = True, e
            break
    fvg_ok, fvg_used = False, None
    for f in structure["fvgs"]:
        if f["filled"] or f["direction"] != want:
            continue
        if len(closed) - 1 - f["index"] > 20:
            continue
        edge = f["bottom"] if want == "bullish" else f["top"]
        if abs(edge - last_close) <= 2.5 * atr14 and \
                ((want == "bullish" and last_close >= f["bottom"]) or
                 (want == "bearish" and last_close <= f["top"])):
            fvg_ok, fvg_used = True, f
            break
    passed = psych_ok or ob_ok or fvg_ok
    path = "psychological_level" if psych_ok else ("order_block" if ob_ok else ("fvg" if fvg_ok else None))
    return {"id": "psych_level_or_block", "name": "Psychological level or swing/order-block confirmation",
            "passed": passed, "direction": direction,
            "values": {"psychological_level": _f(level), "psych_step": step,
                       "last_close": _f(last_close),
                       "distance_to_level_atr": _f(distance_atr),
                       "wick_near_level": wick_near, "close_on_candidate_side": side_ok,
                       "psychological_ok": psych_ok,
                       "order_block_ok": ob_ok,
                       "order_block_event": ob_event,
                       "fvg_ok": fvg_ok, "fvg_used": fvg_used,
                       "path": path},
            "detail": (f"passed via {path}"
                       if passed else
                       f"last close {last_close} is {distance_atr:.2f} ATR from round level "
                       f"{level} (needs <= 0.75 ATR with a wick touch) and no supporting "
                       f"order block / unfilled FVG within 20 bars")}


def _supplementary(closed: list[dict], direction: str) -> dict:
    """Volume / momentum evidence — advisory only, never a confirmation.

    Volume is a PROXY on demo FX data (synthetic volume, no central
    spot-FX volume) and is labelled as such. Momentum uses MACD
    histogram / TSI sign from Stage 2. A supplementary pass adds to
    the rule score; a failure adds a risk note. It can never, alone
    or combined, turn a sub-3-confirmation setup into a decision.
    """
    from .indicators.momentum import macd, tsi
    from .indicators.volume import obv, tick_volume

    df = candles_to_frame(closed)
    _, _, hist = macd(df["close"], 12, 26, 9)
    tsi_s = tsi(df["close"], 25, 13)
    hist_last = float(hist.iloc[-1]) if not pd.isna(hist.iloc[-1]) else None
    tsi_last = float(tsi_s.iloc[-1]) if not pd.isna(tsi_s.iloc[-1]) else None
    want = 1 if direction == "BUY" else -1
    momentum_aligned = (hist_last is not None and (hist_last > 0) == (want > 0))
    tsi_aligned = (tsi_last is not None and (tsi_last > 0) == (want > 0))
    tick_latest, tick_avg = tick_volume(df)
    obv_s = obv(df)
    obv_slope = float(obv_s.iloc[-1] - obv_s.iloc[-6]) if len(obv_s) >= 6 else 0.0
    volume_aligned = bool(tick_latest is not None and not pd.isna(tick_avg.iloc[-1])
                          and tick_latest > float(tick_avg.iloc[-1])
                          and (obv_slope > 0) == (want > 0))
    passed = bool(momentum_aligned or volume_aligned)
    return {"passed": passed, "volume_proxy": True,
            "values": {"macd_hist": _f(hist_last), "macd_aligned": momentum_aligned,
                       "tsi": _f(tsi_last), "tsi_aligned": tsi_aligned,
                       "tick_volume": _f(tick_latest),
                       "tick_volume_avg20": _f(tick_avg.iloc[-1]),
                       "obv_slope_5bar": _f(obv_slope),
                       "volume_aligned": volume_aligned},
            "detail": ("supplementary volume/momentum evidence aligns (proxy volume — advisory only)"
                       if passed else
                       "supplementary volume/momentum evidence does not align; advisory only, "
                       "it cannot pass or fail the setup on its own"),
            "note": "Volume is a proxy: demo FX volume is synthetic and spot FX has no true volume."}


# --------------------------------------------------------------------------
# Main analysis
# --------------------------------------------------------------------------

def analyze_redteam(candles: list[dict], htf_candles: dict[str, list[dict]] | None = None,
                    symbol: str = "USDJPY", timeframe: str = "1m") -> dict:
    """Run the full RED TEAM sequence. Returns a JSON-serialisable dict.

    ``candles`` is the primary-timeframe series; ``htf_candles`` maps
    timeframe label -> stored candle series for the higher timeframes.
    When ``htf_candles`` is empty/None the HTF step reports
    ``unavailable`` and the decision is NO TRADE — HTF data is never
    invented. The result contains NO entry / stop-loss / take-profit
    fields: no price levels are generated.
    """
    symbol = symbol.upper()
    closed = _closed(candles)
    htf = analyze_htf(htf_candles or {})

    if len(closed) < _MIN_BARS:
        return {"rule": RULE, "decision": "NO TRADE", "direction": "NO TRADE",
                "candidate_direction": None, "confidence": 0.0,
                "higher_timeframe": htf,
                "market_conditions": {"insufficient_data": True,
                                      "reason": f"only {len(closed)} closed candles; {_MIN_BARS} required"},
                "confirmations": [], "confirmations_passed": 0,
                "supplementary": None, "structure": None,
                "risks": ["Insufficient closed candles to run the RED TEAM checks."],
                "explanation": {"why_considered": "No setup could be considered: too few closed candles.",
                                "decision_reason": "Insufficient data — NO TRADE is the safe default.",
                                "no_trade_reason": "Insufficient data: fewer than 30 closed candles.",
                                "summary": "Not enough closed candles. NO TRADE."},
                "no_trade_reason": "Insufficient data: fewer than 30 closed candles."}

    df = candles_to_frame(closed)
    atr_series = atr(df, 14)
    atr14 = float(atr_series.iloc[-1])
    last_close = float(closed[-1]["close"])
    rsi_series = rsi(df["close"], 14)
    rsi14 = float(rsi_series.iloc[-1])
    structure = detect_structure(closed)

    # ---- candidate direction -------------------------------------------
    breaks = [e for e in structure["events"] if e["type"] in ("BOS", "CHoCH", "MSS")]
    latest_break = breaks[-1] if breaks else None
    break_recent = bool(latest_break and len(closed) - 1 - latest_break["index"] <= _BREAK_RECENCY)
    e9 = ema_gated(df["close"], 9).iloc[-1]
    e21 = ema_gated(df["close"], 21).iloc[-1]
    if break_recent:
        candidate = "BUY" if latest_break["direction"] == "bullish" else "SELL"
        candidate_source = (f"latest confirmed {latest_break['type']} "
                            f"{latest_break['direction']} break at index {latest_break['index']}")
    elif not pd.isna(e9) and not pd.isna(e21) and float(e9) > float(e21) and rsi14 >= 55:
        candidate, candidate_source = "BUY", "EMA9 above EMA21 with RSI14 >= 55 and no recent structure break"
    elif not pd.isna(e9) and not pd.isna(e21) and float(e9) < float(e21) and rsi14 <= 45:
        candidate, candidate_source = "SELL", "EMA9 below EMA21 with RSI14 <= 45 and no recent structure break"
    else:
        candidate, candidate_source = None, "no recent structure break and no EMA/RSI candidate"

    # ---- B. market conditions ------------------------------------------
    chop = choppiness_index(candles)
    is_choppy = bool(chop is not None and chop > _CHOP_THRESHOLD)
    ema_sep_atr = abs(float(e9) - float(e21)) / atr14 if atr14 > 0 and not pd.isna(e9) else None
    atr_values = [float(v) for v in atr_series.iloc[:-1].tail(20)]
    atr_avg = sum(atr_values) / len(atr_values) if atr_values else None
    atr_ratio = (atr14 / atr_avg) if atr_avg else None
    if atr_ratio is not None and atr_ratio > _VOLATILITY_EXTREME_RATIO:
        vol_regime, vol_ok = "extreme", False
    elif atr_ratio is not None and atr_ratio > 1.1:
        vol_regime, vol_ok = "expanding", True
    elif atr_ratio is not None and atr_ratio < 0.9:
        vol_regime, vol_ok = "contracting", True
    else:
        vol_regime, vol_ok = "normal", True
    last_hour = parse_ts(closed[-1]["timestamp"]).hour
    low_liq = last_hour in _LOW_LIQUIDITY_HOURS
    conditions = {
        "volatility": {"atr14": _f(atr14), "atr14_avg20": _f(atr_avg),
                       "atr_ratio_vs_avg20": _f(atr_ratio),
                       "atr_pct_of_price": _f(100 * atr14 / last_close) if last_close else None,
                       "regime": vol_regime, "extreme": not vol_ok,
                       "detail": f"ATR14 {atr14:.4f} vs 20-bar average "
                                 f"{atr_avg:.4f} (ratio {atr_ratio:.2f}) — regime {vol_regime}" if atr_avg else "ATR average unavailable"},
        "spread": {"status": "unavailable", "value": None,
                   "reason": _SPREAD_UNAVAILABLE, "risk_factor": True},
        "news": {"status": "unavailable", "value": None,
                 "reason": _NEWS_UNAVAILABLE, "risk_factor": True},
        "chop": {"choppiness_index": chop, "period": _CHOP_PERIOD,
                 "threshold": _CHOP_THRESHOLD, "is_choppy": is_choppy,
                 "ema_separation_atr": _f(ema_sep_atr), "rsi14": round(rsi14, 2),
                 "detail": (f"Choppiness Index {chop} above the {_CHOP_THRESHOLD} chop threshold — "
                            f"sideways/choppy market" if is_choppy else
                            f"Choppiness Index {chop} — not choppy") if chop is not None else "Choppiness Index unavailable: too few bars"},
        "liquidity": {"status": "avoid" if low_liq else "normal",
                      "last_candle_utc_hour": last_hour,
                      "low_liquidity_window_utc": "21:00-23:59",
                      "is_low_liquidity": low_liq,
                      "detail": (f"last closed candle at {last_hour:02d}:00 UTC — inside the "
                                f"21:00-23:59 UTC low-liquidity window (heuristic approximation; "
                                f"demo data has no real liquidity feed)" if low_liq else
                                f"last closed candle at {last_hour:02d}:00 UTC — outside the "
                                f"21:00-23:59 UTC low-liquidity window"),
                      "approximation": True,
                      "reason": "session/time-based heuristic only; demo data has no real liquidity feed"},
    }

    # ---- gates -----------------------------------------------------------
    htf_dir = htf["direction"]
    if candidate is None:
        htf_alignment, htf_ok = "no_candidate", False
        htf_reason = "no candidate setup to align against the higher timeframe"
    elif htf_dir == "unavailable":
        htf_alignment, htf_ok = "unavailable", False
        htf_reason = "higher-timeframe data unavailable — HTF confirmation cannot be checked"
    elif htf_dir == "conflicting":
        htf_alignment, htf_ok = "conflicting", False
        htf_reason = "higher timeframes disagree with each other — no reliable HTF direction"
    elif htf_dir == "neutral":
        htf_alignment, htf_ok = "neutral", False
        htf_reason = "higher-timeframe direction is neutral — no HTF confirmation"
    elif (htf_dir == "bullish" and candidate == "BUY") or (htf_dir == "bearish" and candidate == "SELL"):
        htf_alignment, htf_ok = "aligned", True
        htf_reason = f"HTF direction {htf_dir} agrees with the {candidate} setup"
    else:
        htf_alignment, htf_ok = "conflicting", False
        htf_reason = f"HTF direction is {htf_dir} but the setup is {candidate} — conflicting"
    gates = [
        {"id": "htf_alignment", "passed": htf_ok, "alignment": htf_alignment,
         "htf_direction": htf_dir, "candidate_direction": candidate, "detail": htf_reason},
        {"id": "chop", "passed": not is_choppy,
         "detail": conditions["chop"]["detail"]},
        {"id": "volatility", "passed": vol_ok,
         "detail": conditions["volatility"]["detail"]},
        {"id": "liquidity", "passed": not low_liq,
         "detail": conditions["liquidity"]["detail"]},
    ]
    failed_gates = [g for g in gates if not g["passed"]]

    # ---- C. confirmations (only meaningful with a candidate) -------------
    confirmations = []
    supplementary = None
    if candidate is not None:
        confirmations = [
            _confirm_structure(closed, structure, candidate),
            _confirm_ema(closed, candidate, atr14),
            _confirm_rsi(closed, candidate),
            _confirm_levels(closed, structure, symbol, candidate, atr14),
        ]
        supplementary = _supplementary(closed, candidate)
    passed_count = sum(1 for c in confirmations if c["passed"])
    failed = [c for c in confirmations if not c["passed"]]

    # ---- D. decision ------------------------------------------------------
    if candidate is None:
        decision, no_trade_reason = "NO TRADE", "No candidate setup: " + candidate_source + "."
    elif failed_gates:
        decision = "NO TRADE"
        no_trade_reason = "Gate failed: " + "; ".join(g["detail"] for g in failed_gates) + "."
    elif passed_count < 3:
        decision = "NO TRADE"
        no_trade_reason = (f"Only {passed_count} of 4 confirmations passed "
                           f"({', '.join(c['name'] for c in failed)} failed) — at least 3 are required.")
    else:
        decision = candidate
        no_trade_reason = None

    # Rule score (never a win probability): 15 per passed confirmation,
    # 10 when both HTF timeframes agree, 5 for supplementary alignment,
    # 5 for a non-extreme volatility regime. Capped at 95.
    htf_both_agree = len(htf.get("per_timeframe", {})) >= 2 and htf["status"] == "aligned"
    confidence = round(min(95.0, 15 * passed_count
                           + (10 if htf_both_agree else (5 if htf_ok else 0))
                           + (5 if supplementary and supplementary["passed"] else 0)
                           + (5 if vol_ok else 0)), 1)

    breaks_summary = [{"type": e["type"], "index": e["index"], "direction": e["direction"],
                       "price": e["price"]} for e in breaks[-3:]]
    structure_summary = {
        "latest_break": latest_break,
        "recent_breaks": breaks_summary,
        "swings": len(structure["swings"]),
        "open_fvgs": sum(1 for f in structure["fvgs"] if not f["filled"]),
        "total_fvgs": len(structure["fvgs"]),
        "premium_discount_zone": structure["premium_discount"]["zone"],
        "premium_discount_position_pct": structure["premium_discount"]["position_pct"],
        "equal_highs": structure["equal_highs"],
        "equal_lows": structure["equal_lows"],
    }

    risks = [
        "Demo data only — this analysis is computed from synthetic prices, never real market prices.",
        "Spread unknown: " + _SPREAD_UNAVAILABLE + ".",
        "News risk: " + _NEWS_UNAVAILABLE + ".",
    ]
    if low_liq:
        risks.append("Low-liquidity window (21:00-23:59 UTC heuristic) — see market conditions.")
    if is_choppy:
        risks.append("Choppy/sideways market detected by the Choppiness Index.")
    if not vol_ok:
        risks.append("Extreme volatility: ATR14 is more than 2x its 20-bar average.")
    for c in failed:
        risks.append(f"Confirmation failed: {c['name']} — {c['detail']}.")
    if supplementary is not None and not supplementary["passed"]:
        risks.append("Supplementary volume/momentum evidence does not align (advisory only).")
    if supplementary is not None:
        risks.append("Volume evidence is a proxy: demo FX volume is synthetic and spot FX has no true volume.")

    if candidate is None:
        why = "No BUY or SELL setup was considered: " + candidate_source + "."
    elif decision == candidate:
        why = (f"A {candidate} setup was considered because {candidate_source}; "
               f"{passed_count} of 4 confirmations passed, HTF direction is {htf_dir}, "
               f"and all market-condition gates passed.")
    else:
        why = (f"A {candidate} setup was considered because {candidate_source}, "
               f"but it was rejected: {no_trade_reason}")
    explanation = {
        "why_considered": why,
        "decision_reason": (f"{decision} selected: {passed_count} of 4 confirmations passed "
                            f"and every gate passed." if decision != "NO TRADE" else
                            f"NO TRADE selected: {no_trade_reason}"),
        "no_trade_reason": no_trade_reason,
        "summary": why,
    }

    return {"rule": RULE, "decision": decision, "direction": decision,
            "candidate_direction": candidate,
            "candidate_source": candidate_source,
            "confidence": confidence,
            "higher_timeframe": htf,
            "htf_alignment": htf_alignment,
            "market_conditions": conditions,
            "gates": gates,
            "confirmations": confirmations,
            "confirmations_passed": passed_count,
            "confirmations_required": 3,
            "supplementary": supplementary,
            "structure": structure_summary,
            "indicators": {"ema9": _f(e9), "ema21": _f(e21), "rsi14": round(rsi14, 4),
                           "atr14": _f(atr14), "last_close": _f(last_close)},
            "risks": risks,
            "explanation": explanation,
            "no_trade_reason": no_trade_reason,
            "data_note": "All checks computed from closed candles only; the last candle in each "
                         "series is treated as still forming and never confirms anything."}

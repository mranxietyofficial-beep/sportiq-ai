"""Market structure detection — deterministic, closed-candle-only, no repainting.

NO-REPAINT RULE (read before changing this module): an event is
confirmed only on a CLOSED candle, and the last candle in the window
is treated as still forming and is never used to confirm anything.
Detection therefore runs over candles ``0..n-2`` only. A swing at index
``i`` is confirmed by candle ``i+2``; an FVG by candle ``i+2``; a
break/sweep/displacement by the candle itself — in every case the
confirming candle must have index ``<= n-2``. Crucially, whether a
swing/event is known at candle ``i`` depends only on candles up to
``i`` (swings with index ``<= i-2``), never on later candles, so
appending candles can only ADD events for newly confirmed bars; it can
never change or remove an already-confirmed event's type, index or
price. The one exception is an FVG's ``filled`` flag, which records
later price action closing the gap — new information, not a revision
of the FVG itself (its type/index/top/bottom never change).

Rules implemented (all documented here, all deterministic):

- Swing High/Low: fractal, left=2/right=2. Bar ``i`` is a swing high
  when its high is strictly the highest of the 5-bar window
  ``i-2..i+2`` (strictly, so ties are not swings); symmetric for lows.
- BOS / CHoCH / MSS: a close beyond the most recent KNOWN swing
  extreme (known = confirmed by the current bar), crossing from inside
  to outside. BOS continues the current leg (or starts the first leg);
  CHoCH breaks against the current leg; MSS is a CHoCH that breaks the
  very swing extreme the prior leg started from (the frozen
  ``leg_start_extreme`` recorded when the leg began) — an MSS is
  reported INSTEAD of a CHoCH, never both for the same break.
- Fair Value Gap (FVG): 3-candle gap, low[i+2] > high[i] (bullish) or
  high[i+2] < low[i] (bearish); top/bottom are the gap edges, index is
  the middle candle. Inverse FVG: an FVG later fully closed by a
  confirmed candle closing through the whole gap (below the bottom
  for a bullish FVG, above the top for a bearish one); reported as
  its own event and the original FVG is marked ``filled``.
- Order Block: the last opposite-colour candle before a displacement
  move whose close ends beyond the most recent known swing extreme in
  the move's direction. Searched within the 5 bars before the
  displacement candle; if none exists, no order block is reported.
- Breaker Block: an order block whose range was later broken by a
  confirmed close through it AND later retested (a wick entering the
  range) and rejected (close back on the broken side). Reported only
  when both the break and the retest are actually observed.
- Liquidity Sweep: a confirmed candle whose wick extends beyond a
  recent swing extreme by more than 0.01% of price while its close
  stays back inside the extreme (and the previous close was inside).
  Direction is bearish for a sweep of highs, bullish for lows.
- Displacement (ONE rule): a single candle whose body
  ``|close - open|`` is >= 2x the average body of the previous 20
  candles. The 3-candle impulse alternative is NOT used. If the
  previous 20 bodies average 0, any non-zero body counts.
- Premium/Discount: the last close's position within the range formed
  by the most recent confirmed swing high and swing low: premium at
  >= 55%, discount at <= 45%, equilibrium in between. This is a
  snapshot using the last close, not a confirmed event.
"""

from __future__ import annotations

from .indicators._core import parse_ts
from .indicators.levels import equal_highs_lows

_SWEEP_TOL = 0.0001  # 0.01% of price beyond the extreme


def _sorted(candles: list[dict]) -> list[dict]:
    return sorted(candles, key=lambda c: parse_ts(c["timestamp"]))


def _find_swings(candles: list[dict]) -> list[dict]:
    """Confirmed fractal swings (left=2/right=2), confirming bar != last bar."""
    n = len(candles)
    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]
    swings = []
    # Swing at i is confirmed by bar i+2, which must not be the last bar:
    # i + 2 <= n - 2, i.e. i <= n - 4.
    for i in range(2, n - 3):
        window_h = highs[i - 2: i + 3]
        window_l = lows[i - 2: i + 3]
        if highs[i] > max(window_h[:2] + window_h[3:]):
            swings.append({"index": i, "timestamp": candles[i]["timestamp"],
                           "price": round(highs[i], 6), "kind": "high"})
        elif lows[i] < min(window_l[:2] + window_l[3:]):
            swings.append({"index": i, "timestamp": candles[i]["timestamp"],
                           "price": round(lows[i], 6), "kind": "low"})
    return swings


def _colour(candle: dict) -> str:
    if float(candle["close"]) > float(candle["open"]):
        return "bullish"
    if float(candle["close"]) < float(candle["open"]):
        return "bearish"
    return "flat"


def detect_structure(candles: list[dict]) -> dict:
    """Detect market structure over the candle series. See module docstring."""
    ordered = _sorted(candles)
    n = len(ordered)
    if n == 0:
        return {"swings": [], "events": [], "fvgs": [],
                "premium_discount": {"zone": None, "position_pct": None,
                                     "range_high": None, "range_low": None},
                "equal_highs": [], "equal_lows": []}
    closes = [float(c["close"]) for c in ordered]
    opens = [float(c["open"]) for c in ordered]
    highs = [float(c["high"]) for c in ordered]
    lows = [float(c["low"]) for c in ordered]
    last = n - 2  # last CONFIRMED index; index n-1 is still forming
    swings = _find_swings(ordered)
    swings_by_index = {s["index"]: s for s in swings}

    events: list[dict] = []

    def _event(etype, index, price, direction, detail):
        events.append({
            "type": etype, "index": int(index),
            "timestamp": ordered[index]["timestamp"],
            "price": round(float(price), 6),
            "direction": direction, "detail": detail,
        })

    # ---- BOS / CHoCH / MSS + liquidity sweeps (single scan) ----
    leg = None  # "bullish" | "bearish" | None
    leg_start_extreme = None  # swing extreme the current leg started from
    ref_high = None  # most recent KNOWN swing high price
    ref_low = None
    above_high = False  # previous close already beyond ref_high?
    below_low = False
    for i in range(0, last + 1):
        # Swings become known at i when i >= swing_index + 2.
        known_at = i - 2
        if known_at in swings_by_index:
            s = swings_by_index[known_at]
            if s["kind"] == "high":
                ref_high = s["price"]
                above_high = closes[i - 1] > ref_high if i > 0 else False
            else:
                ref_low = s["price"]
                below_low = closes[i - 1] < ref_low if i > 0 else False
        if i == 0:
            continue
        prev_close = closes[i - 1]
        # Bullish break of the most recent known swing high.
        if ref_high is not None and closes[i] > ref_high and not above_high:
            if leg == "bearish" and leg_start_extreme is not None and ref_high >= leg_start_extreme:
                _event("MSS", i, closes[i], "bullish",
                       f"close broke above swing high {ref_high} that defined the prior bearish leg")
            elif leg == "bearish":
                _event("CHoCH", i, closes[i], "bullish",
                       f"close broke above swing high {ref_high} against the bearish leg")
            else:
                _event("BOS", i, closes[i], "bullish",
                       f"close broke above swing high {ref_high} continuing/starting a bullish leg")
            leg = "bullish"
            leg_start_extreme = ref_low
            above_high = True
        elif ref_high is not None and closes[i] > ref_high:
            above_high = True
        # Bearish break of the most recent known swing low.
        if ref_low is not None and closes[i] < ref_low and not below_low:
            if leg == "bullish" and leg_start_extreme is not None and ref_low <= leg_start_extreme:
                _event("MSS", i, closes[i], "bearish",
                       f"close broke below swing low {ref_low} that defined the prior bullish leg")
            elif leg == "bullish":
                _event("CHoCH", i, closes[i], "bearish",
                       f"close broke below swing low {ref_low} against the bullish leg")
            else:
                _event("BOS", i, closes[i], "bearish",
                       f"close broke below swing low {ref_low} continuing/starting a bearish leg")
            leg = "bearish"
            leg_start_extreme = ref_high
            below_low = True
        elif ref_low is not None and closes[i] < ref_low:
            below_low = True
        # Liquidity sweeps: wick beyond the extreme, close back inside,
        # previous close inside (a break is not a sweep).
        if ref_high is not None and prev_close <= ref_high and closes[i] <= ref_high \
                and highs[i] > ref_high * (1 + _SWEEP_TOL):
            _event("LIQUIDITY_SWEEP", i, ref_high, "bearish",
                   f"wick {highs[i]} swept above swing high {ref_high} and closed back inside")
        if ref_low is not None and prev_close >= ref_low and closes[i] >= ref_low \
                and lows[i] < ref_low * (1 - _SWEEP_TOL):
            _event("LIQUIDITY_SWEEP", i, ref_low, "bullish",
                   f"wick {lows[i]} swept below swing low {ref_low} and closed back inside")

    # ---- Fair Value Gaps + Inverse FVGs ----
    fvgs: list[dict] = []
    for i in range(0, n - 3):
        # Confirmation bar is i+2; it must not be the last bar: i+2 <= n-2.
        if i + 2 > last:
            break
        mid = i + 1
        if lows[i + 2] > highs[i]:
            direction, top, bottom = "bullish", lows[i + 2], highs[i]
        elif highs[i + 2] < lows[i]:
            direction, top, bottom = "bearish", highs[i + 2], lows[i]
        else:
            continue
        filled = False
        fill_index = None
        for j in range(i + 3, last + 1):
            if (direction == "bullish" and closes[j] <= bottom) or \
               (direction == "bearish" and closes[j] >= top):
                filled = True
                fill_index = j
                break
        fvgs.append({"index": mid, "timestamp": ordered[mid]["timestamp"],
                     "top": round(top, 6), "bottom": round(bottom, 6),
                     "direction": direction, "filled": filled})
        _event("FVG", mid, (top + bottom) / 2, direction,
               f"{direction} fair value gap top={round(top, 6)} bottom={round(bottom, 6)}")
        if fill_index is not None:
            _event("INVERSE_FVG", fill_index, closes[fill_index],
                   "bearish" if direction == "bullish" else "bullish",
                   f"fair value gap at index {mid} fully closed by a close through it")

    # ---- Displacement + Order Blocks + Breaker Blocks ----
    order_blocks: list[dict] = []
    seen_ob_indices: set[int] = set()
    bodies = [abs(closes[i] - opens[i]) for i in range(n)]
    for i in range(20, last + 1):
        avg_body = sum(bodies[i - 20:i]) / 20
        if not (bodies[i] >= 2 * avg_body or (avg_body == 0 and bodies[i] > 0)):
            continue
        direction = _colour(ordered[i])
        if direction == "flat":
            continue
        _event("DISPLACEMENT", i, closes[i], direction,
               f"body {round(bodies[i], 6)} >= 2x 20-bar average body {round(avg_body, 6)}")
        # Beyond the most recent known swing extreme in the move's direction?
        known_high = max((s["price"] for s in swings if s["kind"] == "high" and s["index"] <= i - 2),
                         default=None)
        known_low = min((s["price"] for s in swings if s["kind"] == "low" and s["index"] <= i - 2),
                        default=None)
        beyond = (direction == "bullish" and known_high is not None and closes[i] > known_high) or \
                 (direction == "bearish" and known_low is not None and closes[i] < known_low)
        if not beyond:
            continue
        opposite = "bearish" if direction == "bullish" else "bullish"
        for j in range(i - 1, max(i - 6, -1), -1):
            if _colour(ordered[j]) == opposite:
                # One order block per candle: several displacement bars
                # may point at the same block, but the zone is one event.
                if j in seen_ob_indices:
                    break
                seen_ob_indices.add(j)
                ob = {"index": j, "low": lows[j], "high": highs[j],
                      "direction": direction, "mid": (lows[j] + highs[j]) / 2}
                order_blocks.append(ob)
                _event("ORDER_BLOCK", j, closes[j], direction,
                       f"last {opposite} candle before {direction} displacement at index {i}; "
                       f"block range low={round(lows[j], 6)} high={round(highs[j], 6)}")
                break
    for ob in order_blocks:
        broken_at = None
        for j in range(ob["index"] + 1, last + 1):
            if (ob["direction"] == "bullish" and closes[j] < ob["low"]) or \
               (ob["direction"] == "bearish" and closes[j] > ob["high"]):
                broken_at = j
                break
        if broken_at is None:
            continue
        for j in range(broken_at + 1, last + 1):
            retest = (ob["direction"] == "bullish" and highs[j] > ob["low"] and closes[j] <= ob["low"]) or \
                     (ob["direction"] == "bearish" and lows[j] < ob["high"] and closes[j] >= ob["high"])
            if retest:
                _event("BREAKER_BLOCK", j, ob["mid"],
                       "bearish" if ob["direction"] == "bullish" else "bullish",
                       f"broken order block at index {ob['index']} retested and rejected at index {j}")
                break

    # ---- Premium / Discount ----
    swing_highs = [s for s in swings if s["kind"] == "high"]
    swing_lows = [s for s in swings if s["kind"] == "low"]
    if swing_highs and swing_lows:
        range_high = max(swing_highs[-1]["price"], swing_lows[-1]["price"])
        range_low = min(swing_highs[-1]["price"], swing_lows[-1]["price"])
        if range_high > range_low:
            position = 100 * (closes[-1] - range_low) / (range_high - range_low)
            zone = "premium" if position >= 55 else ("discount" if position <= 45 else "equilibrium")
            premium_discount = {"zone": zone, "position_pct": round(position, 6),
                                "range_high": round(range_high, 6),
                                "range_low": round(range_low, 6)}
        else:
            premium_discount = {"zone": None, "position_pct": None,
                                "range_high": round(range_high, 6),
                                "range_low": round(range_low, 6)}
    else:
        premium_discount = {"zone": None, "position_pct": None,
                            "range_high": None, "range_low": None}

    equal_highs, equal_lows = equal_highs_lows(swings)
    events.sort(key=lambda e: e["index"])  # stable: insertion order within an index
    return {"swings": swings, "events": events, "fvgs": fvgs,
            "premium_discount": premium_discount,
            "equal_highs": equal_highs, "equal_lows": equal_lows}

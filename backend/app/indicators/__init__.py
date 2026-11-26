"""Stage 2 indicator engine: aggregation + correlation guard.

``compute_all(candles)`` is the single entry point the frontend depends
on. It computes every Stage 2 indicator from the candle series only,
aligns series to the candles (null where undefined), and groups
confirmations into FAMILIES with ONE vote per family at most.

CORRELATION GUARD: highly correlated indicators never count as
independent confirmations. EMA9/EMA21/EMA50/EMA200 alignment is ONE
trend reading; RSI7/RSI14 contribute only RSI14 to the momentum vote
(RSI7 is reported, never voted); Stochastic RSI is reported but
excluded from the momentum vote (it is a transform of RSI and
Stochastic); volatility never votes a direction. Each family dict
carries a ``basis`` string explaining how its vote was derived.

Family vote rules:
- trend: majority of five readings — EMA alignment (all four EMAs
  strictly ordered), SMA20 vs SMA50, HMA16 (close vs HMA), Supertrend
  direction, Ichimoku price vs cloud. Tie / no readings -> "neutral"
  (or null when no reading exists at all).
- momentum: majority of RSI14 (>55 bull / <45 bear), Stochastic %K
  (>50 bull / <50 bear), MACD histogram (>0 bull / <0 bear), CCI20
  (>0 bull / <0 bear), Williams %R (>-50 bull / <-50 bear), ROC12
  (>0 bull / <0 bear), TSI (>0 bull / <0 bear).
- volatility: direction-neutral. Regime "expanding"/"contracting"/
  "neutral" from ATR14 vs its 20-bar average plus Bollinger bandwidth
  vs its 20-bar average; ``direction`` is always null, never a
  BUY/SELL vote.
- volume: majority of OBV (rising vs 20 bars ago), MFI14 (>50 bull /
  <50 bear), CMF20 (>0 bull / <0 bear), VWAP (close above/below).
  Flagged as a proxy in ``basis`` (demo FX volume is synthetic).
- structure: direction of the latest confirmed BOS/CHoCH/MSS event,
  else "neutral".
- levels: proximity of the last close to pivot/PDH/PDL levels
  (``proximity``: "near_resistance"/"near_support"/"mid_range"/null,
  within 0.5 x ATR14); ``direction`` is null unless the close is
  beyond a level (above PDH/R1 -> bullish, below PDL/S1 -> bearish).

``volume_proxy`` is always true: demo FX volume is synthetic (see
``volume.py``). ``insufficient_data`` lists every reported indicator
key whose latest value is null for lack of bars.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._core import atr, candles_to_frame, compute_indicators, ema, rsi, round6, series_to_list, stage1_signal
from .levels import compute_levels
from .momentum import cci, macd, roc, stoch_rsi, stochastic, tsi, williams_r
from .trend import ema_gated, hma, ichimoku, sma, supertrend, wma
from .volatility import atr as atr_fn  # noqa: F401  (re-export convenience)
from .volatility import bollinger_bands, historical_volatility, keltner_channels, stddev
from .volume import cmf, mfi, obv, tick_volume, volume_profile, vwap

__all__ = [
    "candles_to_frame", "ema", "rsi", "atr", "compute_indicators",
    "stage1_signal", "compute_all",
]

INDICATOR_KEYS = [
    "ema9", "ema21", "ema50", "ema200", "sma20", "sma50", "wma20", "hma16",
    "supertrend_direction", "supertrend_upper", "supertrend_lower",
    "ichimoku_tenkan", "ichimoku_kijun", "ichimoku_senkou_a",
    "ichimoku_senkou_b", "ichimoku_chikou",
    "rsi7", "rsi14", "stoch_k", "stoch_d", "stochrsi_k", "stochrsi_d",
    "macd", "macd_signal", "macd_hist", "cci20", "williams_r", "roc12", "tsi",
    "atr7", "atr14", "bb_upper", "bb_middle", "bb_lower", "bb_bandwidth",
    "kc_upper", "kc_middle", "kc_lower", "hist_vol", "stddev20",
    "tick_volume", "tick_volume_avg20", "obv", "mfi14", "cmf20", "vwap",
    "vp_poc", "vp_vah", "vp_val",
    "pdh", "pdl", "pwh", "pwl", "session_high", "session_low",
    "pivot", "pivot_r1", "pivot_r2", "pivot_s1", "pivot_s2",
]

SERIES_KEYS = ["ema9", "ema21", "ema50", "bb_upper", "bb_lower",
               "kc_upper", "kc_lower", "vwap"]


def _latest(series) -> float | None:
    """Latest value of a pandas Series, rounded, NaN -> None."""
    if len(series) == 0:
        return None
    return round6(series.iloc[-1])


def _majority(readings):
    """Majority vote over (name, direction|None) readings.

    Returns (direction, agreeing_names, disagreeing_names) where
    direction is "bullish"/"bearish"/"neutral"/None. Null when no
    reading exists at all; "neutral" on a tie or when every reading
    is None but at least one indicator reported a value.
    """
    bull = [n for n, d in readings if d == "bullish"]
    bear = [n for n, d in readings if d == "bearish"]
    if not bull and not bear:
        return (None, [], []) if not readings else ("neutral", [], [])
    if len(bull) > len(bear):
        return "bullish", bull, bear
    if len(bear) > len(bull):
        return "bearish", bear, bull
    return "neutral", [], bull + bear


def compute_all(candles: list[dict]) -> dict:
    """Compute every Stage 2 indicator + structure + family votes.

    Raises ValueError on an empty candle list. Short series return
    nulls for indicators that need more bars; nothing is invented.
    """
    if not candles:
        raise ValueError("at least one candle is required")
    # Lazy import: structure.py imports indicators.levels/_core, so
    # importing it at module level here would be circular.
    from ..structure import detect_structure

    df = candles_to_frame(candles)
    n = len(df)
    close, high, low = df["close"], df["high"], df["low"]

    # ---- trend ----
    ema_series = {p: ema_gated(close, p) for p in (9, 21, 50, 200)}
    sma20_s, sma50_s = sma(close, 20), sma(close, 50)
    wma20_s, hma16_s = wma(close, 20), hma(close, 16)
    st_dir, st_upper, st_lower = supertrend(df, 10, 3.0)
    ich = ichimoku(df)

    # ---- momentum ----
    rsi7_s, rsi14_s = rsi(close, 7), rsi(close, 14)
    stoch_k_s, stoch_d_s = stochastic(df, 14, 3, 3)
    srsi_k_s, srsi_d_s = stoch_rsi(close, 14, 14, 3, 3)
    macd_s, macd_sig_s, macd_hist_s = macd(close, 12, 26, 9)
    cci_s, will_s, roc_s, tsi_s = cci(df, 20), williams_r(df, 14), roc(close, 12), tsi(close, 25, 13)

    # ---- volatility ----
    atr7_s, atr14_s = atr(df, 7), atr(df, 14)
    bb_u, bb_m, bb_l, bb_bw = bollinger_bands(close, 20, 2.0)
    kc_u, kc_m, kc_l = keltner_channels(df, 20, 10, 2.0)
    hv_s, sd_s = historical_volatility(close, 20), stddev(close, 20)

    # ---- volume (proxies) ----
    tick_latest, tick_avg20_s = tick_volume(df)
    obv_s, mfi_s, cmf_s, vwap_s = obv(df), mfi(df, 14), cmf(df, 20), vwap(df)
    vp_poc, vp_vah, vp_val = volume_profile(df)

    # ---- levels / structure ----
    levels_raw = compute_levels(candles)
    structure = detect_structure(candles)

    def gated_latest(series, period):
        """Latest value, null when fewer than ``period`` bars exist."""
        return _latest(series) if n >= period else None

    indicators = {
        "ema9": _latest(ema_series[9]),
        "ema21": _latest(ema_series[21]),
        "ema50": _latest(ema_series[50]),
        "ema200": _latest(ema_series[200]),
        "sma20": _latest(sma20_s),
        "sma50": _latest(sma50_s),
        "wma20": _latest(wma20_s),
        "hma16": _latest(hma16_s),
        "supertrend_direction": _latest(st_dir),
        "supertrend_upper": _latest(st_upper),
        "supertrend_lower": _latest(st_lower),
        "ichimoku_tenkan": _latest(ich["tenkan"]),
        "ichimoku_kijun": _latest(ich["kijun"]),
        "ichimoku_senkou_a": _latest(ich["senkou_a"]),
        "ichimoku_senkou_b": _latest(ich["senkou_b"]),
        "ichimoku_chikou": _latest(ich["chikou"]),
        "rsi7": gated_latest(rsi7_s, 7),
        "rsi14": gated_latest(rsi14_s, 14),
        "stoch_k": _latest(stoch_k_s),
        "stoch_d": _latest(stoch_d_s),
        "stochrsi_k": _latest(srsi_k_s),
        "stochrsi_d": _latest(srsi_d_s),
        "macd": _latest(macd_s),
        "macd_signal": _latest(macd_sig_s),
        "macd_hist": _latest(macd_hist_s),
        "cci20": _latest(cci_s),
        "williams_r": _latest(will_s),
        "roc12": _latest(roc_s),
        "tsi": _latest(tsi_s),
        "atr7": gated_latest(atr7_s, 7),
        "atr14": gated_latest(atr14_s, 14),
        "bb_upper": _latest(bb_u),
        "bb_middle": _latest(bb_m),
        "bb_lower": _latest(bb_l),
        "bb_bandwidth": _latest(bb_bw),
        "kc_upper": _latest(kc_u),
        "kc_middle": _latest(kc_m),
        "kc_lower": _latest(kc_l),
        "hist_vol": _latest(hv_s),
        "stddev20": _latest(sd_s),
        "tick_volume": round6(tick_latest) if n else None,
        "tick_volume_avg20": _latest(tick_avg20_s),
        "obv": _latest(obv_s),
        "mfi14": _latest(mfi_s),
        "cmf20": _latest(cmf_s),
        "vwap": _latest(vwap_s),
        "vp_poc": round6(vp_poc),
        "vp_vah": round6(vp_vah),
        "vp_val": round6(vp_val),
        "pdh": round6(levels_raw["previous_day_high"]),
        "pdl": round6(levels_raw["previous_day_low"]),
        "pwh": round6(levels_raw["previous_week_high"]),
        "pwl": round6(levels_raw["previous_week_low"]),
        "session_high": round6(levels_raw["session_high"]),
        "session_low": round6(levels_raw["session_low"]),
        "pivot": round6(levels_raw["pivot"]),
        "pivot_r1": round6(levels_raw["pivot_r1"]),
        "pivot_r2": round6(levels_raw["pivot_r2"]),
        "pivot_s1": round6(levels_raw["pivot_s1"]),
        "pivot_s2": round6(levels_raw["pivot_s2"]),
    }
    assert list(indicators) == INDICATOR_KEYS, "indicator key set drifted from contract"

    series = {
        "ema9": series_to_list(ema_series[9]),
        "ema21": series_to_list(ema_series[21]),
        "ema50": series_to_list(ema_series[50]),
        "bb_upper": series_to_list(bb_u),
        "bb_lower": series_to_list(bb_l),
        "kc_upper": series_to_list(kc_u),
        "kc_lower": series_to_list(kc_l),
        "vwap": series_to_list(vwap_s),
    }

    levels = {
        "previous_day_high": indicators["pdh"],
        "previous_day_low": indicators["pdl"],
        "previous_week_high": indicators["pwh"],
        "previous_week_low": indicators["pwl"],
        "session_high": indicators["session_high"],
        "session_low": indicators["session_low"],
        "pivot": indicators["pivot"],
        "pivot_r1": indicators["pivot_r1"],
        "pivot_r2": indicators["pivot_r2"],
        "pivot_s1": indicators["pivot_s1"],
        "pivot_s2": indicators["pivot_s2"],
        "notes": levels_raw["notes"],
    }

    # ---- family votes (one vote per family, correlation guard) ----
    e9, e21, e50, e200 = (indicators[k] for k in ("ema9", "ema21", "ema50", "ema200"))
    if None not in (e9, e21, e50, e200):
        ema_reading = "bullish" if e9 > e21 > e50 > e200 else (
            "bearish" if e9 < e21 < e50 < e200 else None)
    else:
        ema_reading = None
    s20, s50 = indicators["sma20"], indicators["sma50"]
    sma_reading = ("bullish" if s20 > s50 else "bearish") if None not in (s20, s50) else None
    hma_v, last_close = indicators["hma16"], float(close.iloc[-1])
    hma_reading = ("bullish" if last_close > hma_v else "bearish") if hma_v is not None else None
    st_reading = ("bullish" if indicators["supertrend_direction"] == 1.0 else
                  "bearish" if indicators["supertrend_direction"] == -1.0 else None)
    sa, sb = indicators["ichimoku_senkou_a"], indicators["ichimoku_senkou_b"]
    if None not in (sa, sb):
        ich_reading = ("bullish" if last_close > max(sa, sb) else
                       "bearish" if last_close < min(sa, sb) else None)
    else:
        ich_reading = None
    trend_readings = [("ema_alignment", ema_reading), ("sma", sma_reading),
                      ("hma16", hma_reading), ("supertrend", st_reading),
                      ("ichimoku", ich_reading)]
    trend_dir, trend_agree, trend_disagree = _majority(trend_readings)
    if all(d is None for _, d in trend_readings):
        trend_dir = None
    trend_vote = {
        "direction": trend_dir, "agreeing": trend_agree, "disagreeing": trend_disagree,
        "basis": "Majority of one reading each from EMA alignment, SMA20/50, HMA16, "
                 "Supertrend and Ichimoku price-vs-cloud; correlated EMAs count once.",
    }

    def _thr(value, bull_above, bear_below):
        if value is None:
            return None
        if value > bull_above:
            return "bullish"
        if value < bear_below:
            return "bearish"
        return None

    mom_readings = [
        ("rsi14", _thr(indicators["rsi14"], 55, 45)),
        ("stochastic", _thr(indicators["stoch_k"], 50, 50)),
        ("macd", _thr(indicators["macd_hist"], 0, 0)),
        ("cci20", _thr(indicators["cci20"], 0, 0)),
        ("williams_r", _thr(indicators["williams_r"], -50, -50)),
        ("roc12", _thr(indicators["roc12"], 0, 0)),
        ("tsi", _thr(indicators["tsi"], 0, 0)),
    ]
    mom_dir, mom_agree, mom_disagree = _majority(mom_readings)
    if all(d is None for _, d in mom_readings):
        mom_dir = None
    momentum_vote = {
        "direction": mom_dir, "agreeing": mom_agree, "disagreeing": mom_disagree,
        "basis": "Majority of RSI14, Stochastic %K, MACD histogram, CCI20, Williams %R, "
                 "ROC12 and TSI; RSI7 and StochRSI excluded as correlated with RSI14/Stochastic.",
    }

    atr_avg = atr14_s.tail(20).mean() if n >= 20 else None
    bw_avg = bb_bw.tail(20).mean() if n >= 20 else None
    atr_now, bw_now = indicators["atr14"], indicators["bb_bandwidth"]
    expanding = []
    if atr_now is not None and atr_avg is not None and not pd.isna(atr_avg):
        expanding.append("expanding" if atr_now > float(atr_avg) else "contracting")
    if bw_now is not None and bw_avg is not None and not pd.isna(bw_avg):
        expanding.append("expanding" if bw_now > float(bw_avg) else "contracting")
    if expanding and all(e == "expanding" for e in expanding):
        regime, vol_agree, vol_disagree = "expanding", ["atr14", "bollinger_bandwidth"], []
    elif expanding and all(e == "contracting" for e in expanding):
        regime, vol_agree, vol_disagree = "contracting", ["atr14", "bollinger_bandwidth"], []
    elif expanding:
        # ATR and bandwidth disagree: neutral regime, no agreement either way.
        regime, vol_agree, vol_disagree = "neutral", [], []
    else:
        regime, vol_agree, vol_disagree = "neutral", [], []
    volatility_vote = {
        "direction": None, "regime": regime,
        "agreeing": vol_agree, "disagreeing": vol_disagree,
        "basis": "Direction-neutral: ATR14 vs its 20-bar average and Bollinger bandwidth vs "
                 "its 20-bar average; never a BUY/SELL vote.",
    }

    obv_now = indicators["obv"]
    obv_prev = round6(obv_s.iloc[-21]) if n >= 21 else None
    obv_reading = ("bullish" if obv_now > obv_prev else "bearish") \
        if None not in (obv_now, obv_prev) else None
    vol_readings = [
        ("obv", obv_reading),
        ("mfi14", _thr(indicators["mfi14"], 50, 50)),
        ("cmf20", _thr(indicators["cmf20"], 0, 0)),
        ("vwap", ("bullish" if last_close > indicators["vwap"] else "bearish")
         if indicators["vwap"] is not None else None),
    ]
    vol_dir, vol_agree2, vol_disagree2 = _majority(vol_readings)
    if all(d is None for _, d in vol_readings):
        vol_dir = None
    volume_vote = {
        "direction": vol_dir, "agreeing": vol_agree2, "disagreeing": vol_disagree2,
        "basis": "Majority of OBV slope, MFI14, CMF20 and close-vs-VWAP. VOLUME PROXY: "
                 "demo FX volume is synthetic, so this vote is proxy evidence only.",
    }

    breaks = [e for e in structure["events"] if e["type"] in ("BOS", "CHoCH", "MSS")]
    if breaks:
        latest_break = breaks[-1]
        struct_dir = latest_break["direction"]
        struct_agree = [latest_break["type"]]
    else:
        struct_dir, struct_agree = "neutral", []
    structure_vote = {
        "direction": struct_dir, "agreeing": struct_agree, "disagreeing": [],
        "basis": "Direction of the latest confirmed BOS/CHoCH/MSS event, or neutral when "
                 "no structure break is confirmed.",
    }

    atr_v = indicators["atr14"]
    level_vals = [("pivot", indicators["pivot"]), ("pdh", indicators["pdh"]),
                  ("pdl", indicators["pdl"]), ("pivot_r1", indicators["pivot_r1"]),
                  ("pivot_s1", indicators["pivot_s1"])]
    present = [(name, v) for name, v in level_vals if v is not None]
    proximity, near, levels_dir = None, [], None
    if present and atr_v:
        nearest = min(present, key=lambda nv: abs(nv[1] - last_close))
        if abs(nearest[1] - last_close) <= 0.5 * atr_v:
            proximity = "near_resistance" if nearest[1] > last_close else "near_support"
            near = [nearest[0]]
        else:
            proximity = "mid_range"
        if indicators["pdh"] is not None and last_close > indicators["pdh"]:
            levels_dir = "bullish"
        elif indicators["pdl"] is not None and last_close < indicators["pdl"]:
            levels_dir = "bearish"
    levels_vote = {
        "direction": levels_dir, "proximity": proximity,
        "agreeing": near, "disagreeing": [],
        "basis": "Last close vs pivot / previous-day high/low within 0.5 x ATR14; "
                 "direction only when price is beyond a level.",
    }

    family_votes = {"trend": trend_vote, "momentum": momentum_vote,
                    "volatility": volatility_vote, "volume": volume_vote,
                    "structure": structure_vote, "levels": levels_vote}

    insufficient = [k for k in INDICATOR_KEYS if indicators[k] is None]

    return {
        "trend": compute_indicators(candles)["trend"],
        "indicators": indicators,
        "series": series,
        "structure": structure,
        "levels": levels,
        "family_votes": family_votes,
        "volume_proxy": True,
        "insufficient_data": insufficient,
    }

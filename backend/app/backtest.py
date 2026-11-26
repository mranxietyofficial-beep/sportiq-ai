"""Backtesting engine (Stage 4) — runs the REAL RED TEAM engine bar by bar.

Design guarantees (read before changing this module):

- NO FITTING / TRAIN-TEST SEPARATION: the RED TEAM thresholds are fixed,
  documented rules in ``redteam.py``. There is no fitting step anywhere
  in this module: no parameter is estimated, optimised or selected from
  any window. The train window is run and reported separately from the
  test window purely as a chronological comparison; test-window data
  never influences any rule or threshold, because nothing is ever
  fitted. ``run_backtest`` states this explicitly in every result.
- NO FUTURE-DATA LEAKAGE: the decision evaluated at bar ``i`` is
  computed from the candle prefix ending at bar ``i`` only, and the
  RED TEAM engine itself drops the last (still-forming) candle in
  every window, so a decision for bar ``i`` uses only CLOSED candles
  up to bar ``i - 1``. Later bars are never in the window. The fill
  price for a trade opened on that decision is the close of bar ``i``
  itself — a price known when the bar closes, not future data.
- NO REPAINTING: decisions are computed per bar from that bar's prefix
  and recorded in ``decisions``; recomputing on a longer series never
  revises an earlier decision (tested). Confirmed structure events
  come from the same closed-candle guarantees as Stages 2/3.
- LOOKBACK: each decision uses at most the last ``LOOKBACK`` candles
  (80). Every RED TEAM check only needs the last ~40 closed bars
  (EMA 9/21, RSI 14, ATR 14, structure recency 20), so the lookback
  does not change decisions versus the full history; it only keeps a
  full-history run fast enough to be usable. The window is always a
  suffix of the prefix ending at the evaluated bar — never data after it.
- HTF DATA: higher-timeframe candles are the STORED per-timeframe
  series from SQLite, sliced to candles whose timestamp is at or
  before the evaluated bar's timestamp (the RED TEAM engine then drops
  the still-forming HTF candle). Stored HTF series are never resampled
  from the primary series in the API path, exactly as in Stage 3.
  Callers that supply no HTF series get HTF aggregated from the
  primary prefix (``aggregate_candles``) — the test-only path that
  Stage 3 documents for crafted series.
- SPREAD / SLIPPAGE ARE ASSUMPTIONS: demo data has no bid/ask feed, so
  no spread can be measured. ``spread`` and ``slippage`` are stated
  assumptions in price units, applied to every simulated fill, and
  labelled as assumptions in every result. They are never presented
  as measured spread.
- METRICS FROM ACTUAL RUNS ONLY: every metric is computed from the
  simulated trades of that run. Nothing is fabricated. When a run
  has fewer than ``MIN_TRADES_FOR_WIN_RATE`` closed trades, no win
  rate is reported (``win_rate`` is null) and the result says so
  instead of reporting a meaningless percentage. No result claims
  profitability: results are measured numbers on demo data, with the
  demo-data caveat attached.
- EXITS ARE SIMULATED RISK CONTROLS, NOT RED TEAM LEVELS: stop-loss /
  take-profit distances and the maximum holding period are parameters
  the caller sets for the simulation. The RED TEAM engine generates
  no entry / stop-loss / take-profit levels (Stage 3 guarantee, kept).
  A trade also exits on an opposite RED TEAM decision, or is
  force-closed at the last bar of its segment.

Fill rule (documented, applied uniformly):
  BUY entry  = close + spread/2 + slippage
  SELL entry = close - spread/2 - slippage
  BUY exit at a close  = close - spread/2 - slippage
  SELL exit at a close = close + spread/2 + slippage
  Stop-loss / take-profit exits fill AT the level price (the level is
  the worst fill assumed for that exit; spread/slippage are not
  applied a second time on top of a level fill).
  P/L per trade = direction * (exit_price - entry_price) * size,
  where direction is +1 for BUY and -1 for SELL and ``size`` is the
  simulated position size in units (default 1000). No leverage,
  margin, fees beyond the spread/slippage assumption, or partial
  fills are modelled — those are documented simplifications.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from .indicators._core import parse_ts
from .redteam import aggregate_candles, analyze_redteam

logger = logging.getLogger("sportiq.backtest")

LOOKBACK = 80
MIN_TRADES_FOR_WIN_RATE = 5
DEFAULT_SPREAD = 0.02
DEFAULT_SLIPPAGE = 0.01
DEFAULT_STOP_LOSS = 0.50
DEFAULT_TAKE_PROFIT = 1.00
DEFAULT_SIZE = 1000.0
DEFAULT_MAX_HOLD_BARS = 60
MAX_EVALUATION_BARS = 800


class BacktestError(ValueError):
    """Invalid backtest request (bad windows, too few bars, bad params)."""


def _fill_price(direction: str, close: float, spread: float, slippage: float,
                side: str) -> float:
    """Simulated fill at a candle close, with spread/slippage applied."""
    half = spread / 2.0 + slippage
    if side == "entry":
        return close + half if direction == "BUY" else close - half
    return close - half if direction == "BUY" else close + half


def _htf_prefix(htf_full: dict[str, list[dict]], as_of_ts: str) -> dict[str, list[dict]]:
    """Stored HTF candles with timestamp <= the evaluated bar's timestamp."""
    cutoff = parse_ts(as_of_ts)
    out: dict[str, list[dict]] = {}
    for tf, series in htf_full.items():
        sliced = [c for c in series if parse_ts(c["timestamp"]) <= cutoff]
        out[tf] = sliced[-60:]
    return out


def _decide(window: list[dict], htf: dict[str, list[dict]], symbol: str,
            timeframe: str, decision_fn) -> dict:
    """One RED TEAM decision for a window ending at the evaluated bar."""
    if decision_fn is not None:
        result = decision_fn(window, htf, symbol, timeframe)
        if isinstance(result, str):
            return {"decision": result, "confidence": None}
        return {"decision": result.get("decision", "NO TRADE"),
                "confidence": result.get("confidence")}
    analysis = analyze_redteam(window, htf, symbol=symbol, timeframe=timeframe)
    return {"decision": analysis["decision"],
            "confidence": analysis["confidence"]}


def _htf_for_window(window: list[dict], htf_full: dict[str, list[dict]] | None,
                    symbol: str) -> dict[str, list[dict]]:
    if htf_full is not None:
        return _htf_prefix(htf_full, window[-1]["timestamp"])
    return {"15m": aggregate_candles(window, 15)[-60:],
            "1h": aggregate_candles(window, 60)[-60:]}


def run_segment(candles: list[dict], segment_start: int, segment_end: int,
                htf_full: dict[str, list[dict]] | None, symbol: str,
                timeframe: str, spread: float, slippage: float,
                stop_loss: float, take_profit: float,
                max_hold_bars: int, size: float,
                decision_fn=None) -> dict:
    """Run the engine over candles[segment_start:segment_end] (half-open).

    Bars before ``segment_start`` are lookback context only: decisions
    and trades are recorded only for bars inside the segment, and the
    segment always starts flat. A position still open at the last bar
    of the segment is force-closed at that bar's close.
    """
    if segment_end - segment_start < 1:
        raise BacktestError("Segment must contain at least one bar")
    decisions: list[dict] = []
    trades: list[dict] = []
    open_pos: dict | None = None
    signals = 0

    for i in range(segment_start, segment_end):
        window = candles[max(0, i - LOOKBACK + 1): i + 1]
        htf = _htf_for_window(window, htf_full, symbol)
        dec = _decide(window, htf, symbol, timeframe, decision_fn)
        decision = dec["decision"]
        if decision not in ("BUY", "SELL", "NO TRADE"):
            raise BacktestError(f"Decision function returned invalid decision: {decision!r}")
        decisions.append({"bar_index": i, "timestamp": candles[i]["timestamp"],
                          "decision": decision, "confidence": dec["confidence"]})
        if decision in ("BUY", "SELL"):
            signals += 1
        close = float(candles[i]["close"])

        # --- exit check first (a position opened on an earlier bar) ---
        if open_pos is not None:
            exit_info = None
            direction = open_pos["direction"]
            entry_price = open_pos["entry_price"]
            holding = i - open_pos["entry_index"]
            if stop_loss > 0:
                stop_level = entry_price - stop_loss if direction == "BUY" \
                    else entry_price + stop_loss
                breached = close <= stop_level if direction == "BUY" \
                    else close >= stop_level
                if breached:
                    exit_info = (stop_level, "stop_loss")
            if exit_info is None and take_profit > 0:
                tp_level = entry_price + take_profit if direction == "BUY" \
                    else entry_price - take_profit
                breached = close >= tp_level if direction == "BUY" \
                    else close <= tp_level
                if breached:
                    exit_info = (tp_level, "take_profit")
            if exit_info is None and decision in ("BUY", "SELL") and decision != direction:
                exit_info = (_fill_price(direction, close, spread, slippage, "exit"),
                             "opposite_signal")
            if exit_info is None and max_hold_bars > 0 and holding >= max_hold_bars:
                exit_info = (_fill_price(direction, close, spread, slippage, "exit"),
                             "max_hold")
            if exit_info is not None:
                exit_price, reason = exit_info
                pnl = (1 if direction == "BUY" else -1) * (exit_price - entry_price) * size
                trades.append({**open_pos, "exit_price": round(exit_price, 6),
                               "exit_timestamp": candles[i]["timestamp"],
                               "exit_index": i, "exit_reason": reason,
                               "holding_bars": holding,
                               "pnl": round(pnl, 6)})
                open_pos = None

        # --- entry (flat only, one position at a time) ---
        if open_pos is None and decision in ("BUY", "SELL"):
            entry_price = _fill_price(decision, close, spread, slippage, "entry")
            open_pos = {"direction": decision, "entry_price": round(entry_price, 6),
                        "entry_timestamp": candles[i]["timestamp"],
                        "entry_index": i, "entry_close": close, "size": size,
                        "symbol": symbol, "timeframe": timeframe}

    if open_pos is not None:
        i = segment_end - 1
        close = float(candles[i]["close"])
        direction = open_pos["direction"]
        exit_price = _fill_price(direction, close, spread, slippage, "exit")
        pnl = (1 if direction == "BUY" else -1) * (exit_price - open_pos["entry_price"]) * size
        trades.append({**open_pos, "exit_price": round(exit_price, 6),
                       "exit_timestamp": candles[i]["timestamp"],
                       "exit_index": i, "exit_reason": "segment_end",
                       "holding_bars": i - open_pos["entry_index"],
                       "pnl": round(pnl, 6)})

    return {"decisions": decisions, "trades": trades, "signals": signals,
            "metrics": compute_metrics(trades)}


def compute_metrics(trades: list[dict]) -> dict:
    """Metrics computed ONLY from the simulated trades supplied."""
    n = len(trades)
    pnls = [float(t["pnl"]) for t in trades]
    total = round(sum(pnls), 6)
    wins = sum(1 for p in pnls if p > 0)
    losses = sum(1 for p in pnls if p < 0)
    gross_profit = round(sum(p for p in pnls if p > 0), 6)
    gross_loss = round(sum(-p for p in pnls if p < 0), 6)
    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 4)
        profit_factor_note = None
    elif gross_profit > 0:
        profit_factor = None
        profit_factor_note = "No losing trades in this run, so a profit factor cannot be computed."
    else:
        profit_factor = None
        profit_factor_note = "No winning or losing trades in this run."
    # Maximum drawdown on the closed-trade equity curve (starts at 0).
    peak, max_dd = 0.0, 0.0
    equity = 0.0
    for p in pnls:
        equity += p
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    too_few = n < MIN_TRADES_FOR_WIN_RATE
    return {
        "trades": n, "signals": None,  # filled in by the caller (signals != trades)
        "wins": wins, "losses": losses,
        "breakeven_trades": n - wins - losses,
        "win_rate": None if too_few else (round(wins / n, 4) if n else None),
        "win_rate_note": (
            f"Too few trades ({n} closed, {MIN_TRADES_FOR_WIN_RATE} required) "
            "to report a meaningful win rate."
            if too_few else None),
        "total_pnl": total,
        "expectancy": round(total / n, 6) if n else None,
        "profit_factor": profit_factor,
        "profit_factor_note": profit_factor_note,
        "gross_profit": gross_profit, "gross_loss": gross_loss,
        "average_win": round(gross_profit / wins, 6) if wins else None,
        "average_loss": round(gross_loss / losses, 6) if losses else None,
        "max_drawdown": round(max_dd, 6),
        "max_drawdown_note": "Peak-to-trough decline of the closed-trade equity curve, "
                             "in the same units as total P/L (price movement x size).",
        "too_few_trades": too_few,
    }


def _with_signals(metrics: dict, signals: int) -> dict:
    out = dict(metrics)
    out["signals"] = signals
    return out


def _window_indices(candles: list[dict], start_ts: str | None,
                    end_ts: str | None) -> tuple[int, int]:
    """Resolve [start_ts, end_ts) timestamps to half-open candle indices."""
    stamps = [parse_ts(c["timestamp"]) for c in candles]
    start = 0
    end = len(candles)
    if start_ts:
        target = parse_ts(start_ts)
        start = next((i for i, t in enumerate(stamps) if t >= target), len(candles))
    if end_ts:
        target = parse_ts(end_ts)
        end = next((i for i, t in enumerate(stamps) if t >= target), len(candles))
    return start, end


def run_backtest(candles: list[dict], htf_full: dict[str, list[dict]] | None,
                 symbol: str, timeframe: str,
                 train_start: str | None = None, train_end: str | None = None,
                 test_start: str | None = None, test_end: str | None = None,
                 folds: int = 4, spread: float = DEFAULT_SPREAD,
                 slippage: float = DEFAULT_SLIPPAGE,
                 stop_loss: float = DEFAULT_STOP_LOSS,
                 take_profit: float = DEFAULT_TAKE_PROFIT,
                 max_hold_bars: int = DEFAULT_MAX_HOLD_BARS,
                 size: float = DEFAULT_SIZE,
                 decision_fn=None) -> dict:
    """Full backtest: train window, test window, and walk-forward folds.

    Defaults (when no window timestamps are given) split the supplied
    candles chronologically 70% train / 30% test. Walk-forward folds
    partition the TEST window into ``folds`` sequential segments, run
    in order; each fold starts flat with preceding bars as lookback
    context only. Nothing is fitted on any window (see module docstring).
    """
    if len(candles) < 60:
        raise BacktestError(f"At least 60 candles are required, got {len(candles)}")
    if folds < 1 or folds > 8:
        raise BacktestError("folds must be between 1 and 8")
    for name, value in (("spread", spread), ("slippage", slippage),
                        ("stop_loss", stop_loss), ("take_profit", take_profit)):
        if value < 0:
            raise BacktestError(f"{name} must be >= 0")
    if size <= 0:
        raise BacktestError("size must be > 0")
    if max_hold_bars < 0:
        raise BacktestError("max_hold_bars must be >= 0 (0 = unlimited)")

    if train_start is None and test_start is None:
        split = int(len(candles) * 0.7)
        train_idx = (0, split)
        test_idx = (split, len(candles))
    else:
        train_idx = _window_indices(candles, train_start, train_end)
        test_idx = _window_indices(candles, test_start, test_end)
        if train_idx[1] <= train_idx[0]:
            raise BacktestError("Train window is empty: no candles in [train_start, train_end)")
        if test_idx[1] <= test_idx[0]:
            raise BacktestError("Test window is empty: no candles in [test_start, test_end)")
        if train_idx[1] > test_idx[0]:
            raise BacktestError("Train window must end at or before the test window starts "
                                "(chronological separation required)")
    for label, (a, b) in (("train", train_idx), ("test", test_idx)):
        if b - a < 40:
            raise BacktestError(f"{label} window has only {b - a} bars; at least 40 are required")
    total_evals = (train_idx[1] - train_idx[0]) + 2 * (test_idx[1] - test_idx[0])
    if total_evals > MAX_EVALUATION_BARS:
        raise BacktestError(
            f"Requested run would evaluate {total_evals} bars (limit {MAX_EVALUATION_BARS}); "
            "narrow the train/test windows")

    common = dict(htf_full=htf_full, symbol=symbol, timeframe=timeframe,
                  spread=spread, slippage=slippage, stop_loss=stop_loss,
                  take_profit=take_profit, max_hold_bars=max_hold_bars,
                  size=size, decision_fn=decision_fn)

    train = run_segment(candles, train_idx[0], train_idx[1], **common)
    test = run_segment(candles, test_idx[0], test_idx[1], **common)

    # Walk-forward: sequential folds over the test window, in order.
    fold_results = []
    fold_trades: list[dict] = []
    fold_signals = 0
    test_len = test_idx[1] - test_idx[0]
    boundaries = [test_idx[0] + round(test_len * k / folds) for k in range(folds + 1)]
    for k in range(folds):
        seg = run_segment(candles, boundaries[k], boundaries[k + 1], **common)
        fold_trades.extend(seg["trades"])
        fold_signals += seg["signals"]
        fold_results.append({
            "fold": k + 1,
            "start_timestamp": candles[boundaries[k]]["timestamp"],
            "end_timestamp": candles[boundaries[k + 1] - 1]["timestamp"],
            "bars": boundaries[k + 1] - boundaries[k],
            "metrics": _with_signals(seg["metrics"], seg["signals"]),
            "trades": seg["trades"],
        })
    aggregate_metrics = _with_signals(compute_metrics(fold_trades), fold_signals)

    assumptions = {
        "spread": spread, "slippage": slippage,
        "spread_note": "ASSUMPTION: spread is not measured — demo data has no "
                       "bid/ask feed. The stated spread is applied to every "
                       "simulated fill and is never presented as measured spread.",
        "slippage_note": "ASSUMPTION: slippage is a stated simulation "
                         "assumption applied to every simulated fill.",
        "stop_loss": stop_loss, "take_profit": take_profit,
        "stop_take_profit_note": "Simulated risk parameters set for this run. "
                                 "They are NOT levels generated by the RED TEAM "
                                 "engine, which generates no price levels.",
        "max_hold_bars": max_hold_bars, "size": size,
        "size_note": "Simulated position size in units; P/L = direction x "
                     "price movement x size. No leverage or margin modelled.",
        "fill_rule": "Entry/exit at a candle close, adjusted by spread/2 + "
                     "slippage against the trader; stop-loss/take-profit "
                     "exits fill at the level price.",
        "lookback_bars": LOOKBACK,
    }
    separation = {
        "method": "chronological_train_test",
        "train_window": {"start_timestamp": candles[train_idx[0]]["timestamp"],
                         "end_timestamp": candles[train_idx[1] - 1]["timestamp"],
                         "bars": train_idx[1] - train_idx[0]},
        "test_window": {"start_timestamp": candles[test_idx[0]]["timestamp"],
                        "end_timestamp": candles[test_idx[1] - 1]["timestamp"],
                        "bars": test_idx[1] - test_idx[0]},
        "no_fitting_statement": "RED TEAM thresholds are fixed documented "
            "rules in redteam.py. No parameter was fitted, optimised or "
            "selected on the train window or on the test window, so no "
            "test-window data influenced any rule or threshold. The train "
            "window is reported separately as a chronological comparison only.",
        "walk_forward_folds": folds,
    }
    return {
        "symbol": symbol, "timeframe": timeframe,
        "data_source": "demo",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "engine": "redteam-v1",
        "assumptions": assumptions,
        "train_test_separation": separation,
        "train": {"metrics": _with_signals(train["metrics"], train["signals"]),
                  "trades": train["trades"]},
        "test": {"metrics": _with_signals(test["metrics"], test["signals"]),
                 "trades": test["trades"],
                 "decisions": test["decisions"]},
        "walk_forward": {"folds": fold_results,
                         "aggregate_metrics": aggregate_metrics,
                         "aggregate_trades": fold_trades},
        "caveat": "Results are measured numbers from simulated trades on "
                  "DEMO (synthetic) data with assumed spread/slippage. "
                  "They are not evidence of profitability and must never "
                  "be presented as real trading results.",
        "profitability_claim": None,
    }

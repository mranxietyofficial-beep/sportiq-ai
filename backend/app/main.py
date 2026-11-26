"""SPORTIQ AI — Stage 4 API.

FastAPI + SQLite. All data is DEMO MODE (synthetic, labelled). No live
data, no broker code, no real-money trading, no secrets.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .backtest import BacktestError, run_backtest
from .database import (
    DATA_SOURCE,
    db_path,
    get_candles,
    get_last_candle,
    get_setting,
    get_signal_history,
    init_db,
    record_signal,
)
from .demo_data import MARKET_BY_SYMBOL, MARKETS, TIMEFRAMES
from .indicators import compute_all, compute_indicators, stage1_signal  # noqa: F401  (stage1_signal kept for reference/tests)
from .models import BacktestRequest, PaperAccountCreate, PaperPositionClose, PaperPositionOpen
from .paper import (
    PaperError,
    account_summary,
    close_position,
    create_account,
    get_account,
    get_position,
    list_accounts,
    list_positions,
    open_position,
    reset_account,
)
from .redteam import analyze_redteam
from .validation import detect_gaps, validate_candles

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("sportiq.api")

VERSION = "0.4.0-stage4"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db = init_db()
    logger.info("SPORTIQ backend started (DB: %s, data_source=%s)", db_path(), DATA_SOURCE)
    yield
    app.state.db.close()


app = FastAPI(title="SPORTIQ AI", version=VERSION, description="AI-assisted trading analytics — Stage 4 backtesting + paper trading (DEMO MODE)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                   "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _get_db() -> sqlite3.Connection:
    # Lazy init: lifespan normally creates this, but lazy creation keeps the
    # API working under test clients / servers that skip lifespan startup.
    # A cached handle can also be CLOSED (lifespan shutdown closes it but
    # leaves the attribute behind); verify it is alive before reuse so a
    # request can never run against a closed database.
    if hasattr(app.state, "db"):
        try:
            app.state.db.execute("SELECT 1")
            return app.state.db
        except sqlite3.Error:
            pass
    app.state.db = init_db()
    return app.state.db


def _check_symbol(symbol: str) -> dict:
    market = MARKET_BY_SYMBOL.get(symbol.upper())
    if market is None:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")
    return market


def _check_timeframe(timeframe: str) -> str:
    if timeframe not in TIMEFRAMES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported timeframe: {timeframe}. Use one of {sorted(TIMEFRAMES)}",
        )
    return timeframe


@app.get("/api/health")
def health():
    return {"status": "ok", "version": VERSION, "data_source": DATA_SOURCE,
            "timestamp": _now_iso()}


@app.get("/api/markets")
def markets():
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "markets": [{k: m[k] for k in ("symbol", "name", "category", "decimals")}
                        for m in MARKETS]}


@app.get("/api/overview")
def overview():
    conn = _get_db()
    items = []
    for market in MARKETS:
        last = get_last_candle(conn, market["symbol"], "1m")
        prev = get_candles(conn, market["symbol"], "1m", 2)
        change = None
        if last and len(prev) == 2 and prev[0]["close"]:
            change = round(100 * (last["close"] - prev[0]["close"]) / prev[0]["close"], 4)
        items.append({"symbol": market["symbol"], "name": market["name"],
                      "category": market["category"], "decimals": market["decimals"],
                      "last_price": last["close"] if last else None,
                      "last_updated": last["timestamp"] if last else None,
                      "change_pct": change})
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(), "markets": items,
            "paper_balance": float(get_setting(conn, "paper_balance", "10000")),
            "paper_trading_note": "Paper trading simulation is available in Stage 4 "
                                  "(see /api/paper/*). "
                                  "This is the starting virtual balance only."}


@app.get("/api/candles")
def candles(symbol: str = Query("USDJPY"), timeframe: str = Query("1m"),
            limit: int = Query(300, ge=10, le=500)):
    market = _check_symbol(symbol)
    _check_timeframe(timeframe)
    rows = get_candles(_get_db(), market["symbol"], timeframe, limit)
    errors = validate_candles(rows)
    if errors:
        logger.error("Stored candles failed validation for %s %s: %s",
                     market["symbol"], timeframe, errors[:3])
        raise HTTPException(status_code=500, detail="Stored candle data failed validation")
    gaps = detect_gaps(rows, timeframe)
    return {"symbol": market["symbol"], "timeframe": timeframe,
            "data_source": DATA_SOURCE, "generated_at": _now_iso(),
            "count": len(rows), "gaps": gaps, "candles": rows}


@app.get("/api/indicators")
def indicators(symbol: str = Query("USDJPY"), timeframe: str = Query("1m"),
               limit: int = Query(300, ge=30, le=500)):
    market = _check_symbol(symbol)
    _check_timeframe(timeframe)
    rows = get_candles(_get_db(), market["symbol"], timeframe, limit)
    if len(rows) < 30:
        raise HTTPException(status_code=500, detail="Not enough candles to compute indicators")
    ind = compute_indicators(rows)
    full = compute_all(rows)
    return {"symbol": market["symbol"], "timeframe": timeframe,
            "data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "ema9": ind["ema9"], "ema21": ind["ema21"], "rsi14": ind["rsi14"],
            "atr14": ind["atr14"], "trend": ind["trend"],
            "ema9_series": ind["ema9_series"], "ema21_series": ind["ema21_series"],
            "indicators": full["indicators"], "series": full["series"],
            "structure": full["structure"], "levels": full["levels"],
            "family_votes": full["family_votes"],
            "volume_proxy": full["volume_proxy"],
            "insufficient_data": full["insufficient_data"],
            "note": "Stage 2 computes the full indicator engine (trend, momentum, "
                    "volatility, volume proxies, levels) plus market structure and "
                    "family votes. Volume outputs are proxies: demo FX volume is synthetic."}


@app.get("/api/signal")
def signal(symbol: str = Query("USDJPY"), timeframe: str = Query("1m"),
           limit: int = Query(300, ge=30, le=500)):
    market = _check_symbol(symbol)
    _check_timeframe(timeframe)
    conn = _get_db()
    rows = get_candles(conn, market["symbol"], timeframe, limit)
    if len(rows) < 30:
        raise HTTPException(status_code=500, detail="Not enough candles to compute a signal")
    htf = _htf_candles(conn, market["symbol"], timeframe, rows)
    result = analyze_redteam(rows, htf, symbol=market["symbol"], timeframe=timeframe)
    ind = result["indicators"]
    trend = ("uptrend" if ind["ema9"] and ind["ema21"] and ind["ema9"] > ind["ema21"]
             else "downtrend" if ind["ema9"] and ind["ema21"] and ind["ema9"] < ind["ema21"]
             else "sideways")
    passed = [f"{c['name']} — {c['detail']}" for c in result["confirmations"] if c["passed"]]
    failed = [f"{c['name']} — {c['detail']}" for c in result["confirmations"] if not c["passed"]]
    record_signal(conn, market["symbol"], timeframe, result["direction"],
                  result["confidence"], result["rule"], result)
    return {"symbol": market["symbol"], "timeframe": timeframe,
            "data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "disclaimer": "DEMO MODE signal from synthetic data using the RED TEAM "
                          "rules engine. Not trading advice. Confidence is a rule "
                          "score, never a win-rate promise. No price levels are generated.",
            "direction": result["direction"], "confidence": result["confidence"],
            "rule": result["rule"], "trend": trend,
            "indicators": {"ema9": ind["ema9"], "ema21": ind["ema21"],
                           "rsi14": ind["rsi14"], "atr14": ind["atr14"]},
            "confirmations_passed": passed, "confirmations_failed": failed,
            "risks": result["risks"],
            "redteam": result}


def _htf_candles(conn, symbol: str, timeframe: str, primary_rows: list[dict]) -> dict:
    """Stored higher-timeframe series for the RED TEAM HTF step.

    Only timeframes strictly larger than the primary are used, read
    from the same SQLite candle store (never resampled, never
    invented). When the primary timeframe is already the largest
    stored (1h), the primary series itself is used as HTF context and
    the response notes that no higher timeframe is stored.
    """
    order = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}
    # RED TEAM higher timeframes are 15m and 1H only (master prompt).
    higher = [tf for tf in ("15m", "1h") if order[tf] > order[timeframe]]
    if not higher:
        return {timeframe: primary_rows}
    return {tf: get_candles(conn, symbol, tf, 300) for tf in higher}


@app.get("/api/redteam")
def redteam(symbol: str = Query("USDJPY"), timeframe: str = Query("1m"),
            limit: int = Query(300, ge=30, le=500)):
    market = _check_symbol(symbol)
    _check_timeframe(timeframe)
    conn = _get_db()
    rows = get_candles(conn, market["symbol"], timeframe, limit)
    if len(rows) < 30:
        raise HTTPException(status_code=500, detail="Not enough candles to run the RED TEAM analysis")
    htf = _htf_candles(conn, market["symbol"], timeframe, rows)
    result = analyze_redteam(rows, htf, symbol=market["symbol"], timeframe=timeframe)
    return {"symbol": market["symbol"], "timeframe": timeframe,
            "data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "generated_at": _now_iso(),
            "higher_timeframe_source": "stored per-timeframe series from SQLite"
            if len(htf) > 1 or list(htf) != [timeframe]
            else "no higher timeframe stored; primary timeframe used as HTF context",
            **result}


@app.get("/api/signals/history")
def signal_history(symbol: str = Query("USDJPY"), limit: int = Query(50, ge=1, le=200)):
    market = _check_symbol(symbol)
    history = get_signal_history(_get_db(), market["symbol"], limit)
    return {"symbol": market["symbol"], "data_source": DATA_SOURCE,
            "timestamp": _now_iso(), "count": len(history), "signals": history}


# ---------------------------------------------------------------------------
# Stage 4 — backtesting
# ---------------------------------------------------------------------------

def _store_backtest(conn: sqlite3.Connection, symbol: str, timeframe: str,
                    params: dict, result: dict) -> int:
    cur = conn.execute(
        "INSERT INTO backtests (symbol, timeframe, params, result, data_source, created_at)"
        " VALUES (?,?,?,?,?,?)",
        (symbol, timeframe, json.dumps(params), json.dumps(result),
         DATA_SOURCE, _now_iso()))
    conn.commit()
    return cur.lastrowid


@app.post("/api/backtest")
def run_backtest_endpoint(req: BacktestRequest):
    """Run a backtest with the real RED TEAM engine and store the result.

    Runs bar-by-bar over the stored (demo) candles with chronological
    train/test separation and walk-forward folds. No parameter is
    fitted on any window; spread/slippage are stated assumptions.
    """
    market = _check_symbol(req.symbol)
    _check_timeframe(req.timeframe)
    conn = _get_db()
    rows = get_candles(conn, market["symbol"], req.timeframe, 500)
    if len(rows) < 60:
        raise HTTPException(status_code=500, detail="Not enough candles to run a backtest")
    htf = _htf_candles(conn, market["symbol"], req.timeframe, rows)
    # _htf_candles returns only strictly-higher timeframes (or the
    # primary series for 1h); the backtest needs the full stored HTF
    # series sliced by timestamp, so load every stored timeframe that
    # is higher than the primary. For 1h there is none: HTF context
    # is the primary series itself, as in the RED TEAM endpoint.
    htf_full = {tf: get_candles(conn, market["symbol"], tf, 500)
                for tf in htf if tf != req.timeframe} or {req.timeframe: rows}
    try:
        result = run_backtest(
            rows, htf_full, symbol=market["symbol"], timeframe=req.timeframe,
            train_start=req.train_start, train_end=req.train_end,
            test_start=req.test_start, test_end=req.test_end,
            folds=req.folds, spread=req.spread, slippage=req.slippage,
            stop_loss=req.stop_loss, take_profit=req.take_profit,
            max_hold_bars=req.max_hold_bars, size=req.size)
    except BacktestError as exc:
        logger.warning("Backtest rejected: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc))
    params = req.model_dump()
    run_id = _store_backtest(conn, market["symbol"], req.timeframe, params, result)
    logger.info("Backtest run %s stored: %s %s, test trades=%s, test P/L=%s",
                run_id, market["symbol"], req.timeframe,
                result["test"]["metrics"]["trades"], result["test"]["metrics"]["total_pnl"])
    return {"id": run_id, "data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "params": params, **result}


@app.get("/api/backtest/{run_id}")
def get_backtest(run_id: int):
    row = _get_db().execute(
        "SELECT * FROM backtests WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown backtest run: {run_id}")
    result = json.loads(row["result"])
    return {"id": row["id"], "symbol": row["symbol"], "timeframe": row["timeframe"],
            "data_source": row["data_source"], "timestamp": _now_iso(),
            "created_at": row["created_at"],
            "params": json.loads(row["params"]), **result}


@app.get("/api/backtests")
def list_backtests(limit: int = Query(20, ge=1, le=100)):
    rows = _get_db().execute(
        "SELECT id, symbol, timeframe, params, result, data_source, created_at"
        " FROM backtests ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    items = []
    for row in rows:
        result = json.loads(row["result"])
        items.append({"id": row["id"], "symbol": row["symbol"],
                      "timeframe": row["timeframe"],
                      "data_source": row["data_source"],
                      "created_at": row["created_at"],
                      "params": json.loads(row["params"]),
                      "test_metrics": result["test"]["metrics"],
                      "train_metrics": result["train"]["metrics"]})
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "count": len(items), "backtests": items}


# ---------------------------------------------------------------------------
# Stage 4 — paper trading (simulated only, no broker code, no real money)
# ---------------------------------------------------------------------------

def _latest_closed_candle(conn: sqlite3.Connection, symbol: str, timeframe: str) -> dict:
    """Latest CLOSED candle: the last stored candle is still forming."""
    rows = get_candles(conn, symbol, timeframe, 30)
    if len(rows) < 2:
        raise HTTPException(status_code=500, detail="Not enough candles for a paper fill price")
    return rows[-2]


def _paper_error(exc: PaperError, status: int = 422) -> HTTPException:
    return HTTPException(status_code=status, detail=str(exc))


@app.post("/api/paper/accounts")
def create_paper_account(req: PaperAccountCreate):
    try:
        account = create_account(_get_db(), req.starting_balance, req.name)
    except PaperError as exc:
        raise _paper_error(exc)
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(), "account": account}


@app.get("/api/paper/accounts")
def list_paper_accounts():
    accounts = list_accounts(_get_db())
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "count": len(accounts), "accounts": accounts}


@app.get("/api/paper/accounts/{account_id}")
def get_paper_account_summary(account_id: int):
    conn = _get_db()
    try:
        latest = {m["symbol"]: _latest_closed_candle(conn, m["symbol"], "1m")["close"]
                  for m in MARKETS}
    except HTTPException:
        latest = None
    try:
        summary = account_summary(conn, account_id, latest_closes=latest)
    except PaperError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(), **summary}


@app.post("/api/paper/accounts/{account_id}/reset")
def reset_paper_account(account_id: int):
    try:
        account = reset_account(_get_db(), account_id)
    except PaperError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "account": account,
            "note": "Account reset: all simulated positions/trades removed, "
                    "balance restored to the starting balance."}


@app.post("/api/paper/positions")
def open_paper_position(req: PaperPositionOpen):
    """Open a simulated position, only in the current RED TEAM direction.

    The server recomputes the RED TEAM analysis from the stored
    candles and rejects any direction that does not match it. The
    fill price is the latest closed candle's close, adjusted by the
    stated spread/slippage assumptions.
    """
    market = _check_symbol(req.symbol)
    _check_timeframe(req.timeframe)
    if req.direction not in ("BUY", "SELL"):
        raise HTTPException(status_code=422, detail="direction must be BUY or SELL")
    conn = _get_db()
    rows = get_candles(conn, market["symbol"], req.timeframe, 300)
    if len(rows) < 30:
        raise HTTPException(status_code=500, detail="Not enough candles to run the RED TEAM analysis")
    htf = _htf_candles(conn, market["symbol"], req.timeframe, rows)
    decision = analyze_redteam(rows, htf, symbol=market["symbol"],
                               timeframe=req.timeframe)["decision"]
    if decision != req.direction:
        raise HTTPException(
            status_code=422,
            detail=f"RED TEAM decision is {decision}; a {req.direction} position "
                   "cannot be opened from it. Positions open only from RED TEAM decisions.")
    closed = _latest_closed_candle(conn, market["symbol"], req.timeframe)
    try:
        position = open_position(
            conn, req.account_id, market["symbol"], req.timeframe, req.direction,
            req.quantity, float(closed["close"]), closed["timestamp"],
            redteam_decision=decision, stop_loss=req.stop_loss,
            take_profit=req.take_profit, idempotency_key=req.idempotency_key,
            spread=req.spread, slippage=req.slippage)
    except PaperError as exc:
        status = 404 if "Unknown paper account" in str(exc) else 422
        raise _paper_error(exc, status)
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "position": position,
            "fill_note": "Simulated fill at the latest closed candle's close, "
                         "adjusted by the stated spread/slippage assumptions. "
                         "Stop-loss / take-profit are simulated risk parameters "
                         "set by the user, not RED TEAM levels."}


@app.get("/api/paper/positions")
def list_paper_positions(account_id: int = Query(gt=0),
                         status: str | None = Query(None)):
    if status is not None and status not in ("open", "closed"):
        raise HTTPException(status_code=422, detail="status must be 'open' or 'closed'")
    try:
        positions = list_positions(_get_db(), account_id, status)
    except PaperError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "count": len(positions), "positions": positions}


@app.post("/api/paper/positions/{position_id}/close")
def close_paper_position_endpoint(position_id: int, req: PaperPositionClose):
    conn = _get_db()
    try:
        position = get_position(conn, position_id)
    except PaperError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if position["status"] != "open":
        raise HTTPException(status_code=409,
                            detail=f"Position {position_id} is already closed")
    closed = _latest_closed_candle(conn, position["symbol"], position["timeframe"])
    try:
        result = close_position(conn, position_id, float(closed["close"]),
                                closed["timestamp"], reason=req.reason)
    except PaperError as exc:
        raise _paper_error(exc)
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "position": result,
            "fill_note": "Simulated close at the latest closed candle's close "
                         "(manual) or at the stored level price (stop_loss / "
                         "take_profit). Spread/slippage assumptions as recorded "
                         "on the position."}


@app.get("/api/paper/trades")
def list_paper_trades(account_id: int = Query(gt=0)):
    try:
        trades = list_positions(_get_db(), account_id, "closed")
    except PaperError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"data_source": DATA_SOURCE, "timestamp": _now_iso(),
            "account_id": account_id, "count": len(trades), "trades": trades}

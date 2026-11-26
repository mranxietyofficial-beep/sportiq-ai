"""Paper trading simulator (Stage 4) — simulated positions in SQLite.

SIMULATED ONLY. No broker code, no real-money trading, no live prices.
Every position is opened ONLY from a RED TEAM decision: the API layer
recomputes the current RED TEAM analysis and rejects an open whose
direction does not match it; the core functions here additionally
require the caller to pass the RED TEAM decision that authorised the
trade, and refuse any other direction. The RED TEAM engine itself
still generates no entry / stop-loss / take-profit levels (Stage 3
guarantee, kept): stop-loss and take-profit here are SIMULATED RISK
PARAMETERS the user sets per position. They are stored, validated
against the filled entry price, and used only as simulated exit
levels when the user closes at the stop or target. The two concepts
are kept separate in code, in the API, and in the UI wording.

Fill rule (same documented rule as the backtest, so the two agree):
entry/exit at the latest CLOSED candle's close (the last candle in
the stored series is still forming and is never used as a fill),
adjusted by spread/2 + slippage against the trader. Stop-loss /
take-profit closes fill AT the level price. Spread and slippage are
stated ASSUMPTIONS — demo data has no bid/ask feed, so no spread can
be measured; they are never presented as measured spread.

Balance model (documented simplification): the account balance
changes only when a position closes, by its realised P/L. Open
positions do not lock margin and no leverage is modelled. Unrealised
P/L in summaries is an estimate from the latest closed candle's
close, labelled as such.

Idempotency: opening a position requires an ``idempotency_key``
(client-generated). Re-submitting the same key for the same account
returns the original position instead of creating a duplicate.
Closing an already-closed position is an error (409 in the API),
never a second trade.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone

from .backtest import DEFAULT_SLIPPAGE, DEFAULT_SPREAD, compute_metrics

logger = logging.getLogger("sportiq.paper")

DEFAULT_STARTING_BALANCE = 10000.0
MIN_TRADES_FOR_WIN_RATE = 5


class PaperError(ValueError):
    """Invalid paper-trading request (bad inputs, bad state, bad decision)."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def fill_price(direction: str, close: float, spread: float, slippage: float,
               side: str) -> float:
    """Simulated fill at a closed candle's close, spread/slippage applied."""
    half = spread / 2.0 + slippage
    if side == "entry":
        return close + half if direction == "BUY" else close - half
    return close - half if direction == "BUY" else close + half


def realised_pnl(direction: str, quantity: float, entry_price: float,
                 exit_price: float) -> float:
    return round((1 if direction == "BUY" else -1)
                 * (exit_price - entry_price) * quantity, 6)


def validate_risk_levels(direction: str, entry_price: float,
                         stop_loss: float | None,
                         take_profit: float | None) -> None:
    """Risk parameters must sit on the correct side of the filled entry."""
    if stop_loss is not None:
        if direction == "BUY" and not stop_loss < entry_price:
            raise PaperError("stop_loss must be below the entry price for a BUY position")
        if direction == "SELL" and not stop_loss > entry_price:
            raise PaperError("stop_loss must be above the entry price for a SELL position")
    if take_profit is not None:
        if direction == "BUY" and not take_profit > entry_price:
            raise PaperError("take_profit must be above the entry price for a BUY position")
        if direction == "SELL" and not take_profit < entry_price:
            raise PaperError("take_profit must be below the entry price for a SELL position")


# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------

def create_account(conn: sqlite3.Connection, starting_balance: float,
                   name: str | None = None) -> dict:
    if starting_balance <= 0 or starting_balance > 10_000_000:
        raise PaperError("starting_balance must be > 0 and <= 10,000,000")
    now = _now_iso()
    cur = conn.execute(
        "INSERT INTO paper_accounts (name, starting_balance, balance, created_at, updated_at)"
        " VALUES (?,?,?,?,?)",
        (name or "Paper account", float(starting_balance), float(starting_balance), now, now))
    conn.commit()
    logger.info("Paper account %s created with virtual balance %s", cur.lastrowid, starting_balance)
    return get_account(conn, cur.lastrowid)


def get_account(conn: sqlite3.Connection, account_id: int) -> dict:
    row = conn.execute("SELECT * FROM paper_accounts WHERE id=?", (account_id,)).fetchone()
    if row is None:
        raise PaperError(f"Unknown paper account: {account_id}")
    return dict(row)


def list_accounts(conn: sqlite3.Connection) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT * FROM paper_accounts ORDER BY id").fetchall()]


def reset_account(conn: sqlite3.Connection, account_id: int) -> dict:
    """Restore the starting balance and remove all positions/trades.

    Reset is explicit and total: open positions are discarded
    (simulated only — nothing real is held) and the balance returns
    to the account's starting balance.
    """
    account = get_account(conn, account_id)
    conn.execute("DELETE FROM paper_positions WHERE account_id=?", (account_id,))
    conn.execute("UPDATE paper_accounts SET balance=?, updated_at=? WHERE id=?",
                 (account["starting_balance"], _now_iso(), account_id))
    conn.commit()
    logger.info("Paper account %s reset to starting balance %s",
                account_id, account["starting_balance"])
    return get_account(conn, account_id)


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

def open_position(conn: sqlite3.Connection, account_id: int, symbol: str,
                  timeframe: str, direction: str, quantity: float,
                  entry_close: float, entry_timestamp: str,
                  redteam_decision: str, stop_loss: float | None,
                  take_profit: float | None, idempotency_key: str,
                  spread: float = DEFAULT_SPREAD,
                  slippage: float = DEFAULT_SLIPPAGE) -> dict:
    """Open a simulated position, authorised by a RED TEAM decision.

    ``redteam_decision`` must equal ``direction`` and be BUY/SELL;
    anything else (including NO TRADE) is refused. The API layer
    recomputes the live RED TEAM decision and passes it here, so a
    position can only be opened in the direction the engine decided.
    """
    account = get_account(conn, account_id)
    if direction not in ("BUY", "SELL"):
        raise PaperError("direction must be BUY or SELL")
    if redteam_decision != direction:
        raise PaperError(
            f"Position direction {direction} does not match the RED TEAM "
            f"decision ({redteam_decision}); positions open only from RED TEAM decisions")
    if quantity <= 0 or quantity > 1_000_000:
        raise PaperError("quantity must be > 0 and <= 1,000,000")
    if entry_close <= 0:
        raise PaperError("entry close price must be > 0")
    if spread < 0 or slippage < 0:
        raise PaperError("spread and slippage must be >= 0")
    if not idempotency_key or len(idempotency_key) > 128:
        raise PaperError("idempotency_key is required (max 128 characters)")

    existing = conn.execute(
        "SELECT * FROM paper_positions WHERE account_id=? AND idempotency_key=?",
        (account_id, idempotency_key)).fetchone()
    if existing is not None:
        logger.info("Duplicate paper open ignored (idempotency_key=%s)", idempotency_key)
        return {**dict(existing), "duplicate": True}

    entry_price = round(fill_price(direction, entry_close, spread, slippage, "entry"), 6)
    validate_risk_levels(direction, entry_price, stop_loss, take_profit)
    now = _now_iso()
    cur = conn.execute(
        "INSERT INTO paper_positions (account_id, symbol, timeframe, direction,"
        " quantity, entry_price, entry_close, entry_timestamp, stop_loss, take_profit,"
        " spread, slippage, redteam_decision, idempotency_key, status, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?, ?,?)",
        (account_id, symbol.upper(), timeframe, direction, float(quantity),
         entry_price, float(entry_close), entry_timestamp,
         stop_loss, take_profit, float(spread), float(slippage),
         redteam_decision, idempotency_key, "open", now, now))
    conn.commit()
    logger.info("Paper position %s opened: %s %s x %s @ %s (account %s)",
                cur.lastrowid, direction, symbol, quantity, entry_price, account_id)
    return {**dict(conn.execute(
        "SELECT * FROM paper_positions WHERE id=?", (cur.lastrowid,)).fetchone()),
        "duplicate": False}


def get_position(conn: sqlite3.Connection, position_id: int) -> dict:
    row = conn.execute("SELECT * FROM paper_positions WHERE id=?", (position_id,)).fetchone()
    if row is None:
        raise PaperError(f"Unknown paper position: {position_id}")
    return dict(row)


def list_positions(conn: sqlite3.Connection, account_id: int,
                   status: str | None = None) -> list[dict]:
    get_account(conn, account_id)
    if status is not None and status not in ("open", "closed"):
        raise PaperError("status must be 'open' or 'closed'")
    if status:
        rows = conn.execute(
            "SELECT * FROM paper_positions WHERE account_id=? AND status=?"
            " ORDER BY id", (account_id, status)).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM paper_positions WHERE account_id=? ORDER BY id",
            (account_id,)).fetchall()
    return [dict(r) for r in rows]


def close_position(conn: sqlite3.Connection, position_id: int,
                   exit_close: float, exit_timestamp: str,
                   reason: str = "manual") -> dict:
    """Close an open simulated position.

    ``reason``: "manual" fills at the latest closed candle's close
    (spread/slippage applied); "stop_loss" / "take_profit" fill AT
    the stored level price and require that level to be set.
    """
    position = get_position(conn, position_id)
    if position["status"] != "open":
        raise PaperError(f"Position {position_id} is already closed")
    if reason not in ("manual", "stop_loss", "take_profit"):
        raise PaperError("close reason must be manual, stop_loss or take_profit")
    if reason == "manual":
        if exit_close <= 0:
            raise PaperError("exit close price must be > 0")
        exit_price = round(fill_price(position["direction"], exit_close,
                                      position["spread"], position["slippage"], "exit"), 6)
    else:
        level = position[reason]
        if level is None:
            raise PaperError(f"Cannot close at {reason}: no {reason} level was set on this position")
        exit_price = float(level)
    pnl = realised_pnl(position["direction"], position["quantity"],
                       position["entry_price"], exit_price)
    now = _now_iso()
    conn.execute(
        "UPDATE paper_positions SET status='closed', exit_price=?, exit_timestamp=?,"
        " exit_reason=?, realised_pnl=?, updated_at=? WHERE id=?",
        (exit_price, exit_timestamp, reason, pnl, now, position_id))
    account = get_account(conn, position["account_id"])
    conn.execute("UPDATE paper_accounts SET balance=?, updated_at=? WHERE id=?",
                 (round(account["balance"] + pnl, 6), now, position["account_id"]))
    conn.commit()
    logger.info("Paper position %s closed (%s) @ %s, realised P/L %s",
                position_id, reason, exit_price, pnl)
    return get_position(conn, position_id)


def account_summary(conn: sqlite3.Connection, account_id: int,
                    latest_closes: dict[str, float] | None = None) -> dict:
    """Account + positions + metrics computed ONLY from recorded trades.

    ``latest_closes`` maps symbol -> latest closed candle close, used
    only for the labelled unrealised-P/L estimate on open positions.
    """
    account = get_account(conn, account_id)
    positions = list_positions(conn, account_id)
    open_positions = [p for p in positions if p["status"] == "open"]
    closed = [p for p in positions if p["status"] == "closed"]
    trades = [{"direction": p["direction"], "pnl": p["realised_pnl"],
               "entry_price": p["entry_price"], "exit_price": p["exit_price"],
               "quantity": p["quantity"], "symbol": p["symbol"],
               "entry_timestamp": p["entry_timestamp"],
               "exit_timestamp": p["exit_timestamp"],
               "exit_reason": p["exit_reason"]} for p in closed]
    metrics = compute_metrics(trades)
    metrics["signals"] = None
    unrealised = 0.0
    unrealised_available = True
    for p in open_positions:
        latest = (latest_closes or {}).get(p["symbol"])
        if latest is None:
            unrealised_available = False
            continue
        unrealised += realised_pnl(p["direction"], p["quantity"],
                                   p["entry_price"], float(latest))
    return {
        "account": account,
        "open_positions": open_positions,
        "closed_positions": closed,
        "trade_history": trades,
        "metrics": metrics,
        "total_pnl": metrics["total_pnl"],
        "unrealised_pnl_estimate": round(unrealised, 6) if unrealised_available else None,
        "unrealised_note": "Estimate from the latest closed candle's close; "
                           "open positions do not change the balance until closed."
                           if unrealised_available else
                           "Latest closed prices unavailable, so no unrealised estimate is shown.",
        "equity_estimate": round(account["balance"] + unrealised, 6)
                           if unrealised_available else None,
        "assumptions": {
            "spread_note": "ASSUMPTION: spread/slippage recorded per position "
                           "are stated assumptions, never measured spread "
                           "(demo data has no bid/ask feed).",
            "risk_levels_note": "Stop-loss / take-profit are simulated risk "
                                "parameters set by the user, NOT levels "
                                "generated by the RED TEAM engine.",
        },
    }

"""SQLite storage: candles, signal history, settings.

The database is the single source the API reads from. Demo candles are
seeded once, on first start, and never overwritten with different data
mid-run, so repeated reads are consistent.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .demo_data import DATA_SOURCE, MARKETS, TIMEFRAMES, generate_candles
from .validation import validate_candles

logger = logging.getLogger("sportiq.db")

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "sportiq.db"
PAPER_STARTING_BALANCE = 10000.0
SEED_COUNT = 400

SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume INTEGER NOT NULL,
    PRIMARY KEY (symbol, timeframe, timestamp)
);
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    direction TEXT NOT NULL,
    confidence REAL NOT NULL,
    rule TEXT NOT NULL,
    data_source TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS backtests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    params TEXT NOT NULL,
    result TEXT NOT NULL,
    data_source TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_accounts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    starting_balance REAL NOT NULL,
    balance REAL NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL REFERENCES paper_accounts(id),
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    direction TEXT NOT NULL,
    quantity REAL NOT NULL,
    entry_price REAL NOT NULL,
    entry_close REAL NOT NULL,
    entry_timestamp TEXT NOT NULL,
    stop_loss REAL,
    take_profit REAL,
    spread REAL NOT NULL,
    slippage REAL NOT NULL,
    redteam_decision TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    exit_price REAL,
    exit_timestamp TEXT,
    exit_reason TEXT,
    realised_pnl REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (account_id, idempotency_key)
);
"""


def db_path() -> Path:
    return Path(os.environ.get("SPORTIQ_DB", DEFAULT_DB_PATH))


def connect(path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or db_path())
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def seed_if_empty(conn: sqlite3.Connection) -> None:
    count = conn.execute("SELECT COUNT(*) FROM candles").fetchone()[0]
    if count > 0:
        return
    logger.info("Seeding demo candles into %s", db_path())
    for market in MARKETS:
        for timeframe in TIMEFRAMES:
            candles = generate_candles(market["symbol"], timeframe, SEED_COUNT)
            errors = validate_candles(candles)
            if errors:
                raise RuntimeError(f"Generated candles failed validation: {errors[:3]}")
            conn.executemany(
                "INSERT OR IGNORE INTO candles VALUES (?,?,?,?,?,?,?,?)",
                [(market["symbol"], timeframe, c["timestamp"], c["open"], c["high"],
                  c["low"], c["close"], c["volume"]) for c in candles],
            )
    conn.execute(
        "INSERT OR IGNORE INTO settings VALUES (?, ?)",
        ("paper_balance", str(PAPER_STARTING_BALANCE)),
    )
    conn.execute("INSERT OR IGNORE INTO settings VALUES (?, ?)", ("data_source", DATA_SOURCE))
    conn.commit()
    logger.info("Seeded %d candles", conn.execute("SELECT COUNT(*) FROM candles").fetchone()[0])


def init_db(path: Path | None = None) -> sqlite3.Connection:
    conn = connect(path)
    seed_if_empty(conn)
    return conn


def get_candles(conn: sqlite3.Connection, symbol: str, timeframe: str, limit: int) -> list[dict]:
    rows = conn.execute(
        "SELECT timestamp, open, high, low, close, volume FROM candles"
        " WHERE symbol=? AND timeframe=? ORDER BY timestamp DESC LIMIT ?",
        (symbol, timeframe, limit),
    ).fetchall()
    candles = [dict(r) for r in reversed(rows)]
    return candles


def get_last_candle(conn: sqlite3.Connection, symbol: str, timeframe: str = "1m") -> dict | None:
    row = conn.execute(
        "SELECT timestamp, open, high, low, close, volume FROM candles"
        " WHERE symbol=? AND timeframe=? ORDER BY timestamp DESC LIMIT 1",
        (symbol, timeframe),
    ).fetchone()
    return dict(row) if row else None


def get_setting(conn: sqlite3.Connection, key: str, default: str = "") -> str:
    row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return row["value"] if row else default


def record_signal(conn: sqlite3.Connection, symbol: str, timeframe: str,
                  direction: str, confidence: float, rule: str,
                  detail: dict, now: datetime | None = None) -> bool:
    """Store a signal unless an identical one was recorded <60s ago.

    Returns True when a new row was inserted (duplicate prevention).
    """
    now = now or datetime.now(timezone.utc)
    last = conn.execute(
        "SELECT direction, created_at FROM signals WHERE symbol=? AND timeframe=?"
        " ORDER BY id DESC LIMIT 1", (symbol, timeframe)).fetchone()
    if last and last["direction"] == direction:
        last_ts = datetime.fromisoformat(last["created_at"].replace("Z", "+00:00"))
        if (now - last_ts).total_seconds() < 60:
            return False
    conn.execute(
        "INSERT INTO signals (symbol, timeframe, direction, confidence, rule,"
        " data_source, detail, created_at) VALUES (?,?,?,?,?,?,?,?)",
        (symbol, timeframe, direction, confidence, rule, DATA_SOURCE,
         json.dumps(detail), now.isoformat().replace("+00:00", "Z")),
    )
    conn.commit()
    return True


def get_signal_history(conn: sqlite3.Connection, symbol: str, limit: int = 50) -> list[dict]:
    rows = conn.execute(
        "SELECT symbol, timeframe, direction, confidence, rule, data_source,"
        " detail, created_at FROM signals WHERE symbol=? ORDER BY id DESC LIMIT ?",
        (symbol, limit),
    ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["detail"] = json.loads(item["detail"])
        out.append(item)
    return out

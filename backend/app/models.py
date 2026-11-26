"""Pydantic request/response schemas. No secrets, no credentials."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Candle(BaseModel):
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: int


class Market(BaseModel):
    symbol: str
    name: str
    category: str
    decimals: int
    last_price: float | None = None
    change_pct: float | None = None


class BacktestRequest(BaseModel):
    """Stage 4 backtest run request.

    Windows are ISO timestamps; when all four are omitted the stored
    candles are split chronologically 70% train / 30% test. Spread and
    slippage are stated ASSUMPTIONS in price units (demo data has no
    bid/ask feed). Stop-loss / take-profit are simulated risk
    parameters for this run (0 disables them), NOT RED TEAM levels.
    max_hold_bars 0 means unlimited holding within the window.
    """

    symbol: str = "USDJPY"
    timeframe: str = "1m"
    train_start: str | None = None
    train_end: str | None = None
    test_start: str | None = None
    test_end: str | None = None
    folds: int = Field(4, ge=1, le=8)
    spread: float = Field(0.02, ge=0)
    slippage: float = Field(0.01, ge=0)
    stop_loss: float = Field(0.50, ge=0)
    take_profit: float = Field(1.00, ge=0)
    max_hold_bars: int = Field(60, ge=0, le=500)
    size: float = Field(1000.0, gt=0)


class PaperAccountCreate(BaseModel):
    name: str | None = Field(None, max_length=80)
    starting_balance: float = Field(10000.0, gt=0, le=10_000_000)


class PaperPositionOpen(BaseModel):
    """Open a simulated position.

    ``direction`` must match the current RED TEAM decision (the server
    recomputes it and rejects mismatches). ``stop_loss`` /
    ``take_profit`` are optional simulated risk parameters set by the
    user, not RED TEAM levels. ``idempotency_key`` is required so a
    retried request cannot create a duplicate position.
    """

    account_id: int = Field(gt=0)
    symbol: str = "USDJPY"
    timeframe: str = "1m"
    direction: str
    quantity: float = Field(1000.0, gt=0, le=1_000_000)
    stop_loss: float | None = Field(None, gt=0)
    take_profit: float | None = Field(None, gt=0)
    spread: float = Field(0.02, ge=0)
    slippage: float = Field(0.01, ge=0)
    idempotency_key: str = Field(min_length=1, max_length=128)


class PaperPositionClose(BaseModel):
    reason: str = Field("manual", pattern="^(manual|stop_loss|take_profit)$")


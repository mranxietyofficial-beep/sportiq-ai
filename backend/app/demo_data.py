"""Market definitions and the DEMO MODE candle generator.

Every candle produced here is SYNTHETIC. It is labelled data_source="demo"
at every layer (database, API, UI) and must never be presented as real
market prices. The generator is seeded per symbol/timeframe so output is
reproducible for a given end time.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

import numpy as np

DATA_SOURCE = "demo"

TIMEFRAMES = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}

# symbol, display name, category, base price, decimals, typical 1m volatility
MARKETS = [
    {"symbol": "USDJPY", "name": "USD/JPY", "category": "Forex", "base_price": 155.20, "decimals": 3, "volatility": 0.00012},
    {"symbol": "EURUSD", "name": "EUR/USD", "category": "Forex", "base_price": 1.0840, "decimals": 5, "volatility": 0.00010},
    {"symbol": "BTCUSD", "name": "BTC/USD", "category": "Crypto", "base_price": 97400.0, "decimals": 1, "volatility": 0.00060},
    {"symbol": "XAUUSD", "name": "Gold (XAU/USD)", "category": "Commodities", "base_price": 2650.0, "decimals": 2, "volatility": 0.00025},
    {"symbol": "AAPL", "name": "Apple Inc. (AAPL)", "category": "Stocks", "base_price": 231.50, "decimals": 2, "volatility": 0.00030},
]

MARKET_BY_SYMBOL = {m["symbol"]: m for m in MARKETS}


def _seed_for(symbol: str, timeframe: str) -> int:
    digest = hashlib.sha256(f"sportiq-demo-v1:{symbol}:{timeframe}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def timeframe_minutes(timeframe: str) -> int:
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    return TIMEFRAMES[timeframe]


def generate_candles(symbol: str, timeframe: str, count: int = 400,
                     end: datetime | None = None) -> list[dict]:
    """Generate `count` synthetic OHLCV candles ending at `end` (UTC).

    Random walk with mild mean reversion and a slow volatility regime, so
    charts look realistic without ever being real market data.
    """
    market = MARKET_BY_SYMBOL.get(symbol)
    if market is None:
        raise ValueError(f"Unknown symbol: {symbol}")
    minutes = timeframe_minutes(timeframe)
    if end is None:
        end = datetime.now(timezone.utc)
    end = end.astimezone(timezone.utc).replace(second=0, microsecond=0)
    end = end - timedelta(minutes=end.minute % minutes)
    start = end - timedelta(minutes=minutes * (count - 1))

    rng = np.random.default_rng(_seed_for(symbol, timeframe))
    base = market["base_price"]
    vol = market["volatility"]
    # Slowly varying volatility regime (sine + noise), kept deterministic.
    regime = 0.7 + 0.6 * np.abs(np.sin(np.linspace(0, 3.1, count)))
    shocks = rng.normal(0.0, 1.0, count) * vol * regime
    mean_reversion = 0.02
    log_price = np.log(base)
    closes = []
    for shock in shocks:
        log_price += shock - mean_reversion * (log_price - np.log(base))
        closes.append(np.exp(log_price))
    closes = np.asarray(closes)

    candles: list[dict] = []
    prev_close = base
    for i, close in enumerate(closes):
        ts = start + timedelta(minutes=minutes * i)
        open_price = prev_close
        drift = float(close - open_price)
        high = max(open_price, float(close)) + abs(float(rng.normal(0, vol * base * 0.5)))
        low = min(open_price, float(close)) - abs(float(rng.normal(0, vol * base * 0.5)))
        volume = int(rng.integers(80, 900))
        candles.append({
            "timestamp": ts.isoformat().replace("+00:00", "Z"),
            "open": round(float(open_price), market["decimals"]),
            "high": round(float(high), market["decimals"]),
            "low": round(float(low), market["decimals"]),
            "close": round(float(close), market["decimals"]),
            "volume": volume,
        })
        prev_close = float(close)
    return candles

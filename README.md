# SPORTIQ AI

AI-assisted multi-market trading analytics platform. **Strict $0 budget:**
no paid APIs, no paid hosting, no keys, no credit card required.

**Stage 4 (current):** Backtesting + paper trading — the real RED TEAM
engine runs bar-by-bar over stored demo candles with chronological
train/test separation (no fitting — thresholds are fixed rules),
walk-forward folds, and stated spread/slippage assumptions; metrics
come only from actual simulated runs and no profitability is claimed.
Paper trading is simulated in SQLite: positions open only from RED
TEAM decisions, with user-set simulated stop-loss/take-profit risk
parameters, idempotent opens, and trade history from recorded trades
only. See [`docs/STAGE4_REPORT.md`](docs/STAGE4_REPORT.md).

> ⚠️ **DEMO MODE:** all prices in Stage 1 are synthetic, generated locally,
> and are labelled `data_source: "demo"` everywhere. They are NOT real market
> prices. Signals are computed by the RED TEAM rules engine (Stage 3) and
> are not trading advice. No accuracy or profitability
> is claimed. NO TRADE is a normal, safe outcome. No price levels are generated.

See [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) for the
full 6-stage plan and honest notes on what cannot be done for free
(real-time free USD/JPY 1m live data, news filter, spot-FX volume).

## Quick start

### Windows 11 (double-click)

Double-click **`start.bat`**. It creates a virtual environment, installs
dependencies, starts the backend on port 8000, installs frontend
dependencies on first run, and starts the frontend on port 5173.
Open <http://localhost:5173> in your browser.

### Linux / macOS

```bash
bash start.sh
```

Then open <http://localhost:5173>.

### Manual start

Backend (from the project root):

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Frontend (new terminal, from the project root):

```bash
cd frontend
npm install
npm run dev
```

Stop both with `Ctrl+C` in each terminal. When started with `start.sh`,
`Ctrl+C` in that terminal also stops the backgrounded backend; on Windows,
close the separate backend window as well.

### Android app (floating assistant)

The native Android app lives in [`android/`](android/) — see
[`android/README.md`](android/README.md) for build steps, permissions,
and setup. It talks to this same backend and RED TEAM engine over HTTP.

To let a real phone on the same Wi-Fi reach the backend, run the
backend exposed on the local network with the opt-in host flag
(default stays `127.0.0.1`, local machine only):

```bat
REM Windows, before running start.bat:
set SPORTIQ_HOST=0.0.0.0
```

```bash
# Linux/macOS, before running start.sh:
SPORTIQ_HOST=0.0.0.0 bash start.sh
```

Windows Firewall may ask to allow Python/uvicorn on the private
network — allow it for private networks only. Then set the laptop's
LAN address (e.g. `http://192.168.1.10:8000`) in the app's Settings.

## API (Stages 1–4)

All responses carry `data_source: "demo"` and a timestamp.

| Endpoint | Description |
|---|---|
| `GET /api/health` | Status, version, data source |
| `GET /api/markets` | Forex / Crypto / Stocks / Commodities list (USD/JPY first) |
| `GET /api/overview` | Last price + change per market, paper starting balance |
| `GET /api/candles?symbol=USDJPY&timeframe=1m&limit=300` | Validated OHLCV + gap detection |
| `GET /api/indicators?symbol=USDJPY&timeframe=1m` | Full Stage 2 indicator set + structure events + family votes (Stage 1 fields kept for compatibility). Volume outputs are proxies. |
| `GET /api/signal?symbol=USDJPY&timeframe=1m` | BUY / SELL / NO TRADE + RED TEAM explanations, confirmations with values, HTF alignment, risks (rule `redteam-v1`; Stage 1 response fields kept) |
| `GET /api/redteam?symbol=USDJPY&timeframe=1m` | Full step-by-step RED TEAM analysis: HTF, market conditions, gates, 4 confirmations, decision, explanation |
| `GET /api/signals/history?symbol=USDJPY` | Recorded signal history (duplicates suppressed) |
| `POST /api/backtest` | Run a backtest with the real RED TEAM engine (train/test windows, walk-forward folds, spread/slippage assumptions); stores the run and returns its id + metrics. No parameter is fitted on any window; spread/slippage are stated assumptions, never measured. |
| `GET /api/backtest/{id}` | Stored backtest result by run id |
| `GET /api/backtests` | Backtest run history (summaries) |
| `POST /api/paper/accounts` | Create a simulated paper account (virtual starting balance, default $10,000) |
| `GET /api/paper/accounts` | List paper accounts |
| `GET /api/paper/accounts/{id}` | Account summary: balance, open positions, trade history, metrics from recorded trades only |
| `POST /api/paper/accounts/{id}/reset` | Reset an account: remove all simulated positions/trades, restore starting balance |
| `POST /api/paper/positions` | Open a simulated position — only in the current RED TEAM decision's direction; requires an idempotency key; stop-loss/take-profit are optional user-set simulated risk parameters, not RED TEAM levels |
| `GET /api/paper/positions?account_id=…&status=open\|closed` | List paper positions |
| `POST /api/paper/positions/{id}/close` | Close a simulated position (manual at latest closed close, or at the stored stop-loss / take-profit level) |
| `GET /api/paper/trades?account_id=…` | Closed-trade history for an account |

Timeframes: `1m`, `5m`, `15m`, `1h`. Symbols: `USDJPY`, `EURUSD`,
`BTCUSD`, `XAUUSD`, `AAPL`.

## Tests

```bash
# from the project root, with the venv active
python -m pytest backend/tests -q
```

## Project layout

```
sportiq-ai/
  backend/app/      FastAPI app: main.py, database.py, demo_data.py,
                    indicators/ (trend, momentum, volatility, volume,
                    levels), structure.py, redteam.py (Stage 3 RED TEAM
                    engine), validation.py, models.py
  backend/tests/    pytest suite (validation, indicators, structure, API, redteam, backtest, paper)
  frontend/src/     React + Vite + Tailwind + Lightweight Charts
  docs/             IMPLEMENTATION_PLAN.md, STAGE1_REPORT.md, STAGE2_REPORT.md, STAGE3_REPORT.md
  start.sh / start.bat
```

## Rules that always apply

- No real-money trading or broker execution code — in any stage.
- No secrets in code. No broker passwords anywhere.
- No TradingView scraping or bypassing data-provider restrictions.
- No fake features: a panel that is not built yet says so, with no fake values.
- Stages are gated: no stage starts until the previous one is verified and approved.

## Next: Stage 4

Backtesting + paper trading (historical testing with no future leakage,
virtual positions persisted in SQLite). See the implementation plan.
Stage 4 starts only after owner approval.

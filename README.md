# KXBTC Trading Bot

[![Tests](https://github.com/mohamadtarabulsi/kxbtc-trading-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/mohamadtarabulsi/kxbtc-trading-bot/actions/workflows/tests.yml)

_Built March–April 2026. Published on GitHub in December 2026._

A Python trading and monitoring system for Kalshi's 15-minute Bitcoin contracts (KXBTC15M), with a maker bot, a signal scanner for manual trading, and an alternate immediate-or-cancel (IOC) strategy.

## What it does

- **Maker bot ([`maker_bot.py`](maker_bot.py)):** every 250 ms it compares a BTC price built from four exchanges with the strike of the current contract and Kalshi's live order book. When the active strategy's trend, volatility, timing and price rules line up, it posts a post-only limit order, reposts it as the bid moves, and holds a filled position to settlement.
- **Switchable strategies:** three entry strategies that all require the 1-, 3- and 5-minute BTC trends to line up: trend alignment with a volatility floor (the default), bid acceleration, and a variant with a wider timing window and bid range. Switch with `/strategy` in Telegram.
- **Scanner mode:** without `--auto`, the bot places no entries. It sends Telegram alerts for its entry rule and exit alerts for open positions, and you trade manually on Kalshi. `/auto on` turns on automatic entries.
- **Alternate IOC strategy ([`simple_bot.py`](simple_bot.py)):** a separate bot with its own entry, exit and settlement logic. It enters with immediate-or-cancel orders and exits with fill-or-kill orders.
- **Safety:** pre-trade checks in [`risk.py`](risk.py) (kill switch, daily loss limit, consecutive losses, position size), a 30-minute pause after 5 losses in a row, open-position recovery from Kalshi after a restart, and order cleanup scoped to the runner's `KALSHI_ORDER_PREFIX`.

## Architecture

[`price_feed.py`](price_feed.py) streams BTC trades from Coinbase, Kraken, Bitstamp and Gemini, loads one-minute candle history from Coinbase, and builds a BRTI proxy price from those exchanges, plus volatility measures. [`kalshi_ws.py`](kalshi_ws.py) keeps the order book for the current contract and reports fills and order updates. [`kalshi_client.py`](kalshi_client.py) signs REST requests with [`kalshi_auth.py`](kalshi_auth.py), rate-limits reads and writes, places and cancels orders, and pauses new orders if one cannot be confirmed. `maker_bot.py` runs the scan loop, applies the active strategy, checks `risk.py` before each order, and sends alerts and takes commands through Telegram. `simple_bot.py` reuses the REST client, price feed and risk checks.

[nexus-market-maker](https://github.com/mohamadtarabulsi/nexus-market-maker) is a separate maker strategy built on the same Kalshi client core.

```mermaid
flowchart LR
    EX["Coinbase, Kraken,<br/>Bitstamp, Gemini"] -->|BTC trades| PF["price_feed.py"]
    KWS["Kalshi WebSocket"] -->|order book, fills| WS["kalshi_ws.py"]
    PF --> MB["maker_bot.py<br/>scan loop"]
    WS --> MB
    MB -->|pre-trade checks| RK["risk.py"]
    MB -->|orders, balance, positions| KC["kalshi_client.py"]
    KC -->|signed REST| KAPI["Kalshi REST API"]
    MB <-->|alerts, commands| TG["Telegram"]
```

## Tech stack

- Python 3.11+ with asyncio
- aiohttp (REST calls), websockets (exchange and Kalshi streams), cryptography (Ed25519 or RSA-PSS request signing), numpy, python-telegram-bot, python-dotenv
- Kalshi Trade API v2 (REST and WebSocket), public BTC market data from Coinbase, Kraken, Bitstamp and Gemini, and the Telegram Bot API
- Sample systemd unit in [`deploy/`](deploy/maker-bot.service.example)
- pytest, pytest-asyncio and GitHub Actions

## Run it locally in paper mode

Use Python 3.11 or newer from the repository directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

There is no offline mode for the bot itself. Both paper options need a Kalshi API key and network access to Kalshi and the BTC exchanges. Generate one in your regular [Kalshi account](https://kalshi.com/account/profile). Set `KALSHI_API_KEY_ID` and `KALSHI_PRIVATE_KEY_PATH` in your local `.env`. The path points to your downloaded PEM file. Base64-encoded PEM is supported through `KALSHI_PRIVATE_KEY_B64`. Both Ed25519 and RSA work.

**Dry run.** This reads your balance, positions and live markets, logs the orders it would post and simulates fills instead of submitting them:

```sh
python maker_bot.py --dry-run --auto
```

**Kalshi demo exchange.** To trade with paper money, use the optional [Kalshi Demo environment](https://docs.kalshi.com/getting_started/demo_env): set `USE_DEMO=true`, supply a separate demo key, and run `python maker_bot.py --auto`. See [Kalshi's API key guide](https://docs.kalshi.com/getting_started/api_keys).

**Live trading and other modes.** `KALSHI_ENABLE_LIVE_TRADING` gates the production exchange only. Set `KALSHI_ENABLE_LIVE_TRADING=true` and run `python maker_bot.py --auto` to submit orders on your regular account. Run `python maker_bot.py` to start in manual scanning mode. `python simple_bot.py` runs the alternate IOC strategy. It has no dry-run flag, so try it on the demo exchange first. Use a separate account or subaccount when you run multiple strategies so their positions and balances stay independent.

Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` for optional alerts and commands. Use `/help`, `/scan`, `/strategy`, and `/auto on` to inspect the scanner, switch strategies, and turn on automatic entries. Use a distinct `KALSHI_ORDER_PREFIX` for each runner so order cleanup is scoped to that runner. If Kalshi cannot confirm an order after a timeout or server error, the bot pauses new orders and sends a Telegram alert. Check open orders and positions on Kalshi, then restart the bot.

Credentials stay in your local environment. The maker recovers open positions through Kalshi, and in-app session statistics reset on restart. Use your Kalshi account for trade history.

## Run the tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The test suite runs fully offline and needs no Kalshi account. Order error handling is tested against a local stand-in for the Kalshi REST API. WebSocket message parsing, order and stats tracking, the volatility and fee helpers in `maker_bot.py`, and `simple_bot.py`'s entry and settlement logic are tested with mocks and fixed data. The maker bot's switchable strategies, repricing and position sizing are written inline in the scan loop and order code and are not yet covered by unit tests. [GitHub Actions](.github/workflows/tests.yml) runs the suite on every push and pull request.

## What I'd do next

- Run a nightly paper-trading session against Kalshi's demo exchange in CI.
- Keep trade history and session P&L in SQLite so stats survive restarts.
- Look up an unconfirmed order by its client order ID and resume automatically instead of waiting for a restart.

## License

MIT licensed. See [LICENSE](LICENSE).

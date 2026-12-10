# KXBTC Trading Bot

KXBTC is a Kalshi trading and monitoring system for 15-minute Bitcoin contracts. It includes a maker bot, a scanner for manual trading signals, and an alternate immediate-or-cancel (IOC) strategy.

## Run the maker bot

Use Python 3.11 or newer from the repository directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Generate an API key in your regular [Kalshi account](https://kalshi.com/account/profile). Set `KALSHI_API_KEY_ID` and `KALSHI_PRIVATE_KEY_PATH` in your local `.env`. The path points to your downloaded PEM file. Base64-encoded PEM is supported through `KALSHI_PRIVATE_KEY_B64`. Both Ed25519 and RSA work.

```sh
python maker_bot.py --dry-run --auto
```

The dry run scans markets and simulates order placement when the strategy finds an entry. Set `KALSHI_ENABLE_LIVE_TRADING=true` and run `python maker_bot.py --auto` to submit orders on your regular account. Run `python maker_bot.py` to start in manual scanning mode. Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` for optional alerts and commands. Use `/help`, `/scan`, `/strategy`, and `/auto on` to inspect the scanner, switch strategies, and turn on automatic entries. Use a distinct `KALSHI_ORDER_PREFIX` for each runner so order cleanup is scoped to that runner. If Kalshi cannot confirm an order after a timeout or server error, the bot pauses new orders and sends a Telegram alert. Check open orders and positions on Kalshi, then restart the bot.

The maker combines a four-exchange BTC feed with Kalshi WebSocket quotes, trend and volatility filters, expiry and repricing logic, order and fill tracking, position recovery, and risk controls. `python simple_bot.py` runs the alternate IOC strategy, including its own entry, exit, and settlement logic. Use a separate account or subaccount when you run multiple strategies so their positions and balances stay independent.

To use the optional [Kalshi Demo environment](https://docs.kalshi.com/getting_started/demo_env), set `USE_DEMO=true` and supply a separate demo key. See [Kalshi's API key guide](https://docs.kalshi.com/getting_started/api_keys).

## Session data

The strategies use live market feeds. Credentials stay in your local environment. The maker recovers open positions through Kalshi, and in-app session statistics reset on restart. Use your Kalshi account for trade history. The repository includes the unit tests and a systemd example.

MIT licensed.

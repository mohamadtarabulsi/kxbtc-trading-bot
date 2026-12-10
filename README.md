# KXBTC Trading Bot

Watch a Kalshi 15-minute Bitcoin market and submit a limit buy when the selected outcome is offered at or below a price you set. Each run submits at most one immediate-or-cancel order. Any unfilled quantity is canceled by Kalshi.

## Install

Use Python 3.11 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Preview and trade

```sh
python trade.py --list
python trade.py --ticker YOUR_KXBTC15M_TICKER --side yes --max-price-cents 40 --contracts 1 --wait-seconds 0
```

These commands use Kalshi Demo. Preview requires no key. The second command checks the price once. Omit `--wait-seconds 0` to watch for up to 120 seconds, or set your own wait time.

To submit an order, generate a key in **your** [Kalshi Demo account](https://demo.kalshi.co/) and store the downloaded private key outside the repository. The bot supports Ed25519 and RSA keys.

```sh
export KALSHI_API_KEY_ID='your-demo-key-id'
export KALSHI_PRIVATE_KEY_PATH="$HOME/.config/kalshi/demo.pem"
python trade.py --ticker YOUR_KXBTC15M_TICKER --side yes --max-price-cents 40 --contracts 1 --execute
```

For production, use your production key and market ticker. Add both `--live` and `--execute` to place an order that can use real funds. `--live` by itself only previews production prices. Contract quantity and the order limit bound the premium for the run before fees. The example price is illustrative.

If a submission response is inconclusive, check the printed client order ID and your order history before starting another run.

## Market data and offline replay

```sh
python market_data.py
python market_data.py --list
python market_data.py --ticker YOUR_KXBTC15M_TICKER
python market_data.py --replay example_book.jsonl
```

The first command replays fictional order-book data. The list and ticker commands read public production data.

[Kalshi API keys](https://docs.kalshi.com/getting_started/api_keys) · [Demo environment](https://docs.kalshi.com/getting_started/demo_env) · [Order API](https://docs.kalshi.com/api-reference/orders/create-order-v2)

MIT licensed.

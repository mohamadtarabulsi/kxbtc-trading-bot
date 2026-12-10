# KXBTC Trading Bot

The public edition contains the market data portion of KXBTC. It discovers open 15-minute Bitcoin markets on Kalshi, reads both sides of an order book, and replays order book updates using exact decimal arithmetic.

## Quick start

Python 3.11 or newer. The example runs offline with fictional data.

```sh
python3 market_data.py
```

To fetch current public market data, run `python3 market_data.py --list`, then pass a ticker from the output to `python3 market_data.py --ticker TICKER`. Requests use [Kalshi's public market data API](https://docs.kalshi.com/getting_started/quick_start_market_data). The project includes no order submission.

The first line of a replay JSONL file contains a market ticker and an initial `orderbook_fp` snapshot. Each later line contains a side, a price, and a signed change in quantity. Run `python3 market_data.py --replay PATH` to inspect your own fixture.

MIT licensed.

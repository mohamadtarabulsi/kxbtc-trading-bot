# Lab: real data, backtests and your own model

The lab downloads settled KXBTC15M contracts and BTC prices from public market-data endpoints, replays them to show how a strategy in [`rules.toml`](../rules.toml) would have entered, and trains your own model on them. It needs no Kalshi account and never places orders. Downloading and backtesting use only the standard library; training, and backtesting a strategy that uses a model, need scikit-learn (`pip install -r requirements-ml.txt`).

Run it from the repository directory with Python 3.11 or newer:

```sh
python -m lab fetch --days 7        # download the last 7 days into data/
python -m lab backtest --all        # test every strategy in rules.toml
python -m lab train                 # train a model as model.toml describes
```

The backtester calls the same `rules.evaluate()` the bot uses, so a strategy means the same thing in both. A typical loop: edit `rules.toml` (or a copy), check it with `python rules.py`, then run `python -m lab backtest --all` and compare.

## Download data

```sh
python -m lab fetch --days 7
python -m lab fetch --start 2026-11-01 --end 2026-11-30
python -m lab fetch --days 3 --out other_data
```

`--start` and `--end` are UTC dates, and both days are included. Without `--end`, the range runs to now. Contracts are picked by their close time.

What it fetches:

- **Settled contracts** from Kalshi's market listing. Kalshi serves contracts settled before a cutoff date (`GET /historical/cutoff`) from separate `/historical/...` endpoints. The command asks for the cutoff and uses whichever endpoints the date range needs.
- **Kalshi 1-minute candles** for each contract: yes bid and yes ask (open, high, low, close) and the last trade. Recent contracts come in batches; older ones one at a time.
- **Coinbase BTC-USD 1-minute candles** for the whole range, plus `--lookback` minutes before the first contract (default 1500, the 25 hours of closes the bot keeps). The default strategy averages the 1-minute move over 1500 closes, so a shorter lookback changes that average for the first day of data; the backtest prints a note when it happens.

Requests are spaced at least 0.3 s apart. HTTP 429 and 5xx answers are retried with growing waits, and the command prints each retry. Running the same command again skips contracts that already have a price row for every minute and BTC chunks (5 hours each) that are already complete, so an interrupted download resumes where it stopped. A line cut off by an interrupted write is dropped. `--kalshi-url` points at another Kalshi API base URL; the default is `https://api.elections.kalshi.com/trade-api/v2`.

## The files

All timestamps are Unix seconds, UTC. In the two price files `ts` is the **end** of a one-minute period: the row with `ts = T` covers the minute that ends at `T`, and its close is the price at `T`. The files load into pandas, a spreadsheet or anything else that reads CSV. Empty cells mean the API gave no value.

`markets.csv`, one row per settled contract:

| column | meaning |
| --- | --- |
| `ticker` | Kalshi ticker, like `KXBTC15M-26DEC080345-45` |
| `open_ts`, `close_ts` | when the contract opened and closed (15 minutes apart) |
| `strike` | the price to beat, in dollars (`floor_strike`) |
| `expiration_value` | the settlement value Kalshi reported, in dollars |
| `result` | `yes` or `no` |

`market_prices.csv`, one row per contract per minute, prices in dollars:

| column | meaning |
| --- | --- |
| `ticker`, `ts` | contract and minute |
| `yes_bid`, `yes_ask` | best yes bid and ask at the end of the minute |
| `yes_bid_low`, `yes_bid_high` | lowest and highest yes bid during the minute |
| `yes_ask_low`, `yes_ask_high` | lowest and highest yes ask during the minute |
| `last_price` | last trade price in the minute |
| `volume` | traded volume in the minute, as Kalshi reports it |

The NO side's bid is `1 - yes_ask` and its ask is `1 - yes_bid`. A contract's book often starts empty, so in its first minute `yes_bid_low` can be 0 and `yes_ask_high` close to 1.

`btc_1m.csv`, one row per minute: `ts`, `open`, `high`, `low`, `close`, `volume` (BTC). Coinbase stamps a candle with the start of its minute; the file stores the end, so it lines up with `market_prices.csv`. Coinbase leaves out minutes without trades; the backtest carries the last close over gaps of up to five minutes.

`series.json` is Kalshi's record for the KXBTC15M series, including `fee_type` and `fee_multiplier`, which set the backtest's fee rates (see [Fees](#fees)).

## Backtest

```sh
python -m lab backtest                                  # the active strategy, maker fills
python -m lab backtest --all --fill taker
python -m lab backtest --strategy trend_wide_bid --start YYYY-MM-DD --end YYYY-MM-DD
python -m lab backtest --rules my_rules.toml --all --csv data/trades.csv
```

`--start` and `--end` are UTC days, both included; pick them inside the range you fetched.

Without `--rules` the backtest reads `$KXBTC_RULES` or `rules.toml`, like the bot, but it does not read `.env`. Without `--strategy` or `--all` it tests the active strategy.

For each contract, the backtest checks every whole minute from one minute after the open (14 minutes left) to one minute before the close (1 minute left). At each minute it builds the same snapshot the bot builds: the BTC price and recent 1-minute closes, the strike, the time left, the order book and up to six minutes of bid history for this contract. A strategy enters a contract at most once, at the first qualifying minute that fills, and holds to settlement. Kalshi's `result` decides the win.

For each strategy it prints the contracts seen, entries, wins and win rate, average entry price, fees, the total and per-entry result in dollars, the worst losing streak, and a table by UTC day. With `--fill maker` it also counts contracts where orders were posted but never filled, and post-only orders that Kalshi would have rejected (see below). `--csv` writes one row per trade: strategy, ticker, close and entry time, minutes left, side, BTC price, strike, entry price, contracts, fee, result, won and dollar result.

A strategy with `model` and `min_model_prob` gets the model's probability at each minute, computed from the same snapshot, and enters only at or above the threshold. Before it runs, the backtest prints the contracts each model was trained and tested on. It refuses to run, with exit code 2, if any contract in the backtest closes before the end of a model's training window: inside the window the model has already seen how those contracts settled, and before it the model was fitted on later data. It suggests a `--start` date after the window, and a strategy without a model that can still run on those dates. Contracts after the window, the model's own test window included, are a fair test. `--allow-overlap` runs it anyway and prints a warning that the results are not a fair test.

### Fill models

- `--fill taker` buys at our side's ask at that minute: the yes ask for YES, `1 - yes_bid` for NO.
- `--fill maker` (the default, as the bot posts post-only orders) posts at our side's bid, rounded to the cent as the bot does. The order fills at that price if our side's ask falls to it or lower within the next `--maker-wait` minutes (default 1) and before the close; for NO that means the yes bid rising to `1 - our price`. If it doesn't fill, the next qualifying minute posts again at the new bid, as the bot reposts while its rules hold.

KXBTC15M prices move in 1c steps from 10c to 90c and in 0.1c steps below 10c and above 90c (the market's `price_ranges`). A bid of 93.7c is posted at 94c, and if the ask is 93.8c that order would cross it. Kalshi rejects a post-only order that would cross, so the backtest posts nothing that minute and counts it under "post-only rejected"; the next qualifying minute tries again. The bot rounds the same way, so it meets the same rejections live.

`--contracts N` sizes each order (default 1).

### Fees

Kalshi's fee schedule uses a quadratic fee, rounded up to the next cent per order:

```
fee = round_up(rate × contracts × price × (1 − price))
```

Kalshi names each series' fee model in its `fee_type`, which `fetch` saves in `series.json` and prints. The backtest reads it from the data folder:

| `fee_type` | taker fills | maker fills |
| --- | --- | --- |
| `quadratic` | 0.07 | no fee |
| `quadratic_with_maker_fees` | 0.07 | 0.0175 |
| missing or anything else | 0.07 | 0.0175 (a cautious assumption) |

Both rates are multiplied by `fee_multiplier`. KXBTC15M reported `quadratic` with multiplier 1 when this was written. The backtest prints the rate it used and why; `--fee-rate` replaces it, and `--fee-rate 0` turns fees off. Check Kalshi's current fee schedule before relying on these rates.

## Train a model

```sh
python -m lab train                                   # reads model.toml
python -m lab train --config my_model.toml --name trend_gbm
python -m lab train --start YYYY-MM-DD --end YYYY-MM-DD
python -m lab train --list-features
```

[`model.toml`](../model.toml) says which data to use, which features, the minutes left at which each contract is sampled, the share of contracts held out for testing, and the model type and its scikit-learn parameters (`gradient_boosting` or `logistic_regression`). `--name`, `--data`, `--start` and `--end` override the file, and `--models-dir` changes where the model is saved (default `models/`).

**Rows.** Each contract gives one row per sample minute. A row describes the side in the money at that minute, which is the side the bot buys (YES when BTC is above the strike, NO otherwise), and its label is 1 if that side won by Kalshi's result. Features use only data up to that minute. A row is skipped when a feature cannot be computed, for example with less than 61 minutes of BTC history or no order book. A strategy asks its model at every minute of its `minutes_remaining` window, so sample the minutes your strategy trades in.

**Features** are small functions in [`features.py`](features.py), computed from the same snapshot the rules see: time left, distance from the strike, a random-walk probability, BTC trends and volatility, time of day, and the order book (our side's bid and ask, the spread, the market's mid, recent bid changes). `--list-features` prints them all. Signed features are positive when they favour our side. To add one, write a function in `features.py` with the `@feature` decorator and a one-line docstring; it can then be named in `model.toml`. If it looks back more than 60 minutes, raise `HISTORY_MINUTES` at the top of the file.

**Split.** Contracts are split whole and in time order: the earliest train the model, and the latest `test_fraction` of them test it. No contract has rows on both sides.

**Report.** On the test rows only, it prints the Brier score and log loss of the model and of three references: the base rate of the training rows, the random-walk probability, and the market's mid for our side. Lower is better, and a model is only worth using where it beats the market. It also prints a calibration table (how often our side won in each band of predicted probability) and the feature importances or coefficients.

**Files.** It saves `models/NAME.joblib`, the model trained on the training contracts, and `models/NAME.json` with the features, the config, the training and test windows, the scores, the calibration table, the scikit-learn version and the file's SHA-256. `models/` is ignored by git.

**Loading.** A `.joblib` file is a pickle, which can run code when it is loaded, so only load model files you trained yourself. Loading reads the `.json` file first, refuses a `.joblib` whose hash does not match it, prints a reminder, and notes when the scikit-learn version differs from the one it was trained with.

To use a model, add `model = "models/NAME.joblib"` (relative to the rules file) and `min_model_prob` to a strategy in `rules.toml`, then backtest it on later days. Train up to a day a couple of days before the last day you fetched, and backtest from the next day:

```sh
python -m lab train --end YYYY-MM-DD
python -m lab backtest --strategy trend_with_model --start YYYY-MM-DD
```

The bot computes the same features from its live state at each scan and skips the entry when the probability is below `min_model_prob`, or when a feature or the model fails. scikit-learn is only imported when a strategy uses a model, and the bot refuses to start or switch to such a strategy if scikit-learn or the model's files are missing.

## What it leaves out

This is a minute-resolution approximation of a bot that reacts every 250 ms. Read results with that in mind:

- **One order book per minute.** The bot sees every change; the backtest sees the candle close. Prices that appear and vanish within a minute are missed, and a strategy with a 0-15 minute window can't enter in the first minute.
- **Coinbase, not BRTI.** Kalshi sets the strike and settles on a 60-second average of CF Benchmarks' BRTI, an index built from several exchanges. The backtest picks YES or NO from the Coinbase close, which can differ noticeably from that average when BTC moves fast, so near the strike it can pick the other side from what the index showed. Settlement is exact, since it uses Kalshi's result.
- **Trends and the average move** use minute-aligned Coinbase closes, and the newest close is the price at that minute, so an `n`-minute trend covers exactly `n` minutes. The bot's live candles take Coinbase and Kraken trades on its own 60-second timer and its newest close is its last finished candle, so the same trend covers between `n` and `n + 1` minutes; its BTC price is a proxy built from four exchanges.
- **Maker fills ignore the queue.** Other orders at the same price may fill first, and the bot may cancel a resting order between minutes when a trend turns. Partial fills are not modelled.
- **Taker fills assume** the ask had enough size for the order.
- **No risk controls.** The bot's 30-minute pause after losses, the daily loss limit, the kill switch and position sizing are not applied.
- **Model features differ in the bot.** Trained and backtested features come from minute-aligned Coinbase closes and Kalshi's one-minute candles. The bot computes them from its own candles, its four-exchange BTC price and its per-second bid samples, so short-lookback features such as `trend_1m` cover a somewhat longer window live, as above.

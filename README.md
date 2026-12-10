# KXBTC Trading Bot

[![Tests](https://github.com/mohamadtarabulsi/kxbtc-trading-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/mohamadtarabulsi/kxbtc-trading-bot/actions/workflows/tests.yml)

_Built March–April 2026. Editable rules, the data lab and model training added in December 2026, when it was published on GitHub._

A Python trading and monitoring system for Kalshi's 15-minute Bitcoin contracts (KXBTC15M), with a maker bot, a signal scanner for manual trading, and an alternate immediate-or-cancel (IOC) strategy.

## What it does

- **Maker bot ([`maker_bot.py`](maker_bot.py)):** every 250 ms it compares a BTC price built from four exchanges with the strike of the current contract and Kalshi's live order book. When the active strategy's trend, volatility, timing and price rules line up, it posts a post-only limit order, reposts it as the bid moves, and holds a filled position to settlement.
- **Editable entry rules ([`rules.toml`](rules.toml)):** each strategy is a short list of conditions (minutes left, distance from the strike, BTC trend lookbacks, average 1-minute move, bid range, spread, a rising bid, and optionally a model you trained). Three ship with the repo, all requiring the 1-, 3- and 5-minute BTC trends to line up: trend alignment with a volatility floor (the default), bid acceleration, and trend alignment alone with a wider bid range. Switch with `/strategy` in Telegram. See [Change the rules](#change-the-rules).
- **Backtests on real data ([`lab/`](lab/README.md)):** `python -m lab fetch` downloads settled contracts, their 1-minute order-book candles and BTC prices from public endpoints into plain CSV files, and `python -m lab backtest` replays them through the same rule checks the bot uses. No Kalshi account is needed. See [Backtest rules on real data](#backtest-rules-on-real-data).
- **Train your own model:** `python -m lab train` turns the downloaded contracts into labelled rows, trains a scikit-learn classifier set up in [`model.toml`](model.toml), and scores it on later contracts against the market's own prices. A strategy can then require a minimum model probability. See [Train your own model](#train-your-own-model).
- **Scanner mode:** without `--auto`, the bot places no entries. It sends Telegram alerts for its entry rule and exit alerts for open positions, and you trade manually on Kalshi. `/auto on` turns on automatic entries.
- **Alternate IOC strategy ([`simple_bot.py`](simple_bot.py)):** a separate bot with its own entry, exit and settlement logic. It enters with immediate-or-cancel orders and exits with fill-or-kill orders.
- **Safety:** pre-trade checks in [`risk.py`](risk.py) (kill switch, daily loss limit, consecutive losses, position size), a 30-minute pause after 5 losses in a row, open-position recovery from Kalshi after a restart, and order cleanup scoped to the runner's `KALSHI_ORDER_PREFIX`.

## Architecture

[`price_feed.py`](price_feed.py) streams BTC trades from Coinbase, Kraken, Bitstamp and Gemini, loads one-minute candle history from Coinbase, and builds a BRTI proxy price from those exchanges, plus volatility measures. [`kalshi_ws.py`](kalshi_ws.py) keeps the order book for the current contract and reports fills and order updates. [`kalshi_client.py`](kalshi_client.py) signs REST requests with [`kalshi_auth.py`](kalshi_auth.py), rate-limits reads and writes, places and cancels orders, and pauses new orders if one cannot be confirmed. `maker_bot.py` runs the scan loop, checks the active strategy from `rules.toml` through [`rules.py`](rules.py), checks `risk.py` before each order, and sends alerts and takes commands through Telegram. `simple_bot.py` reuses the REST client, price feed and risk checks.

The [`lab/`](lab/README.md) package runs apart from the bots. `python -m lab fetch` saves public market data as CSV files, `backtest` replays them through `rules.py`, and `train` fits a model and saves it under `models/`. When a strategy names a model, `rules.py` loads it, and the bot and the backtest compute its features with [`lab/features.py`](lab/features.py).

[nexus-market-maker](https://github.com/mohamadtarabulsi/nexus-market-maker) is a separate maker strategy built on the same Kalshi client core.

```mermaid
flowchart LR
    subgraph bot ["Trading bot"]
        EX["Coinbase, Kraken,<br/>Bitstamp, Gemini"] -->|BTC trades| PF["price_feed.py"]
        KWS["Kalshi WebSocket"] -->|order book, fills| WS["kalshi_ws.py"]
        PF --> MB["maker_bot.py<br/>scan loop"]
        WS --> MB
        MB -->|pre-trade checks| RK["risk.py"]
        MB -->|orders, balance, positions| KC["kalshi_client.py"]
        KC -->|signed REST| KAPI["Kalshi REST API"]
        MB <-->|alerts, commands| TG["Telegram"]
    end
    RT["rules.toml"] --> RP["rules.py"]
    RP -->|entry checks| MB
    subgraph lab ["Lab (python -m lab)"]
        PUB["Kalshi and Coinbase<br/>public market data"] -->|fetch| CSV["data/*.csv"]
        CSV --> BT["backtest"]
        CSV --> TR["train"]
        TR --> MOD["models/NAME.joblib"]
    end
    RP -->|entry checks| BT
    MOD -->|model rule| RP
```

## Tech stack

- Python 3.11+ with asyncio
- aiohttp (REST calls), websockets (exchange and Kalshi streams), cryptography (Ed25519 or RSA-PSS request signing), numpy, python-telegram-bot, python-dotenv
- Kalshi Trade API v2 (REST and WebSocket), public BTC market data from Coinbase, Kraken, Bitstamp and Gemini, and the Telegram Bot API
- The standard library only for the rules, downloads and backtests; scikit-learn and joblib ([`requirements-ml.txt`](requirements-ml.txt)) only for training a model and for strategies that use one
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

Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` for optional alerts and commands. Use `/help` to list the commands, `/scan` to check the current contract against the active strategy, `/strategy` to switch strategies, `/rules` to show or reload the rules, and `/auto on` to turn on automatic entries. Use a distinct `KALSHI_ORDER_PREFIX` for each runner so order cleanup is scoped to that runner. If Kalshi cannot confirm an order after a timeout or server error, the bot pauses new orders and sends a Telegram alert. Check open orders and positions on Kalshi, then restart the bot.

Credentials stay in your local environment. The maker recovers open positions through Kalshi, and in-app session statistics reset on restart. Use your Kalshi account for trade history.

## Change the rules

The maker bot's entry strategies live in [`rules.toml`](rules.toml). Each `[strategies.<name>]` table is one strategy, and the bot posts an entry only when every condition of the active strategy holds. "Our side" is YES when BTC is above the strike and NO otherwise. Prices are in dollars, so `0.75` means 75c.

| key | the bot enters only when | units and default |
| --- | --- | --- |
| `description` | (text shown in Telegram) | default `""` |
| `minutes_remaining` | the minutes left on the contract are within `[low, high]` | minutes, 0 to 15; required |
| `bid_range` | the best bid for our side is within `[low, high]` | dollars, 0.01 to 0.99; required |
| `min_distance` | BTC is at least this far from the strike | dollars, 0 or more; default 0 |
| `min_avg_move` | the average absolute 1-minute BTC move is at least this | dollars, 0 or more; default 0 (off) |
| `avg_move_window` | (how many 1-minute closes that average uses) | whole closes, at least 3; default 1500, about 25 hours |
| `trends` | for each `n`, BTC has not moved against our side since the 1-minute close `n` minutes before the latest one | list of different whole minutes >= 1, like `[1, 3, 5]`; default `[]` (off) |
| `max_spread` | yes ask minus yes bid is at most this | dollars, 0 to 1; default 0.10 |
| `bid_rising_minutes` | our bid rose at least 1c in each of the last `n` minutes | whole minutes, 0 to 6; default 0 (off) |
| `model` | (a model file from `python -m lab train`, relative to the rules file) | path; optional, needs `requirements-ml.txt` |
| `min_model_prob` | the model's probability that our side wins is at least this | probability, above 0 and at most 1; set with `model` |

Strategy names use lowercase letters, digits and underscores. To add a strategy, change the `active = ...` line at the top of the file to `active = "my_rule"` and add a table at the end:

```toml
[strategies.my_rule]
description = "Trends agree, 2-6 minutes left, 70-90c"
minutes_remaining = [2, 6]
min_distance = 25
trends = [1, 3]
bid_range = [0.70, 0.90]
```

Check the file after editing it:

```sh
python rules.py
```

It lists each strategy's conditions, or prints one error that names the strategy and key to fix. The bot also refuses to start with an invalid file.

**Switch strategies** by changing `active`, or while the bot runs with `/strategy <name>` in Telegram. `/rules` shows the active strategy, and `/rules reload` reads the file again and keeps the old rules if the new file is invalid. A reload also makes the file's `active` strategy current again, replacing an earlier `/strategy` choice; the reply says so. `/scan` shows whether the current contract passes and lists any conditions that fail. `/cap` and `/mr` change the bid range and the maximum minutes left in memory only, until the next reload or restart.

**Use another file** by setting `KXBTC_RULES` to its path, in the environment or in `.env`. The lab commands read `KXBTC_RULES` from the environment but not from `.env`; give them `--rules` instead.

[`rules.py`](rules.py) is the one place these conditions are checked. The entry check, the re-check that cancels a resting order, `/scan` and the backtest all call it. While an order rests, the bot cancels it if BTC crosses the strike or the strategy's trends or average move stop holding, and reposts it as the bid moves within `bid_range`. A model condition is checked when the order is first posted, not on each repost.

## Backtest rules on real data

The [`lab/`](lab/README.md) package downloads real settled contracts and replays them through your rules. It uses only public market-data endpoints and the standard library, so it needs no API key:

```sh
python -m lab fetch --days 7
python -m lab backtest --all
python -m lab backtest --strategy my_rule --fill taker --csv data/trades.csv
python -m lab backtest --rules my_rules.toml --start YYYY-MM-DD --end YYYY-MM-DD
```

`--start` and `--end` pick UTC days, both included, inside the range you fetched.

`fetch` writes `data/markets.csv` (one row per contract, with Kalshi's result), `data/market_prices.csv` (each contract's 1-minute bid and ask) and `data/btc_1m.csv` (Coinbase 1-minute candles). Running it again resumes where it stopped.

`backtest` checks every whole minute of every contract with `rules.evaluate()`, enters at most once per contract and settles on Kalshi's result. For each strategy it prints the contracts seen, entries, wins, average entry price, fees, the dollar result per entry and in total, the worst losing streak and a table by day. `--csv` writes every trade.

- **Fill models.** `--fill maker`, the default because the bot posts post-only orders, posts at our side's bid rounded to the cent and counts a fill if our side's ask reaches that price within the next minute (`--maker-wait` sets the minutes). Below 10c and above 90c these contracts trade in 0.1c steps, so the rounded price can reach the ask; Kalshi rejects a post-only order that would cross, and the backtest counts that minute as a rejected post with no fill. `--fill taker` buys at our side's ask.
- **Fees.** Kalshi's quadratic fee, rounded up to the cent per order: `round_up(rate × contracts × price × (1 − price))`. The rates follow the series record that `fetch` saves: with `fee_type` `quadratic`, which KXBTC15M reported when this was written, taker fills pay rate 0.07 and maker fills pay nothing; with `quadratic_with_maker_fees`, maker fills pay 0.0175; `fee_multiplier` scales both. Without a record, or with another fee type, both rates apply. The backtest prints the rate it used and why. `--fee-rate` replaces it, and 0 turns fees off. Check Kalshi's current fee schedule before relying on these rates.
- **Limitations.** It is a minute-resolution approximation of a bot that reacts every 250 ms, so it sees one order book per minute and misses prices that come and go within a minute. It picks our side from Coinbase prices, while Kalshi sets the strike and settles on a 60-second average of CF Benchmarks' BRTI, an index built from several exchanges, so near the strike it can pick the other side from what the index showed; the result itself is Kalshi's. Maker fills ignore queue position and partial fills, taker fills assume the ask had enough size, and the bot's loss pause, daily loss limit and position sizing are not applied.

[lab/README.md](lab/README.md) lists the file columns and the rest of the details.

## Train your own model

Install the optional requirements, which add scikit-learn and joblib, then train on the data you fetched:

```sh
python -m pip install -r requirements-ml.txt
python -m lab train --list-features
python -m lab train --end YYYY-MM-DD
```

Pick an `--end` day a couple of days before the last day you fetched, so later contracts are left for a backtest.

[`model.toml`](model.toml) sets the features by name, the minutes left at which each contract is sampled (for example `[2, 4, 7, 10]`, inside the window of the strategy that will use the model), the share of contracts held out for testing, the dates, and the model type, `gradient_boosting` or `logistic_regression`, with its scikit-learn parameters. Command-line options override the name, data folder and dates. Each row describes the side in the money at the sample minute, which is the side the bot buys, and its label is 1 if that side won. Contracts are split whole and in time order, so every test contract closes after every training contract.

The report covers the held-out contracts only. It shows the Brier score and log loss of the model next to three references: the base rate of the training rows, a random-walk probability from recent volatility, and the market's own probability, the mid of our side's bid and ask. A model only adds something where it beats the market's mid. The report also prints a calibration table and the feature importances or coefficients. The model is saved as `models/NAME.joblib`, with `models/NAME.json` recording its features, config, training and test windows, scores and scikit-learn version.

**Use it in a rule.** Name the model in a strategy, and the bot enters only when the model's probability that our side wins is at least `min_model_prob`:

```toml
[strategies.trend_with_model]
description = "Trend alignment + my model"
minutes_remaining = [2, 10]
trends = [1, 3, 5]
bid_range = [0.55, 0.95]
model = "models/my_model.joblib"
min_model_prob = 0.9
```

The bot and the backtest compute the model's features from the same kind of snapshot with [`lab/features.py`](lab/features.py), so training, backtests and live trading run the same feature code. The live inputs differ: the bot uses its own 1-minute candles, its four-exchange BTC price and per-second bid samples instead of Coinbase and Kalshi minute candles. In training and backtests the newest 1-minute close is the price at that minute, so an `n`-minute trend covers exactly `n` minutes; in the bot the newest close is its last finished candle, so the same trend covers between `n` and `n + 1` minutes. Short-lookback features such as `trend_1m` therefore cover a somewhat longer window live than in training. scikit-learn is imported only when a strategy uses a model. The bot refuses to start with such a strategy, or to switch to it, if scikit-learn or the model's files are missing, and it skips the entry if a feature or the model fails.

**Leakage guard.** Backtest a model on contracts it was not trained on:

```sh
python -m lab backtest --strategy trend_with_model --start YYYY-MM-DD
```

Use a `--start` day after your training `--end`. If any contract in the backtest closes before the end of the model's training window, the backtest stops and suggests a later `--start`: inside the window the model has seen how those contracts settled, and before it the model was fitted on later data. Strategies without a model can still run on those dates with `--strategy`. `--allow-overlap` runs it anyway, with a warning that the results are not a fair test.

Model files are pickles, which can run code when they are loaded, so only load models you trained yourself. Loading reads the `.json` file first, refuses a model file whose SHA-256 does not match it, and prints that reminder.

## Run the tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The test suite runs fully offline and needs no Kalshi account. Order error handling is tested against a local stand-in for the Kalshi REST API. WebSocket message parsing, order and stats tracking, the volatility and fee helpers in `maker_bot.py`, and `simple_bot.py`'s entry and settlement logic are tested with mocks and fixed data. The rules loader and checks are tested in `tests/test_rules.py`. `tests/test_rules_equivalence.py` keeps a copy of the bot's earlier hard-coded entry code and checks that the three shipped strategies make the same entry and cancel decisions on thousands of seeded random market states and a set of edge cases. The lab's download, CSV loading and backtest code is tested in `tests/test_lab_*.py` against small recorded responses from Kalshi's and Coinbase's public endpoints in `tests/fixtures/lab/`, with no network access. Features, training, model files, the model condition in the bot and the backtest, and the leakage guard are tested on seeded synthetic contracts from `tests/lab_synthetic.py`. `tests/test_scan_rules.py` runs the bot's scan loop with stubbed feeds and checks which orders it posts, reposts and cancels. Position sizing is written inline in the order code and is not yet covered by unit tests.

With `requirements-dev.txt`, 387 tests pass and 13 are skipped: the ones that train or load a model need scikit-learn. To run all 400 (`requirements-ml.txt` also installs the dev requirements):

```sh
python -m pip install -r requirements-ml.txt
python -m pytest -q
```

[GitHub Actions](.github/workflows/tests.yml) runs the suite both ways on Python 3.11 and 3.13, on every push and pull request.

## What I'd do next

- Run a nightly paper-trading session against Kalshi's demo exchange in CI.
- Keep trade history and session P&L in SQLite so stats survive restarts.
- Look up an unconfirmed order by its client order ID and resume automatically instead of waiting for a restart.

## License

MIT licensed. See [LICENSE](LICENSE).

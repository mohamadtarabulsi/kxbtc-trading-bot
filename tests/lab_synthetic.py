"""Seeded synthetic contracts for offline tests of training and backtests.

Not real data and not a market model: BTC follows a driftless random walk,
each contract's strike is the BTC close at its open, the result is decided
by the close at its close time, and the Kalshi book sits around the
random-walk probability with a 2c spread. That is enough to exercise every
code path without the network. The same seed always gives the same data.
"""

import math
import random

from lab import data, features

START = 1_798_761_600   # 2027-01-01 00:00 UTC, an arbitrary fixed date
WARMUP = 90             # minutes of BTC before the first contract
SIGMA = 0.0007          # per-minute volatility of the walk


def make_dataset(contracts=96, seed=7, start=START):
    """A data.Dataset with `contracts` back-to-back 15-minute contracts."""
    rng = random.Random(seed)
    minutes = WARMUP + 15 * contracts
    log_price = math.log(60_000.0)
    closes = {}
    for k in range(minutes + 1):
        closes[start + 60 * k] = round(math.exp(log_price), 2)
        log_price += rng.gauss(0.0, SIGMA)

    markets, prices = [], {}
    for i in range(contracts):
        open_ts = start + 60 * WARMUP + 900 * i
        close_ts = open_ts + 900
        strike = closes[open_ts]
        final = closes[close_ts]
        market = data.Market(ticker=f"SYNTH15M-{close_ts}", open_ts=open_ts,
                             close_ts=close_ts, strike=strike, expiration_value=final,
                             result="yes" if final > strike else "no")
        markets.append(market)
        prices[market.ticker] = {
            ts: _minute(ts, closes[ts], strike, (close_ts - ts) / 60, rng)
            for ts in range(open_ts + 60, close_ts + 1, 60)
        }
    return data.Dataset(markets=markets, prices=prices, btc=data.BtcCloses(closes))


def _minute(ts, price, strike, minutes_left, rng):
    """A book around the random-walk chance that YES wins, with some noise."""
    if minutes_left > 0:
        z = math.log(price / strike) / (SIGMA * math.sqrt(minutes_left))
        p_yes = features.normal_cdf(z)
    else:
        p_yes = 1.0 if price > strike else 0.0
    mid = min(max(p_yes + rng.gauss(0.0, 0.03), 0.02), 0.98)
    yes_bid = round(mid - 0.01, 2)
    yes_ask = round(yes_bid + 0.02, 2)
    return data.MinutePrice(ts=ts, yes_bid=yes_bid, yes_ask=yes_ask,
                            yes_bid_low=round(yes_bid - 0.01, 2), yes_bid_high=yes_bid,
                            yes_ask_low=round(yes_ask - 0.01, 2), yes_ask_high=yes_ask,
                            last_price=yes_bid, volume=10.0)


def write_csv(dataset, folder):
    """Write `dataset` as the CSV files `python -m lab fetch` writes."""
    data.write_rows(folder / data.MARKETS_FILE, data.MARKET_COLUMNS,
                    [vars(m) for m in dataset.markets])
    data.write_rows(folder / data.PRICES_FILE, data.PRICE_COLUMNS,
                    [dict(vars(p), ticker=ticker)
                     for ticker, minutes in dataset.prices.items() for p in minutes.values()])
    first = dataset.btc.first_ts
    data.write_rows(folder / data.BTC_FILE, data.BTC_COLUMNS,
                    [{"ts": first + 60 * k, "close": dataset.btc.close_at(first + 60 * k)}
                     for k in range(len(dataset.btc))])

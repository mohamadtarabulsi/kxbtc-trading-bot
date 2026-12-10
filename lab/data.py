"""Load the CSV files written by `python -m lab fetch` and build per-minute
Snapshots that rules.evaluate() and the model features understand.

All timestamps are Unix seconds, UTC. In market_prices.csv and btc_1m.csv,
`ts` is the END of a one-minute period, so the row with ts = T describes the
minute that ends at T and its close is the price at T. The columns are
listed in lab/README.md.

BTC prices come from Coinbase BTC-USD. Kalshi sets the strike and settles
these contracts on a 60-second average of CF Benchmarks' BRTI, an index built
from several exchanges. A Coinbase close can differ noticeably from that
average, especially when BTC moves fast, so near the strike the side a
Coinbase price puts us on can differ from the settlement side.
"""

import csv
import io
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import rules

MARKETS_FILE = "markets.csv"
PRICES_FILE = "market_prices.csv"
BTC_FILE = "btc_1m.csv"
SERIES_FILE = "series.json"

MARKET_COLUMNS = ["ticker", "open_ts", "close_ts", "strike", "expiration_value", "result"]
PRICE_COLUMNS = ["ticker", "ts", "yes_bid", "yes_ask", "yes_bid_low", "yes_bid_high",
                 "yes_ask_low", "yes_ask_high", "last_price", "volume"]
BTC_COLUMNS = ["ts", "open", "high", "low", "close", "volume"]

BID_HISTORY_MINUTES = 6  # the bot keeps about 6.6 minutes of bid samples
MAX_FILL_MINUTES = 5     # longest gap in BTC data bridged with the last close


@dataclass(frozen=True)
class Market:
    """One settled contract."""

    ticker: str
    open_ts: int
    close_ts: int
    strike: float
    expiration_value: float | None  # settlement BRTI average, if Kalshi gave it
    result: str                     # "yes" or "no"


@dataclass(frozen=True)
class MinutePrice:
    """Kalshi's 1-minute candle for one contract, in dollars."""

    ts: int
    yes_bid: float | None       # closes, used as the order book at ts
    yes_ask: float | None
    yes_bid_low: float | None
    yes_bid_high: float | None
    yes_ask_low: float | None
    yes_ask_high: float | None
    last_price: float | None
    volume: float | None


class BtcCloses:
    """1-minute BTC closes on a regular minute grid.

    Gaps of up to MAX_FILL_MINUTES are filled with the last close. Longer
    gaps stay empty, and history() never reaches back across one.
    """

    def __init__(self, closes_by_ts):
        """`closes_by_ts` maps minute-end timestamps (multiples of 60) to closes."""
        ordered = sorted(closes_by_ts.items())
        self.first_ts = ordered[0][0] if ordered else 0
        self._grid = []
        previous = None
        for ts, close in ordered:
            if previous is not None:
                gap = (ts - previous) // 60 - 1
                fill = self._grid[-1] if gap <= MAX_FILL_MINUTES else None
                self._grid.extend([fill] * gap)
            self._grid.append(close)
            previous = ts

    def __len__(self):
        return len(self._grid)

    def _index(self, ts):
        index, offset = divmod(ts - self.first_ts, 60)
        if offset or index < 0 or index >= len(self._grid):
            return None
        return index

    def close_at(self, ts):
        """The close of the minute ending at `ts`, or None."""
        index = self._index(ts)
        return None if index is None else self._grid[index]

    def history(self, ts, count):
        """Up to `count` closes ending at `ts`, oldest first."""
        index = self._index(ts)
        if index is None or self._grid[index] is None:
            return []
        closes = self._grid[max(index - count + 1, 0):index + 1]
        if None in closes:
            gap = len(closes) - 1 - closes[::-1].index(None)
            closes = closes[gap + 1:]
        return closes


@dataclass
class Dataset:
    """Everything the backtest needs, loaded from one data folder."""

    markets: list[Market]
    prices: dict[str, dict[int, MinutePrice]]
    btc: BtcCloses


# ---------------------------------------------------------------------------
# CSV files
# ---------------------------------------------------------------------------

def _number(text):
    return float(text) if text not in ("", None) else None


def _cell(value):
    return "" if value is None else value


def read_rows(path):
    """Rows of a CSV file as dicts, or [] if the file does not exist.

    A last line without a newline was cut off mid-write and is ignored.
    """
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
    return list(csv.DictReader(io.StringIO(text, newline="")))


def write_rows(path, columns, rows):
    """Replace `path` with a CSV of `rows` (dicts), written atomically."""
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: _cell(row.get(key)) for key in columns} for row in rows)
    os.replace(temp, path)


def _drop_partial_line(path):
    """Cut a last line that has no newline (an interrupted write) off the file."""
    with path.open("rb+") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            return
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) == b"\n":
            return
        handle.seek(0)
        handle.truncate(handle.read().rfind(b"\n") + 1)


def append_rows(path, columns, rows):
    """Append `rows` to a CSV, writing the header first if the file is new.

    A cut-off last line left by an interrupted run is removed first.
    """
    path = Path(path)
    if path.exists():
        _drop_partial_line(path)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerows({key: _cell(row.get(key)) for key in columns} for row in rows)


def parse_day(text):
    """Midnight UTC of a YYYY-MM-DD date, as Unix seconds."""
    day = datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(day.timestamp())


def load_markets(path):
    """Markets from markets.csv, sorted by close time."""
    markets = [
        Market(ticker=row["ticker"], open_ts=int(row["open_ts"]),
               close_ts=int(row["close_ts"]), strike=float(row["strike"]),
               expiration_value=_number(row["expiration_value"]), result=row["result"])
        for row in read_rows(path)
    ]
    return sorted(markets, key=lambda m: (m.close_ts, m.ticker))


def load_market_prices(path):
    """{ticker: {ts: MinutePrice}} from market_prices.csv. Later rows win."""
    prices = {}
    for row in read_rows(path):
        minute = MinutePrice(ts=int(row["ts"]), **{
            key: _number(row[key]) for key in PRICE_COLUMNS[2:]})
        prices.setdefault(row["ticker"], {})[minute.ts] = minute
    return prices


def load_btc(path):
    """BtcCloses from btc_1m.csv. Later rows win."""
    return BtcCloses({int(row["ts"]): float(row["close"]) for row in read_rows(path)})


def load_series(data_dir):
    """Kalshi's series record from series.json, or None if it is missing or unreadable."""
    try:
        series = json.loads((Path(data_dir) / SERIES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return series if isinstance(series, dict) else None


def load(data_dir="data", start_ts=None, end_ts=None):
    """Load a data folder, keeping markets that close in [start_ts, end_ts)."""
    data_dir = Path(data_dir)
    if not (data_dir / MARKETS_FILE).exists():
        raise FileNotFoundError(f"{data_dir / MARKETS_FILE} not found; "
                                f"run `python -m lab fetch` first")
    markets = [m for m in load_markets(data_dir / MARKETS_FILE)
               if (start_ts is None or m.close_ts >= start_ts)
               and (end_ts is None or m.close_ts < end_ts)]
    return Dataset(markets=markets,
                   prices=load_market_prices(data_dir / PRICES_FILE),
                   btc=load_btc(data_dir / BTC_FILE))


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------

def entry_times(market):
    """The minute marks at which an entry is checked: one minute after the
    open (the first Kalshi candle) up to one minute before the close."""
    return range(market.open_ts + 60, market.close_ts, 60)


def bid_history(market, prices, ts):
    """(seconds_ago, yes_bid, no_bid) samples at whole minutes, oldest first.

    Covers up to BID_HISTORY_MINUTES back, within this contract only, and
    only minutes with both a yes bid and a yes ask, like the bot's samples.
    The NO bid is 1 - yes ask.
    """
    samples = []
    for minutes_ago in range(BID_HISTORY_MINUTES, -1, -1):
        at = ts - 60 * minutes_ago
        price = prices.get(at)
        if at <= market.open_ts or price is None:
            continue
        if price.yes_bid is None or price.yes_ask is None:
            continue
        samples.append((60 * minutes_ago, price.yes_bid, max(0.0, 1.0 - price.yes_ask)))
    return samples


def snapshot_at(data, market, ts, history=1500):
    """The Snapshot rules.evaluate() sees at minute mark `ts`, or None
    without a BTC close at `ts`.

    The BTC price is the Coinbase close at `ts` and closes_1m holds up to
    `history` closes ending at `ts`. The order book is Kalshi's candle close
    at `ts`; a minute without a candle has no book. The snapshot's time is
    `ts`, which the time-of-day model features use.
    """
    btc_price = data.btc.close_at(ts)
    if btc_price is None:
        return None
    prices = data.prices.get(market.ticker, {})
    price = prices.get(ts)
    return rules.snapshot_from_market(
        btc_price=btc_price,
        strike=market.strike,
        minutes_remaining=(market.close_ts - ts) / 60,
        closes_1m=data.btc.history(ts, history),
        yes_bid=price.yes_bid if price else None,
        yes_ask=price.yes_ask if price else None,
        bid_history=bid_history(market, prices, ts),
        ts=ts,
    )

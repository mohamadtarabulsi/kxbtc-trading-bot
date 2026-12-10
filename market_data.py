"""Read public Kalshi market data or replay an order book locally."""

from dataclasses import dataclass, field
from decimal import Decimal
import argparse
import json
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen

API = "https://external-api.kalshi.com/trade-api/v2"
SIDES = ("yes", "no")


def public_get(path, **params):
    query = "?" + urlencode(params) if params else ""
    with urlopen(API + path + query, timeout=15) as response:
        return json.load(response)


def active_markets(fetch=public_get):
    """Fetch open 15-minute Bitcoin market tickers, following cursor pages."""
    cursor = None
    used = set()
    while True:
        params = {"series_ticker": "KXBTC15M", "status": "open"}
        if cursor:
            params["cursor"] = cursor
        data = fetch("/markets", **params)
        yield from (entry["ticker"] for entry in data["markets"])
        cursor = data.get("cursor")
        if not cursor:
            return
        if cursor in used:
            raise ValueError("Kalshi repeated a market cursor.")
        used.add(cursor)


@dataclass
class OrderBook:
    ticker: str
    levels: dict = field(default_factory=lambda: {side: {} for side in SIDES})

    def load(self, snapshot):
        self.levels = {
            side: {
                Decimal(price): Decimal(quantity)
                for price, quantity in snapshot.get(f"{side}_dollars", [])
                if Decimal(quantity) > 0
            }
            for side in SIDES
        }

    def update(self, side, price, delta):
        price, delta = Decimal(price), Decimal(delta)
        levels = self.levels[side]
        quantity = levels.get(price, Decimal(0)) + delta
        if quantity > 0:
            levels[price] = quantity
        else:
            levels.pop(price, None)

    def best_quotes(self):
        """Derive asks from bids on the opposite side of the binary book."""
        yes, no = (max(self.levels[side], default=None) for side in SIDES)

        def as_text(value):
            return str(value) if value is not None else None
        return {
            "ticker": self.ticker,
            "yes_bid": as_text(yes),
            "yes_ask": as_text(1 - no if no is not None else None),
            "no_bid": as_text(no),
            "no_ask": as_text(1 - yes if yes is not None else None),
        }


def replay(path):
    with path.open(encoding="utf-8") as stream:
        first = json.loads(next(stream, "{}"))
        if "ticker" not in first or "orderbook_fp" not in first:
            raise ValueError("The first replay line must contain a ticker and a snapshot.")
        book = OrderBook(first["ticker"])
        book.load(first["orderbook_fp"])
        yield book.best_quotes()
        for line in stream:
            update = json.loads(line)
            book.update(update["side"], update["price"], update["delta"])
            yield book.best_quotes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--list", action="store_true", help="List open KXBTC15M markets")
    modes.add_argument("--ticker", help="Fetch a public market's order book")
    modes.add_argument("--replay", type=Path, help="Replay a JSONL order book")
    args = parser.parse_args()
    if args.list:
        for ticker in active_markets():
            print(ticker)
    elif args.ticker:
        book = OrderBook(args.ticker)
        payload = public_get(f"/markets/{quote(args.ticker, safe='')}/orderbook")
        book.load(payload["orderbook_fp"])
        print(json.dumps(book.best_quotes()))
    else:
        fixture = args.replay or Path(__file__).with_name("example_book.jsonl")
        for quotes in replay(fixture):
            print(json.dumps(quotes))


if __name__ == "__main__":
    main()

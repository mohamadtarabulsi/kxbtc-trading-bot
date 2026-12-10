"""Watch a Bitcoin market and place one limit order when your price is available."""

import argparse
import sys
import time
from decimal import Decimal, DecimalException
from uuid import uuid4

import httpx

from kalshi import ExchangeError, Kalshi, best_bid
from market_data import active_markets


def watch_and_trade(exchange, args):
    cap = Decimal(args.max_price_cents) / 100
    opposite = "no" if args.side == "yes" else "yes"
    deadline = time.monotonic() + args.wait_seconds

    while True:
        bid = best_bid(exchange.orderbook(args.ticker), opposite)
        if bid is not None and Decimal(0) < 1 - bid <= cap:
            print(f"Best {args.side.upper()} ask ${1 - bid:.4f}, limit ${cap:.2f}.", flush=True)
            if not args.execute:
                print("Preview only. Add --execute to submit this order.")
                return 0

            order_id = str(uuid4())
            print(f"Submitting once with client order ID {order_id}.", flush=True)
            side, price = ("bid", cap) if args.side == "yes" else ("ask", 1 - cap)
            try:
                result = exchange.place_order(args.ticker, side, price, args.contracts, order_id)
                print(f"Order {result['order_id']}: {result['fill_count']} contracts filled.")
            except (ExchangeError, KeyError) as exc:
                raise ExchangeError(
                    f"Could not confirm order {order_id}. Check Kalshi before rerunning."
                ) from exc
            return 0

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print("No quote met the price limit. No order was submitted.")
            return 0
        time.sleep(min(2, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="List open KXBTC15M market tickers")
    mode.add_argument("--ticker", help="KXBTC15M ticker to watch")
    parser.add_argument("--side", choices=("yes", "no"))
    parser.add_argument("--max-price-cents", type=int, help="Maximum price per contract before fees")
    parser.add_argument("--contracts", type=int, help="Maximum contracts for this run")
    parser.add_argument("--wait-seconds", type=int, default=120, help="Use 0 to check only once")
    parser.add_argument("--execute", action="store_true", help="Submit one order if the price matches")
    parser.add_argument("--live", action="store_true", help="Use production instead of Kalshi Demo")
    args = parser.parse_args()
    if args.list and args.execute:
        parser.error("--list does not submit orders")
    if args.ticker and (
        not args.ticker.startswith("KXBTC15M-") or args.side is None
        or args.max_price_cents not in range(1, 100)
        or args.contracts is None or args.contracts < 1 or args.wait_seconds < 0
    ):
        parser.error("Provide a KXBTC15M ticker, side, 1–99¢ limit, positive quantity and nonnegative wait.")

    try:
        with httpx.Client(timeout=10) as http:
            exchange = Kalshi(http, live=args.live, authenticated=args.execute)
            if args.list:
                for ticker in active_markets(exchange.get_public):
                    print(ticker)
            else:
                mode = "production" if args.live else "Kalshi Demo"
                premium = Decimal(args.contracts * args.max_price_cents) / 100
                print(f"{mode}. Maximum premium ${premium:.2f} before fees.", flush=True)
                return watch_and_trade(exchange, args)
    except (ExchangeError, DecimalException, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

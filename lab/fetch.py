"""Download settled KXBTC15M contracts and BTC prices as plain CSV files.

    python -m lab fetch --days 7
    python -m lab fetch --start 2026-11-01 --end 2026-11-30 --out data

Writes under --out (default data/):

    markets.csv        one row per settled contract
    market_prices.csv  one row per contract per minute (Kalshi 1-minute candles)
    btc_1m.csv         Coinbase BTC-USD 1-minute candles
    series.json        Kalshi's record for the series, including its fee type

Uses only public market-data endpoints, with no API key. Requests are spaced
out and retried with backoff on HTTP 429 and 5xx. Running the command again
skips contracts whose minutes are already on disk and 5-hour BTC chunks
that are already complete.
"""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone
from http.client import HTTPException
from pathlib import Path

from . import data

KALSHI_URL = "https://api.elections.kalshi.com/trade-api/v2"
COINBASE_URL = "https://api.exchange.coinbase.com"
SERIES = "KXBTC15M"

HELP = "download settled contracts and BTC prices"
DEFAULT_DAYS = 7
DEFAULT_LOOKBACK = 1500     # minutes of BTC before the first contract (the bot keeps 1500)
MAX_BATCH_CANDLES = 10000   # Kalshi's limit: contracts x minutes spanned, per batch request
BTC_CHUNK = 300             # minutes per Coinbase request (its maximum)
BTC_CHUNK_COMPLETE = 295    # a chunk with this many minutes on disk is not fetched again
MIN_INTERVAL = 0.4          # seconds between requests
MAX_BACKOFF = 60.0


class FetchError(RuntimeError):
    """A request that failed for good."""


class Http:
    """GET JSON with a minimum gap between requests and retries with backoff."""

    def __init__(self, min_interval=MIN_INTERVAL, attempts=10, log=None,
                 urlopen=urllib.request.urlopen, sleep=time.sleep, clock=time.monotonic):
        self.min_interval = min_interval
        self.attempts = attempts
        self.requests = 0
        self.retries = 0
        self._log = log
        self._urlopen = urlopen
        self._sleep = sleep
        self._clock = clock
        self._last = None

    def _wait_turn(self):
        if self._last is not None:
            wait = self._last + self.min_interval - self._clock()
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def get_json(self, url, params=None):
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        delay = 1.0
        for attempt in range(1, self.attempts + 1):
            self._wait_turn()
            self.requests += 1
            try:
                request = urllib.request.Request(
                    url, headers={"Accept": "application/json", "User-Agent": "kxbtc-lab"})
                with self._urlopen(request, timeout=30) as response:
                    body = response.read()
            except urllib.error.HTTPError as exc:
                if exc.code != 429 and exc.code < 500:
                    raise FetchError(f"GET {url}: HTTP {exc.code} {_body(exc)}") from None
                problem, wait = f"HTTP {exc.code}", _retry_after(exc) or delay
            except (urllib.error.URLError, HTTPException, TimeoutError, ConnectionError) as exc:
                problem, wait = str(exc) or type(exc).__name__, delay
            else:
                try:
                    return json.loads(body.decode("utf-8"))
                except ValueError:
                    raise FetchError(f"GET {url}: the answer is not JSON") from None
            if attempt == self.attempts:
                raise FetchError(f"GET {url}: {problem} after {attempt} tries")
            wait = min(wait, MAX_BACKOFF)
            self.retries += 1
            if self._log:
                self._log(f"  {problem}, retrying in {wait:.0f}s")
            self._sleep(wait)
            delay = min(delay * 2, MAX_BACKOFF)


def _body(error):
    try:
        return error.read(300).decode("utf-8", "replace")
    except Exception:
        return ""


def _retry_after(error):
    try:
        return float(error.headers.get("Retry-After"))
    except (AttributeError, TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Kalshi
# ---------------------------------------------------------------------------

def iso_to_ts(text):
    return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())


def ts_to_iso(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def market_record(raw):
    """A markets.csv row from one API market, or None if it did not settle yes/no."""
    if raw.get("result") not in ("yes", "no") or raw.get("floor_strike") is None:
        return None
    return {
        "ticker": raw["ticker"],
        "open_ts": iso_to_ts(raw["open_time"]),
        "close_ts": iso_to_ts(raw["close_time"]),
        "strike": float(raw["floor_strike"]),
        "expiration_value": raw.get("expiration_value") or "",
        "result": raw["result"],
    }


def _market_pages(http, url, params, stop=None):
    """Every market across a cursor-paginated listing."""
    cursor = ""
    while True:
        page = http.get_json(url, {**params, "cursor": cursor} if cursor else params)
        markets = page.get("markets") or []
        yield from markets
        cursor = page.get("cursor") or ""
        if not cursor or not markets or (stop and stop(markets)):
            return


def settled_cutoff(http, base):
    """Unix time before which settled markets are served by /historical."""
    try:
        cutoff = http.get_json(f"{base}/historical/cutoff").get("market_settled_ts")
    except FetchError:
        return 0
    return iso_to_ts(cutoff) if cutoff else 0


def list_markets(http, base, start_ts, end_ts, log=lambda _: None):
    """Settled markets closing in [start_ts, end_ts), from the live and
    historical listings as needed. Returns (records, cutoff)."""
    cutoff = settled_cutoff(http, base)
    found = {}
    if end_ts > cutoff:
        params = {"series_ticker": SERIES, "status": "settled", "limit": 1000,
                  "min_close_ts": start_ts, "max_close_ts": end_ts - 1}
        for raw in _market_pages(http, f"{base}/markets", params):
            found[raw["ticker"]] = raw
    if start_ts < cutoff:
        # The historical listing runs newest first and has no time filter,
        # so stop once a page reaches back past start_ts.
        def older_than_start(markets):
            oldest = min(iso_to_ts(m["close_time"]) for m in markets)
            log(f"markets: historical listing back to {ts_to_iso(oldest)}")
            return oldest < start_ts
        params = {"series_ticker": SERIES, "limit": 1000}
        for raw in _market_pages(http, f"{base}/historical/markets", params,
                                 stop=older_than_start):
            found.setdefault(raw["ticker"], raw)
    records = [market_record(raw) for raw in found.values()]
    records = [r for r in records if r and start_ts <= r["close_ts"] < end_ts]
    return sorted(records, key=lambda r: (r["close_ts"], r["ticker"])), cutoff


def _price(group, name):
    """A dollar price from a candle group. Live candles name fields
    'close_dollars'; historical ones name them 'close'."""
    if not group:
        return None
    value = group.get(f"{name}_dollars", group.get(name))
    return None if value in (None, "") else float(value)


def candle_record(ticker, candle):
    """A market_prices.csv row from one Kalshi candlestick."""
    bid = candle.get("yes_bid") or {}
    ask = candle.get("yes_ask") or {}
    volume = candle.get("volume_fp", candle.get("volume"))
    return {
        "ticker": ticker,
        "ts": int(candle["end_period_ts"]),
        "yes_bid": _price(bid, "close"),
        "yes_ask": _price(ask, "close"),
        "yes_bid_low": _price(bid, "low"),
        "yes_bid_high": _price(bid, "high"),
        "yes_ask_low": _price(ask, "low"),
        "yes_ask_high": _price(ask, "high"),
        "last_price": _price(candle.get("price"), "close"),
        "volume": None if volume in (None, "") else float(volume),
    }


def candle_batches(markets):
    """Split markets (sorted by close) into batches within MAX_BATCH_CANDLES."""
    batches = []
    for market in markets:
        batch = batches[-1] + [market] if batches else [market]
        span = (max(m["close_ts"] for m in batch) - min(m["open_ts"] for m in batch)) // 60
        if batches and len(batch) * (span + 1) <= MAX_BATCH_CANDLES:
            batches[-1] = batch
        else:
            batches.append([market])
    return batches


def live_candles(http, base, markets):
    """{ticker: candles} for several live markets in one request."""
    params = {"market_tickers": ",".join(m["ticker"] for m in markets),
              "start_ts": min(m["open_ts"] for m in markets),
              "end_ts": max(m["close_ts"] for m in markets),
              "period_interval": 1}
    page = http.get_json(f"{base}/markets/candlesticks", params)
    return {item["market_ticker"]: item.get("candlesticks") or []
            for item in page.get("markets") or []}


def historical_candles(http, base, market):
    """Candles for one market from the historical endpoint."""
    params = {"start_ts": market["open_ts"], "end_ts": market["close_ts"],
              "period_interval": 1}
    url = f"{base}/historical/markets/{urllib.parse.quote(market['ticker'])}/candlesticks"
    return http.get_json(url, params).get("candlesticks") or []


def _contract_rows(market, candles):
    rows = [candle_record(market["ticker"], c) for c in candles]
    return [r for r in rows if market["open_ts"] < r["ts"] <= market["close_ts"]]


def fetch_market_prices(http, base, markets, cutoff, path, log):
    """Append 1-minute prices for every market not already in `path`.

    A market counts as done once it has a row for every minute; one cut
    short by an interrupted run is fetched again (the loader keeps the
    later rows).
    """
    rows_on_disk = Counter(row["ticker"] for row in data.read_rows(path))
    done = {m["ticker"] for m in markets
            if rows_on_disk[m["ticker"]] >= (m["close_ts"] - m["open_ts"]) // 60}
    todo = [m for m in markets if m["ticker"] not in done]
    log(f"prices: {len(done)} contracts on disk, {len(todo)} to fetch")
    live = [m for m in todo if m["close_ts"] >= cutoff]
    old = [m for m in todo if m["close_ts"] < cutoff]
    count = empty = 0

    for batch in candle_batches(live):
        candles = live_candles(http, base, batch)
        rows = []
        for market in batch:
            found = _contract_rows(market, candles.get(market["ticker"], []))
            if not found:
                old.append(market)  # try the historical endpoint instead
                continue
            rows += found
            count += 1
        data.append_rows(path, data.PRICE_COLUMNS, rows)
        log(f"prices: {count}/{len(todo)} contracts")

    for market in old:
        try:
            rows = _contract_rows(market, historical_candles(http, base, market))
        except FetchError as exc:
            log(f"prices: skipped {market['ticker']}: {exc}")
            rows = []
        if rows:
            data.append_rows(path, data.PRICE_COLUMNS, rows)
            count += 1
        else:
            empty += 1
        if (count + empty) % 25 == 0:
            log(f"prices: {count}/{len(todo)} contracts")
    log(f"prices: done, {count} fetched, {empty} without candles")


# ---------------------------------------------------------------------------
# Coinbase
# ---------------------------------------------------------------------------

def btc_chunk(http, base, chunk_start, end_ts):
    """Coinbase 1-minute candles that start in [chunk_start, chunk_start + 300 min)
    and end by end_ts.

    Coinbase stamps a candle with the start of its minute; the rows use the
    end of the minute, like Kalshi. Coinbase leaves out minutes without
    trades, and pads ranges that reach past now with zero-volume rows,
    which are dropped.
    """
    last_start = min(chunk_start + (BTC_CHUNK - 1) * 60, end_ts - 60)
    params = {"granularity": 60, "start": ts_to_iso(chunk_start), "end": ts_to_iso(last_start)}
    candles = http.get_json(f"{base}/products/BTC-USD/candles", params)
    return [{"ts": int(c[0]) + 60, "open": c[3], "high": c[2], "low": c[1],
             "close": c[4], "volume": c[5]}
            for c in sorted(candles) if c[5] > 0 and int(c[0]) + 60 <= end_ts]


def fetch_btc(http, base, start_ts, end_ts, path, log):
    """Append BTC candles so minutes ending in [start_ts, end_ts] are covered.

    Requests are aligned to 300-minute chunks; a chunk that is already
    (nearly) complete on disk is skipped.
    """
    have = {int(row["ts"]) for row in data.read_rows(path)}
    size = BTC_CHUNK * 60
    per_chunk = Counter((ts - 60) // size * size for ts in have)
    chunks = range((start_ts - 60) // size * size, end_ts, size)
    todo = [c for c in chunks if per_chunk[c] < BTC_CHUNK_COMPLETE]
    log(f"btc: {len(chunks) - len(todo)} of {len(chunks)} chunks on disk")
    for n, chunk in enumerate(todo, 1):
        rows = [r for r in btc_chunk(http, base, chunk, end_ts) if r["ts"] not in have]
        data.append_rows(path, data.BTC_COLUMNS, rows)
        have.update(r["ts"] for r in rows)
        if n % 10 == 0 or n == len(todo):
            log(f"btc: {n}/{len(todo)} chunks")


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------

def fetch(out_dir, start_ts, end_ts, lookback=DEFAULT_LOOKBACK,
          kalshi_url=KALSHI_URL, coinbase_url=COINBASE_URL, http=None, log=print):
    """Download everything for markets closing in [start_ts, end_ts) into out_dir."""
    http = http or Http(log=log)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kalshi_url = kalshi_url.rstrip("/")

    series = http.get_json(f"{kalshi_url}/series/{SERIES}").get("series") or {}
    (out / data.SERIES_FILE).write_text(json.dumps(series, indent=1) + "\n", encoding="utf-8")
    log(f"series {SERIES}: fee_type={series.get('fee_type')} "
        f"fee_multiplier={series.get('fee_multiplier')}")

    markets, cutoff = list_markets(http, kalshi_url, start_ts, end_ts, log)
    known = {row["ticker"]: row for row in data.read_rows(out / data.MARKETS_FILE)}
    known.update((m["ticker"], m) for m in markets)
    merged = sorted(known.values(), key=lambda r: (int(r["close_ts"]), r["ticker"]))
    data.write_rows(out / data.MARKETS_FILE, data.MARKET_COLUMNS, merged)
    log(f"markets: {len(markets)} settled from {ts_to_iso(start_ts)} to {ts_to_iso(end_ts)} "
        f"({len(merged)} in {data.MARKETS_FILE})")
    if not markets:
        return

    fetch_btc(http, coinbase_url.rstrip("/"),
              min(m["open_ts"] for m in markets) - lookback * 60,
              max(m["close_ts"] for m in markets), out / data.BTC_FILE, log)
    fetch_market_prices(http, kalshi_url, markets, cutoff, out / data.PRICES_FILE, log)
    log(f"done: {http.requests} requests ({http.retries} retried), files in {out}")


def time_window(days=None, start=None, end=None, now=None):
    """(start_ts, end_ts) from --days or --start/--end. Both dates are
    included; the end is never later than now."""
    now = int(time.time() if now is None else now)
    if start:
        start_ts = data.parse_day(start)
        end_ts = data.parse_day(end) + 86400 if end else now
    else:
        end_ts = data.parse_day(end) + 86400 if end else now
        days = DEFAULT_DAYS if days is None else days
        start_ts = end_ts - int(timedelta(days=days).total_seconds())
    end_ts = min(end_ts, now)
    if start_ts >= end_ts:
        raise ValueError("the start must be before the end")
    return start_ts, end_ts


def add_arguments(parser):
    parser.add_argument("--days", type=float,
                        help=f"the last N days (default {DEFAULT_DAYS} without --start)")
    parser.add_argument("--start", metavar="YYYY-MM-DD", help="first UTC day")
    parser.add_argument("--end", metavar="YYYY-MM-DD", help="last UTC day (default: now)")
    parser.add_argument("--out", default="data", help="output folder (default data)")
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK, metavar="MIN",
                        help="minutes of BTC history before the first contract "
                             f"(default {DEFAULT_LOOKBACK}, what the bot keeps)")
    parser.add_argument("--kalshi-url", default=KALSHI_URL,
                        help=f"Kalshi API base URL (default {KALSHI_URL})")


def run(args):
    if args.days is not None and args.start:
        print("error: use --days or --start, not both")
        return 2
    try:
        start_ts, end_ts = time_window(args.days, args.start, args.end)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    try:
        fetch(args.out, start_ts, end_ts, lookback=args.lookback, kalshi_url=args.kalshi_url)
    except FetchError as exc:
        print(f"error: {exc}\nRun the same command again to resume.")
        return 1
    return 0

"""Helpers for the lab tests: recorded API responses and a fake HTTP layer.

The JSON files in tests/fixtures/lab/ are real responses from Kalshi's and
Coinbase's public market-data endpoints, recorded in December 2026 and
trimmed to the fields the lab reads:

    kalshi_markets_live.json        two settled contracts (2026-12-08 08:15-08:45 UTC)
    kalshi_candles_live.json        their 1-minute candles (batch endpoint)
    kalshi_markets_historical.json  one contract from before the historical cutoff
    kalshi_candles_historical.json  its candles (historical endpoint)
    coinbase_btc_*.json             BTC-USD 1-minute candles around those contracts
    kalshi_cutoff.json, kalshi_series.json
"""

import io
import json
import urllib.error
import urllib.parse
from datetime import datetime
from pathlib import Path

from lab import fetch

FIXTURES = Path(__file__).parent / "fixtures" / "lab"


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def http_error(url, code, headers=None):
    return urllib.error.HTTPError(url, code, "error", headers or {},
                                  io.BytesIO(b'{"error":{"code":"test"}}'))


class FakeApi:
    """A stand-in for urllib's urlopen that answers from the fixtures.

    `failures` maps a path ending, like "/markets/candlesticks", to HTTP
    status codes returned, in order, before the real answer.
    `live_page_size` splits the live market listing into cursor pages.
    """

    def __init__(self, failures=None, live_page_size=None):
        self.requests = []
        self.failures = {path: list(codes) for path, codes in (failures or {}).items()}
        self.live_page_size = live_page_size

    def __call__(self, request, timeout=None):
        url = urllib.parse.urlsplit(request.full_url)
        params = dict(urllib.parse.parse_qsl(url.query))
        self.requests.append((url.path, params))
        for ending, codes in self.failures.items():
            if url.path.endswith(ending) and codes:
                raise http_error(request.full_url, codes.pop(0))
        body = self.answer(url.path, params)
        if body is None:
            raise http_error(request.full_url, 404)
        return FakeResponse(json.dumps(body).encode("utf-8"))

    def paths(self, ending):
        """Query parameters of the requests whose path ends with `ending`.
        "/markets" does not match "/historical/markets"."""
        return [params for path, params in self.requests if path.endswith(ending)
                and ("historical" in ending or "/historical/" not in path)]

    def answer(self, path, params):
        if path.endswith("/historical/cutoff"):
            return fixture("kalshi_cutoff.json")
        if path.endswith("/series/KXBTC15M"):
            return fixture("kalshi_series.json")
        if path.endswith("/products/BTC-USD/candles"):
            return self._btc(params)
        if path.endswith("/markets/candlesticks"):
            return self._live_candles(params)
        if path.endswith("/candlesticks") and "/historical/markets/" in path:
            recorded = fixture("kalshi_candles_historical.json")
            if path.split("/")[-2] != recorded["ticker"]:
                return {"candlesticks": []}
            return recorded
        if path.endswith("/historical/markets"):
            return fixture("kalshi_markets_historical.json")
        if path.endswith("/markets"):
            return self._live_markets(params)
        return None

    def _live_markets(self, params):
        markets = [m for m in fixture("kalshi_markets_live.json")["markets"]
                   if int(params["min_close_ts"]) <= fetch.iso_to_ts(m["close_time"])
                   <= int(params["max_close_ts"])]
        if not self.live_page_size:
            return {"cursor": "", "markets": markets}
        start = int(params.get("cursor") or 0)
        end = start + self.live_page_size
        return {"cursor": str(end) if end < len(markets) else "", "markets": markets[start:end]}

    def _live_candles(self, params):
        wanted = params["market_tickers"].split(",")
        return {"markets": [m for m in fixture("kalshi_candles_live.json")["markets"]
                            if m["market_ticker"] in wanted]}

    def _btc(self, params):
        def ts(text):
            return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())
        rows = fixture("coinbase_btc_live.json") + fixture("coinbase_btc_historical.json")
        rows = [r for r in rows if ts(params["start"]) <= r[0] <= ts(params["end"])]
        return sorted(rows, reverse=True)


def quiet_http(api, **options):
    """An Http client for tests: no real waiting, sleeps recorded."""
    sleeps = []
    http = fetch.Http(min_interval=0, urlopen=api, sleep=sleeps.append, **options)
    return http, sleeps


def fetch_fixture_data(out_dir):
    """Fetch every recorded contract into out_dir with the fake API.

    Two runs, like a user fetching two date ranges into one folder:
    2026-12-08 (live endpoints) and 2026-10-01 (historical endpoints).
    Returns the FakeApi.
    """
    api = FakeApi()
    http, _ = quiet_http(api)
    for day in ("2026-12-08", "2026-10-01"):
        start = fetch.data.parse_day(day)
        fetch.fetch(out_dir, start, start + 86400, lookback=10, http=http, log=lambda _: None)
    return api

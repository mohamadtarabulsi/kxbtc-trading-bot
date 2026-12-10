"""Downloading contracts and prices (lab/fetch.py), against a fake HTTP layer."""

import json

import pytest

from lab import data, fetch
from tests.lab_helpers import (
    FakeApi,
    FakeResponse,
    fetch_fixture_data,
    fixture,
    http_error,
    quiet_http,
)

LIVE_DAY = data.parse_day("2026-12-08")
OLD_DAY = data.parse_day("2026-10-01")
CUTOFF = fetch.iso_to_ts(fixture("kalshi_cutoff.json")["market_settled_ts"])


def run_fetch(api, out_dir, start, end, lookback=10):
    http, sleeps = quiet_http(api)
    lines = []
    fetch.fetch(out_dir, start, end, lookback=lookback, http=http, log=lines.append)
    return lines, sleeps


# ---------------------------------------------------------------------------
# Http
# ---------------------------------------------------------------------------

def test_http_retries_429_and_5xx_with_backoff():
    api = FakeApi(failures={"/historical/cutoff": [429, 503, 429]})
    http, sleeps = quiet_http(api)
    assert http.get_json("https://x/historical/cutoff")["market_settled_ts"]
    assert sleeps == [1.0, 2.0, 4.0]
    assert http.requests == 4 and http.retries == 3


def test_http_honours_retry_after():
    calls = []

    def urlopen(request, timeout=None):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise http_error(request.full_url, 429, {"Retry-After": "7"})
        return FakeApi()(request)

    http, sleeps = quiet_http(urlopen)
    http.get_json("https://x/historical/cutoff")
    assert sleeps == [7.0]


def test_http_gives_up_after_its_attempts():
    api = FakeApi(failures={"/historical/cutoff": [429] * 10})
    http, sleeps = quiet_http(api, attempts=3)
    with pytest.raises(fetch.FetchError, match="HTTP 429 after 3 tries"):
        http.get_json("https://x/historical/cutoff")
    assert len(sleeps) == 2


def test_http_does_not_retry_client_errors():
    api = FakeApi()
    http, sleeps = quiet_http(api)
    with pytest.raises(fetch.FetchError, match="HTTP 404"):
        http.get_json("https://x/no/such/path")
    assert http.requests == 1 and sleeps == []


def test_http_retries_dropped_connections_and_rejects_non_json():
    calls = []

    def urlopen(request, timeout=None):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise ConnectionResetError("reset by peer")
        return FakeResponse(b"<html>maintenance</html>")

    http, sleeps = quiet_http(urlopen)
    with pytest.raises(fetch.FetchError, match="not JSON"):
        http.get_json("https://x/historical/cutoff")
    assert len(calls) == 2 and sleeps == [1.0]


def test_http_spaces_requests_out():
    now = [100.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    http = fetch.Http(min_interval=0.25, urlopen=FakeApi(), sleep=sleep, clock=lambda: now[0])
    for _ in range(3):
        http.get_json("https://x/historical/cutoff")
    assert sleeps == [0.25, 0.25]


def test_http_sends_query_parameters():
    api = FakeApi()
    http, _ = quiet_http(api)
    http.get_json("https://x/markets", {"min_close_ts": 1, "max_close_ts": 2, "series_ticker": "S"})
    assert api.requests[0][1] == {"min_close_ts": "1", "max_close_ts": "2", "series_ticker": "S"}


# ---------------------------------------------------------------------------
# Kalshi records
# ---------------------------------------------------------------------------

def test_market_record_from_recorded_market():
    raw = fixture("kalshi_markets_live.json")["markets"][0]
    assert fetch.market_record(raw) == {
        "ticker": "KXBTC15M-26DEC080345-45",
        "open_ts": fetch.iso_to_ts("2026-12-08T08:30:00Z"),
        "close_ts": fetch.iso_to_ts("2026-12-08T08:45:00Z"),
        "strike": 47399.06,
        "expiration_value": "47431.12",
        "result": "yes",
    }


@pytest.mark.parametrize("change", [{"result": ""}, {"result": "void"}, {"floor_strike": None}])
def test_market_record_skips_unsettled_or_strikeless(change):
    raw = dict(fixture("kalshi_markets_live.json")["markets"][0], **change)
    assert fetch.market_record(raw) is None


def test_candle_record_reads_live_and_historical_field_names():
    live = fixture("kalshi_candles_live.json")["markets"][0]["candlesticks"][0]
    old = fixture("kalshi_candles_historical.json")["candlesticks"][0]
    assert fetch.candle_record("A", live) == {
        "ticker": "A", "ts": 1796718660, "yes_bid": 0.53, "yes_ask": 0.54,
        "yes_bid_low": 0.0, "yes_bid_high": 0.58, "yes_ask_low": 0.43, "yes_ask_high": 0.999,
        "last_price": 0.54, "volume": 219071.73}
    assert fetch.candle_record("B", old) == {
        "ticker": "B", "ts": 1790869560, "yes_bid": 0.74, "yes_ask": 0.75,
        "yes_bid_low": 0.0, "yes_bid_high": 0.74, "yes_ask_low": 0.58, "yes_ask_high": 0.8,
        "last_price": 0.75, "volume": 139164.84}


def test_candle_record_keeps_missing_prices_empty():
    row = fetch.candle_record("A", {"end_period_ts": 60, "price": {"close_dollars": None}})
    assert row["yes_bid"] is None and row["last_price"] is None and row["volume"] is None


def test_candle_batches_stay_under_kalshis_limit():
    markets = [{"ticker": str(i), "open_ts": i * 900, "close_ts": (i + 1) * 900}
               for i in range(100)]
    batches = fetch.candle_batches(markets)
    assert [m for b in batches for m in b] == markets
    for batch in batches:
        span = (batch[-1]["close_ts"] - batch[0]["open_ts"]) // 60
        assert len(batch) * (span + 1) <= fetch.MAX_BATCH_CANDLES
    assert len(batches[0]) == 25


# ---------------------------------------------------------------------------
# Listing markets
# ---------------------------------------------------------------------------

def test_live_listing_follows_the_cursor():
    api = FakeApi(live_page_size=1)
    http, _ = quiet_http(api)
    markets, cutoff = fetch.list_markets(http, "https://k", LIVE_DAY, LIVE_DAY + 86400)
    assert [m["ticker"] for m in markets] == ["KXBTC15M-26DEC080330-30", "KXBTC15M-26DEC080345-45"]
    assert cutoff == CUTOFF
    pages = api.paths("/markets")
    assert [p.get("cursor") for p in pages] == [None, "1"]
    assert pages[0]["status"] == "settled" and pages[0]["series_ticker"] == "KXBTC15M"
    assert pages[0]["max_close_ts"] == str(LIVE_DAY + 86400 - 1)
    assert api.paths("/historical/markets") == []


def test_old_dates_use_the_historical_listing():
    api = FakeApi()
    http, _ = quiet_http(api)
    markets, _ = fetch.list_markets(http, "https://k", OLD_DAY, OLD_DAY + 86400)
    assert [m["ticker"] for m in markets] == ["KXBTC15M-26OCT011200-00"]
    assert api.paths("/markets") == []


def test_historical_listing_stops_once_past_the_start():
    def page(close_times, cursor):
        return {"cursor": cursor, "markets": [
            {"ticker": f"T{t}", "open_time": fetch.ts_to_iso(t - 900),
             "close_time": fetch.ts_to_iso(t), "floor_strike": 1.0, "result": "yes"}
            for t in close_times]}

    pages = {None: page([5000, 4100], "p2"), "p2": page([3200, 2300], "p3"),
             "p3": page([1400], "")}

    class Api(FakeApi):
        def answer(self, path, params):
            if path.endswith("/historical/markets"):
                return pages[params.get("cursor")]
            return super().answer(path, params)

    api = Api()
    http, _ = quiet_http(api)
    markets, _ = fetch.list_markets(http, "https://k", 3000, 4500)
    assert [m["ticker"] for m in markets] == ["T3200", "T4100"]
    assert len(api.paths("/historical/markets")) == 2


# ---------------------------------------------------------------------------
# The whole fetch
# ---------------------------------------------------------------------------

def test_fetch_writes_the_three_csv_files(tmp_path):
    fetch_fixture_data(tmp_path)
    markets = data.read_rows(tmp_path / data.MARKETS_FILE)
    assert [m["ticker"] for m in markets] == [
        "KXBTC15M-26OCT011200-00", "KXBTC15M-26DEC080330-30", "KXBTC15M-26DEC080345-45"]
    assert list(markets[0]) == data.MARKET_COLUMNS
    assert markets[1]["result"] == "no" and markets[2]["result"] == "yes"

    prices = data.read_rows(tmp_path / data.PRICES_FILE)
    per_ticker = {m["ticker"]: [p for p in prices if p["ticker"] == m["ticker"]] for m in markets}
    # 15 one-minute candles each; the batch's extra candle after the close is dropped
    assert {t: len(rows) for t, rows in per_ticker.items()} == {m["ticker"]: 15 for m in markets}
    for market in markets:
        stamps = [int(p["ts"]) for p in per_ticker[market["ticker"]]]
        assert stamps == list(range(int(market["open_ts"]) + 60, int(market["close_ts"]) + 1, 60))

    btc = data.read_rows(tmp_path / data.BTC_FILE)
    coinbase = fixture("coinbase_btc_live.json") + fixture("coinbase_btc_historical.json")
    by_start = {row[0]: row for row in coinbase}
    for row in btc:  # the CSV stamps the end of the minute
        assert float(row["close"]) == by_start[int(row["ts"]) - 60][4]
    assert len(btc) == len({row["ts"] for row in btc})

    series = json.loads((tmp_path / data.SERIES_FILE).read_text())
    assert series["fee_type"] == "quadratic"


def test_fetch_resumes_without_repeating_downloads(tmp_path):
    api = FakeApi()
    run_fetch(api, tmp_path, LIVE_DAY, LIVE_DAY + 86400)
    files = {name: (tmp_path / name).read_text()
             for name in (data.MARKETS_FILE, data.PRICES_FILE, data.BTC_FILE)}
    candle_requests = len(api.paths("/candlesticks"))

    lines, _ = run_fetch(api, tmp_path, LIVE_DAY, LIVE_DAY + 86400)
    assert len(api.paths("/candlesticks")) == candle_requests
    assert "prices: 2 contracts on disk, 0 to fetch" in lines
    for name, text in files.items():
        assert (tmp_path / name).read_text() == text, name


def test_fetch_completes_a_contract_cut_short_by_an_interrupted_run(tmp_path):
    api = FakeApi()
    run_fetch(api, tmp_path, LIVE_DAY, LIVE_DAY + 86400)
    path = tmp_path / data.PRICES_FILE
    complete = data.load_market_prices(path)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:-3]) + lines[-3][:10])   # 3 minutes lost, one line cut

    lines, _ = run_fetch(api, tmp_path, LIVE_DAY, LIVE_DAY + 86400)
    assert "prices: 1 contracts on disk, 1 to fetch" in lines
    assert data.load_market_prices(path) == complete


def test_fetch_retries_a_429_on_the_candle_batch(tmp_path):
    api = FakeApi(failures={"/markets/candlesticks": [429, 429]})
    lines, sleeps = run_fetch(api, tmp_path, LIVE_DAY, LIVE_DAY + 86400)
    assert sleeps == [1.0, 2.0]
    assert len(data.read_rows(tmp_path / data.PRICES_FILE)) == 30
    assert "prices: done, 2 fetched, 0 without candles" in lines


def test_live_markets_missing_from_the_batch_use_the_historical_endpoint(tmp_path):
    class Api(FakeApi):
        def _live_candles(self, params):
            return {"markets": []}

    api = Api()
    lines, _ = run_fetch(api, tmp_path, LIVE_DAY, LIVE_DAY + 86400)
    assert len(api.paths("/markets/candlesticks")) == 1
    assert len([p for p, _ in api.requests if "/historical/markets/" in p]) == 2
    assert "prices: done, 0 fetched, 2 without candles" in lines


def test_fetch_with_no_markets_writes_an_empty_list(tmp_path):
    api = FakeApi()
    lines, _ = run_fetch(api, tmp_path, LIVE_DAY + 86400, LIVE_DAY + 2 * 86400)
    assert data.read_rows(tmp_path / data.MARKETS_FILE) == []
    assert not (tmp_path / data.PRICES_FILE).exists()
    assert api.paths("/products/BTC-USD/candles") == []


# ---------------------------------------------------------------------------
# BTC chunks
# ---------------------------------------------------------------------------

BASE = 18000 * 55556   # a Unix time on a 300-minute boundary
NOW = BASE + 86400


class SyntheticCoinbase(FakeApi):
    """Coinbase answers for any range: one candle per minute, newest first,
    padded with zero-volume rows from NOW on, as Coinbase does."""

    def answer(self, path, params):
        start = fetch.iso_to_ts(params["start"])
        end = fetch.iso_to_ts(params["end"])
        return [[t, 1.0, 3.0, 2.0, 2.5, 0 if t >= NOW else 1.5]
                for t in range(end, start - 1, -60)]


def test_btc_chunks_already_on_disk_are_skipped(tmp_path):
    api = SyntheticCoinbase()
    http, _ = quiet_http(api)
    path = tmp_path / data.BTC_FILE
    start, end = BASE + 60, BASE + 12 * 3600
    fetch.fetch_btc(http, "https://c", start, end, path, log=lambda _: None)
    assert len(api.requests) == 3  # 12 hours in 300-minute chunks
    assert [int(r["ts"]) for r in data.read_rows(path)] == list(range(start, end + 1, 60))

    lines = []
    fetch.fetch_btc(http, "https://c", start, end, path, log=lines.append)
    # the last chunk stops part-way, at `end`, so only it is fetched again
    assert len(api.requests) == 4
    assert lines[0] == "btc: 2 of 3 chunks on disk"
    assert [int(r["ts"]) for r in data.read_rows(path)] == list(range(start, end + 1, 60))


def test_btc_rows_never_reach_past_the_end_or_carry_zero_volume():
    api = SyntheticCoinbase()
    http, _ = quiet_http(api)
    end = NOW + 600
    rows = fetch.btc_chunk(http, "https://c", NOW - 3600, end)
    assert max(r["ts"] for r in rows) == NOW
    assert all(r["volume"] > 0 for r in rows)
    assert fetch.iso_to_ts(api.requests[0][1]["end"]) == end - 60


# ---------------------------------------------------------------------------
# Dates and the command line
# ---------------------------------------------------------------------------

def test_time_window_from_days_and_dates():
    now = data.parse_day("2026-12-10") + 3600
    assert fetch.time_window(days=2, now=now) == (now - 2 * 86400, now)
    assert fetch.time_window(start="2026-12-01", end="2026-12-02", now=now) == (
        data.parse_day("2026-12-01"), data.parse_day("2026-12-03"))
    assert fetch.time_window(start="2026-12-09", now=now) == (data.parse_day("2026-12-09"), now)
    assert fetch.time_window(start="2026-12-09", end="2026-12-31", now=now)[1] == now
    with pytest.raises(ValueError):
        fetch.time_window(start="2026-12-11", now=now)
    with pytest.raises(ValueError):
        fetch.time_window(days=0, now=now)


def test_fetch_command_rejects_days_with_start(capsys):
    from lab.__main__ import main
    assert main(["fetch", "--days", "2", "--start", "2026-12-01"]) == 2
    assert "not both" in capsys.readouterr().out

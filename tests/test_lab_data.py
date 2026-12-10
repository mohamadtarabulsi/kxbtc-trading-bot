"""Loading the lab's CSV files and building Snapshots (lab/data.py)."""

import pytest

from lab import data
from tests.lab_helpers import fetch_fixture_data, fixture

T0 = 1_800_000_000 - 1_800_000_000 % 900   # a quarter-hour boundary


def market(open_ts=T0, strike=100.0, result="yes", ticker="TEST-1"):
    return data.Market(ticker=ticker, open_ts=open_ts, close_ts=open_ts + 900,
                       strike=strike, expiration_value=None, result=result)


def minute(ts, yes_bid, yes_ask):
    return data.MinutePrice(ts=ts, yes_bid=yes_bid, yes_ask=yes_ask, yes_bid_low=yes_bid,
                            yes_bid_high=yes_bid, yes_ask_low=yes_ask, yes_ask_high=yes_ask,
                            last_price=None, volume=None)


# ---------------------------------------------------------------------------
# CSV files
# ---------------------------------------------------------------------------

def test_csv_round_trip(tmp_path):
    markets = [{"ticker": "B", "open_ts": T0 + 900, "close_ts": T0 + 1800, "strike": 101.5,
                "expiration_value": "", "result": "no"},
               {"ticker": "A", "open_ts": T0, "close_ts": T0 + 900, "strike": 100.25,
                "expiration_value": "101.5", "result": "yes"}]
    data.write_rows(tmp_path / data.MARKETS_FILE, data.MARKET_COLUMNS, markets)
    prices = [{"ticker": "A", "ts": T0 + 60, "yes_bid": 0.41, "yes_ask": 0.43, "yes_bid_low": 0.0,
               "yes_bid_high": 0.5, "yes_ask_low": 0.4, "yes_ask_high": 0.999,
               "last_price": None, "volume": 12.5}]
    data.append_rows(tmp_path / data.PRICES_FILE, data.PRICE_COLUMNS, prices)
    data.append_rows(tmp_path / data.PRICES_FILE, data.PRICE_COLUMNS,
                     [dict(prices[0], ts=T0 + 120, yes_bid=None)])
    data.append_rows(tmp_path / data.BTC_FILE, data.BTC_COLUMNS,
                     [{"ts": T0 + 60 * i, "open": 1, "high": 2, "low": 0.5, "close": 100 + i,
                       "volume": 3} for i in range(3)])

    loaded = data.load(tmp_path)
    assert loaded.markets == [
        data.Market("A", T0, T0 + 900, 100.25, 101.5, "yes"),
        data.Market("B", T0 + 900, T0 + 1800, 101.5, None, "no")]
    assert loaded.prices["A"][T0 + 60] == data.MinutePrice(
        T0 + 60, 0.41, 0.43, 0.0, 0.5, 0.4, 0.999, None, 12.5)
    assert loaded.prices["A"][T0 + 120].yes_bid is None
    assert [loaded.btc.close_at(T0 + 60 * i) for i in range(3)] == [100.0, 101.0, 102.0]
    header = (tmp_path / data.PRICES_FILE).read_text().splitlines()[0]
    assert header == ",".join(data.PRICE_COLUMNS)
    assert (tmp_path / data.PRICES_FILE).read_text().count("ticker") == 1


def test_a_cut_off_last_line_is_ignored_and_then_replaced(tmp_path):
    path = tmp_path / data.BTC_FILE
    rows = [{"ts": T0 + 60 * i, "close": 100 + i} for i in range(3)]
    data.append_rows(path, data.BTC_COLUMNS, rows)
    path.write_bytes(path.read_bytes()[:-6])   # an interrupted write: the last row lost "102,\r\n"
    assert [row["close"] for row in data.read_rows(path)] == ["100", "101"]

    data.append_rows(path, data.BTC_COLUMNS, [{"ts": T0 + 180, "close": 103}])
    assert [row["close"] for row in data.read_rows(path)] == ["100", "101", "103"]
    assert path.read_bytes().endswith(b"\r\n")


def test_series_record(tmp_path):
    assert data.load_series(tmp_path) is None
    (tmp_path / data.SERIES_FILE).write_text('{"fee_type": "quadratic"}')
    assert data.load_series(tmp_path) == {"fee_type": "quadratic"}
    (tmp_path / data.SERIES_FILE).write_text("{oops")
    assert data.load_series(tmp_path) is None


def test_load_keeps_markets_in_the_date_range(tmp_path):
    rows = [{"ticker": str(i), "open_ts": T0 + 900 * i, "close_ts": T0 + 900 * (i + 1),
             "strike": 1, "expiration_value": "", "result": "yes"} for i in range(4)]
    data.write_rows(tmp_path / data.MARKETS_FILE, data.MARKET_COLUMNS, rows)
    loaded = data.load(tmp_path, start_ts=T0 + 1800, end_ts=T0 + 3600)
    assert [m.ticker for m in loaded.markets] == ["1", "2"]


def test_load_without_data_says_to_fetch(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m lab fetch"):
        data.load(tmp_path / "nothing")


def test_parse_day():
    assert data.parse_day("1970-01-02") == 86400
    with pytest.raises(ValueError):
        data.parse_day("12/01/2026")


# ---------------------------------------------------------------------------
# BTC closes
# ---------------------------------------------------------------------------

def test_btc_history_is_oldest_first_and_bounded():
    btc = data.BtcCloses({T0 + 60 * i: float(i) for i in range(10)})
    assert btc.history(T0 + 540, 4) == [6.0, 7.0, 8.0, 9.0]
    assert btc.history(T0 + 120, 100) == [0.0, 1.0, 2.0]
    assert btc.history(T0 + 600, 3) == [] and btc.close_at(T0 + 600) is None
    assert btc.close_at(T0 + 30) is None and btc.close_at(T0 - 60) is None


def test_btc_short_gaps_carry_the_last_close():
    closes = {T0: 1.0, T0 + 60: 2.0, T0 + 60 * 4: 5.0}
    btc = data.BtcCloses(closes)
    assert btc.history(T0 + 240, 10) == [1.0, 2.0, 2.0, 2.0, 5.0]


def test_btc_history_stops_at_a_long_gap():
    gap = data.MAX_FILL_MINUTES + 1
    closes = {T0: 1.0, T0 + 60: 2.0, T0 + 60 * (gap + 2): 9.0, T0 + 60 * (gap + 3): 10.0}
    btc = data.BtcCloses(closes)
    assert btc.close_at(T0 + 120) is None
    assert btc.history(T0 + 60 * (gap + 3), 100) == [9.0, 10.0]
    assert len(btc) == gap + 4


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------

def test_entry_times_run_from_one_minute_after_open_to_one_before_close():
    times = list(data.entry_times(market()))
    assert times[0] == T0 + 60 and times[-1] == T0 + 840 and len(times) == 14


def test_bid_history_uses_this_contract_and_whole_minutes():
    m = market()
    prices = {T0 + 60 * k: minute(T0 + 60 * k, 0.40 + k / 100, 0.42 + k / 100)
              for k in range(1, 10)}
    prices[T0 + 300] = minute(T0 + 300, None, 0.5)   # no bid: skipped
    history = data.bid_history(m, prices, T0 + 420)
    assert [h[0] for h in history] == [360, 300, 240, 180, 60, 0]
    seconds, yes_bid, no_bid = history[-1]
    assert yes_bid == pytest.approx(0.47) and no_bid == pytest.approx(1 - 0.49)
    # nothing from before the open, at most six minutes back
    assert [h[0] for h in data.bid_history(m, prices, T0 + 120)] == [60, 0]
    assert [h[0] for h in data.bid_history(m, prices, T0 + 540)][0] == 360


def test_snapshot_at_uses_the_minute_close_and_our_side():
    m = market(strike=105.0)
    btc = data.BtcCloses({T0 + 60 * i: 100.0 + i for i in range(-5, 16)})
    prices = {T0 + 600: minute(T0 + 600, 0.70, 0.73)}
    dataset = data.Dataset(markets=[m], prices={m.ticker: prices}, btc=btc)

    snap = data.snapshot_at(dataset, m, T0 + 600, history=4)
    assert snap.side == "yes" and snap.btc_price == 110.0 and snap.distance == 5.0
    assert snap.minutes_remaining == 5.0
    assert snap.closes_1m == [107.0, 108.0, 109.0, 110.0]
    assert snap.bid == 0.70 and (snap.yes_bid, snap.yes_ask) == (0.70, 0.73)

    below = data.snapshot_at(dataset, m, T0 + 120, history=4)
    assert below.side == "no" and below.bid is None and below.yes_bid is None

    assert data.snapshot_at(dataset, m, T0 + 60 * 20) is None  # no BTC close


def test_snapshots_from_recorded_data_line_up(tmp_path):
    """BTC, strike and order book in a Snapshot come from the same minute."""
    fetch_fixture_data(tmp_path)
    dataset = data.load(tmp_path)
    coinbase = {row[0]: row[4] for row in fixture("coinbase_btc_live.json")}
    candles = {c["end_period_ts"]: c for m in fixture("kalshi_candles_live.json")["markets"]
               if m["market_ticker"] == "KXBTC15M-26DEC080345-45" for c in m["candlesticks"]}

    m = next(m for m in dataset.markets if m.ticker == "KXBTC15M-26DEC080345-45")
    for ts in data.entry_times(m):
        snap = data.snapshot_at(dataset, m, ts, history=5)
        assert snap.btc_price == coinbase[ts - 60]   # Coinbase stamps the minute's start
        assert snap.yes_bid == float(candles[ts]["yes_bid"]["close_dollars"])
        assert snap.yes_ask == float(candles[ts]["yes_ask"]["close_dollars"])
        assert snap.side == ("yes" if snap.btc_price > 47399.06 else "no")
        assert snap.closes_1m[-1] == snap.btc_price and len(snap.closes_1m) == 5

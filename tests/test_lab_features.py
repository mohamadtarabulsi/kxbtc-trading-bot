"""Model features computed from a rules.Snapshot (lab/features.py)."""

import math
from datetime import datetime, timezone

import pytest

import rules
from lab import data, features
from tests.lab_synthetic import make_dataset

MONDAY_1330 = datetime(2026, 12, 7, 13, 30, tzinfo=timezone.utc).timestamp()


def snap(side="yes", price=100.5, strike=100.0, closes=None, yes_bid=0.80, yes_ask=0.82,
         history=(), minutes=4.0, ts=MONDAY_1330):
    """A snapshot built the way the bot and the backtest build theirs."""
    closes = [100.0 + 0.1 * k for k in range(61)] if closes is None else closes
    if side == "no":
        strike = price + abs(price - strike)
    return rules.snapshot_from_market(btc_price=price, strike=strike, minutes_remaining=minutes,
                                      closes_1m=closes, yes_bid=yes_bid, yes_ask=yes_ask,
                                      bid_history=history, ts=ts)


def value(name, s):
    return features.FEATURES[name](s)


def test_every_feature_is_registered_and_described():
    assert len(features.FEATURES) >= 20
    for name, function in features.FEATURES.items():
        assert function.__name__ == name
        assert features.describe(name).endswith(".")


def test_check_names_rejects_unknown_features():
    features.check_names(["distance", "market_prob"])
    with pytest.raises(features.FeatureError, match="unknown feature.*nope"):
        features.check_names(["distance", "nope"])


def test_compute_keeps_order_and_needs_every_value():
    s = snap()
    assert features.compute(["distance", "minutes_remaining"], s) == [0.5, 4.0]
    assert features.compute(["distance", "bid"], snap(yes_bid=None)) is None


def test_distance_features():
    s = snap(price=60_010.0, strike=60_000.0, closes=[60_000.0] * 61)
    assert value("distance", s) == 10.0
    assert value("distance_bps", s) == pytest.approx(10000 * 10 / 60_010)


def test_trends_are_positive_toward_our_side():
    closes = [100.0] * 50 + [101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0,
                             109.0, 110.0, 111.0]
    up = snap(price=111.0, strike=100.0, closes=closes)
    assert value("trend_1m", up) == 1.0
    assert value("trend_5m", up) == 5.0
    assert value("trend_15m", up) == 11.0
    down = snap(side="no", price=111.0, strike=112.0, closes=closes)
    assert down.side == "no"
    assert value("trend_1m", down) == -1.0
    assert value("trend_60m", down) == -11.0
    assert value("trend_60m", snap(closes=closes[1:])) is None   # needs 61 closes


def test_moves_and_volatility():
    closes = [100.0, 101.0] * 31   # 62 closes, every move is $1
    s = snap(price=101.0, closes=closes)
    assert value("avg_move_15m", s) == 1.0
    assert value("avg_move_60m", s) == 1.0
    assert value("move_ratio_15_60", s) == 1.0
    assert value("volatility_15m", s) == pytest.approx(math.log(101 / 100))
    assert value("move_ratio_15_60", snap(closes=[100.0] * 61)) == 1.0
    assert value("volatility_60m", snap(closes=[100.0] * 60)) is None


def test_random_walk_probability():
    flat = [100.0, 100.1] * 31
    sigma = value("volatility_60m", snap(closes=flat))
    s = snap(price=101.0, strike=100.0, closes=flat, minutes=4.0)
    z = math.log(101.0 / 100.0) / (sigma * 2.0)
    assert value("z_score", s) == pytest.approx(z)
    assert value("random_walk_prob", s) == pytest.approx(0.5 * (1 + math.erf(z / math.sqrt(2))))
    at_strike = snap(price=100.0, strike=100.0, closes=flat)
    assert value("random_walk_prob", at_strike) == 0.5
    calm = snap(price=101.0, strike=100.0, closes=[100.0] * 61)   # no volatility at all
    assert value("random_walk_prob", calm) == pytest.approx(1.0)


def test_range_position_and_strike_crossings():
    closes = [90.0] * 30 + [110.0] * 30
    assert value("range_position_60m", snap(price=105.0, strike=100.0, closes=closes)) == 0.75
    assert value("range_position_60m", snap(side="no", price=95.0, strike=100.0,
                                            closes=closes)) == pytest.approx(0.75)
    zigzag = [99.0, 101.0] * 8   # 16 closes, 15 crossings of 100
    assert value("strike_crossings_15m", snap(price=101.0, strike=100.0, closes=zigzag)) == 15
    assert value("strike_crossings_15m", snap(closes=[100.0] * 15)) is None


def test_time_of_day():
    s = snap(ts=MONDAY_1330)
    assert value("hour_sin", s) == pytest.approx(math.sin(2 * math.pi * 13.5 / 24))
    assert value("hour_cos", s) == pytest.approx(math.cos(2 * math.pi * 13.5 / 24))
    assert value("weekend", s) == 0
    assert value("weekend", snap(ts=MONDAY_1330 - 86400)) == 1   # Sunday
    assert value("hour_sin", snap(ts=None)) is None


def test_book_features_for_each_side():
    yes = snap(yes_bid=0.80, yes_ask=0.83)
    assert (value("bid", yes), value("ask", yes)) == (0.80, 0.83)
    assert value("spread", yes) == pytest.approx(0.03)
    assert value("market_prob", yes) == pytest.approx(0.815)
    no = snap(side="no", yes_bid=0.10, yes_ask=0.12)
    assert value("bid", no) == pytest.approx(0.88)
    assert value("ask", no) == pytest.approx(0.90)
    assert value("market_prob", no) == pytest.approx(0.89)
    assert value("market_prob", snap(yes_ask=None)) is None


def test_bid_changes_from_bid_history():
    history = [(180, 0.70, 0.29), (120, 0.72, 0.27), (60, 0.75, 0.24), (0, 0.80, 0.19)]
    s = snap(history=history)
    assert value("bid_change_1m", s) == pytest.approx(0.05)
    assert value("bid_change_3m", s) == pytest.approx(0.10)
    no = snap(side="no", history=history)
    assert value("bid_change_1m", no) == pytest.approx(-0.05)
    assert value("bid_change_3m", snap(history=history[1:])) is None
    assert value("bid_change_1m", snap(history=[])) is None


def test_features_only_use_data_up_to_the_snapshot():
    """Changing BTC and prices after a minute does not change its features."""
    ds = make_dataset(contracts=8)
    market = ds.markets[5]
    ts = market.close_ts - 7 * 60
    names = list(features.FEATURES)
    before = features.compute(names, data.snapshot_at(ds, market, ts, history=1500))

    grid = range(ds.btc.first_ts, ds.btc.first_ts + 60 * len(ds.btc), 60)
    closes = {t: ds.btc.close_at(t) * (1.05 if t > ts else 1) for t in grid}
    other = data.MinutePrice(0, 0.5, 0.6, 0.5, 0.5, 0.6, 0.6, None, None)
    prices = {ticker: {t: (p if t <= ts else other) for t, p in minutes.items()}
              for ticker, minutes in ds.prices.items()}
    changed = data.Dataset(markets=ds.markets, prices=prices, btc=data.BtcCloses(closes))
    after = features.compute(names, data.snapshot_at(changed, market, ts, history=1500))
    assert before is not None and after == before

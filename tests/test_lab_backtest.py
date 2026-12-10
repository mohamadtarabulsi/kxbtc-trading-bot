"""Backtesting rules on settled contracts (lab/backtest.py).

Most tests build small contracts by hand, so every entry, fill and result
is known in advance. The last ones run on the recorded real responses.
"""

import csv

import pytest

import rules
from lab import backtest, data
from lab.__main__ import main
from tests.lab_helpers import fetch_fixture_data, fixture

T0 = 1_800_000_000 - 1_800_000_000 % 86400   # midnight UTC
STRIKE = 100.0

SIMPLE = """
active = "simple"

[strategies.simple]
minutes_remaining = [1, 14]
bid_range = [0.60, 0.90]
"""


def strategy(text=SIMPLE, name=None):
    loaded = rules.parse_rules(text)
    return loaded.strategies[name or loaded.active]


def book(yes_bid, yes_ask, yes_ask_low=None, yes_bid_high=None):
    """Book values for one minute; the lows and highs default to the closes."""
    return (yes_bid, yes_ask,
            yes_ask if yes_ask_low is None else yes_ask_low,
            yes_bid if yes_bid_high is None else yes_bid_high)


def contract(index, result, books, btc=110.0, start=T0):
    """A contract, its minute prices and BTC closes.

    `books` maps minutes after the open (1-15) to book() tuples. BTC is
    `btc` from 10 minutes before the open to the close, or {minute: price}
    for those minutes.
    """
    open_ts = start + 900 * index
    market = data.Market(ticker=f"TEST-{start}-{index}", open_ts=open_ts,
                         close_ts=open_ts + 900, strike=STRIKE, expiration_value=None,
                         result=result)
    prices = {}
    for k, (bid, ask, ask_low, bid_high) in books.items():
        ts = open_ts + 60 * k
        prices[ts] = data.MinutePrice(ts, bid, ask, bid, bid_high, ask_low, ask, None, None)
    closes = {open_ts + 60 * k: btc[k] if isinstance(btc, dict) else btc
              for k in range(-10, 16)}
    return market, prices, closes


def dataset(*contracts):
    markets, prices, closes = [], {}, {}
    for market, minute_prices, btc in contracts:
        markets.append(market)
        prices[market.ticker] = minute_prices
        closes.update(btc)
    return data.Dataset(markets=markets, prices=prices, btc=data.BtcCloses(closes))


def run(ds, strategies=None, **options):
    strategies = strategies or [strategy()]
    reports = backtest.run_backtest(ds, strategies, **options)
    return reports if len(strategies) > 1 else reports[strategies[0].name]


# ---------------------------------------------------------------------------
# Fees and prices
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rate, contracts, price, fee", [
    (0.07, 1, 0.50, 0.02),      # 1.75c rounds up
    (0.07, 100, 0.50, 1.75),
    (0.07, 4, 0.50, 0.07),      # exactly 7c, no float creep to 8c
    (0.07, 10, 0.72, 0.15),     # 14.112c
    (0.0175, 1, 0.90, 0.01),
    (0.0175, 100, 0.90, 0.16),  # 15.75c
    (0, 5, 0.50, 0.0),
])
def test_kalshi_fee_rounds_up_to_the_cent(rate, contracts, price, fee):
    assert backtest.kalshi_fee(rate, contracts, price) == fee


@pytest.mark.parametrize("series, taker, maker, why", [
    ({"fee_type": "quadratic", "fee_multiplier": 1}, 0.07, 0.0, "taker fills only"),
    ({"fee_type": "quadratic_with_maker_fees", "fee_multiplier": 1}, 0.07, 0.0175,
     "taker and maker fills"),
    ({"fee_type": "quadratic_with_maker_fees", "fee_multiplier": 2}, 0.14, 0.035,
     "fee_multiplier 2"),
    ({"fee_type": "flat"}, 0.07, 0.0175, "fee_type flat: assuming both fills pay"),
    (None, 0.07, 0.0175, "no series.json: assuming both fills pay"),
])
def test_fee_rates_follow_the_series_fee_type(series, taker, maker, why):
    rates, explanation = backtest.fee_rates(series)
    assert rates == {"taker": taker, "maker": maker}
    assert why in explanation


def test_taker_price_is_our_sides_ask():
    minute = data.MinutePrice(0, 0.25, 0.27, None, None, None, None, None, None)
    assert backtest.taker_price("yes", minute) == 0.27
    assert backtest.taker_price("no", minute) == 0.75
    empty = data.MinutePrice(0, 0.0, 1.0, None, None, None, None, None, None)
    assert backtest.taker_price("yes", empty) is None
    assert backtest.taker_price("no", empty) is None
    assert backtest.taker_price("yes", None) is None


def test_trade_pnl_after_fee():
    trade = backtest.Trade("s", "T", 0, 0, "yes", 0, 0, entry_price=0.72, contracts=10,
                           fee=0.15, result="yes")
    assert trade.won and trade.pnl == pytest.approx(10 - 7.2 - 0.15)
    lost = backtest.Trade("s", "T", 0, 0, "no", 0, 0, entry_price=0.72, contracts=10,
                          fee=0.15, result="yes")
    assert not lost.won and lost.pnl == pytest.approx(-7.2 - 0.15)


# ---------------------------------------------------------------------------
# Taker fills
# ---------------------------------------------------------------------------

def test_taker_enters_once_at_the_first_qualifying_minute():
    c = contract(0, "yes", {1: book(0.50, 0.52), 2: book(0.70, 0.72), 3: book(0.80, 0.81)})
    report = run(dataset(c), fill="taker")
    assert report.seen == 1 and len(report.trades) == 1
    trade = report.trades[0]
    assert trade.entry_ts == T0 + 120 and trade.side == "yes"
    assert trade.entry_price == 0.72 and trade.fee == 0.02
    assert trade.pnl == pytest.approx(1 - 0.72 - 0.02)


def test_taker_on_the_no_side_pays_one_minus_the_yes_bid():
    c = contract(0, "yes", {3: book(0.25, 0.27)}, btc=90.0)
    trade = run(dataset(c), fill="taker").trades[0]
    assert trade.side == "no" and trade.entry_price == 0.75 and not trade.won
    assert trade.pnl == pytest.approx(-0.75 - 0.02)


def test_contracts_and_fee_rate_options():
    c = contract(0, "yes", {2: book(0.70, 0.72)})
    trade = run(dataset(c), fill="taker", contracts=10).trades[0]
    assert trade.fee == 0.15 and trade.pnl == pytest.approx(10 * 0.28 - 0.15)
    free = run(dataset(c), fill="taker", fee_rate=0).trades[0]
    assert free.fee == 0 and free.pnl == pytest.approx(0.28)


def test_no_entry_at_the_close_or_outside_the_window():
    late = strategy(SIMPLE.replace("[1, 14]", "[0, 2]"))
    c = contract(0, "yes", {k: book(0.70, 0.72) for k in range(1, 16)})
    trade = run(dataset(c), [late], fill="taker").trades[0]
    assert trade.entry_ts == T0 + 13 * 60   # 2 minutes left; never 0 minutes left
    only_close = contract(0, "yes", {15: book(0.70, 0.72)})
    assert run(dataset(only_close), [late], fill="taker").trades == []


def test_the_rules_see_btc_history():
    trending = strategy(SIMPLE + "trends = [1, 3]\n")
    falling = {k: 120.0 - k for k in range(-10, 16)}   # above the strike, but falling
    c = contract(0, "yes", {k: book(0.70, 0.72) for k in range(1, 15)}, btc=falling)
    assert run(dataset(c), [trending], fill="taker").trades == []
    rising = {k: 101.0 + k / 10 for k in range(-10, 16)}
    c = contract(0, "yes", {k: book(0.70, 0.72) for k in range(1, 15)}, btc=rising)
    assert len(run(dataset(c), [trending], fill="taker").trades) == 1


def test_contracts_without_prices_are_not_counted():
    c = contract(0, "yes", {})
    report = run(dataset(c), fill="taker")
    assert report.seen == 0 and report.by_day() == []


# ---------------------------------------------------------------------------
# Maker fills
# ---------------------------------------------------------------------------

def test_maker_fills_when_the_ask_reaches_our_bid_next_minute():
    c = contract(0, "yes", {2: book(0.70, 0.72), 3: book(0.66, 0.70, yes_ask_low=0.70)})
    report = run(dataset(c))
    trade = report.trades[0]
    assert trade.entry_ts == T0 + 120 and trade.entry_price == 0.70
    assert trade.fee == 0.01 and trade.pnl == pytest.approx(0.29)
    assert report.unfilled == 0


def test_maker_reposts_at_the_new_bid_until_filled():
    c = contract(0, "yes", {2: book(0.70, 0.72),
                            3: book(0.75, 0.77, yes_ask_low=0.71),   # misses 0.70
                            4: book(0.80, 0.82, yes_ask_low=0.75)})  # fills 0.75
    trade = run(dataset(c)).trades[0]
    assert trade.entry_ts == T0 + 180 and trade.entry_price == 0.75


def test_maker_that_never_fills_counts_as_unfilled():
    c = contract(0, "yes", {k: book(0.70, 0.72) for k in range(1, 15)})
    report = run(dataset(c))
    assert report.trades == [] and report.unfilled == 1


def test_maker_order_that_would_cross_the_ask_is_rejected():
    # Above 90c prices move in 0.1c steps: a 93.7c bid posts at 94c, at or
    # above the 93.8c ask, which a post-only order cannot do.
    wide = strategy(SIMPLE.replace("0.60, 0.90", "0.60, 0.95"))
    c = contract(0, "yes", {2: book(0.937, 0.938), 3: book(0.92, 0.93),
                            4: book(0.91, 0.93, yes_ask_low=0.92)})
    report = run(dataset(c), [wide])
    assert report.rejected == 1
    assert [(t.entry_ts, t.entry_price) for t in report.trades] == [(T0 + 180, 0.92)]
    assert "post-only rejected   1" in backtest.format_report(report, wide, "maker")
    # taker fills are not affected
    assert run(dataset(c), [wide], fill="taker").trades[0].entry_price == 0.938


def test_rejected_post_is_not_counted_as_posted_and_unfilled():
    wide = strategy(SIMPLE.replace("0.60, 0.90", "0.60, 0.95"))
    c = contract(0, "yes", {2: book(0.937, 0.938)})
    report = run(dataset(c), [wide])
    assert report.trades == [] and report.rejected == 1 and report.unfilled == 0


def test_crosses_ask_on_both_sides():
    minute = data.MinutePrice(0, 0.062, 0.063, None, None, None, None, None, None)
    no_snap = rules.snapshot_from_market(90.0, 100.0, 5, [], 0.062, 0.063)
    assert no_snap.bid == pytest.approx(0.937)          # posts at 0.94; the NO ask is 0.938
    assert backtest.crosses_ask(no_snap, minute)
    yes_snap = rules.snapshot_from_market(110.0, 100.0, 5, [], 0.062, 0.063)
    assert not backtest.crosses_ask(yes_snap, minute)   # posts at 0.06, below the 0.063 ask
    assert not backtest.crosses_ask(no_snap, None)


def test_maker_no_side_fills_when_the_yes_bid_rises_to_our_price():
    # our NO bid is 1 - 0.27 = 0.73; the NO ask is 1 - yes bid high
    c = contract(0, "no", {2: book(0.25, 0.27), 3: book(0.24, 0.26, yes_bid_high=0.27)},
                 btc=90.0)
    trade = run(dataset(c)).trades[0]
    assert trade.side == "no" and trade.entry_price == pytest.approx(0.73) and trade.won


def test_maker_wait_never_looks_past_the_close():
    c = contract(0, "yes", {14: book(0.70, 0.72), 15: book(0.70, 0.72),
                            16: book(0.60, 0.62)})
    report = run(dataset(c), maker_wait=3)
    assert report.trades == [] and report.unfilled == 1
    c = contract(0, "yes", {12: book(0.70, 0.72), 13: book(0.71, 0.73),
                            14: book(0.71, 0.73), 15: book(0.60, 0.62)})
    trade = run(dataset(c), maker_wait=3).trades[0]
    assert trade.entry_ts == T0 + 12 * 60 and trade.entry_price == 0.70


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def test_report_totals_streaks_and_days():
    win, lose = book(0.70, 0.72), book(0.70, 0.72)
    day2 = T0 + 86400
    contracts = [contract(0, "yes", {2: win}), contract(1, "no", {2: lose}),
                 contract(2, "no", {2: lose}), contract(3, "yes", {2: win}),
                 contract(0, "yes", {2: win}, start=day2), contract(1, "yes", {}, start=day2)]
    report = run(dataset(*contracts), fill="taker")
    assert len(report.trades) == 5 and report.wins == 3 and report.seen == 5
    assert report.worst_losing_streak() == 2
    assert report.fees == pytest.approx(0.10)
    assert report.total == pytest.approx(3 * 0.26 - 2 * 0.74)
    assert report.by_day() == [
        (backtest._day(T0), 4, 4, 2, pytest.approx(2 * 0.26 - 2 * 0.74)),
        (backtest._day(day2), 1, 1, 1, pytest.approx(0.26))]
    text = backtest.format_report(report, strategy(), "taker", active=True)
    assert "simple  (active)" in text and "wins                 3 (60.0%)" in text
    assert "worst losing streak  2" in text
    assert "-$0.70 total, -$0.14 per entry" in text and "-$0.96" in text


def test_strategies_are_tested_independently():
    picky = strategy(SIMPLE.replace("simple", "picky").replace("0.60, 0.90", "0.80, 0.90"))
    c = contract(0, "yes", {2: book(0.70, 0.72), 5: book(0.85, 0.86)})
    reports = run(dataset(c), [strategy(), picky], fill="taker")
    assert reports["simple"].trades[0].entry_price == 0.72
    assert reports["picky"].trades[0].entry_price == 0.86


class FakeModel:
    """Stands in for lab.model.Model: a fixed probability per minute."""

    def __init__(self, by_minute):
        self.by_minute = by_minute

    def probabilities(self, snaps):
        return [self.by_minute.get(round(15 - snap.minutes_remaining)) for snap in snaps]


def test_model_strategies_enter_when_the_model_agrees():
    with_model = strategy(SIMPLE + 'model = "m.joblib"\nmin_model_prob = 0.6\n')
    c = contract(0, "yes", {2: book(0.70, 0.72), 3: book(0.71, 0.73), 4: book(0.72, 0.74)})
    model = FakeModel({2: 0.55, 3: None, 4: 0.6})
    report = run(dataset(c), [with_model], fill="taker", models={"simple": model})
    assert [t.entry_ts for t in report.trades] == [T0 + 240]
    assert run(dataset(c), [with_model], fill="taker").trades == []   # no model given
    text = backtest.format_report(report, with_model, "taker")
    assert "model                m.joblib, probability >= 0.6" in text


def test_model_probability_is_per_strategy():
    plain = strategy(SIMPLE.replace("simple", "plain"))
    with_model = strategy(SIMPLE + 'model = "m.joblib"\nmin_model_prob = 0.9\n')
    c = contract(0, "yes", {2: book(0.70, 0.72)})
    reports = run(dataset(c), [with_model, plain], fill="taker",
                  models={"simple": FakeModel({2: 0.5})})
    assert reports["simple"].trades == [] and len(reports["plain"].trades) == 1


def test_history_needed():
    assert backtest.history_needed([strategy()]) == 1
    assert backtest.history_needed([strategy(SIMPLE + "trends = [1, 5]\n")]) == 6
    assert backtest.history_needed([strategy(SIMPLE + "min_avg_move = 5\n")]) == 1500
    with_model = strategy(SIMPLE + 'model = "m.joblib"\nmin_model_prob = 0.9\n')
    assert backtest.history_needed([with_model]) == 61


def test_unknown_fill_model():
    with pytest.raises(ValueError):
        backtest.run_backtest(dataset(), [strategy()], fill="midpoint")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def test_command_line_backtest_and_trade_csv(tmp_path, capsys):
    contracts = [contract(0, "yes", {2: book(0.70, 0.72)}),
                 contract(2, "no", {3: book(0.25, 0.27)}, btc=90.0)]
    data.write_rows(tmp_path / data.MARKETS_FILE, data.MARKET_COLUMNS,
                    [vars(market) for market, _, _ in contracts])
    data.write_rows(tmp_path / data.PRICES_FILE, data.PRICE_COLUMNS,
                    [dict(vars(p), ticker=market.ticker)
                     for market, prices, _ in contracts for p in prices.values()])
    data.write_rows(tmp_path / data.BTC_FILE, data.BTC_COLUMNS,
                    [{"ts": ts, "close": close}
                     for _, _, btc in contracts for ts, close in sorted(btc.items())])
    rules_file = tmp_path / "my_rules.toml"
    rules_file.write_text(SIMPLE + SIMPLE.replace('active = "simple"', "")
                          .replace("simple", "other"))

    trades = tmp_path / "trades.csv"
    code = main(["backtest", "--data", str(tmp_path), "--rules", str(rules_file), "--all",
                 "--fill", "taker", "--csv", str(trades)])
    out = capsys.readouterr().out
    assert code == 0
    assert "simple  (active)" in out and "\nother\n" in out
    assert "Fill: taker" in out
    assert "Fee rate 0.07 for taker fills (no series.json: assuming both fills pay" in out
    rows = list(csv.DictReader(trades.open()))
    assert [r["strategy"] for r in rows] == ["simple", "simple", "other", "other"]
    assert list(rows[0]) == backtest.TRADE_COLUMNS
    assert rows[1]["side"] == "no" and rows[1]["entry_price"] == "0.7500"
    assert rows[1]["won"] == "1" and rows[1]["minutes_remaining"] == "12"


def test_command_line_errors(tmp_path, capsys):
    rules_file = tmp_path / "r.toml"
    rules_file.write_text(SIMPLE)
    assert main(["backtest", "--data", str(tmp_path), "--rules", str(rules_file)]) == 2
    assert "python -m lab fetch" in capsys.readouterr().out
    assert main(["backtest", "--rules", str(rules_file), "--strategy", "nope"]) == 2
    assert "no strategy 'nope'" in capsys.readouterr().out
    rules_file.write_text("active = 1")
    assert main(["backtest", "--rules", str(rules_file)]) == 2
    assert main(["backtest", "--rules", str(tmp_path / "r.toml"), "--contracts", "0"]) == 2
    assert main(["backtest", "--rules", str(tmp_path / "r.toml"), "--fee-rate", "-1"]) == 2
    assert "--fee-rate must be 0 or more" in capsys.readouterr().out


def test_command_line_reports_a_csv_it_cannot_write(tmp_path, capsys):
    fetch_fixture_data(tmp_path)
    rules_file = tmp_path / "r.toml"
    rules_file.write_text(ANY_BID)
    code = main(["backtest", "--data", str(tmp_path), "--rules", str(rules_file),
                 "--csv", str(tmp_path / "missing" / "trades.csv")])
    assert code == 2
    assert "error: cannot write" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Recorded real data
# ---------------------------------------------------------------------------

ANY_BID = """
active = "any_bid"

[strategies.any_bid]
minutes_remaining = [0, 15]
bid_range = [0.01, 0.99]
max_spread = 1.0
"""


def test_backtest_on_recorded_contracts(tmp_path):
    fetch_fixture_data(tmp_path)
    ds = data.load(tmp_path)
    report = run(ds, [strategy(ANY_BID)], fill="taker")
    assert report.seen == 3 and len(report.trades) == 3

    coinbase = {row[0]: row[4] for row in fixture("coinbase_btc_live.json")
                + fixture("coinbase_btc_historical.json")}
    results = {m.ticker: m for m in ds.markets}
    for trade in report.trades:
        market = results[trade.ticker]
        first = market.open_ts + 60   # every recorded contract has a usable book then
        assert trade.entry_ts == first
        assert trade.btc_price == coinbase[first - 60]
        assert trade.side == ("yes" if trade.btc_price > market.strike else "no")
        price = ds.prices[trade.ticker][first]
        expected = price.yes_ask if trade.side == "yes" else round(1 - price.yes_bid, 4)
        assert trade.entry_price == expected
        assert trade.result == market.result


def test_command_line_on_recorded_contracts(tmp_path, capsys):
    fetch_fixture_data(tmp_path)
    rules_file = tmp_path / "r.toml"
    rules_file.write_text(ANY_BID)
    assert main(["backtest", "--data", str(tmp_path), "--rules", str(rules_file),
                 "--start", "2026-12-08", "--end", "2026-12-08"]) == 0
    out = capsys.readouterr().out
    assert "2 contracts closing 2026-12-08 08:30 to 2026-12-08 08:45 UTC" in out
    assert "Fill: maker" in out
    assert ("Fee rate 0.0 for maker fills (series.json: fee_type quadratic (taker fills only), "
            "fee_multiplier 1)") in out
    assert "less BTC history" not in out


def test_maker_posts_at_the_bid_rounded_to_the_cent():
    # NO bid 1 - 0.097 = 0.903 is posted at 0.90, and fills when the NO ask
    # (1 - yes bid high) reaches 0.90
    c = contract(0, "no", {2: book(0.09, 0.097), 3: book(0.09, 0.097, yes_bid_high=0.099),
                           4: book(0.09, 0.097, yes_bid_high=0.10)}, btc=90.0)
    wide = strategy(SIMPLE.replace("0.60, 0.90", "0.60, 0.95"))
    trade = run(dataset(c), [wide]).trades[0]
    assert trade.entry_ts == T0 + 180 and trade.entry_price == 0.90

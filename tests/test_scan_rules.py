"""The scan loop's use of the rules (MakerBot._scan).

The bot runs with stubbed feeds, a fixed contract and recording stand-ins
for posting and cancelling orders, so each test sees exactly which orders
one scan would post or cancel. No network and no Kalshi client.
"""

import asyncio
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import maker_bot
import rules

TICKER = "KXBTC15M-TEST"
STRIKE = 90_900.0
RULES = """
active = "trend"

[strategies.trend]
minutes_remaining = [0, 7]
min_avg_move = 20
trends = [1, 3, 5]
bid_range = [0.75, 0.94]
"""
BUSY_UP = [90_000 + 25 * i for i in range(40)]   # rising $25 a minute, last close 90,975
CALM_UP = [90_800 + 5 * i for i in range(40)]    # rising $5 a minute, last close 90,995


def scan_bot(closes=BUSY_UP, btc=91_010, yes_bid=0.80, yes_ask=0.82, auto_trade=True):
    """A MakerBot 4 minutes before the close of TICKER, with BTC above the strike."""
    bot = maker_bot.MakerBot.__new__(maker_bot.MakerBot)
    bot._rules = rules.parse_rules(RULES)
    bot._strategies = dict(bot._rules.strategies)
    bot._active_strategy = bot._rules.active
    bot._last_model_error = None
    bot.dry_run = False
    bot._auto_trade = auto_trade
    bot.price_feed = SimpleNamespace(
        candle_closes_1min=deque((Decimal(c) for c in closes), maxlen=1500),
        get_brti_proxy=lambda: Decimal(btc), get_price_staleness=lambda: 0.1)
    bot.kalshi_ws = SimpleNamespace(current_yes_bid=yes_bid, current_yes_ask=yes_ask,
                                    ticker_age=lambda: 0.1)
    bot._pending_settlement_ticker = None
    bot._market_cache = [{"ticker": TICKER, "status": "active", "floor_strike": STRIKE}]
    bot._market_cache_ts = time.time()
    bot._MARKET_CACHE_TTL = 1e9
    bot._current_ticker = TICKER
    bot._current_strike = STRIKE
    bot._current_close_time = datetime.now(timezone.utc) + timedelta(minutes=4)
    bot.current_position = None
    bot.resting_order = None
    bot._next_contract_ticker = None
    bot.stats = maker_bot.StatsTracker()
    bot.stats.reset_daily(1000.0)
    bot._balance_cache, bot._balance_cache_ts = Decimal("1000"), time.time()
    bot.risk = None
    bot._pause_until = 0
    bot._bid_history = deque(maxlen=400)
    bot._last_bid_snapshot_second = None
    bot._last_vol_regime = None
    bot._traded_tickers = set()
    bot._alerts_enabled = False
    bot._btc_history = []
    bot.telegram = None

    bot.calls = []

    async def post(distance_sign, bid, mode, tier, **kwargs):
        bot.calls.append(("post", bid))
        bot.resting_order = SimpleNamespace(
            side="yes" if distance_sign > 0 else "no", posted_ts=time.time(),
            limit_price=bid, mode=mode, tier=tier, is_filled=lambda: False)

    async def cancel(reason):
        bot.calls.append(("cancel", reason))
        bot.resting_order = None

    bot._post_maker_order, bot._cancel_resting_order = post, cancel
    return bot


def scan(bot):
    bot.calls.clear()
    asyncio.run(bot._scan())
    return bot.calls


def test_entry_posts_at_the_bid_only_with_auto_trade_on():
    assert scan(scan_bot(auto_trade=False)) == []
    assert scan(scan_bot()) == [("post", 0.80)]


def test_no_entry_when_the_rules_fail():
    assert scan(scan_bot(closes=CALM_UP)) == []             # average move below $20
    assert scan(scan_bot(yes_bid=0.70, yes_ask=0.72)) == []  # bid below the range


def test_resting_order_reposts_only_inside_the_bid_range():
    bot = scan_bot()
    scan(bot)
    bot.kalshi_ws.current_yes_bid, bot.kalshi_ws.current_yes_ask = 0.83, 0.85
    assert scan(bot) == [("cancel", "repost"), ("post", 0.83)]
    bot.kalshi_ws.current_yes_bid, bot.kalshi_ws.current_yes_ask = 0.70, 0.72
    assert scan(bot) == []                                   # below the range: keep the order
    bot.kalshi_ws.current_yes_bid, bot.kalshi_ws.current_yes_ask = 0.96, 0.97
    assert scan(bot) == [("cancel", "bid_over_cap")]         # above it: cancel, no new entry


def test_resting_order_is_cancelled_when_the_trend_turns():
    bot = scan_bot()
    scan(bot)
    bot.price_feed.get_brti_proxy = lambda: Decimal(90_940)  # below the last close, above strike
    assert scan(bot) == [("cancel", "1m_trend_reversed")]


def test_resting_order_is_cancelled_when_the_average_move_drops():
    bot = scan_bot()
    scan(bot)
    bot.price_feed.candle_closes_1min = deque(Decimal(c) for c in CALM_UP)
    assert scan(bot) == [("cancel", "vol_dropped_5")]

"""Tests for WideEntry strategy."""

import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from simple_bot import SimpleBot


def _make_bot(bankroll=Decimal("500")):
    with patch('simple_bot.KalshiClient'):
        bot = SimpleBot()
    bot.kalshi = MagicMock()
    bot.kalshi.get_balance = AsyncMock(return_value=bankroll)
    bot.kalshi.get_btc_markets = AsyncMock(return_value=[])
    bot.kalshi.get_positions = AsyncMock(return_value=[])
    bot.kalshi.get_market = AsyncMock(return_value={})
    async def fill_order(*, count, price, **_):
        return {
            "order_id": "test-123", "fill_count_fp": str(count),
            "remaining_count_fp": "0.00", "status": "executed",
            "taker_fill_cost_dollars": str(price * count), "taker_fees_dollars": "0",
        }
    bot.kalshi.create_order = AsyncMock(side_effect=fill_order)
    bot.kalshi.cancel_order = AsyncMock()
    bot.kalshi.batch_cancel_all = AsyncMock(return_value={})
    bot.kalshi.close = AsyncMock()
    bot.price_feed = MagicMock()
    bot.price_feed.get_brti_proxy = MagicMock(return_value=Decimal("67000"))
    bot.price_feed.get_60s_return = MagicMock(return_value=0.001)
    bot.price_feed.get_price_staleness = MagicMock(return_value=1.0)
    bot.price_feed.ewma_vol = 0.0002  # low vol for tests
    bot.price_feed.candle_closes_1min = [Decimal("66950"), Decimal("66960"), Decimal("66970"), Decimal("66980"), Decimal("67000")]
    bot.risk = MagicMock()
    bot.risk.kill_switch_active = False
    bot.risk.check_pre_trade = MagicMock(return_value=(True, ""))
    bot.risk.record_trade_result = MagicMock()
    bot.risk.refresh_bankroll = MagicMock()
    bot.bankroll = bankroll
    bot._balance_cache = bankroll
    bot._balance_cache_ts = time.time()
    bot._last_trade_time = None
    bot.telegram = None
    return bot


def _make_market(ticker="KXBTC15M-TEST-00", target=66900.0,
                 yes_bid="0.8000", yes_ask="0.8200",
                 minutes_ahead=4.0, status="active", result=""):
    now = datetime.now(timezone.utc)
    close = now + timedelta(minutes=minutes_ahead)
    open_t = close - timedelta(minutes=15)
    m = {
        "ticker": ticker, "floor_strike": target, "strike_type": "greater_or_equal",
        "yes_bid_dollars": yes_bid, "yes_ask_dollars": yes_ask,
        "close_time": close.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "open_time": open_t.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": status,
    }
    if result:
        m["result"] = result
    return m


class TestEntryAllConditions:
    @pytest.mark.asyncio
    async def test_entry_all_conditions_met(self):
        """82c, 4 min left, $100 dist, safety>0.7, trend away, 20 min gap → TRADE."""
        bot = _make_bot()
        bot.price_feed.get_brti_proxy.return_value = Decimal("67000")  # $100 above target
        market = _make_market(target=66900, yes_bid="0.8000", yes_ask="0.8200", minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_called_once()

    @pytest.mark.asyncio
    async def test_entry_too_cheap(self):
        """Bid below 55 cents is rejected."""
        bot = _make_bot()
        bot.price_feed.get_brti_proxy.return_value = Decimal("67000")
        market = _make_market(target=66900, yes_bid="0.5400", yes_ask="0.5600", minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_entry_too_expensive(self):
        """92c → SKIP (max 90c)."""
        bot = _make_bot()
        bot.price_feed.get_brti_proxy.return_value = Decimal("67000")
        market = _make_market(target=66900, yes_bid="0.9200", yes_ask="0.9400", minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_entry_too_early(self):
        """Markets with more than 15 minutes left are excluded."""
        bot = _make_bot()
        bot.price_feed.get_brti_proxy.return_value = Decimal("67000")
        market = _make_market(target=66900, yes_bid="0.8000", yes_ask="0.8200", minutes_ahead=16)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_entry_twap_zone(self):
        """0.3 min left → SKIP (min 0.5 min)."""
        bot = _make_bot()
        bot.price_feed.get_brti_proxy.return_value = Decimal("67000")
        market = _make_market(target=66900, yes_bid="0.8000", yes_ask="0.8200", minutes_ahead=0.3)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_entry_distance_too_small(self):
        """The price must be at least $25 from strike."""
        bot = _make_bot()
        bot.price_feed.get_brti_proxy.return_value = Decimal("66920")  # only $20 above
        market = _make_market(target=66900, yes_bid="0.8000", yes_ask="0.8200", minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_entry_safety_too_low(self):
        """High vol, small distance → safety < 0.3 → SKIP."""
        bot = _make_bot()
        bot.price_feed.ewma_vol = 200.0 / 67000  # $200/min vol
        bot.price_feed.get_brti_proxy.return_value = Decimal("66960")  # $60 above
        market = _make_market(target=66900, yes_bid="0.8000", yes_ask="0.8200", minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_entry_against_trend(self):
        """BTC dropping but YES side → SKIP (trend against)."""
        bot = _make_bot()
        bot.price_feed.get_brti_proxy.return_value = Decimal("67000")
        # Candles show BTC was higher 5 min ago → dropping
        bot.price_feed.candle_closes_1min = [Decimal("67050"), Decimal("67040"), Decimal("67030"), Decimal("67020"), Decimal("67000")]
        market = _make_market(target=66900, yes_bid="0.8000", yes_ask="0.8200", minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_not_called()

    # Trade gap removed — bot can trade every contract

    @pytest.mark.asyncio
    async def test_entry_stale_price(self):
        """Price 10 sec old → SKIP."""
        bot = _make_bot()
        bot.price_feed.get_price_staleness.return_value = 10.0
        market = _make_market(minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_not_called()


class TestOrderFill:
    @pytest.mark.asyncio
    async def test_fill_check(self):
        """An unfilled IOC leaves no position or resting order."""
        bot = _make_bot()
        bot.kalshi.create_order.side_effect = None
        bot.kalshi.create_order.return_value = {
            "order_id": "ioc-1", "fill_count_fp": "0.00",
            "remaining_count_fp": "0.00", "status": "canceled",
        }
        bot.price_feed.get_brti_proxy.return_value = Decimal("67000")
        market = _make_market(target=66900, yes_bid="0.8000", yes_ask="0.8200", minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_awaited_once()
        assert bot.kalshi.create_order.call_args.kwargs["time_in_force"] == "immediate_or_cancel"
        bot.kalshi.cancel_order.assert_not_called()
        assert bot.current_position is None


class TestSettlement:
    @pytest.mark.asyncio
    async def test_hold_to_settlement_win(self):
        bot = _make_bot()
        bot.current_position = {
            "ticker": "KXBTC15M-TEST-00", "side": "yes", "contracts": 10,
            "entry_price": Decimal("0.80"), "fill_price": Decimal("0.82"),
            "timestamp": datetime.now(),
        }
        bot._market_cache = _make_market(ticker="KXBTC15M-NEW-00", minutes_ahead=15)
        bot._market_cache_ts = time.time()
        bot.kalshi.get_market.return_value = _make_market(minutes_ahead=0, result="yes")
        await bot.manage_position()
        assert bot.current_position is None
        assert bot.wins == 1
        assert bot.session_pnl > 0

    @pytest.mark.asyncio
    async def test_hold_to_settlement_loss(self):
        bot = _make_bot()
        bot.current_position = {
            "ticker": "KXBTC15M-TEST-00", "side": "yes", "contracts": 10,
            "entry_price": Decimal("0.80"), "fill_price": Decimal("0.82"),
            "timestamp": datetime.now(),
        }
        bot._market_cache = _make_market(ticker="KXBTC15M-NEW-00", minutes_ahead=15)
        bot._market_cache_ts = time.time()
        bot.kalshi.get_market.return_value = _make_market(minutes_ahead=0, result="no")
        await bot.manage_position()
        assert bot.current_position is None
        assert bot.losses == 1

    @pytest.mark.asyncio
    async def test_no_exit_method(self):
        """_exit_position should NOT exist."""
        bot = _make_bot()
        assert not hasattr(bot, "_exit_position")


class TestMisc:
    @pytest.mark.asyncio
    async def test_real_balance(self):
        """Sizing uses API balance."""
        bot = _make_bot(bankroll=Decimal("1000"))
        bot.price_feed.get_brti_proxy.return_value = Decimal("67000")
        market = _make_market(target=66900, yes_bid="0.8000", yes_ask="0.8200", minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_awaited_once()
        order = bot.kalshi.create_order.call_args.kwargs
        assert order["count"] == int(Decimal("1000") * bot.POSITION_PCT / order["price"])

    @pytest.mark.asyncio
    async def test_max_spend_cap(self):
        """$10K cap enforced even with large bankroll."""
        bot = _make_bot(bankroll=Decimal("100000"))
        bot.price_feed.get_brti_proxy.return_value = Decimal("67000")
        market = _make_market(target=66900, yes_bid="0.8000", yes_ask="0.8200", minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        if bot.kalshi.create_order.called:
            call_args = bot.kalshi.create_order.call_args
            contracts = call_args[1].get("count", call_args[0][2] if len(call_args[0]) > 2 else 0)
            # $10K / 82c = ~12,195 contracts max
            assert contracts <= 12200

    @pytest.mark.asyncio
    async def test_kill_switch_blocks(self):
        bot = _make_bot()
        bot.risk.kill_switch_active = True
        market = _make_market(minutes_ahead=4)
        bot._market_cache = market
        bot._market_cache_ts = time.time()
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_one_position_at_a_time(self):
        bot = _make_bot()
        bot.current_position = {"ticker": "existing"}
        await bot.evaluate_entry()
        bot.kalshi.create_order.assert_not_called()

    def test_telegram_attributes(self):
        with patch('simple_bot.KalshiClient'):
            bot = SimpleBot()
        for attr in ["kalshi", "session_pnl", "manual_pnl", "wins", "losses",
                     "manual_wins", "manual_losses",
                     "current_position",
                     "POSITION_PCT", "MAX_SPEND", "_balance_cache"]:
            assert hasattr(bot, attr), f"Missing: {attr}"

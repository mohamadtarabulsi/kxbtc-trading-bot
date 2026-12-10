"""KXBTC15M G1-4 Evolved bot.

ENTER when ALL 5 true:
  1. Entry price 55-82c (conviction)
  2. Time remaining 0.5-15 minutes
  3. BTC $25+ from target
  4. Safety ratio > 0.3
  5. BTC 5-min trend moving AWAY from target

EXIT: Smart exit if up 10%+ AND BTC within $50 of strike AND momentum toward strike.
      Otherwise hold to settlement.

SIZING: 15% of real Kalshi balance, capped at $10,000.

Run: python simple_bot.py
"""

import asyncio
import logging
import math
import os
import signal
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal

from kalshi_client import KalshiClient
from price_feed import PriceFeed
from risk import RiskManager
from dotenv import load_dotenv

try:
    from telegram_bot import TelegramNotifier
except ImportError:
    TelegramNotifier = None

logger = logging.getLogger("simple_bot")


class SimpleBot:
    """KXBTC15M G1-4 Evolved bot."""

    # G1-4 entry conditions
    MIN_ENTRY = Decimal("0.55")
    MAX_ENTRY = Decimal("0.82")
    MIN_DISTANCE = 25       # dollars
    MIN_SAFETY = 0.3
    MIN_MINUTES = 0.5       # 30 seconds
    MAX_MINUTES = 15.0
    # Sizing
    POSITION_PCT = Decimal("0.15")
    MAX_SPEND = Decimal("10000")
    MAX_CONTRACTS = 99999

    # Smart exit: sell only when profitable AND danger signals present
    SMART_EXIT_MIN_PROFIT = 0.10   # position must be up 10%+ from entry
    SMART_EXIT_DANGER_DIST = 50    # BTC within $50 of strike
    SMART_EXIT_MOM_THRESH = 10     # momentum toward strike > $10/candle avg

    LOOP_INTERVAL = 0.25    # 250ms
    MARKET_CACHE_TTL = 0.5

    def __init__(self):
        load_dotenv()

        self.kalshi = KalshiClient()
        self.kalshi.on_orders_paused = self._on_orders_paused
        self.price_feed = PriceFeed()
        self.risk = None
        self.telegram = None

        # State
        self.bankroll = Decimal("0")
        self.session_pnl = Decimal("0")   # bot's own trades only
        self.manual_pnl = Decimal("0")    # manual trades only
        self.wins = 0
        self.losses = 0
        self.manual_wins = 0
        self.manual_losses = 0
        self.current_position = None
        self._last_trade_time = None  # tracked for logging only
        self._traded_tickers = set()  # anti-churn: never re-enter same contract
        self._shutdown = asyncio.Event()
        self._tasks = []

        # Balance cache
        self._balance_cache = None
        self._balance_cache_ts = 0

        # API cache
        self._market_cache = None
        self._market_cache_ts = 0
        self._skip_count = 0

        # Settlement polling
        self._last_settlement_check = 0

        # Position monitoring
        self._last_position_check = 0

        # Anomaly detection
        self._last_known_losses = 0
        self._last_known_wins = 0

        # Settlement dedup
        self._settled_tickers = set()

    async def _on_orders_paused(self, message):
        """Alert the operator when the Kalshi client pauses order placement."""
        if self.telegram:
            await self.telegram.send(message, level="CRITICAL")
        else:
            logger.error(message)

    async def get_current_bankroll(self):
        """Real balance from Kalshi API. Cached 30 seconds."""
        now = time.time()
        if self._balance_cache is not None and (now - self._balance_cache_ts) < 30:
            return self._balance_cache
        try:
            self._balance_cache = await self.kalshi.get_balance()
            self._balance_cache_ts = now
            self.bankroll = self._balance_cache
        except Exception:
            pass
        return self._balance_cache or Decimal("0")

    async def startup(self):
        """Initialize everything."""
        self._last_known_losses = self.losses
        self._last_known_wins = self.wins
        self.bankroll = await self.kalshi.get_balance()
        self._balance_cache = self.bankroll
        self._balance_cache_ts = time.time()
        self.risk = RiskManager(self.bankroll)
        # Reset drawdown tracking — start fresh each session
        self.risk.peak_bankroll = self.bankroll
        self.risk.daily_pnl = Decimal("0")
        self.risk.consecutive_losses = 0
        self.risk.kill_switch_active = False
        self.risk.kill_switch_reason = ""
        logger.info("Balance: $%s", self.bankroll)

        await self.price_feed.bootstrap_history()
        logger.info("Price feed ready: %d candles", len(self.price_feed.candle_closes_1min))

        self._tasks.append(asyncio.create_task(self.price_feed._ws_connect_coinbase()))
        self._tasks.append(asyncio.create_task(self.price_feed._ws_connect_kraken()))
        self._tasks.append(asyncio.create_task(self.price_feed.candle_aggregation_loop()))

        for _ in range(30):
            try:
                self.price_feed.get_brti_proxy()
                break
            except Exception:
                await asyncio.sleep(1)

        # Telegram
        token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
        if token and chat_id and TelegramNotifier:
            self.telegram = TelegramNotifier(token, chat_id)
            self.telegram.set_trading_bot(self)
            await self.telegram.setup_commands()
            try:
                real_bal = await self.get_current_bankroll()
                await self.telegram.send(
                    f"BOT STARTED — G1-4 Evolved\n"
                    f"Balance: ${real_bal}\n"
                    f"Entry: 55-82c | 0.5-15min | $25+ dist\n"
                    f"Filters: trend + safety(0.3)\n"
                    f"Sizing: {int(self.POSITION_PCT*100)}% | Max: $10K\n"
                    f"Exit: Smart (10%+ profit, $50 danger, $10 mom)\n"
                    f"Record: {self.wins}W/{self.losses}L ${float(self.session_pnl):+.2f}"
                )
            except Exception:
                pass

        try:
            await self.kalshi.batch_cancel_all()
            logger.info("Cleared resting orders")
        except Exception:
            pass

        # Position recovery
        try:
            positions = await self.kalshi.get_positions()
            for pos in positions:
                ticker = pos.get("ticker", "")
                if "KXBTC15M" in ticker:
                    count = int(float(pos.get("position_fp", "0")))
                    if count != 0:
                        side = "yes" if count > 0 else "no"
                        # Get target from market data for exit logic
                        rec_target = 0
                        try:
                            rec_market = await self.kalshi.get_market(ticker)
                            rec_target = float(rec_market.get("floor_strike", 0))
                        except Exception:
                            pass
                        logger.info("RECOVERED POSITION: %s %s %d contracts target=$%.0f",
                                    side, ticker, abs(count), rec_target)
                        rec_count = abs(count)
                        rec_est_cost = Decimal("0.70") * Decimal(str(rec_count))
                        self.current_position = {
                            "ticker": ticker,
                            "side": side,
                            "contracts": rec_count,
                            "entry_price": Decimal("0.70"),
                            "fill_price": Decimal("0.70"),
                            "actual_cost": rec_est_cost,
                            "actual_fees": Decimal("0"),
                            "target": rec_target,
                            "timestamp": datetime.now(),
                        }
                        self._traded_tickers.add(ticker)
                        break
        except Exception as e:
            logger.error("Position recovery failed: %s", e)

        logger.info("G1-4 bot ready. 55-82c | 0.5-15min | $25+ | safety>0.3 | trend")

    async def get_kxbtc15m_market(self):
        """Get current open KXBTC15M contract. Cached 500ms."""
        now = time.time()
        if self._market_cache and (now - self._market_cache_ts) < self.MARKET_CACHE_TTL:
            return self._market_cache
        markets = await self.kalshi.get_btc_markets()
        for m in markets:
            if m.get("ticker", "").startswith("KXBTC15M") and m.get("status") in ("active", "open"):
                self._market_cache = m
                self._market_cache_ts = now
                return m
        self._market_cache = None
        return None

    def compute_minutes_remaining(self, market):
        close_str = market.get("close_time", "")
        try:
            close = datetime.fromisoformat(close_str.replace("Z", "+00:00"))
            return max(0, (close - datetime.now(timezone.utc)).total_seconds() / 60.0)
        except Exception:
            return 0

    async def evaluate_entry(self):
        """Enter when ALL 5 conditions met. G1-4 Evolved."""
        if self.current_position:
            return
        if self.risk and self.risk.kill_switch_active:
            return

        # Stale price check
        price_age = self.price_feed.get_price_staleness()
        if price_age > 5:
            return

        market = await self.get_kxbtc15m_market()
        if not market:
            return

        ticker = market.get("ticker", "")
        target = float(market.get("floor_strike", 0))
        if target <= 0:
            return

        # Anti-churn: never re-enter a contract we already traded
        if ticker in self._traded_tickers:
            return

        # CONDITION 1: Time remaining 0.5-15 minutes
        minutes_left = self.compute_minutes_remaining(market)
        if minutes_left > self.MAX_MINUTES or minutes_left < self.MIN_MINUTES:
            return

        # Get BTC price
        try:
            btc_price = float(self.price_feed.get_brti_proxy())
        except Exception:
            return

        distance = btc_price - target
        abs_distance = abs(distance)

        # CONDITION 2: Distance $25+
        if abs_distance < self.MIN_DISTANCE:
            return

        # CONDITION 3: Entry price 55-82c
        yes_bid = Decimal(market.get("yes_bid_dollars", "0.50"))
        yes_ask = Decimal(market.get("yes_ask_dollars", "0.50"))
        no_bid = Decimal("1") - yes_ask
        no_ask = Decimal("1") - yes_bid

        side = None
        entry_price = None
        conviction = None

        if distance > 0:
            conviction = yes_bid
            entry_price = yes_ask
            side = "yes"
        elif distance < 0:
            conviction = no_bid
            entry_price = no_ask
            side = "no"
        else:
            return

        if conviction < self.MIN_ENTRY or conviction > self.MAX_ENTRY:
            self._skip_count += 1
            if self._skip_count % 16 == 0:
                if conviction < self.MIN_ENTRY:
                    logger.info("SKIP %s: conv %s < 55c | dist=$%.0f | %.1fmin", ticker, conviction, abs_distance, minutes_left)
                else:
                    logger.info("SKIP %s: conv %s > 82c | dist=$%.0f | %.1fmin", ticker, conviction, abs_distance, minutes_left)
            return

        # CONDITION 4: Safety ratio > 0.3
        vol = self.price_feed.ewma_vol * btc_price
        if vol < 10:
            vol = 10
        expected_move = vol * math.sqrt(max(minutes_left, 0.1))
        safety = abs_distance / max(expected_move, 1)

        if safety < self.MIN_SAFETY:
            logger.info("SKIP %s: safety %.2f < 0.3 | dist=$%.0f vol=$%.0f time=%.1fmin",
                        ticker, safety, abs_distance, vol, minutes_left)
            return

        # CONDITION 5: BTC moving AWAY from target (5-min trend)
        try:
            closes = list(self.price_feed.candle_closes_1min)
            if len(closes) >= 5:
                btc_5min_ago = float(closes[-5])
                btc_now = float(closes[-1])
                trend = btc_now - btc_5min_ago

                if distance > 0 and trend < 0:
                    logger.info("SKIP %s: trend against YES (BTC dropped $%.0f in 5min)", ticker, abs(trend))
                    return
                if distance < 0 and trend > 0:
                    logger.info("SKIP %s: trend against NO (BTC rose $%.0f in 5min)", ticker, abs(trend))
                    return
        except Exception:
            pass

        # ALL 5 CONDITIONS MET — PLACE TRADE

        # No fill buffer — enter at ask price, capped at MAX_ENTRY
        fill_price = min(entry_price, self.MAX_ENTRY)

        # Size from the current balance and apply the spend cap.
        real_balance = await self.get_current_bankroll()
        max_spend = min(real_balance * self.POSITION_PCT, self.MAX_SPEND)
        contracts = int(max_spend / fill_price)
        if contracts < 1:
            return

        # Risk check
        if self.risk:
            self.risk.refresh_bankroll(real_balance)
            positions = []
            try:
                raw = await self.kalshi.get_positions()
                positions = [p for p in raw if float(p.get("position_fp", "0")) != 0]
            except Exception:
                pass
            allowed, reason = self.risk.check_pre_trade(real_balance, fill_price * contracts, positions)
            if not allowed:
                logger.info("BLOCKED: %s — %s", ticker, reason)
                return

        logger.info(
            "TRADE: %s %d %s @ %sc | BTC=$%.0f target=$%.0f dist=$%+.0f | "
            "conv=%d%% | %.1fmin left | safety=%.2f | vol=$%.0f",
            side.upper(), contracts, ticker, fill_price,
            btc_price, target, distance, int(float(conviction) * 100),
            minutes_left, safety, vol,
        )

        try:
            # IOC order — first attempt
            order = await self.kalshi.create_order(
                ticker=ticker, side=side, count=contracts,
                price=fill_price, post_only=False,
                time_in_force="immediate_or_cancel",
            )

            filled = float(order.get("fill_count_fp", "0"))
            if filled == 0:
                logger.info("NOT FILLED (IOC): %s @ %sc — will retry next tick",
                            ticker, fill_price)
                return

            total_filled = int(filled)
            remaining = contracts - total_filled
            total_cost = Decimal(order.get("taker_fill_cost_dollars", "0"))
            total_fees = Decimal(order.get("taker_fees_dollars", "0"))

            # If partial, retry up to 3 times
            if remaining > 0:
                retry_price = min(fill_price + Decimal("0.02"), self.MAX_ENTRY)
                for attempt in range(3):
                    await asyncio.sleep(0.25)
                    # Safety: BTC crossed target?
                    try:
                        btc_now = float(self.price_feed.get_brti_proxy())
                        if (side == "yes" and btc_now < target) or \
                           (side == "no" and btc_now > target):
                            logger.info("BTC crossed during fill — stopping at %d/%d",
                                        total_filled, contracts)
                            break
                    except Exception:
                        break
                    try:
                        retry_order = await self.kalshi.create_order(
                            ticker=ticker, side=side, count=remaining,
                            price=retry_price, post_only=False,
                            time_in_force="immediate_or_cancel",
                        )
                        extra = float(retry_order.get("fill_count_fp", "0"))
                        if extra > 0:
                            total_filled += int(extra)
                            remaining = contracts - total_filled
                            total_cost += Decimal(retry_order.get("taker_fill_cost_dollars", "0"))
                            total_fees += Decimal(retry_order.get("taker_fees_dollars", "0"))
                            logger.info("RETRY FILL: +%d, total %d/%d",
                                        int(extra), total_filled, contracts)
                        if remaining <= 0:
                            break
                    except Exception as e:
                        logger.error("Retry fill failed: %s", e)
                        break
                if remaining > 0:
                    logger.info("PARTIAL FILL: got %d of %d — accepting",
                                total_filled, contracts)

            # Calculate actual avg entry from Kalshi costs
            actual_avg_entry = total_cost / Decimal(str(total_filled))

            # Block this contract and track position
            self._traded_tickers.add(ticker)
            self.current_position = {
                "ticker": ticker,
                "side": side,
                "contracts": total_filled,
                "entry_price": actual_avg_entry,
                "fill_price": fill_price,
                "actual_cost": total_cost,
                "actual_fees": total_fees,
                "target": target,
                "timestamp": datetime.now(),
            }
            self._last_trade_time = datetime.now()
            self._balance_cache = None

            partial = f" (partial, wanted {contracts})" if total_filled < contracts else ""
            logger.info("FILLED: %s %d%s @ avg %sc | cost=$%.2f fees=$%.2f",
                        side.upper(), total_filled, partial, actual_avg_entry,
                        float(total_cost), float(total_fees))

            try:
                if self.telegram:
                    await self.telegram.send(
                        f"TRADE\n"
                        f"BUY {total_filled} {side.upper()}{partial}\n"
                        f"Contract: {ticker}\n"
                        f"Avg price: {int(float(actual_avg_entry)*100)}c | "
                        f"Cost: ${float(total_cost):.2f} | Fees: ${float(total_fees):.2f}\n"
                        f"BTC: ${btc_price:,.2f}\n"
                        f"Distance: ${abs_distance:,.0f} | Safety: {safety:.2f} | {minutes_left:.1f}min"
                    )
            except Exception:
                pass

        except Exception as e:
            logger.error("ORDER FAILED: %s — %s", ticker, e)

    async def manage_position(self):
        """Monitor position. Exit if BTC crosses target. Otherwise hold to settlement."""
        if not self.current_position:
            await self._check_manual_trades()
            return

        pos = self.current_position
        ticker = pos["ticker"]

        # Already settled — clear stale position
        if ticker in self._settled_tickers:
            self.current_position = None
            return

        side = pos["side"]
        target = pos.get("target", 0)

        # Poll every 2 seconds (fast for exit detection)
        now = time.time()
        if now - self._last_settlement_check < 2:
            return
        self._last_settlement_check = now

        # Check position size changes (manual adds)
        try:
            positions = await self.kalshi.get_positions()
            for p in positions:
                if p.get("ticker") == ticker:
                    raw_count = int(float(p.get("position_fp", "0")))
                    real_count = abs(raw_count)
                    if real_count != pos["contracts"] and real_count > 0:
                        logger.info("POSITION CHANGED: was %d now %d (manual add?)",
                                    pos["contracts"], real_count)
                        pos["contracts"] = real_count
                    break
        except Exception:
            pass

        # Poll settlement directly
        try:
            market_data = await self.kalshi.get_market(ticker)
            result = market_data.get("result", "")
            if result in ("yes", "no"):
                await self._handle_settlement(result)
                return
        except Exception as e:
            logger.error("Settlement check failed: %s", e)

        # Check via cached market (in case ticker changed)
        market = await self.get_kxbtc15m_market()
        if market and market.get("ticker") != ticker:
            try:
                old_market = await self.kalshi.get_market(ticker)
                result = old_market.get("result", "")
                if result in ("yes", "no"):
                    await self._handle_settlement(result)
            except Exception:
                pass
            return

        # --- SMART EXIT: sell only when profitable AND danger approaching ---
        # All 3 conditions must be true: up 10%+, BTC within $50, momentum toward strike
        if target > 0 and market:
            try:
                btc_price = float(self.price_feed.get_brti_proxy())

                # Condition 1: Position up >= 10% from entry
                if side == "yes":
                    current_bid = Decimal(market.get("yes_bid_dollars", "0"))
                else:
                    current_bid = Decimal("1") - Decimal(market.get("yes_ask_dollars", "1"))

                entry_p = pos.get("entry_price", Decimal("0.70"))
                # Use actual sell price (bid - 2c spread) for profit calculation
                actual_sell = current_bid - Decimal("0.02")
                if entry_p > 0 and actual_sell > 0:
                    profit_pct = float((actual_sell - entry_p) / entry_p)
                else:
                    profit_pct = 0

                if profit_pct < self.SMART_EXIT_MIN_PROFIT:
                    return  # not profitable enough — hold

                # Condition 2: BTC within $50 of strike
                btc_dist = abs(btc_price - target)
                if btc_dist > self.SMART_EXIT_DANGER_DIST:
                    return  # BTC still far from strike — hold

                # Condition 3: BTC momentum toward strike > $10/candle avg (3 candles)
                try:
                    closes = list(self.price_feed.candle_closes_1min)
                    if len(closes) >= 4:
                        moves = []
                        for i in range(-3, 0):
                            move = float(closes[i]) - float(closes[i - 1])
                            # "toward strike" = down for YES, up for NO
                            toward = -move if side == "yes" else move
                            moves.append(toward)
                        avg_mom = sum(moves) / len(moves)
                        if avg_mom < self.SMART_EXIT_MOM_THRESH:
                            return  # momentum not toward strike — hold
                    else:
                        return  # not enough candle data — hold
                except Exception:
                    return  # can't compute momentum — hold

                # ALL 3 CONDITIONS MET — SMART EXIT
                logger.info("SMART EXIT: %s up %.0f%% | BTC $%.0f from strike | mom $%.0f/candle toward",
                            side, profit_pct * 100, btc_dist, avg_mom)

                sell_price = current_bid - Decimal("0.02")
                try:
                    order = await self.kalshi.create_order(
                        ticker=ticker, side=side, action="sell",
                        count=pos["contracts"], price=sell_price,
                        post_only=False,
                        time_in_force="fill_or_kill",
                    )
                    filled = float(order.get("fill_count_fp", "0"))
                    if filled > 0:
                        self._settled_tickers.add(ticker)
                        sell_revenue = Decimal(order.get("taker_fill_cost_dollars", "0"))
                        sell_fees = Decimal(order.get("taker_fees_dollars", "0"))
                        fill_frac = Decimal(str(filled)) / Decimal(str(pos["contracts"]))
                        entry_cost_portion = pos.get("actual_cost", Decimal("0")) * fill_frac
                        entry_fees_portion = pos.get("actual_fees", Decimal("0")) * fill_frac
                        pnl = sell_revenue - entry_cost_portion - entry_fees_portion - sell_fees
                        exit_won = pnl > 0
                        if pos.get("manual"):
                            self.manual_pnl += pnl
                            if exit_won: self.manual_wins += 1
                            else: self.manual_losses += 1
                        else:
                            self.session_pnl += pnl
                            if exit_won: self.wins += 1
                            else: self.losses += 1

                        self._settled_tickers.add(ticker)

                        self.current_position = None
                        self._balance_cache = None

                        logger.info("SMART EXIT FILLED: sold %d @ %s | P&L: $%.2f | %dW/%dL $%.2f",
                                    int(filled), sell_price, float(pnl),
                                    self.wins, self.losses, float(self.session_pnl))

                        try:
                            if self.telegram:
                                wr = self.wins / max(self.wins + self.losses, 1) * 100
                                await self.telegram.send(
                                    f"SMART EXIT\n"
                                    f"{ticker}\n"
                                    f"Sold {int(filled)} @ {int(float(sell_price)*100)}c\n"
                                    f"Profit locked: ${float(pnl):+.2f} (was up {profit_pct*100:.0f}%)\n"
                                    f"BTC ${btc_dist:.0f} from strike | Mom ${avg_mom:.0f}/candle\n"
                                    f"Record: {self.wins}W/{self.losses}L ({wr:.0f}%) ${float(self.session_pnl):+.2f}"
                                )
                        except Exception as e:
                            logger.error("Smart exit Telegram failed: %s", e)
                        return
                    else:
                        # FOK failed — no buyers. Hold to settlement.
                        logger.info("SMART EXIT NO FILL (FOK) — holding to settlement")
                except Exception as e:
                    if "409" in str(e) and "fill_or_kill" in str(e):
                        logger.info("SMART EXIT NO FILL (FOK insufficient volume) — holding to settlement")
                    else:
                        logger.error("SMART EXIT ORDER FAILED: %s — holding", e)
            except Exception as e:
                logger.error("Smart exit check error: %s", e)

    async def _check_manual_trades(self):
        """Detect manual trades on the configured Kalshi account."""
        now = time.time()
        if now - self._last_position_check < 30:
            return
        self._last_position_check = now

        try:
            # Build complete set of tickers the bot knows about
            bot_tickers = set(self._traded_tickers)
            if self.current_position:
                bot_tickers.add(self.current_position["ticker"])

            positions = await self.kalshi.get_positions()
            for pos in positions:
                ticker = pos.get("ticker", "")
                if "KXBTC15M" not in ticker:
                    continue
                if ticker in bot_tickers or ticker in self._settled_tickers:
                    continue
                raw_count = int(float(pos.get("position_fp", "0")))
                if raw_count == 0:
                    continue

                side = "yes" if raw_count > 0 else "no"
                count = abs(raw_count)

                # Get target for exit logic
                man_target = 0
                try:
                    man_market = await self.kalshi.get_market(ticker)
                    man_target = float(man_market.get("floor_strike", 0))
                except Exception:
                    pass
                logger.info("MANUAL TRADE DETECTED: %s %s %d contracts target=$%.0f",
                            side, ticker, count, man_target)
                est_cost = Decimal("0.70") * Decimal(str(count))
                self.current_position = {
                    "ticker": ticker,
                    "side": side,
                    "contracts": count,
                    "entry_price": Decimal("0.70"),  # estimate
                    "fill_price": Decimal("0.70"),
                    "actual_cost": est_cost,
                    "actual_fees": Decimal("0"),
                    "target": man_target,
                    "timestamp": datetime.now(),
                    "manual": True,
                }
                self._traded_tickers.add(ticker)

                try:
                    if self.telegram:
                        await self.telegram.send(
                            f"MANUAL TRADE DETECTED\n{side.upper()} {count} {ticker}"
                        )
                except Exception:
                    pass
                break  # only track one position
        except Exception:
            pass

    async def _handle_settlement(self, result):
        """Handle contract settlement. Uses actual Kalshi costs for P&L."""
        pos = self.current_position
        if not pos:
            return

        ticker = pos["ticker"]

        # Hard dedup: _settled_tickers (survives within session)
        if ticker in self._settled_tickers:
            self.current_position = None
            return

        # Lock this ticker IMMEDIATELY — before any mutations
        self._settled_tickers.add(ticker)

        side = pos["side"]
        contracts = pos["contracts"]
        actual_cost = pos.get("actual_cost", Decimal("0"))
        actual_fees = pos.get("actual_fees", Decimal("0"))

        is_manual = pos.get("manual", False)
        won = (result == side)
        if won:
            revenue = Decimal(str(contracts)) * Decimal("1.00")
            pnl = revenue - actual_cost - actual_fees
            if is_manual:
                self.manual_wins += 1
            else:
                self.wins += 1
        else:
            pnl = -(actual_cost + actual_fees)
            if is_manual:
                self.manual_losses += 1
            else:
                self.losses += 1

        if is_manual:
            self.manual_pnl += pnl
        else:
            self.session_pnl += pnl

        self.current_position = None
        self._balance_cache = None

        logger.info("SETTLED %s: %s result=%s pnl=$%.2f | Total: %dW/%dL Bot P&L=$%.2f",
                    "WIN" if won else "LOSS", pos["ticker"], result, float(pnl),
                    self.wins, self.losses, float(self.session_pnl))

        try:
            if self.telegram:
                wr = self.wins / max(self.wins + self.losses, 1) * 100
                await self.telegram.send(
                    f"{'WIN' if won else 'LOSS'} SETTLED\n"
                    f"{pos['ticker']}\n"
                    f"Result: {result.upper()} | P&L: ${float(pnl):+.2f}\n"
                    f"Record: {self.wins}W/{self.losses}L ({wr:.0f}%) ${float(self.session_pnl):+.2f}"
                )
        except Exception as e:
            logger.error("Settlement Telegram failed: %s", e)

    async def run(self):
        """Main loop."""
        await self.startup()

        logger.info("Starting main loop (every %dms)", int(self.LOOP_INTERVAL * 1000))

        tick_count = 0

        while not self._shutdown.is_set():
            try:
                await self.evaluate_entry()
            except Exception as e:
                logger.error("evaluate_entry error: %s", e, exc_info=True)

            try:
                await self.manage_position()
            except Exception as e:
                logger.error("manage_position error: %s", e, exc_info=True)

            # Anomaly detection: wins or losses should never jump by 2+ in one tick
            anomaly = False
            if self.losses > self._last_known_losses + 1:
                logger.error("ANOMALY: losses jumped %d → %d",
                             self._last_known_losses, self.losses)
                anomaly = True
            if self.wins > self._last_known_wins + 1:
                logger.error("ANOMALY: wins jumped %d → %d",
                             self._last_known_wins, self.wins)
                anomaly = True
            if anomaly:
                if self.risk:
                    self.risk.kill_switch_active = True
                try:
                    if self.telegram:
                        await self.telegram.send(
                            f"ANOMALY: W {self._last_known_wins}→{self.wins} "
                            f"L {self._last_known_losses}→{self.losses}\n"
                            f"Kill switch activated.")
                except Exception:
                    pass
            self._last_known_losses = self.losses
            self._last_known_wins = self.wins

            # Status line every 4 seconds
            try:
                tick_count += 1
                if tick_count % 16 == 0:
                    real_bal = await self.get_current_bankroll()
                    btc = float(self.price_feed.get_brti_proxy())
                    pos_str = "watching"
                    if self.current_position:
                        p = self.current_position
                        pos_str = f"{p['side'].upper()} {p['contracts']} {p['ticker']}"
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] BTC: ${btc:,.2f} | Bal: ${real_bal} | "
                          f"{self.wins}W/{self.losses}L | Bot P&L: ${float(self.session_pnl):+.2f} | {pos_str}")
            except Exception:
                pass

            # Balance refresh every 5 minutes
            try:
                if tick_count % (4 * 60 * 5) == 0:
                    self._balance_cache = None
            except Exception:
                pass

            # Clear traded tickers every hour
            if tick_count % (4 * 60 * 60) == 0:
                self._traded_tickers.clear()

            try:
                await asyncio.wait_for(self._shutdown.wait(), timeout=self.LOOP_INTERVAL)
                break
            except asyncio.TimeoutError:
                pass

        # Shutdown
        logger.info("Shutting down")
        try:
            await self.kalshi.batch_cancel_all()
        except Exception:
            pass
        for t in self._tasks:
            t.cancel()
        try:
            await self.kalshi.close()
        except Exception:
            pass
        if self.telegram:
            try:
                await self.telegram.send(
                    f"Bot stopped | {self.wins}W/{self.losses}L | Bot P&L: ${float(self.session_pnl):+.2f}"
                )
                await self.telegram.stop()
            except Exception:
                pass

        print(f"\nFINAL: {self.wins}W/{self.losses}L | Bot P&L: ${float(self.session_pnl):+.2f}")


def main():
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    root.addHandler(console)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    bot = SimpleBot()
    loop = asyncio.new_event_loop()

    def _stop():
        logger.info("Signal received, shutting down")
        bot._shutdown.set()

    loop.add_signal_handler(signal.SIGINT, _stop)
    loop.add_signal_handler(signal.SIGTERM, _stop)
    loop.run_until_complete(bot.run())


if __name__ == "__main__":
    main()

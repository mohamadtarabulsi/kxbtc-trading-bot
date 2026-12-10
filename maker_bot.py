"""
Maker bot core functions: vol calculation, tier qualification, sizing, and maker fees.

Includes the MakerBot main loop: scan, entry modes (early + normal),
order management, settlement handling, and Telegram commands.
"""

import argparse
import asyncio
import logging
import math
import os
import signal
import time
from datetime import datetime, timezone
from decimal import Decimal

from dotenv import load_dotenv

logger = logging.getLogger("maker_bot")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAKER_FEE_MULTIPLIER = 0.0175

BASE_TIERS = [
    {"name": "T1", "min_dist": 140, "max_mr": 9, "max_bid": 0.85},
    {"name": "T2", "min_dist":  95, "max_mr": 7, "max_bid": 0.90},
    {"name": "T3", "min_dist":  70, "max_mr": 4, "max_bid": 0.85},
]

# ---------------------------------------------------------------------------
# Vol helpers
# ---------------------------------------------------------------------------

def compute_vol_ewma_abs(btc_prices: dict, ts: int, window: int = 30) -> float:
    """
    EWMA of absolute dollar BTC price changes per minute.

    Args:
        btc_prices: dict mapping unix_timestamp_string -> float price
        ts: current unix timestamp (int)
        window: number of minutes to look back

    Returns:
        EWMA vol floored at 10.
    """
    LAMBDA = 0.93

    # Collect timestamps within the window, sorted ascending
    timestamps = sorted(
        int(k) for k in btc_prices
        if (ts - window * 60) <= int(k) <= ts
    )

    if len(timestamps) < 2:
        return 10.0

    # Build list of absolute changes per minute gap
    changes = []
    for i in range(1, len(timestamps)):
        prev_price = btc_prices[str(timestamps[i - 1])]
        curr_price = btc_prices[str(timestamps[i])]
        changes.append(abs(curr_price - prev_price))

    if not changes:
        return 10.0

    # Seed with mean of first 3 changes (or fewer if not enough)
    seed_count = min(3, len(changes))
    vol = sum(changes[:seed_count]) / seed_count

    # Apply EWMA starting from the element after the seed
    for change in changes[seed_count:]:
        vol = LAMBDA * vol + (1 - LAMBDA) * change

    return max(vol, 10.0)


def compute_vol_scale(vol_per_min: float) -> float:
    """
    Scale factor derived from vol.  vol_per_min / 30, clamped [0.5, 3.0].
    """
    return max(0.5, min(vol_per_min / 30, 3.0))


# ---------------------------------------------------------------------------
# Tier qualification
# ---------------------------------------------------------------------------

def check_tier_qualification(dist: float, mr: float, bid: float,
                             vol_scale: float) -> tuple:
    """
    Check whether (dist, mr, bid) qualifies under any base tier after
    applying vol_scale to the distance threshold.

    Returns:
        (True, tier_name) if any tier qualifies, else (False, None).
        Tiers are checked in order T1 -> T2 -> T3; first match wins.
    """
    for tier in BASE_TIERS:
        scaled_dist = tier["min_dist"] * vol_scale
        if dist >= scaled_dist and mr <= tier["max_mr"] and bid <= tier["max_bid"]:
            return (True, tier["name"])
    return (False, None)


# ---------------------------------------------------------------------------
# Sizing
# ---------------------------------------------------------------------------

def compute_sizing(vol_per_min: float, balance: float) -> tuple:
    """
    Determine position sizing percentage and reason.

    Returns:
        (pct, reason_string)
    """
    if vol_per_min < 25:
        pct = 0.15
        reason = "low vol 1.5x"
    else:
        pct = 0.10
        reason = "normal vol"

    max_spend = min(balance * pct, 10000)  # noqa: F841 — available for callers
    return (pct, reason)


# ---------------------------------------------------------------------------
# Fees
# ---------------------------------------------------------------------------

def compute_maker_fee(price: float, contracts: int) -> float:
    """
    Maker fee = 0.0175 * contracts * price * (1 - price)
    """
    return MAKER_FEE_MULTIPLIER * contracts * price * (1 - price)


# ---------------------------------------------------------------------------
# Momentum / Trend / Speed helpers
# ---------------------------------------------------------------------------

def compute_btc_speed(prices, n_minutes=3):
    """
    Average absolute distance change per minute over last *n_minutes*.

    Uses the last n_minutes+1 prices. Returns abs(last - first) / n.
    """
    n = min(n_minutes, len(prices) - 1)
    if n <= 0:
        return 0.0
    return abs(prices[-1] - prices[-(n + 1)]) / n


# ---------------------------------------------------------------------------
# Entry logic
# ---------------------------------------------------------------------------

def should_cancel_early_order(posted_ts, now_ts, btc_crossed, tier_qualified,
                              mr):
    """
    Determine whether an early order should be cancelled.

    Returns a reason string, or None if no cancel is needed.
    Priority order:
        1. btc_crossed          -> "btc_crossed_strike"
        2. mr < 1               -> "mr_below_1"
        3. tier_qualified       -> "tier_qualified_handoff"
        4. age > 90s            -> "timeout_90s"
        5. None
    """
    if btc_crossed:
        return "btc_crossed_strike"
    if mr < 1:
        return "mr_below_1"
    if tier_qualified:
        return "tier_qualified_handoff"
    if now_ts - posted_ts > 90:
        return "timeout_90s"
    return None


# ---------------------------------------------------------------------------
# Order tracking
# ---------------------------------------------------------------------------

class OrderTracker:
    def __init__(self, order_id, ticker, side, limit_price, mode, tier, posted_ts):
        self.order_id = order_id
        self.ticker = ticker
        self.side = side
        self.limit_price = limit_price
        self.mode = mode       # "early" or "normal"
        self.tier = tier       # "T1", "T2", "T3"
        self.posted_ts = posted_ts
        self.fills = []        # list of {"price": float, "count": float, "cost": float}
        self.total_filled = 0
        self.total_cost = 0.0
        self.total_ordered = 0  # set by _post_maker_order for fill-based promotion
        self.penny_ahead_done = False  # True after one penny-ahead bump

    def record_fill(self, price, count, cost):
        self.fills.append({"price": price, "count": count, "cost": cost})
        self.total_filled += count
        self.total_cost += cost

    def avg_entry(self):
        if self.total_filled == 0:
            return 0
        return self.total_cost / self.total_filled

    def is_filled(self):
        return self.total_filled > 0


# ---------------------------------------------------------------------------
# In-memory session statistics
# ---------------------------------------------------------------------------

class StatsTracker:
    def __init__(self):
        self.wins = 0
        self.losses = 0
        self.session_pnl = 0.0
        self.daily_start_balance = 0
        self.peak_balance = 0
        self.daily_pnl = 0.0
        # Mode-split tracking
        self.early_count = 0
        self.early_wins = 0
        self.early_total_price = 0.0
        self.early_pnl = 0.0
        self.normal_count = 0
        self.normal_wins = 0
        self.normal_total_price = 0.0
        self.normal_pnl = 0.0
        # Fill rate tracking
        self.orders_posted = 0
        self.orders_filled = 0

    @property
    def early_avg_price(self):
        return self.early_total_price / self.early_count if self.early_count > 0 else 0

    @property
    def normal_avg_price(self):
        return self.normal_total_price / self.normal_count if self.normal_count > 0 else 0

    @property
    def avg_fill_price(self):
        total_count = self.early_count + self.normal_count
        if not total_count:
            return 0
        return (self.early_total_price + self.normal_total_price) / total_count

    def record_trade(self, mode, won, pnl, fill_price):
        """Record a completed trade."""
        if won:
            self.wins += 1
        else:
            self.losses += 1
        self.session_pnl += pnl
        self.daily_pnl += pnl

        if mode == "early":
            self.early_count += 1
            self.early_total_price += fill_price
            self.early_pnl += pnl
            if won:
                self.early_wins += 1
        else:
            self.normal_count += 1
            self.normal_total_price += fill_price
            self.normal_pnl += pnl
            if won:
                self.normal_wins += 1

    def daily_limit_hit(self, balance):
        """Returns True if drawdown from peak exceeds 25%."""
        if self.peak_balance <= 0:
            return False
        # Update peak (high-water mark)
        if balance > self.peak_balance:
            self.peak_balance = balance
        loss_pct = (self.peak_balance - balance) / self.peak_balance
        return loss_pct >= 0.25

    def reset_daily(self, balance):
        self.daily_start_balance = balance
        self.peak_balance = balance
        self.daily_pnl = 0.0



# ---------------------------------------------------------------------------
# MakerBot — main loop
# ---------------------------------------------------------------------------

class MakerBot:
    """KXBTC15M Nexus — real-time orderbook, 1-min trend filter.

    Vol: max(EWMA, max_5min_move).
    MR-adaptive distance with both-direction vol scaling:
      MR 0-2 (frontrun):  $20 × clamp(hybrid_vol/20, 0.5, 3.0)
      MR 2-4 (mid):       $100 × clamp(hybrid_vol/35, 0.5, 3.0)
      MR 4-6 (late):      $200 × clamp(hybrid_vol/35, 0.5, 3.0)
      MR 6+:              SKIP

    Entry: 70-99c maker only.
    Adaptive repost: 1s (MR<2), 10s (MR<4), 30s (MR>4).
    Consecutive loss pause: 5 losses → 30 min halt.
    Hold to settlement.
    """

    SCAN_INTERVAL = 0.25       # 250ms scan loop
    EARLY_TIMEOUT = 90         # seconds before early order is cancelled
    # No absolute contract cap — dynamic sizing from balance × sizing_pct
    # decides. Set to a high number instead of removing the min() calls so
    # Kalshi's own per-order limits still bind. Previously capped at 100.
    MAX_CONTRACTS = 100000
    MAX_SPEND = Decimal("10000")
    DAILY_LOSS_LIMIT = 0.25    # 25% of daily start balance

    def __init__(self, dry_run=False, auto_trade=False):
        load_dotenv()
        self.dry_run = dry_run

        # Lazy imports to avoid circular / env issues at module load time
        from kalshi_client import KalshiClient
        from kalshi_ws import KalshiWS
        from price_feed import PriceFeed

        self.kalshi = KalshiClient()
        self.kalshi.on_orders_paused = self._on_orders_paused
        self.kalshi_ws = KalshiWS()
        self.price_feed = PriceFeed()
        self.risk = None
        self.telegram = None

        self.stats = StatsTracker()

        # ── Strategy system ──
        # Named strategies with switchable rules
        # Each has: cap (max bid), min_bid (min bid), plus strategy-specific params
        self._strategies = {
            # Default strategy uses short-term trend alignment and a minimum
            # volatility threshold, then holds filled positions to settlement.
            "week1_vol20": {
                "name": "Trend alignment + volatility floor",
                "week1_vol20": True,
                "mr_min": 0, "mr_max": 7,
                "min_dist": 0,
                "cap": 0.94, "min_bid": 0.75,
                "min_vol": 20,
            },
            # Alternate bid-acceleration strategy.
            "bidaccel_trend3": {
                "name": "bidaccel + trend_min=3 (fallback)",
                "bidaccel": True,
                "mr_min": 0, "mr_max": 15,
                "min_dist": 0,
                "cap": 0.99, "min_bid": 0.10,
            },
            # Alternate trend strategy.
            "evo1_verified": {
                "name": "evo:1 verified (trend-3, MR 1-7)",
                "evo1": True,
                "mr_min": 1, "mr_max": 7,
                "min_dist": 0,
                "cap": 0.95, "min_bid": 0.55,
            },
        }
        self._active_strategy = "week1_vol20"
        self._vol_scale_mode = "off"  # kept for /scan display only; no effect on active strategies
        # Trend lookbacks (1m/3m/5m) are hardcoded ON for all active strategies
        # (enforced directly in the entry branches). These flags are retained
        # only so legacy display/log sites keep working.
        self._trend_1m = True
        self._trend_3m = True
        self._trend_5m = True
        # Order state
        self.resting_order = None       # OrderTracker or None
        self.current_position = None    # dict with ticker, side, contracts, entry_price, mode, tier
        self._traded_tickers = set()
        self._current_ticker = None
        self._current_strike = 0
        self._current_close_time = None
        self._next_contract_ticker = None
        self._pending_settlement_ticker = None  # ticker awaiting result from Kalshi
        self._pending_settlement_position = None  # saved position for background settlement
        self._shutdown = asyncio.Event()

        # BTC price history for momentum/speed  — (timestamp, price) tuples
        self._btc_history = []

        # Balance cache
        self._balance_cache = None
        self._balance_cache_ts = 0

        # Market list cache (REST is expensive at 250ms scan rate)
        self._market_cache = None
        self._market_cache_ts = 0
        self._MARKET_CACHE_TTL = 2.0  # refresh every 2 seconds

        # Configurable sizing (adjustable via Telegram /setsize)
        # Raised from 10%/15% to 15%/20% for aggressive recovery mode.
        self._sizing_pct_normal = 0.15   # 15%
        self._sizing_pct_low = 0.20      # 20% (low vol)

        # Bid history tracker for bidaccel_trend3 strategy.
        # Samples every second. Stores (ticker, unix_ts, yes_bid, no_bid).
        # Cleared on ticker change. Used to detect "bid rose ≥1c 3 consecutive
        # 60-second intervals" by reading bid at now, now-60, now-120, now-180.
        from collections import deque
        self._bid_history = deque(maxlen=400)  # ~6.6 min at 1s cadence
        self._last_bid_snapshot_second = None

        # REST latency tracking
        self._last_rest_latency = 0.0

        # Vol regime tracking (for logging transitions)
        self._last_vol_regime = None

        # Consecutive loss tracking + pause
        self._consecutive_losses = 0
        self._pause_until = 0.0       # unix timestamp; 0 = not paused
        self._MAX_CONSEC_LOSSES = 5   # pause after this many in a row
        self._PAUSE_DURATION = 1800   # 30 minutes

        # Toggleable settings (adjustable via Telegram)
        self._orderbook_pricing = True  # True=orderbook, False=ticker fallback

        # --- Manual trading / scanner alerter ---
        self._auto_trade = auto_trade
        self._alerts_enabled = True       # send Telegram alerts for signals
        self._alert_cooldown_sec = 180    # dedupe same signal on same ticker
        self._last_alerts = {}            # (ticker, sig_type) -> ts
        self._alert_history = []          # last 20 alerts for /signals
        self._manual_size = 25            # default suggested contracts in alerts
        self._last_btc_spike_ts = 0       # for spike detection dedupe

        # Background tasks for cleanup
        self._tasks = []

    # ------------------------------------------------------------------
    # Run — main entry point
    # ------------------------------------------------------------------

    async def run(self):
        """Start all subsystems and enter the scan loop."""
        # --- Price feed ---
        await self.price_feed.bootstrap_history()
        logger.info("Price feed ready: %d candles", len(self.price_feed.candle_closes_1min))
        self._tasks.append(asyncio.create_task(self.price_feed._ws_connect_coinbase()))
        self._tasks.append(asyncio.create_task(self.price_feed._ws_connect_kraken()))
        self._tasks.append(asyncio.create_task(self.price_feed._ws_connect_bitstamp()))
        self._tasks.append(asyncio.create_task(self.price_feed._ws_connect_gemini()))
        self._tasks.append(asyncio.create_task(self.price_feed.candle_aggregation_loop()))

        # Wait for at least one BTC price
        for _ in range(30):
            try:
                self.price_feed.get_brti_proxy()
                break
            except Exception:
                await asyncio.sleep(1)

        # --- Balance + Risk ---
        balance = await self.kalshi.get_balance()
        self._balance_cache = balance
        self._balance_cache_ts = time.time()

        from risk import RiskManager
        self.risk = RiskManager(balance)
        self.risk.peak_bankroll = balance
        self.risk.daily_pnl = Decimal("0")
        self.risk.consecutive_losses = 0
        self.risk.kill_switch_active = False
        self.risk.kill_switch_reason = ""

        if self.stats.daily_start_balance <= 0:
            self.stats.reset_daily(float(balance))

        # --- Kalshi WebSocket ---
        await self.kalshi_ws.connect()

        # Wire fill + order_update callbacks
        self.kalshi_ws.on_fill = self._on_fill_sync
        self.kalshi_ws.on_order_update = self._on_order_update_sync

        # --- Telegram ---
        try:
            token = os.getenv("TELEGRAM_BOT_TOKEN", "")
            chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
            if token and chat_id:
                from telegram_bot import TelegramNotifier
                self.telegram = TelegramNotifier(token, chat_id)
                # Don't call set_trading_bot — that's for simple_bot.py commands
                # We register our own commands via _register_telegram_commands
                await self._register_telegram_commands()
                try:
                    strat = self._strategies[self._active_strategy]
                    t1 = "ON" if self._trend_1m else "OFF"
                    t3 = "ON" if self._trend_3m else "OFF"
                    t5 = "ON" if self._trend_5m else "OFF"

                    # Build strategy description
                    if "evolved_tiers" in strat:
                        tier_lines = []
                        for et in strat["evolved_tiers"]:
                            tier_lines.append(f"MR 0-{et['mr_max']}: d>=${et['dist']} cap {et['cap']:.0%}")
                        strat_desc = "\n".join(f"\U000023F1 {t}" for t in tier_lines)
                    elif "tiers" in strat:
                        tier_lines = []
                        for mr_max, dist_req in strat["tiers"]:
                            tier_lines.append(f"MR 0-{mr_max}: d>=${dist_req}")
                        strat_desc = "\n".join(f"\U000023F1 {t}" for t in tier_lines)
                    else:
                        strat_desc = f"\U000023F1 {strat['name']}"

                    await self.telegram.send(
                        f"\U0001F7E2 BOT STARTED\n"
                        f"\n"
                        f"\U0001F4B0 Balance  ${balance}\n"
                        f"\U0001F4CA Record  {self.stats.wins}W/{self.stats.losses}L  ${self.stats.session_pnl:+.2f}\n"
                        f"\n"
                        f"\U0001F3AF Strategy: {self._active_strategy} ({strat['name']})\n"
                        f"{strat_desc}\n"
                        f"\n"
                        f"\U0001F6E1 Trend: 1m {t1} | 3m {t3} | 5m {t5}\n"
                        f"\U0001F4CA Vol scale: {self._vol_scale_mode}\n"
                        f"\U0001F4D6 Orderbook pricing | Maker only\n"
                    )
                except Exception:
                    pass
        except Exception as e:
            logger.warning("Telegram init failed: %s", e)

        # --- Cancel any leftover resting orders ---
        if not self.dry_run:
            try:
                await self.kalshi.batch_cancel_all()
                logger.info("Cleared any leftover resting orders")
            except Exception as e:
                logger.warning("Failed to clear leftover orders: %s", e)

        # --- Recover open positions from Kalshi (crash recovery) ---
        try:
            positions = await self.kalshi.get_positions()
            for pos in positions:
                count = float(pos.get("position_fp", pos.get("position", "0")))
                ticker = pos.get("ticker", pos.get("market_ticker", ""))
                if count != 0 and ticker.startswith("KXBTC15M"):
                    side = "yes" if count > 0 else "no"
                    # Get market info for entry price estimate
                    try:
                        mkt = await self.kalshi.get_market(ticker)
                        market_result = mkt.get("result", "")
                        if market_result in ("yes", "no"):
                            # Already settled — skip
                            logger.info("Recovered settled position %s (%s) — ignoring", ticker, market_result)
                            continue
                    except Exception:
                        pass
                    self.current_position = {
                        "ticker": ticker,
                        "side": side,
                        "contracts": int(abs(count)),
                        "entry_price": 0.70,  # approximate — exact price unknown after crash
                        "mode": "recovered",
                        "tier": "?",
                        "total_cost": 0,
                        "timestamp": time.time(),
                        "time_to_fill": 0,
                    }
                    self._traded_tickers.add(ticker)
                    logger.warning("RECOVERED position: %s %d %s (entry unknown)", side, int(abs(count)), ticker)
                    if self.telegram:
                        try:
                            await self.telegram.send(
                                f"RECOVERED position from crash:\n"
                                f"{side.upper()} {int(abs(count))} {ticker}\n"
                                f"Entry price unknown — holding to settlement"
                            )
                        except Exception:
                            pass
                    break  # only one position at a time
        except Exception as e:
            logger.warning("Position recovery failed: %s", e)

        # --- Signal handlers ---
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda: self._shutdown.set())

        # --- Scan loop ---
        logger.info("Nexus Maker Bot scan loop starting (%.0fms interval)", self.SCAN_INTERVAL * 1000)
        try:
            while not self._shutdown.is_set():
                try:
                    await self._scan()
                except Exception:
                    logger.error("Scan error", exc_info=True)
                await asyncio.sleep(self.SCAN_INTERVAL)
        finally:
            await self._cleanup()

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    async def _cleanup(self):
        """Graceful shutdown."""
        logger.info("Shutting down...")

        # Send shutdown alert before closing connections
        if self.telegram:
            try:
                pos_str = "None"
                if self.current_position:
                    p = self.current_position
                    pos_str = f"{p['side'].upper()} {p['contracts']} {p['ticker']}"
                total = self.stats.wins + self.stats.losses
                wr = (self.stats.wins / total * 100) if total > 0 else 0
                await self.telegram.send(
                    f"\U0001F534 BOT STOPPED\n"
                    f"\n"
                    f"\U0001F4CA {self.stats.wins}W/{self.stats.losses}L ({wr:.1f}%)  ${self.stats.session_pnl:+.2f}\n"
                    f"\U0001F4E6 Position  {pos_str}\n"
                    f"\U0001F4DD Resting  {'Yes' if self.resting_order else 'None'}"
                )
            except Exception:
                pass

        # Cancel resting order
        if self.resting_order:
            try:
                await self._cancel_resting_order("shutdown")
            except Exception:
                pass

        # Close connections
        try:
            await self.kalshi_ws.close()
        except Exception:
            pass
        try:
            await self.price_feed.close()
        except Exception:
            pass
        try:
            await self.kalshi.close()
        except Exception:
            pass

        # Cancel background tasks
        for t in self._tasks:
            if not t.done():
                t.cancel()
        for t in self._tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass

        # Stop Telegram
        if hasattr(self, '_telegram_app') and self._telegram_app:
            try:
                await self._telegram_app.updater.stop()
                await self._telegram_app.stop()
                await self._telegram_app.shutdown()
            except Exception:
                pass

        logger.info("Shutdown complete")

    # ------------------------------------------------------------------
    # Scan — single 250ms iteration
    # ------------------------------------------------------------------

    async def _scan(self):
        # 1. BTC price staleness
        btc_staleness = self.price_feed.get_price_staleness()
        if btc_staleness > 1.0:
            if btc_staleness > 5.0:
                logger.warning("BTC price stale: %.1fs", btc_staleness)
            return

        # 1b. Check pending settlement from previous contract
        if self._pending_settlement_ticker:
            ticker = self._pending_settlement_ticker
            try:
                result_data = await self.kalshi.get_market(ticker)
                result = result_data.get("result", "")
                if result in ("yes", "no"):
                    saved_pos = getattr(self, '_pending_settlement_position', None)
                    if saved_pos and saved_pos.get("ticker") == ticker:
                        # Temporarily restore position for settlement handler
                        new_contract_pos = self.current_position
                        self.current_position = saved_pos
                        await self._handle_settlement(ticker, result)
                        # Restore the new contract's position (if we entered one)
                        self.current_position = new_contract_pos
                    else:
                        logger.warning("Pending settlement %s -> %s but no saved position", ticker, result)
                    self._pending_settlement_ticker = None
                    self._pending_settlement_position = None
                    logger.info("Pending settlement resolved: %s -> %s", ticker, result)
            except Exception:
                pass  # will retry next scan

        # 2. Kalshi data staleness
        kalshi_age = self.kalshi_ws.ticker_age()
        if kalshi_age > 2.0 and self._current_ticker:
            logger.debug("Kalshi data stale: %.1fs", kalshi_age)

        # 3. Get active KXBTC15M contract (cached to avoid hammering REST)
        now = time.time()
        if self._market_cache is None or (now - self._market_cache_ts) >= self._MARKET_CACHE_TTL:
            try:
                self._market_cache = await self.kalshi.get_btc_markets()
                self._market_cache_ts = now
            except Exception as e:
                logger.warning("get_btc_markets failed: %s", e)
                if self._market_cache is None:
                    return
        markets = self._market_cache

        active_market = None
        for m in markets:
            ticker = m.get("ticker", "")
            if ticker.startswith("KXBTC15M") and m.get("status") in ("active", "open"):
                active_market = m
                break

        if not active_market:
            return

        new_ticker = active_market["ticker"]
        # Log ALL market fields once per contract for debugging strike issues
        if new_ticker != self._current_ticker:
            logger.info("RAW MARKET DATA for %s: %s", new_ticker,
                        {k: v for k, v in active_market.items()
                         if k in ("floor_strike", "cap_strike", "strike_price",
                                  "custom_strike", "strike_type", "yes_sub_title",
                                  "no_sub_title", "notional_value_dollars")})
        # Try multiple strike field names — Kalshi API may vary
        new_strike = 0
        for field in ("floor_strike", "cap_strike", "strike_price", "custom_strike"):
            val = active_market.get(field)
            if val is not None:
                try:
                    s = float(val)
                    if s > 1000:  # must be a real BTC price
                        new_strike = s
                        break
                except (ValueError, TypeError):
                    pass
        # Fallback: try to extract strike from subtitle (e.g., "above $72,032")
        if new_strike == 0:
            import re
            for sub_field in ("yes_sub_title", "no_sub_title"):
                subtitle = active_market.get(sub_field, "") or ""
                matches = re.findall(r"\$?([\d,]+\.?\d*)", subtitle)
                for match in matches:
                    try:
                        val = float(match.replace(",", ""))
                        if val > 10000:
                            new_strike = val
                            logger.info("Strike from subtitle '%s': $%.2f", subtitle, val)
                            break
                    except ValueError:
                        pass
                if new_strike > 0:
                    break
        # Fallback: fetch event title which contains "$XX,XXX.XX target"
        if new_strike == 0:
            import re
            event_ticker = active_market.get("event_ticker", "")
            if event_ticker:
                try:
                    event_data = await self.kalshi.get_event(event_ticker)
                    event_title = event_data.get("title", "") or ""
                    matches = re.findall(r"\$?([\d,]+\.?\d*)", event_title)
                    for match in matches:
                        try:
                            val = float(match.replace(",", ""))
                            if val > 10000:
                                new_strike = val
                                logger.info("Strike from event title '%s': $%.2f", event_title, val)
                                break
                        except ValueError:
                            pass
                except Exception as e:
                    logger.debug("Event fetch failed for %s: %s", event_ticker, e)

        if new_strike == 0:
            # Only log once per contract to avoid spam
            last_fail = getattr(self, '_last_strike_fail_ticker', '')
            if new_ticker != last_fail:
                logger.error("Strike parse FAILED for %s — ALL fields: %s",
                             new_ticker, dict(active_market))
                self._last_strike_fail_ticker = new_ticker
        close_str = active_market.get("close_time", "")

        # 4. Contract transition
        if new_ticker != self._current_ticker:
            if self._current_ticker is not None:
                await self._handle_contract_transition(new_ticker)
            self._current_ticker = new_ticker
            self._current_strike = new_strike
            try:
                self._current_close_time = datetime.fromisoformat(
                    close_str.replace("Z", "+00:00")
                )
            except Exception:
                self._current_close_time = None
            await self.kalshi_ws.subscribe(new_ticker)
            self.kalshi_ws._spread_history.clear()
            self.kalshi_ws._ob_update_count = 0
            logger.info("Tracking contract: %s  strike=$%.0f", new_ticker, new_strike)

        strike = self._current_strike
        if strike <= 0:
            return

        # Sanity check: strike must be near current BTC price
        try:
            btc_sanity = float(self.price_feed.get_brti_proxy())
            if abs(btc_sanity - strike) > 5000:
                logger.warning("Strike sanity FAIL: strike=$%.0f btc=$%.0f (diff=$%.0f), skipping",
                               strike, btc_sanity, abs(btc_sanity - strike))
                return
        except Exception:
            pass

        # 5. Minutes remaining
        mr = self.compute_minutes_remaining()

        # 5b. Settlement check — non-blocking background task
        if self.current_position and mr is not None and mr <= 0.1:
            settle_cooldown = getattr(self, '_last_settle_check_ts', 0)
            if time.time() - settle_cooldown >= 20:
                self._last_settle_check_ts = time.time()
                asyncio.create_task(self._check_settlement_via_api())

        if mr is None or mr < 0:
            return
        # Don't enter new positions in the last 15 seconds — order won't fill
        can_enter = mr >= 0.25

        # 6. Prefetch next contract when MR < 1.5
        if mr < 1.5 and self._next_contract_ticker is None:
            self._prefetch_next_contract(markets)

        # 8. Daily loss limit
        balance = await self.get_current_bankroll()
        if self.stats.daily_limit_hit(float(balance)):
            if not (self.risk and self.risk.kill_switch_active):
                logger.warning("Daily loss limit hit — cancelling all orders")
                # Cancel any resting order IMMEDIATELY
                if self.resting_order:
                    await self._cancel_resting_order("daily_loss_limit")
                try:
                    await self.kalshi.batch_cancel_all()
                except Exception:
                    pass
                if self.risk:
                    self.risk.activate_kill_switch("Daily loss limit (25%)")
                if self.telegram:
                    try:
                        await self.telegram.send("DAILY LOSS LIMIT (25%) — all orders cancelled, trading halted\n\nUse /resume confirm to resume", level="CRITICAL")
                    except Exception:
                        pass
            return

        if self.risk and self.risk.kill_switch_active:
            return

        # 8b. Consecutive loss pause flag (blocks new entries, not order management)
        loss_paused = time.time() < self._pause_until

        # 9. Compute entry signals
        try:
            btc_price = float(self.price_feed.get_brti_proxy())
        except Exception:
            return

        distance = btc_price - strike
        abs_dist = abs(distance)
        side = "yes" if distance > 0 else "no"
        distance_sign = 1 if distance > 0 else -1

        # Vol
        candles = list(self.price_feed.candle_closes_1min)
        candle_prices_float = [float(c) for c in candles[-35:]] if candles else []
        vol_per_min = 10.0
        if len(candle_prices_float) >= 2:
            # Build a simple btc_prices dict for compute_vol_ewma_abs
            now_ts = int(time.time())
            btc_dict = {}
            for i, p in enumerate(candle_prices_float):
                ts_key = str(now_ts - (len(candle_prices_float) - 1 - i) * 60)
                btc_dict[ts_key] = p
            vol_per_min = compute_vol_ewma_abs(btc_dict, now_ts)
        vol_scale = compute_vol_scale(vol_per_min)

        # 9a. Bid-history snapshot for bidaccel_trend3 strategy.
        # Snapshot every second from the live orderbook. Keeps ~6.6 min
        # per contract; cleared when ticker changes.
        try:
            yes_bid_live = self.kalshi_ws.current_yes_bid
            yes_ask_live = self.kalshi_ws.current_yes_ask
            if yes_bid_live is not None and yes_ask_live is not None:
                now_sec = int(time.time())
                if now_sec != self._last_bid_snapshot_second:
                    # Reset history on ticker change
                    if self._bid_history and self._bid_history[-1][0] != self._current_ticker:
                        self._bid_history.clear()
                    # no-bid approximation: 1 - yes_ask
                    no_bid_live = max(0.0, 1.0 - float(yes_ask_live))
                    self._bid_history.append(
                        (self._current_ticker, now_sec,
                         float(yes_bid_live), no_bid_live)
                    )
                    self._last_bid_snapshot_second = now_sec
        except Exception:
            pass

        # Log vol regime transitions
        if vol_per_min < 25:
            regime = "low"
        elif vol_per_min < 70:
            regime = "normal"
        elif vol_per_min < 150:
            regime = "high"
        else:
            regime = "extreme"
        if self._last_vol_regime is not None and regime != self._last_vol_regime:
            logger.info("Vol regime change: %s -> %s (vol=$%.0f/min, scale=%.2f)",
                        self._last_vol_regime, regime, vol_per_min, vol_scale)
        self._last_vol_regime = regime

        # 10. Check yes bid from WS
        yes_bid_cents = self.kalshi_ws.current_yes_bid
        yes_ask_cents = self.kalshi_ws.current_yes_ask

        # BTC crossed strike?
        btc_crossed = (side == "yes" and btc_price < strike) or (side == "no" and btc_price > strike)

        # 10b. Dry run: simulate fill after 30 seconds
        if self.dry_run and self.resting_order and not self.current_position:
            age = time.time() - self.resting_order.posted_ts
            if age >= 30:
                tracker = self.resting_order
                fill_price = tracker.limit_price
                count = tracker.total_ordered or 4
                cost = fill_price * count
                tracker.record_fill(fill_price, count, cost)
                logger.info("[DRY RUN] Simulated fill: %s %d @ %.2f after %.0fs",
                            tracker.side, count, fill_price, age)
                self._set_position_from_tracker(tracker, count)
                self.resting_order = None
                if self.telegram:
                    try:
                        await self.telegram.send(
                            f"[DRY RUN] FILL: {tracker.side.upper()} {count} @ {int(fill_price*100)}c\n"
                            f"Simulated fill after {age:.0f}s"
                        )
                    except Exception:
                        pass

        # 11. Resting order management
        if self.resting_order and not self.current_position:
            order = self.resting_order
            age = time.time() - order.posted_ts

            if btc_crossed:
                await self._cancel_resting_order("btc_crossed_strike")
            elif mr < 0.5:
                await self._cancel_resting_order("mr_below_0.5")
            else:
                # ── CONTINUOUS REPOST: check every scan (~1s) ──
                # Only cancel if entry conditions are no longer met.
                # Repost immediately if bid price changed.

                if not order.is_filled():
                    should_cancel = False
                    cancel_reason = ""
                    _strat_live = self._strategies.get(self._active_strategy, {})

                    # Cancel if BTC crossed strike
                    if (order.side == "yes" and btc_price < strike) or \
                       (order.side == "no" and btc_price > strike):
                        should_cancel = True; cancel_reason = "btc_crossed"

                    # Full trend re-check: all three lookbacks (1m/3m/5m)
                    # must stay aligned with our side. Applies to all
                    # active strategies that require trend_min=3.
                    if not should_cancel:
                        candles_1m = [float(c) for c in self.price_feed.candle_closes_1min]
                        if len(candles_1m) < 6:
                            should_cancel = True; cancel_reason = "trend_insufficient_history"
                        else:
                            for idx, label in ((2, "1m"), (4, "3m"), (6, "5m")):
                                btc_ago = candles_1m[-idx]
                                if (side == "yes" and btc_price < btc_ago) or \
                                   (side == "no" and btc_price > btc_ago):
                                    should_cancel = True
                                    cancel_reason = f"{label}_trend_reversed"
                                    break

                    # Vol re-check for week1_vol20
                    if not should_cancel and _strat_live.get("week1_vol20"):
                        min_vol_r = _strat_live.get("min_vol", 0)
                        if min_vol_r > 0:
                            candles_r = [float(c) for c in self.price_feed.candle_closes_1min]
                            if len(candles_r) >= 3:
                                avg_move_r = sum(abs(candles_r[i] - candles_r[i+1]) for i in range(len(candles_r)-1)) / max(len(candles_r)-1, 1)
                                if avg_move_r < min_vol_r:
                                    should_cancel = True; cancel_reason = f"vol_dropped_{avg_move_r:.0f}"
                            else:
                                should_cancel = True; cancel_reason = "vol_insufficient_history"

                    if should_cancel:
                        logger.info("ORDER CANCEL: %s", cancel_reason)
                        await self._cancel_resting_order(cancel_reason)
                    else:
                        # Repost every scan — track bid as fast as possible
                        new_bid = self._get_entry_bid(distance_sign)
                        old_bid = order.limit_price
                        if new_bid is not None and new_bid != old_bid:
                            _rs = self._strategies.get(self._active_strategy, {})
                            repost_cap = _rs.get("cap", 0.85)
                            repost_min = _rs.get("min_bid", 0.01)
                            if repost_min <= new_bid <= repost_cap:
                                logger.info("REPOST: bid %.2f → %.2f (age %.0fs)", old_bid, new_bid, age)
                                mode = order.mode; tier = order.tier
                                await self._cancel_resting_order("repost")
                                if not self.current_position and not self.resting_order:
                                    await self._post_maker_order(distance_sign, new_bid, mode, tier, mr=mr, dist=abs_dist, vol_scale=vol_scale)
                            elif new_bid > repost_cap:
                                logger.info("ORDER CANCEL: bid %.2f > cap %.2f", new_bid, repost_cap)
                                await self._cancel_resting_order("bid_over_cap")

        # 12. Entry logic — MR-adaptive distance, skip MR > 6
        if not self.current_position and not self.resting_order and can_enter and not loss_paused:
            # Anti-churn: skip tickers we already traded
            if self._current_ticker in self._traded_tickers:
                pass
            else:
                # ============================================================
                # STRATEGY ENGINE: week1_vol20 (default) / bidaccel_trend3 /
                # evo1_verified. Switch with /strategy <name>.
                # ============================================================
                strat = self._strategies.get(self._active_strategy, self._strategies["week1_vol20"])

                # Check if entry qualifies
                qualifies_now = False
                entry_cap = strat.get("cap", 0.85)
                vs = 1.0  # no vol scaling for active strategies

                # Shared trend check — all three lookbacks (1m/3m/5m) must
                # align with our side. Blocks if
                # history is too short. Used by week1_vol20, bidaccel, evo1.
                candles_1m_live = [float(c) for c in self.price_feed.candle_closes_1min]

                def _trends_all_aligned():
                    if len(candles_1m_live) < 6:
                        return False
                    for idx in (2, 4, 6):
                        btc_ago = candles_1m_live[-idx]
                        against = (side == "yes" and btc_price < btc_ago) or \
                                  (side == "no" and btc_price > btc_ago)
                        if against:
                            return False
                    return True

                if strat.get("week1_vol20"):
                    # week1_vol20 — DEFAULT. Requires ALL:
                    #   (a) MR in [mr_min, mr_max]
                    #   (b) distance >= min_dist
                    #   (c) 5-min avg |Δ BTC| >= min_vol ($/min)
                    #   (d) 1m/3m/5m BTC trends all aligned with our side
                    # Bid range (min_bid..cap) enforced below at order post.
                    mr_min_w = strat.get("mr_min", 0)
                    mr_max_w = strat.get("mr_max", 7)
                    min_dist_w = strat.get("min_dist", 0)
                    min_vol_w = strat.get("min_vol", 0)
                    if mr_min_w <= mr <= mr_max_w and abs_dist >= min_dist_w:
                        vol_ok = True
                        if min_vol_w > 0:
                            if len(candles_1m_live) >= 3:
                                avg_move = sum(abs(candles_1m_live[i] - candles_1m_live[i+1]) for i in range(len(candles_1m_live)-1)) / max(len(candles_1m_live)-1, 1)
                                if avg_move < min_vol_w:
                                    vol_ok = False
                            else:
                                vol_ok = False
                        if vol_ok and _trends_all_aligned():
                            qualifies_now = True
                elif strat.get("bidaccel"):
                    # bidaccel_trend3 fallback — bid acceleration + 3/3 trends.
                    mr_min_b = strat.get("mr_min", 0)
                    mr_max_b = strat.get("mr_max", 15)
                    min_dist_b = strat.get("min_dist", 0)
                    if mr_min_b <= mr <= mr_max_b and abs_dist >= min_dist_b and _trends_all_aligned():
                        samples = [h for h in list(self._bid_history)
                                   if h[0] == self._current_ticker]
                        if len(samples) >= 4:
                            now_sec_b = samples[-1][1]
                            if now_sec_b - samples[0][1] >= 180:
                                def _bid_at(target_ts):
                                    closest = min(samples, key=lambda s: abs(s[1] - target_ts))
                                    if abs(closest[1] - target_ts) > 20:
                                        return None
                                    return closest[2] if side == "yes" else closest[3]
                                b_now = _bid_at(now_sec_b)
                                b_60 = _bid_at(now_sec_b - 60)
                                b_120 = _bid_at(now_sec_b - 120)
                                b_180 = _bid_at(now_sec_b - 180)
                                if None not in (b_now, b_60, b_120, b_180):
                                    rose_3_bars = (
                                        b_now - b_60 >= 0.01 and
                                        b_60 - b_120 >= 0.01 and
                                        b_120 - b_180 >= 0.01
                                    )
                                    if rose_3_bars:
                                        qualifies_now = True
                elif strat.get("evo1"):
                    # evo:1 fallback — MR 1-7 + bid 0.55-0.95 + 3/3 trends.
                    mr_min_e = strat.get("mr_min", 1)
                    mr_max_e = strat.get("mr_max", 7)
                    min_dist_e = strat.get("min_dist", 0)
                    if mr_min_e <= mr <= mr_max_e and abs_dist >= min_dist_e and _trends_all_aligned():
                        qualifies_now = True

                if qualifies_now:
                    cap = entry_cap
                    min_bid = strat.get("min_bid", 0.01)
                    bid = self._get_entry_bid(distance_sign)
                    if bid is not None and min_bid <= bid <= cap:
                        yes_ask_c = self.kalshi_ws.current_yes_ask
                        yes_bid_c = self.kalshi_ws.current_yes_bid
                        if yes_ask_c is not None and yes_bid_c is not None:
                            # Skip if spread is too wide (>10c) — bid won't fill
                            spread = abs(yes_ask_c - yes_bid_c)
                            if spread <= 0.10 and self._auto_trade:
                                mode = self._active_strategy
                                tier = f"{self._active_strategy.upper()}d{abs_dist:.0f}"
                                logger.info(
                                    "%s ENTRY: dist=$%.0f mr=%.1f bid=%.2f vol=$%.0f vs=%.2f spread=%.0fc",
                                    self._active_strategy.upper(), abs_dist, mr, bid, vol_per_min, vs, spread*100,
                                )
                                await self._post_maker_order(
                                    distance_sign, bid, mode, tier,
                                    mr=mr, dist=abs_dist, vol_scale=vs,
                                )

        # 12b. SCANNER/ALERTER — evaluate manual-trading signals every scan
        if self._alerts_enabled and self._current_ticker and self._current_strike:
            try:
                await self._evaluate_manual_signals(
                    ticker=self._current_ticker, btc_price=btc_price,
                    strike=self._current_strike, mr=mr if mr is not None else 0.0,
                    abs_dist=abs(btc_price - self._current_strike) if self._current_strike else 0,
                    vol_per_min=vol_per_min,
                )
            except Exception as e:
                logger.debug("Scanner alert error: %s", e)

        # 13. Track BTC price history
        self._btc_history.append((time.time(), btc_price))
        # Keep last 5 minutes at ~4 samples/sec
        if len(self._btc_history) > 2400:
            self._btc_history = self._btc_history[-1200:]  # keep ~5 min at 4 samples/sec

    # ------------------------------------------------------------------
    # Contract transition
    # ------------------------------------------------------------------

    async def _handle_contract_transition(self, new_ticker):
        """Handle transition from one 15-min contract to the next."""
        old_ticker = self._current_ticker
        logger.info("Contract transition: %s -> %s", old_ticker, new_ticker)

        # Cancel any resting order
        if self.resting_order:
            try:
                await self._cancel_resting_order("contract_transition")
            except Exception:
                logger.warning("Failed to cancel resting order on transition")

        # Save old position for background settlement, clear immediately
        # so new contract can trade without waiting for Kalshi result
        if self.current_position and self.current_position.get("ticker") == old_ticker:
            self._pending_settlement_position = dict(self.current_position)
            self._pending_settlement_ticker = old_ticker
            self.current_position = None  # unblock new entries immediately
            logger.info("Saved position for background settlement: %s", old_ticker)
            # Try to settle immediately (non-blocking)
            try:
                result_data = await self.kalshi.get_market(old_ticker)
                result = result_data.get("result", "")
                if result in ("yes", "no"):
                    # Temporarily restore position for _handle_settlement
                    self.current_position = self._pending_settlement_position
                    await self._handle_settlement(old_ticker, result)
                    self._pending_settlement_ticker = None
                    self._pending_settlement_position = None
            except Exception as e:
                logger.debug("Immediate settlement check failed: %s (will retry)", e)

        # Unsubscribe old ticker
        if old_ticker:
            try:
                await self.kalshi_ws.unsubscribe(old_ticker)
            except Exception:
                pass

        # Reset state
        self._next_contract_ticker = None

    # ------------------------------------------------------------------
    # Bid helper
    # ------------------------------------------------------------------

    def _get_entry_bid(self, distance_sign):
        """Return the bid price in dollars (0-1 range) for our side.

        Yes side: use yes_bid from WS (already in dollars).
        No side: no_bid = 1 - yes_ask (already in dollars).
        """
        yes_bid = self.kalshi_ws.current_yes_bid
        yes_ask = self.kalshi_ws.current_yes_ask

        if yes_bid is None or yes_ask is None:
            return None

        if distance_sign > 0:
            bid = float(yes_bid)  # already in dollars
        else:
            bid = 1.0 - float(yes_ask)  # no_bid = 1 - yes_ask

        # Sanity check — silently skip extreme prices (normal near expiry)
        if bid < 0.01 or bid > 0.99:
            return None
        return bid

    # ------------------------------------------------------------------
    # Manual-trading scanner / alerter
    # ------------------------------------------------------------------

    def _alert_ok(self, ticker, sig_type):
        """Cooldown check — don't spam same signal on same ticker."""
        key = (ticker, sig_type)
        now = time.time()
        last = self._last_alerts.get(key, 0)
        if now - last < self._alert_cooldown_sec: return False
        self._last_alerts[key] = now
        return True

    def _trends_aligned_count(self, side, btc_now):
        """How many of 1m/3m/5m BTC trends align with side. Returns 0-3."""
        candles = [float(c) for c in self.price_feed.candle_closes_1min]
        if len(candles) < 6: return -1  # insufficient history
        aligned = 0
        for idx in (2, 4, 6):
            btc_ago = candles[-idx]
            if side == "yes" and btc_now > btc_ago: aligned += 1
            elif side == "no" and btc_now < btc_ago: aligned += 1
        return aligned

    def _btc_velocity(self, seconds_back=10):
        """BTC $ moved in last N seconds (from _btc_history)."""
        if len(self._btc_history) < 2: return 0
        now_ts, now_p = self._btc_history[-1]
        target = now_ts - seconds_back
        for ts, p in reversed(self._btc_history):
            if ts <= target:
                return now_p - p
        return 0

    def _bid_moved_recently(self, side, window_sec=60):
        """How much has our-side bid moved in last N seconds."""
        samples = [h for h in list(self._bid_history) if h[0] == self._current_ticker]
        if len(samples) < 2: return None
        now_s = samples[-1][1]
        bid_now = samples[-1][2] if side == "yes" else samples[-1][3]
        target = now_s - window_sec
        prior = min(samples, key=lambda s: abs(s[1] - target))
        if abs(prior[1] - target) > 20: return None
        bid_then = prior[2] if side == "yes" else prior[3]
        if bid_now is None or bid_then is None: return None
        return bid_now - bid_then

    async def _send_alert(self, sig_type, title, lines):
        """Push a structured alert to Telegram + log."""
        if not self.telegram: return
        msg = f"{title}\n" + "\n".join(lines)
        try:
            await self.telegram.send(msg, level="INFO")
        except Exception:
            pass
        self._alert_history.append({"ts": time.time(), "type": sig_type, "msg": msg})
        if len(self._alert_history) > 20:
            self._alert_history = self._alert_history[-20:]
        logger.info("ALERT %s", sig_type)

    async def _evaluate_manual_signals(self, ticker, btc_price, strike, mr, abs_dist, vol_per_min):
        """Scanner: ONE validated ENTRY rule + exit alerts for open positions.

        ENTRY:
          - MR 2-7 minutes remaining
          - Distance 25-75 from strike (tighter — 75+ is negative EV)
          - Bid on winning side is 75-88c
          - At least 2 of 3 BTC trends aligned (1m/3m/5m)
          - BTC moved >$10 toward winner in last 60 seconds

        EXIT (while holding):
          - Bid +5c from entry → scalp exit
          - BTC crossed strike → cut loss
        """
        distance = btc_price - strike
        side = "yes" if distance > 0 else "no"
        yes_bid = self.kalshi_ws.current_yes_bid
        yes_ask = self.kalshi_ws.current_yes_ask
        if yes_bid is None or yes_ask is None: return
        our_bid = yes_bid if side == "yes" else (1 - yes_ask)

        # --- ENTRY RULE ---
        in_mr = 2 <= mr <= 7
        in_dist = 25 <= abs_dist <= 75
        in_bid = 0.75 <= our_bid <= 0.88
        if in_mr and in_dist and in_bid:
            candles = [float(c) for c in self.price_feed.candle_closes_1min]
            if len(candles) >= 6:
                sign = 1 if side == "yes" else -1
                bp_60 = candles[-2]
                bp_180 = candles[-4]
                bp_300 = candles[-6]
                trends = sum(1 for p in (bp_60, bp_180, bp_300) if sign * (btc_price - p) > 0)
                move_60 = sign * (btc_price - bp_60)
                if trends >= 2 and move_60 > 10:
                    if self._alert_ok(ticker, "entry"):
                        await self._send_alert(
                            "entry",
                            "🟢 ENTRY SIGNAL",
                            [f"📊 {ticker}",
                             f"Strike ${strike:,.0f} | BTC ${btc_price:,.0f}",
                             f"BUY {side.upper()} at {our_bid*100:.0f}c",
                             f"MR {mr:.1f}m | Dist ${abs_dist:,.0f} | Trends {trends}/3",
                             f"BTC +${move_60:.0f} toward winner in 60s",
                             f"Fill at 75-88c. Target: +5c or settle.",
                             f"⚠️ Cut if BTC crosses strike"])

        # --- EXIT ALERTS (if position open) ---
        if not self.current_position: return
        pos = self.current_position
        pos_side = pos.get("side")
        pos_entry = pos.get("entry_price", 0)
        pos_contracts = pos.get("contracts", 0)
        if not pos_side or pos_entry <= 0: return
        current_bid = yes_bid if pos_side == "yes" else (1 - yes_ask)
        pos_sign = 1 if pos_side == "yes" else -1

        # === SCALP EXIT at +5c ===
        if current_bid - pos_entry >= 0.05:
            if self._alert_ok(ticker, "exit_scalp"):
                profit = (current_bid - pos_entry) * pos_contracts
                await self._send_alert(
                    "exit_scalp",
                    "💰 SCALP EXIT — bid +5c",
                    [f"{pos_side.upper()} × {pos_contracts} @ {pos_entry*100:.0f}c",
                     f"Current bid: {current_bid*100:.0f}c (+{(current_bid-pos_entry)*100:.0f}c)",
                     f"Sell for +${profit:.2f}, or hold for +${(1-pos_entry)*pos_contracts:.2f}"])

        # === BTC CROSSED STRIKE (already too late — cut loss) ===
        bad_cross = ((pos_side == "yes" and btc_price < strike) or
                     (pos_side == "no" and btc_price > strike))
        if bad_cross:
            if self._alert_ok(ticker, "exit_cross"):
                await self._send_alert(
                    "exit_cross",
                    "🚨 BTC CROSSED STRIKE — EXIT NOW",
                    [f"{pos_side.upper()} × {pos_contracts} @ {pos_entry*100:.0f}c",
                     f"BTC ${btc_price:,.0f} | Strike ${strike:,.0f}",
                     f"You are losing. Sell at {current_bid*100:.0f}c.",
                     f"MR {mr:.1f}m remaining"])
            return  # already crossed — no further warnings needed

        # === PREDICTIVE: BTC heading toward strike, projected cross before settle ===
        # Compute velocity TOWARD strike in last 60s
        vel_60_total = self._btc_velocity(60)  # $ per minute
        vel_toward_strike = -pos_sign * vel_60_total  # positive = moving toward strike
        if vel_toward_strike > 5 and abs_dist > 0:
            # minutes until BTC reaches strike at this velocity
            mins_to_cross = abs_dist / vel_toward_strike
            # warn if cross projected within remaining MR
            if mins_to_cross < mr:
                if self._alert_ok(ticker, "warn_cross_projected"):
                    await self._send_alert(
                        "warn_cross_projected",
                        f"⚠️ BTC TRENDING TOWARD STRIKE — projected cross in {mins_to_cross:.1f}m",
                        [f"{pos_side.upper()} × {pos_contracts} @ {pos_entry*100:.0f}c",
                         f"BTC ${btc_price:,.0f} | Strike ${strike:,.0f} | Dist ${abs_dist:.0f}",
                         f"Speed toward strike: ${vel_toward_strike:.0f}/min",
                         f"Projected cross in {mins_to_cross:.1f}m (MR {mr:.1f}m remaining)",
                         f"Current bid: {current_bid*100:.0f}c",
                         f"💡 Consider exit before BTC crosses — margin is thin"])

        # === PREDICTIVE: momentum flipped against you ===
        # BTC was moving AWAY from strike, now moving TOWARD it
        vel_30 = self._btc_velocity(30)
        vel_180 = self._btc_velocity(180)
        was_moving_away = -pos_sign * vel_180 < -5  # 3m ago: BTC moving away from strike
        now_moving_toward = -pos_sign * vel_30 > 5  # last 30s: BTC moving toward strike
        if was_moving_away and now_moving_toward:
            if self._alert_ok(ticker, "warn_momentum_flipped"):
                await self._send_alert(
                    "warn_momentum_flipped",
                    "🔄 MOMENTUM FLIPPED AGAINST YOU",
                    [f"{pos_side.upper()} × {pos_contracts} @ {pos_entry*100:.0f}c",
                     f"BTC was moving AWAY from strike (${-pos_sign*vel_180:+.0f}/m)",
                     f"Last 30s: moving TOWARD strike (${vel_toward_strike:+.0f}/m)",
                     f"MR {mr:.1f}m | Dist ${abs_dist:.0f}",
                     f"💡 Consider selling at {current_bid*100:.0f}c before BTC closes in"])

        # === PREDICTIVE: distance halved rapidly ===
        # If dist dropped fast (>30% in 60s) AND BTC still heading toward strike
        candles_live = [float(c) for c in self.price_feed.candle_closes_1min]
        if len(candles_live) >= 2:
            btc_1m_ago = candles_live[-2]
            dist_1m_ago = abs(btc_1m_ago - strike)
            # Also must have been on same side 1m ago (not flipped yet)
            same_side_1m = ((pos_side == "yes" and btc_1m_ago > strike) or
                            (pos_side == "no" and btc_1m_ago < strike))
            if same_side_1m and dist_1m_ago > 0:
                dist_shrink_pct = (dist_1m_ago - abs_dist) / dist_1m_ago
                if dist_shrink_pct > 0.30 and abs_dist < 40:
                    if self._alert_ok(ticker, "warn_dist_collapse"):
                        await self._send_alert(
                            "warn_dist_collapse",
                            f"🔻 DIST COLLAPSING — {dist_shrink_pct*100:.0f}% in 60s",
                            [f"{pos_side.upper()} × {pos_contracts} @ {pos_entry*100:.0f}c",
                             f"Dist 1m ago: ${dist_1m_ago:.0f} → now ${abs_dist:.0f}",
                             f"BTC ${btc_price:,.0f} vs Strike ${strike:,.0f}",
                             f"MR {mr:.1f}m | Bid {current_bid*100:.0f}c",
                             f"💡 BTC rushing to strike — exit likely wise"])

    # ------------------------------------------------------------------
    # Post maker order
    # ------------------------------------------------------------------

    async def _post_maker_order(self, distance_sign, bid_price, mode, tier,
                               mr=0, dist=0, vol_scale=1.0):
        """Compute sizing and post a maker-only order.

        Guards: skips if a position or resting order already exists.
        """
        # Guard: don't double-up
        if self.current_position or self.resting_order:
            return

        side = "yes" if distance_sign > 0 else "no"

        # Sizing
        balance = await self.get_current_bankroll()
        vol_per_min = 10.0
        candles = list(self.price_feed.candle_closes_1min)
        if len(candles) >= 2:
            now_ts = int(time.time())
            btc_dict = {}
            prices_f = [float(c) for c in candles[-35:]]
            for i, p in enumerate(prices_f):
                ts_key = str(now_ts - (len(prices_f) - 1 - i) * 60)
                btc_dict[ts_key] = p
            vol_per_min = compute_vol_ewma_abs(btc_dict, now_ts)

        if vol_per_min < 25:
            pct = self._sizing_pct_low
            sizing_reason = f"low vol {pct*100:.1f}%"
        else:
            pct = self._sizing_pct_normal
            sizing_reason = f"normal {pct*100:.1f}%"

        spend = float(balance) * pct
        spend = min(spend, float(self.MAX_SPEND))
        if spend <= 0 or bid_price <= 0:
            return

        contracts = int(spend / bid_price)
        contracts = min(contracts, self.MAX_CONTRACTS)
        if contracts <= 0:
            return

        # Risk pre-trade check
        if self.risk:
            position_cost = Decimal(str(bid_price)) * Decimal(str(contracts))
            ok, reason = self.risk.check_pre_trade(
                balance, position_cost, [self.current_position] if self.current_position else []
            )
            if not ok:
                logger.info("Risk blocked: %s", reason)
                return

        # Place order
        vol_est = vol_scale * 30
        prefix = "[DRY RUN] " if self.dry_run else ""

        if self.dry_run:
            logger.info(
                "DRY RUN: WOULD POST %s %dx @ %.2f | MR=%.1f dist=$%.0f vol=$%.0f tier=%s mode=%s",
                side, contracts, bid_price, mr, dist, vol_est, tier, mode,
            )
            # Simulate: create a fake order that "fills" after 30s
            order_id = f"dry-{int(time.time())}"
            status = "resting"
            fill_count = 0
        else:
            price_decimal = Decimal(str(round(bid_price, 2)))
            try:
                resp = await self.kalshi.create_order(
                    ticker=self._current_ticker,
                    side=side,
                    count=contracts,
                    price=price_decimal,
                    post_only=True,
                )
            except Exception as e:
                logger.error("Order creation failed: %s", e)
                return
            order_id = resp.get("order_id", "")
            status = resp.get("status", "")
            fill_count = int(float(resp.get("fill_count_fp", "0")))

        logger.info(
            "%sOrder placed: %s %s %d @ %.2f  mode=%s tier=%s  MR=%.1f dist=$%.0f vol=$%.0f scale=%.2f  status=%s  fills=%d",
            prefix, side, self._current_ticker, contracts, bid_price, mode, tier,
            mr, dist, vol_est, vol_scale, status, fill_count,
        )

        # Create tracker
        tracker = OrderTracker(
            order_id=order_id,
            ticker=self._current_ticker,
            side=side,
            limit_price=bid_price,
            mode=mode,
            tier=tier,
            posted_ts=time.time(),
        )
        tracker.total_ordered = contracts
        tracker.entry_mr = mr
        tracker.entry_dist = dist
        tracker.entry_vol = vol_per_min
        try:
            tracker.entry_btc = float(self.price_feed.get_brti_proxy())
        except Exception:
            tracker.entry_btc = 0.0

        # If immediately filled (post_only can still fill if price crosses)
        if fill_count > 0:
            fill_price = bid_price
            cost = fill_price * fill_count
            tracker.record_fill(fill_price, fill_count, cost)

        self.stats.orders_posted += 1

        if status in ("executed", "filled") or fill_count >= contracts:
            # Fully filled immediately
            self._set_position_from_tracker(tracker, contracts)
        else:
            # Resting
            self.resting_order = tracker

        # Telegram alert
        if self.telegram:
            try:
                await self.telegram.send(
                    f"\U0001F4E4 ORDER  {mode.upper()} {tier}\n"
                    f"{side.upper()} {contracts} @ {int(bid_price*100)}c\n"
                    f"MR {mr:.1f}m  |  dist ${dist:.0f}  |  vol ${vol_est:.0f}/m (x{vol_scale:.1f})\n"
                    f"Size {pct*100:.1f}% ({sizing_reason})\n"
                    f"{self._current_ticker}"
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Taker IOC fallback (when maker doesn't fill)
    # ------------------------------------------------------------------

    async def _post_taker_ioc(self, distance_sign, bid_price, mode, tier, mr=0, dist=0):
        """Post a taker IOC order as fallback when maker didn't fill.

        Uses the YES ask (or NO ask) to cross the spread and get an immediate fill.
        """
        if self.current_position or self.resting_order:
            return

        side = "yes" if distance_sign > 0 else "no"

        # Get the ask price (taker crosses the spread)
        yes_ask = self.kalshi_ws.current_yes_ask
        yes_bid = self.kalshi_ws.current_yes_bid
        if yes_ask is None or yes_bid is None:
            return

        if distance_sign > 0:
            ask_price = float(yes_ask)  # buying YES at ask
        else:
            ask_price = 1.0 - float(yes_bid)  # buying NO at no_ask = 1 - yes_bid

        if ask_price < 0.70 or ask_price > 0.99:
            return

        # Sizing (same as maker)
        balance = await self.get_current_bankroll()
        vol_per_min = 10.0
        candles = list(self.price_feed.candle_closes_1min)
        if len(candles) >= 2:
            now_ts = int(time.time())
            btc_dict = {}
            prices_f = [float(c) for c in candles[-35:]]
            for i, p in enumerate(prices_f):
                ts_key = str(now_ts - (len(prices_f) - 1 - i) * 60)
                btc_dict[ts_key] = p
            vol_per_min = compute_vol_ewma_abs(btc_dict, now_ts)

        if vol_per_min < 25:
            pct = self._sizing_pct_low
        else:
            pct = self._sizing_pct_normal

        spend = float(balance) * pct
        spend = min(spend, float(self.MAX_SPEND))
        if spend <= 0:
            return

        contracts = int(spend / ask_price)
        contracts = min(contracts, self.MAX_CONTRACTS)
        if contracts <= 0:
            return

        if self.dry_run:
            logger.info("DRY RUN: TAKER IOC %s %d @ %.2f", side, contracts, ask_price)
            return

        price_decimal = Decimal(str(round(ask_price, 2)))
        try:
            resp = await self.kalshi.create_order(
                ticker=self._current_ticker,
                side=side,
                count=contracts,
                price=price_decimal,
                post_only=False,
                time_in_force="immediate_or_cancel",
            )
        except Exception as e:
            logger.error("Taker IOC failed: %s", e)
            return

        order_id = resp.get("order_id", "")
        fill_count = int(float(resp.get("fill_count_fp", "0")))
        status = resp.get("status", "")

        logger.info(
            "TAKER IOC: %s %s %d @ %.2f  mode=%s  status=%s  fills=%d",
            side, self._current_ticker, contracts, ask_price, mode, status, fill_count,
        )

        if fill_count > 0:
            tracker = OrderTracker(
                order_id=order_id, ticker=self._current_ticker,
                side=side, limit_price=ask_price, mode=f"{mode}_taker",
                tier=tier, posted_ts=time.time(),
            )
            tracker.total_ordered = contracts
            tracker.record_fill(ask_price, fill_count, ask_price * fill_count)
            self.stats.orders_posted += 1
            self._set_position_from_tracker(tracker, fill_count)

            if self.telegram:
                try:
                    await self.telegram.send(
                        f"TAKER FALLBACK FILL: {side.upper()} {fill_count} @ {int(ask_price*100)}c\n"
                        f"Maker unfilled → IOC taker at ask\n"
                        f"{self._current_ticker}"
                    )
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Cancel resting order
    # ------------------------------------------------------------------

    async def _cancel_resting_order(self, reason):
        """Cancel the current resting order."""
        if not self.resting_order:
            return

        order_id = self.resting_order.order_id
        mode = self.resting_order.mode

        if self.dry_run:
            logger.info("DRY RUN: WOULD CANCEL %s order %s reason=%s", mode, order_id, reason)
        else:
            logger.info("Cancelling %s order %s: %s", mode, order_id, reason)
            try:
                await self.kalshi.cancel_order(order_id)
            except Exception as e:
                logger.warning("Cancel order failed: %s", e)

        # If partial fills happened, we have a position
        if self.resting_order.is_filled():
            self._set_position_from_tracker(self.resting_order, self.resting_order.total_filled)
            logger.info("Partial fill retained as position: %d contracts", self.resting_order.total_filled)

        if self.telegram:
            try:
                await self.telegram.send(
                    f"\U0000274C CANCEL  {mode} {order_id[:8]}\n"
                    f"Reason  {reason}"
                )
            except Exception:
                pass

        self.resting_order = None

    # ------------------------------------------------------------------
    # Fill callback (WebSocket — called synchronously from KalshiWS)
    # ------------------------------------------------------------------

    def _on_fill_sync(self, fill_data):
        """Synchronous callback wired to KalshiWS.on_fill.

        Schedules the async handler on the event loop.
        """
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._handle_fill(fill_data))
        except RuntimeError:
            logger.warning("No event loop for fill callback")

    async def _handle_fill(self, fill_data):
        """Process a fill notification from WebSocket."""
        order_id = fill_data.get("order_id")
        count = fill_data.get("count", 0)
        yes_price = fill_data.get("yes_price")
        no_price = fill_data.get("no_price")

        if not self.resting_order or self.resting_order.order_id != order_id:
            logger.debug("Fill for unknown order: %s", order_id)
            return

        tracker = self.resting_order
        # Determine fill price in dollars (WS prices are already in dollars)
        if tracker.side == "yes" and yes_price is not None:
            fill_price = float(yes_price)  # already dollars
        elif tracker.side == "no" and no_price is not None:
            fill_price = float(no_price)  # already dollars
        else:
            fill_price = tracker.limit_price

        cost = fill_price * count
        tracker.record_fill(fill_price, count, cost)

        logger.info(
            "Fill: %s %d @ %.2f  total=%d  order=%s",
            tracker.side, count, fill_price, tracker.total_filled, order_id[:8],
        )

        # Promote to position if all contracts filled (safety net for missed order_update)
        if tracker.total_ordered > 0 and tracker.total_filled >= tracker.total_ordered:
            self._set_position_from_tracker(tracker, tracker.total_filled)
            self.resting_order = None
            logger.info("Position promoted from fill callback (all %d filled)", tracker.total_filled)

        if self.telegram:
            try:
                time_to_fill = time.time() - tracker.posted_ts
                await self.telegram.send(
                    f"\U00002705 FILL  {tracker.side.upper()} {count} @ {int(fill_price*100)}c\n"
                    f"Total {tracker.total_filled}/{tracker.total_ordered}\n"
                    f"Avg entry {int(tracker.avg_entry()*100)}c  |  {tracker.mode} {tracker.tier}\n"
                    f"Fill time {time_to_fill:.0f}s"
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Order update callback
    # ------------------------------------------------------------------

    def _on_order_update_sync(self, update_data):
        """Synchronous callback for order status changes."""
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._handle_order_update(update_data))
        except RuntimeError:
            pass

    async def _handle_order_update(self, update_data):
        """Process order status updates (cancelled, executed, etc.)."""
        order_id = update_data.get("order_id")
        status = update_data.get("status")

        if not self.resting_order or self.resting_order.order_id != order_id:
            return

        tracker = self.resting_order

        if status in ("executed", "filled"):
            # If fill messages already arrived, promote now with real fill price.
            # Otherwise, let _handle_fill promote when they arrive (prevents losing
            # the real fill price to limit_price fallback).
            if tracker.total_filled > 0:
                logger.info("Order %s executed — promoting with %d fills", order_id[:8], tracker.total_filled)
                self._set_position_from_tracker(tracker, tracker.total_filled)
                self.resting_order = None
            else:
                # Mark as executed; _handle_fill will promote when fills arrive
                tracker._order_update_executed = True
                logger.info("Order %s marked executed, waiting for fill messages", order_id[:8])
        elif status in ("cancelled", "canceled"):
            # Cancelled externally (e.g. by exchange)
            if tracker.is_filled():
                self._set_position_from_tracker(tracker, tracker.total_filled)
                logger.info("Order cancelled but had %d partial fills", tracker.total_filled)
            else:
                logger.info("Order %s cancelled with no fills", order_id[:8])
            self.resting_order = None

    # ------------------------------------------------------------------
    # Position from tracker
    # ------------------------------------------------------------------

    def _set_position_from_tracker(self, tracker, contracts):
        """Set current_position from an OrderTracker."""
        if contracts <= 0:
            return
        self.stats.orders_filled += 1
        entry_price = tracker.avg_entry() if tracker.avg_entry() > 0 else tracker.limit_price
        self.current_position = {
            "ticker": tracker.ticker,
            "side": tracker.side,
            "contracts": contracts,
            "entry_price": entry_price,
            "mode": tracker.mode,
            "tier": tracker.tier,
            "total_cost": tracker.total_cost,
            "timestamp": time.time(),
            "time_to_fill": round(time.time() - tracker.posted_ts, 1),
            "mr": getattr(tracker, 'entry_mr', 0),
            "dist": getattr(tracker, 'entry_dist', 0),
            "vol": getattr(tracker, 'entry_vol', 0),
            "btc": getattr(tracker, 'entry_btc', 0),
            "strike": self._current_strike,
        }
        self._traded_tickers.add(tracker.ticker)
        logger.info(
            "Position set: %s %d %s @ %.2f  mode=%s tier=%s",
            tracker.side, contracts, tracker.ticker, entry_price, tracker.mode, tracker.tier,
        )

    # ------------------------------------------------------------------
    # Settlement
    # ------------------------------------------------------------------

    async def _check_settlement_via_api(self):
        """Check if current position's contract has settled.

        Kalshi settles KXBTC15M using CF Benchmarks BRTI — a 60-second
        average of per-second prices from 7 exchanges.  We MUST use
        Kalshi's official result, not our local BTC feed.

        Called when MR <= 0.1.  Retries up to 5 times with 3s gaps so we
        detect the result within ~15s of Kalshi publishing it.
        """
        if not self.current_position:
            return
        ticker = self.current_position["ticker"]
        for attempt in range(5):
            try:
                market_data = await self.kalshi.get_market(ticker)
                result = market_data.get("result", "")
                if result in ("yes", "no"):
                    await self._handle_settlement(ticker, result)
                    return
            except Exception as e:
                logger.debug("Settlement check attempt %d error: %s", attempt + 1, e)
            if attempt < 4:
                await asyncio.sleep(3)

    async def _handle_settlement(self, ticker, result):
        """Process a settled contract."""
        if not self.current_position or self.current_position["ticker"] != ticker:
            return

        pos = self.current_position
        side = pos["side"]
        contracts = pos["contracts"]
        entry_price = pos["entry_price"]
        mode = pos.get("mode", "normal")
        tier = pos.get("tier", "T1")

        # Won = our side matches the result
        won = (side == result)

        # PnL calculation
        if won:
            # Payout is $1 per contract; cost is entry_price per contract
            pnl = (1.0 - entry_price) * contracts
        else:
            # Lost everything we paid
            pnl = -entry_price * contracts

        # Subtract maker fees
        fee = compute_maker_fee(entry_price, contracts)
        pnl -= fee

        logger.info(
            "SETTLED: %s %s %d @ %.2f  result=%s  won=%s  pnl=$%.2f  fee=$%.2f",
            side, ticker, contracts, entry_price, result, won, pnl, fee,
        )

        # Track consecutive losses + pause
        if won:
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1
            if self._consecutive_losses >= self._MAX_CONSEC_LOSSES:
                self._pause_until = time.time() + self._PAUSE_DURATION
                logger.warning(
                    "%d consecutive losses — pausing %d min",
                    self._consecutive_losses, self._PAUSE_DURATION // 60,
                )
                if self.telegram:
                    try:
                        await self.telegram.send(
                            f"\U000026A0 {self._consecutive_losses} consecutive losses\n"
                            f"Pausing trading for {self._PAUSE_DURATION // 60} min"
                        )
                    except Exception:
                        pass

        # Record in stats
        time_to_fill = pos.get("time_to_fill", 0)
        self.stats.record_trade(
            mode=mode,
            won=won,
            pnl=pnl,
            fill_price=entry_price,
        )

        # Update risk manager
        if self.risk and hasattr(self.risk, 'record_trade_result'):
            self.risk.record_trade_result(Decimal(str(round(pnl, 2))))

        # Store for cross-contract signals
        self._last_settlement_result = result
        self._last_settlement_won = won

        # Clear the settled position
        self.current_position = None

        # Telegram alert
        if self.telegram:
            try:
                emoji_str = "WIN" if won else "LOSS"
                pnl_str = f"+${pnl:.2f}" if pnl >= 0 else f"-${abs(pnl):.2f}"
                total = self.stats.wins + self.stats.losses
                wr = (self.stats.wins / total * 100) if total > 0 else 0
                icon = "\U0001F4B0" if won else "\U0001F6A8"
                await self.telegram.send(
                    f"{icon} {emoji_str}  {side.upper()} {contracts} @ {int(entry_price*100)}c\n"
                    f"Result {result.upper()}  |  P&L {pnl_str}  (fee ${fee:.2f})\n"
                    f"\U0001F4CA {self.stats.wins}W/{self.stats.losses}L ({wr:.1f}%)  ${self.stats.session_pnl:+.2f}\n"
                    f"{ticker}"
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Minutes remaining
    # ------------------------------------------------------------------

    def compute_minutes_remaining(self):
        """Compute minutes remaining on the current contract."""
        if self._current_close_time is None:
            return None
        now = datetime.now(timezone.utc)
        delta = (self._current_close_time - now).total_seconds()
        return max(0, delta / 60.0)

    # ------------------------------------------------------------------
    # Balance cache
    # ------------------------------------------------------------------

    async def get_current_bankroll(self):
        """Real balance from Kalshi API. Cached 30 seconds."""
        now = time.time()
        if self._balance_cache is not None and (now - self._balance_cache_ts) < 30:
            return self._balance_cache
        try:
            t0 = time.time()
            self._balance_cache = await self.kalshi.get_balance()
            self._last_rest_latency = time.time() - t0
            self._balance_cache_ts = now
        except Exception:
            pass
        return self._balance_cache or Decimal("0")

    # ------------------------------------------------------------------
    # Prefetch next contract
    # ------------------------------------------------------------------

    def _prefetch_next_contract(self, markets):
        """Identify the next KXBTC15M contract for smooth transition."""
        current = self._current_ticker
        for m in markets:
            ticker = m.get("ticker", "")
            if ticker.startswith("KXBTC15M") and ticker != current:
                self._next_contract_ticker = ticker
                logger.debug("Next contract prefetched: %s", ticker)
                return

    # ------------------------------------------------------------------
    # Telegram command registration
    # ------------------------------------------------------------------

    async def _on_orders_paused(self, message):
        """Alert the operator when the Kalshi client pauses order placement."""
        if self.telegram:
            await self.telegram.send(message, level="CRITICAL")
        else:
            logger.error(message)

    async def _register_telegram_commands(self):
        """Register Telegram command handlers for this bot."""
        if not self.telegram:
            return

        from telegram.ext import Application, CommandHandler, ContextTypes
        from telegram import Update

        app = Application.builder().token(self.telegram.bot_token).build()

        async def _check(update):
            return str(update.effective_chat.id) == str(self.telegram.chat_id)

        async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            try:
                bal = await self.get_current_bankroll()
                btc = float(self.price_feed.get_brti_proxy())

                candles = list(self.price_feed.candle_closes_1min)
                vol_per_min = 10.0
                vol_scale = 0.5
                if len(candles) >= 2:
                    now_ts = int(time.time())
                    btc_dict = {}
                    prices_f = [float(c) for c in candles[-35:]]
                    for i, p in enumerate(prices_f):
                        ts_key = str(now_ts - (len(prices_f) - 1 - i) * 60)
                        btc_dict[ts_key] = p
                    vol_per_min = compute_vol_ewma_abs(btc_dict, now_ts)
                    vol_scale = compute_vol_scale(vol_per_min)

                if vol_per_min < 25:
                    pct = self._sizing_pct_low
                    sizing_reason = f"low vol {pct*100:.1f}%"
                else:
                    pct = self._sizing_pct_normal
                    sizing_reason = f"normal {pct*100:.1f}%"

                pos_str = "None"
                if self.current_position:
                    p = self.current_position
                    pos_str = (
                        f"{p['side'].upper()} {p['contracts']} "
                        f"{p['ticker']} @ {int(p['entry_price']*100)}c"
                    )
                resting_str = "None"
                if self.resting_order:
                    r = self.resting_order
                    resting_str = (
                        f"{r.mode} {r.tier} {r.side.upper()} @ {int(r.limit_price*100)}c "
                        f"fills={r.total_filled}"
                    )

                regime = "low" if vol_per_min < 25 else ("high" if vol_per_min > 60 else "normal")
                btc_age = self.price_feed.get_price_staleness()
                k_age = self.kalshi_ws.ticker_age()
                kill = "Active" if not (self.risk and self.risk.kill_switch_active) else "KILLED"

                s = self.stats
                fr = (s.orders_filled / s.orders_posted * 100) if s.orders_posted > 0 else 0

                mr_val = self.compute_minutes_remaining()
                mr_str = f"{mr_val:.1f}" if mr_val is not None else "N/A"
                dist_str = f"${abs(btc - self._current_strike):.0f}" if self._current_strike else "N/A"
                # Vol-scaled distance thresholds (#10 config)
                vs_fr = max(0.5, min(vol_per_min / 20, 3.0))
                vs_w1 = max(0.5, min(vol_per_min / 35, 3.0))
                if mr_val is not None and mr_val <= 2:
                    req = f"${20*vs_fr:.0f}"
                elif mr_val is not None and mr_val <= 4:
                    req = f"${100*vs_w1:.0f}"
                elif mr_val is not None and mr_val <= 6:
                    req = f"${200*vs_w1:.0f}"
                else:
                    req = "SKIP"

                total = s.wins + s.losses
                wr = (s.wins / total * 100) if total > 0 else 0

                # Current contract bid price
                dist_sign = 1 if btc > self._current_strike else -1
                cur_bid = self._get_entry_bid(dist_sign) if self._current_strike > 0 else None
                cur_bid_str = f"{cur_bid*100:.0f}c" if cur_bid else "N/A"
                side_str = "YES" if dist_sign > 0 else "NO"

                # Average fill price
                avg_fill = s.avg_fill_price
                avg_fill_str = f"{avg_fill*100:.0f}c" if avg_fill > 0 else "N/A"

                # Strategy info
                strat = self._strategies[self._active_strategy]
                t1 = "1m" if self._trend_1m else ""
                t3 = "3m" if self._trend_3m else ""
                t5 = "5m" if self._trend_5m else ""
                trend_str = "+".join(f for f in [t1, t3, t5] if f) or "OFF"

                kill_icon = "\U0001F7E2" if kill == "Active" else "\U0001F534"
                await update.message.reply_text(
                    f"\U000020BF  ${btc:,.2f}  |  Strike ${self._current_strike:,.0f}\n"
                    f"\U0001F4CF Dist {dist_str}  |  MR {mr_str}m\n"
                    f"\U0001F4B3 Bid: {cur_bid_str} ({side_str})  |  Vol ${vol_per_min:.0f}/m [{regime}]\n"
                    f"\U0001F3AF {self._active_strategy} ({strat['name']})  |  Trend: {trend_str}\n"
                    f"\n"
                    f"\U0001F3C6 {s.wins}W / {s.losses}L  ({wr:.1f}%)\n"
                    f"\U0001F4B5 PnL  ${s.session_pnl:+.2f}\n"
                    f"\U0001F4B3 Avg fill: {avg_fill_str}  |  Fills {s.orders_filled}/{s.orders_posted} ({fr:.0f}%)\n"
                    f"\n"
                    f"\U0001F4E6 {pos_str}\n"
                    f"\U0001F4DD {resting_str}\n"
                    f"\U0001F4B0 Bal ${bal}  |  Size {pct*100:.1f}%\n"
                    f"\n"
                    f"{kill_icon} {kill}  |  BTC {btc_age:.1f}s  |  Kalshi {k_age:.1f}s"
                )
            except Exception as e:
                await update.message.reply_text(f"Error: {e}")

        async def cmd_config(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            try:
                candles = list(self.price_feed.candle_closes_1min)
                vol_per_min = 10.0
                vol_scale = 0.5
                if len(candles) >= 2:
                    now_ts = int(time.time())
                    btc_dict = {}
                    prices_f = [float(c) for c in candles[-35:]]
                    for i, p in enumerate(prices_f):
                        ts_key = str(now_ts - (len(prices_f) - 1 - i) * 60)
                        btc_dict[ts_key] = p
                    vol_per_min = compute_vol_ewma_abs(btc_dict, now_ts)
                    vol_scale = compute_vol_scale(vol_per_min)

                vs_fr = max(0.5, min(vol_per_min / 20, 3.0))
                vs_w1 = max(0.5, min(vol_per_min / 35, 3.0))

                strat = self._strategies[self._active_strategy]
                cap = strat.get("cap", 0.85)
                min_bid = strat.get("min_bid", 0.01)

                lines = [f"CONFIG — {self._active_strategy} ({strat['name']})"]
                lines.append(f"Vol: ${vol_per_min:.1f}/min")
                lines.append("")

                # Show strategy tiers
                vs_raw = vol_per_min / 35.0
                if self._vol_scale_mode == "off": vs = 1.0
                elif self._vol_scale_mode == "up": vs = max(1.0, min(vs_raw, 3.0))
                else: vs = max(0.5, min(vs_raw, 3.0))

                if strat.get("sr_strategy"):
                    ewma = getattr(self.price_feed, 'ewma_vol', 0.0003)
                    btc_now = float(self.price_feed.get_brti_proxy())
                    r_prices = [float(c) for c in list(self.price_feed.candle_closes_1min)[-6:]]
                    max_mv = max(abs(r_prices[i]-r_prices[i+1]) for i in range(len(r_prices)-1)) if len(r_prices)>=2 else 0
                    vol_d = max(ewma * btc_now, max_mv)
                    if vol_d < 10: vol_d = 10
                    mr_now = self.compute_minutes_remaining() or 7
                    exp_move = vol_d * math.sqrt(max(mr_now, 0.1))
                    lines.append(f"G1-4 Original (SR-based):")
                    lines.append(f"  MR 0-{strat['mr_max']}  |  d>=${strat['min_dist']}  |  SR>{strat['min_sr']}")
                    lines.append(f"  Bid: {min_bid*100:.0f}-{cap*100:.0f}c")
                    lines.append(f"  Vol: ${vol_d:.0f}/min  |  Exp move: ${exp_move:.0f}")
                    lines.append(f"  Current SR threshold: d>${exp_move * strat['min_sr']:.0f}")
                elif "evolved_tiers" in strat:
                    lines.append("Evolved Tiers (T3 → T2 → T1):")
                    for et in strat["evolved_tiers"]:
                        eff_dist = et["dist"] * vs
                        lines.append(f"  MR 0-{et['mr_max']}: d>=${et['dist']}"
                                     f"{f' x {vs:.2f} = ${eff_dist:.0f}' if vs != 1.0 else ''}"
                                     f"  bid {min_bid*100:.0f}-{et['cap']*100:.0f}c")
                elif "tiers" in strat:
                    lines.append("Distance Tiers:")
                    for mr_max, dist_req in strat["tiers"]:
                        eff_dist = dist_req * vs
                        lines.append(f"  MR 0-{mr_max}: d>=${dist_req}"
                                     f"{f' x {vs:.2f} = ${eff_dist:.0f}' if vs != 1.0 else ''}"
                                     f"  bid {min_bid*100:.0f}-{cap*100:.0f}c")

                t1 = "ON" if self._trend_1m else "OFF"
                t3 = "ON" if self._trend_3m else "OFF"
                t5 = "ON" if self._trend_5m else "OFF"
                lines.append(f"\nTrend: 1m {t1} | 3m {t3} | 5m {t5}")
                lines.append(f"Vol scale: {self._vol_scale_mode} (vs={vs:.2f})")
                lines.append(f"Sizing: {self._sizing_pct_normal*100:.1f}%")
                lines.append(f"Repost: 1s/10s/30s adaptive")

                await update.message.reply_text("\n".join(lines))
            except Exception as e:
                await update.message.reply_text(f"Error: {e}")

        async def cmd_health(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            try:
                pf = self.price_feed
                cb_age = time.time() - pf.coinbase_last_update if pf.coinbase_last_update else 999
                kr_age = time.time() - pf.kraken_last_update if pf.kraken_last_update else 999
                bs_age = time.time() - pf.bitstamp_last_update if pf.bitstamp_last_update else 999
                gm_age = time.time() - pf.gemini_last_update if pf.gemini_last_update else 999
                btc_age = pf.get_price_staleness()
                k_ticker_age = self.kalshi_ws.ticker_age()
                k_ob_age = self.kalshi_ws.orderbook_age()

                cb_ok = "\U0001F7E2" if cb_age < 10 else "\U0001F534"
                kr_ok = "\U0001F7E2" if kr_age < 10 else "\U0001F534"
                bs_ok = "\U0001F7E2" if bs_age < 30 else "\U0001F534"
                gm_ok = "\U0001F7E2" if gm_age < 30 else "\U0001F534"
                k_ok = "\U0001F7E2" if k_ticker_age < 10 else "\U0001F534"
                ob_ok = "\U0001F7E2" if k_ob_age < 10 else "\U0001F534"

                mr_val = self.compute_minutes_remaining()
                mr_str = f"{mr_val:.1f}m" if mr_val is not None else "N/A"

                yes_bid = self.kalshi_ws.current_yes_bid
                yes_ask = self.kalshi_ws.current_yes_ask
                # Determine which side the bot would trade
                try:
                    btc_now = float(self.price_feed.get_brti_proxy())
                    strike = self._current_strike
                    if strike > 0:
                        bot_side = "YES" if btc_now > strike else "NO"
                        dist_now = abs(btc_now - strike)
                        if bot_side == "YES":
                            our_bid = f"{yes_bid*100:.0f}c" if yes_bid is not None else "N/A"
                            our_ask = f"{yes_ask*100:.0f}c" if yes_ask is not None else "N/A"
                        else:
                            # NO bid = 1 - yes_ask, NO ask = 1 - yes_bid
                            no_bid = (1.0 - yes_ask) if yes_ask is not None else None
                            no_ask = (1.0 - yes_bid) if yes_bid is not None else None
                            our_bid = f"{no_bid*100:.0f}c" if no_bid is not None else "N/A"
                            our_ask = f"{no_ask*100:.0f}c" if no_ask is not None else "N/A"
                    else:
                        bot_side = "?"
                        dist_now = 0
                        our_bid = f"{yes_bid*100:.0f}c" if yes_bid is not None else "N/A"
                        our_ask = f"{yes_ask*100:.0f}c" if yes_ask is not None else "N/A"
                except Exception:
                    bot_side = "?"
                    dist_now = 0
                    our_bid = f"{yes_bid*100:.0f}c" if yes_bid is not None else "N/A"
                    our_ask = f"{yes_ask*100:.0f}c" if yes_ask is not None else "N/A"
                spread_str = "N/A"
                if yes_bid is not None and yes_ask is not None:
                    spread = float(yes_ask) - float(yes_bid)
                    spread_str = f"{spread*100:.0f}c"
                ob_src = "orderbook" if (self._current_ticker and self._current_ticker in self.kalshi_ws._orderbooks) else "ticker"

                pause_str = ""
                if self._pause_until > time.time():
                    remaining = int(self._pause_until - time.time())
                    pause_str = f"\n\U000026A0 PAUSED {remaining}s remaining ({self._consecutive_losses} consec losses)"

                await update.message.reply_text(
                    f"\U0001F4E1 WS HEALTH\n"
                    f"{cb_ok} Coinbase  {cb_age:.0f}s\n"
                    f"{kr_ok} Kraken  {kr_age:.0f}s\n"
                    f"{bs_ok} Bitstamp  {bs_age:.0f}s\n"
                    f"{gm_ok} Gemini  {gm_age:.0f}s\n"
                    f"{k_ok} Kalshi ticker  {k_ticker_age:.0f}s\n"
                    f"{ob_ok} Kalshi book  {k_ob_age:.0f}s\n"
                    f"\n"
                    f"\U0001F4CA BTC age {btc_age:.1f}s  |  REST {self._last_rest_latency*1000:.0f}ms\n"
                    f"\U0001F4D6 {bot_side} Bid {our_bid}  |  Ask {our_ask}  |  Spread {spread_str}  [{ob_src}]\n"
                    f"\U0001F4CB {self._current_ticker or 'None'}  |  MR {mr_str}  |  Dist ${dist_now:.0f}"
                    f"{pause_str}"
                )
            except Exception as e:
                await update.message.reply_text(f"Error: {e}")

        async def cmd_kill(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            self._shutdown.set()
            if self.risk:
                self.risk.activate_kill_switch("Manual kill via Telegram")
            try:
                await self.kalshi.batch_cancel_all()
            except Exception:
                pass
            await update.message.reply_text("Kill switch ACTIVATED. Bot shutting down.")

        async def cmd_resume(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            if context.args and context.args[0] == "confirm":
                self._shutdown.clear()
                self._pause_until = 0.0
                self._consecutive_losses = 0
                if self.risk:
                    self.risk.kill_switch_active = False
                    self.risk.kill_switch_reason = ""
                    self.risk.consecutive_losses = 0
                await update.message.reply_text("Resumed. Kill switch + loss pause cleared.")
            else:
                await update.message.reply_text("Type /resume confirm")

        async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            await update.message.reply_text(
                "KXBTC15M SCANNER BOT\n"
                "(auto-trade OFF — manual filling)\n\n"
                "Scanner rule:\n"
                "  MR 2-7, dist 25-75, bid 75-88c,\n"
                "  ≥2/3 trends aligned, BTC moved >$10\n"
                "  toward winner in last 60s\n\n"
                "Core:\n"
                "/scan - current contract vs rule\n"
                "/signals - last 10 alerts fired\n"
                "/status - bot health\n"
                "/health - WS feeds\n\n"
                "Control:\n"
                "/auto on|off - enable or disable automatic entries\n"
                "/alerts on|off - toggle entry/exit alerts\n"
                "/manual_size N - suggested contracts shown in alerts\n"
                "/strategy - switch auto-strategy (only used if /auto on)\n"
                "/setsize NORMAL [LOW] - sizing percentages\n"
                "/kill - halt trading\n"
                "/resume confirm - un-halt\n\n"
                "Info / debug:\n"
                "/config - current settings"
            )

        async def cmd_setsize(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return

            # Rules mode: normal/low vol sizing
            if not context.args:
                await update.message.reply_text(
                    f"Current sizing: normal={self._sizing_pct_normal*100:.1f}%, "
                    f"low_vol={self._sizing_pct_low*100:.1f}%\n"
                    f"Usage: /setsize NORMAL [LOW]\n"
                    f"Example: /setsize 5 7.5"
                )
                return
            try:
                normal_pct = float(context.args[0])
                if normal_pct < 1 or normal_pct > 30:
                    await update.message.reply_text("Sizing must be between 1% and 30%")
                    return
                low_pct = float(context.args[1]) if len(context.args) >= 2 else normal_pct * 1.5
                if low_pct < 1 or low_pct > 30:
                    await update.message.reply_text("Low vol sizing must be between 1% and 30%")
                    return
                old_normal = self._sizing_pct_normal
                old_low = self._sizing_pct_low
                self._sizing_pct_normal = normal_pct / 100
                self._sizing_pct_low = low_pct / 100
                await update.message.reply_text(
                    f"Sizing updated:\n"
                    f"Normal: {old_normal*100:.1f}% → {normal_pct:.1f}%\n"
                    f"Low vol: {old_low*100:.1f}% → {low_pct:.1f}%"
                )
                logger.info("Sizing changed: %.1f%% normal, %.1f%% low vol", normal_pct, low_pct)
            except Exception as e:
                await update.message.reply_text(f"Error: {e}")

        async def cmd_setmaxcontracts(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            if not context.args:
                await update.message.reply_text(f"Current max contracts: {self.MAX_CONTRACTS}\nUsage: /setmaxcontracts N")
                return
            try:
                n = int(context.args[0])
                if n < 1 or n > 99999:
                    await update.message.reply_text("Must be between 1 and 99999")
                    return
                old = self.MAX_CONTRACTS
                self.MAX_CONTRACTS = n
                await update.message.reply_text(f"Max contracts: {old} → {n}")
                logger.info("Max contracts changed: %d → %d", old, n)
            except Exception as e:
                await update.message.reply_text(f"Error: {e}")
        async def cmd_trend(update: Update, context: ContextTypes.DEFAULT_TYPE):
            await update.message.reply_text(
                "Scanner uses 1m/3m/5m trend lookbacks (≥2/3 aligned).\n"
                "Uses fixed entry rules.\n"
                "See /scan for current alignment."
            )
            return
            # Legacy code below — kept for reference but unreachable
            _legacy = lambda: None  # noqa
            if not await _check(update):
                return
            args = context.args
            if not args:
                t1 = "ON" if self._trend_1m else "OFF"
                t3 = "ON" if self._trend_3m else "OFF"
                t5 = "ON" if self._trend_5m else "OFF"
                await update.message.reply_text(
                    f"Trend filters:\n"
                    f"  1m: {t1}\n"
                    f"  3m: {t3}\n"
                    f"  5m: {t5}\n\n"
                    f"/trend on — all on\n"
                    f"/trend off — all off\n"
                    f"/trend 1m off — toggle specific\n"
                    f"/trend 3m on\n"
                    f"/trend 5m off"
                )
                return
            cmd = args[0].lower()
            if cmd == "on":
                self._trend_1m = self._trend_3m = self._trend_5m = True
                await update.message.reply_text("Trend: 1m ON, 3m ON, 5m ON")
            elif cmd == "off":
                self._trend_1m = self._trend_3m = self._trend_5m = False
                await update.message.reply_text("Trend: ALL OFF (dangerous!)")
            elif cmd in ("1m", "3m", "5m") and len(args) >= 2:
                val = args[1].lower() == "on"
                if cmd == "1m": self._trend_1m = val
                elif cmd == "3m": self._trend_3m = val
                elif cmd == "5m": self._trend_5m = val
                t1 = "ON" if self._trend_1m else "OFF"
                t3 = "ON" if self._trend_3m else "OFF"
                t5 = "ON" if self._trend_5m else "OFF"
                await update.message.reply_text(f"Trend: 1m {t1}, 3m {t3}, 5m {t5}")
            else:
                await update.message.reply_text("Usage: /trend on|off | /trend 1m|3m|5m on|off")

        # Cross filter removed — strategy engine handles all filtering

        async def cmd_cap(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            strat = self._strategies[self._active_strategy]
            current_min = strat.get("min_bid", 0.01)
            if not context.args:
                lines = [f"Active: {self._active_strategy}  min bid: {current_min*100:.0f}c", ""]
                if "evolved_tiers" in strat:
                    for et in strat["evolved_tiers"]:
                        lines.append(f"  MR 0-{et['mr_max']}: {current_min*100:.0f}c - {et['cap']*100:.0f}c")
                else:
                    c = strat.get("cap", 0.85)
                    lines.append(f"  {current_min*100:.0f}c - {c*100:.0f}c")
                lines.append(f"\n/cap min 50 — set min bid")
                lines.append(f"/cap 85 — set max cap (all tiers)")
                lines.append(f"/cap 50 85 — set min and max")
                await update.message.reply_text("\n".join(lines))
                return
            try:
                args = context.args
                # /cap min 50
                if args[0].lower() == "min" and len(args) >= 2:
                    val = int(args[1])
                    if not (1 <= val <= 99):
                        await update.message.reply_text("Must be 1-99")
                        return
                    old = current_min
                    self._strategies[self._active_strategy]["min_bid"] = val / 100.0
                    await update.message.reply_text(f"{self._active_strategy} min: {old*100:.0f}c → {val}c")
                    return

                # Check if first arg is a strategy name
                target = self._active_strategy
                arg_offset = 0
                if args[0].lower() in self._strategies:
                    target = args[0].lower()
                    arg_offset = 1

                remaining = args[arg_offset:]
                target_strat = self._strategies[target]

                def _set_all_caps(strat, new_cap):
                    """Set cap on strategy and all evolved tiers."""
                    strat["cap"] = new_cap
                    if "evolved_tiers" in strat:
                        for et in strat["evolved_tiers"]:
                            et["cap"] = new_cap

                if len(remaining) == 1:
                    # /cap 85 — set max cap on all tiers
                    cap = int(remaining[0])
                    if not (1 <= cap <= 99):
                        await update.message.reply_text("Must be 1-99")
                        return
                    _set_all_caps(target_strat, cap / 100.0)
                    await update.message.reply_text(f"{target} cap → {cap}c (all tiers)")
                elif len(remaining) == 2:
                    # /cap 50 85 — set min and max on all tiers
                    mn = int(remaining[0])
                    mx = int(remaining[1])
                    if not (1 <= mn <= 99 and 1 <= mx <= 99 and mn < mx):
                        await update.message.reply_text("Must be 1-99 and min < max")
                        return
                    target_strat["min_bid"] = mn / 100.0
                    _set_all_caps(target_strat, mx / 100.0)
                    await update.message.reply_text(f"{target}: {mn}-{mx}c (all tiers)")
                else:
                    await update.message.reply_text("Usage: /cap 85 | /cap min 50 | /cap 50 85 | /cap g2 50 90")
            except Exception as e:
                await update.message.reply_text(f"Error: {e}")

        app.add_handler(CommandHandler("status", cmd_status))
        app.add_handler(CommandHandler("config", cmd_config))
        app.add_handler(CommandHandler("health", cmd_health))
        app.add_handler(CommandHandler("setsize", cmd_setsize))
        app.add_handler(CommandHandler("setmaxcontracts", cmd_setmaxcontracts))
        app.add_handler(CommandHandler("kill", cmd_kill))
        app.add_handler(CommandHandler("resume", cmd_resume))
        app.add_handler(CommandHandler("trend", cmd_trend))
        # cross filter command removed

        async def cmd_strategy(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            if not context.args:
                strat = self._strategies[self._active_strategy]
                lines = [
                    f"Active: {self._active_strategy} — {strat['name']}",
                    f"Vol scale: {self._vol_scale_mode}",
                    "",
                    "Available strategies:",
                ]
                for k, v in self._strategies.items():
                    marker = " ◀" if k == self._active_strategy else ""
                    if v.get("sr_strategy"):
                        lines.append(f"  /strategy {k} — {v['name']} (MR0-{v['mr_max']} SR>{v['min_sr']} d>={v['min_dist']} {v['min_bid']*100:.0f}-{v['cap']*100:.0f}c){marker}")
                    elif "evolved_tiers" in v:
                        tier_strs = [f"MR{t['mr_max']}:d{t['dist']}" for t in v["evolved_tiers"]]
                        lines.append(f"  /strategy {k} — {v['name']} ({' | '.join(tier_strs)}){marker}")
                    elif "tiers" in v:
                        tiers_str = "/".join(str(d) for _, d in v["tiers"])
                        lines.append(f"  /strategy {k} — {v['name']} ({tiers_str}){marker}")
                    else:
                        lines.append(f"  /strategy {k} — {v['name']}{marker}")
                lines.append("")
                lines.append("Vol scale: /volscale off|up|both")
                await update.message.reply_text("\n".join(lines))
                return
            name = context.args[0].lower()
            if name not in self._strategies:
                await update.message.reply_text(f"Unknown strategy: {name}\nAvailable: {', '.join(self._strategies.keys())}")
                return
            old = self._active_strategy
            self._active_strategy = name
            strat = self._strategies[name]
            logger.info("Strategy changed: %s -> %s", old, name)
            await update.message.reply_text(f"Strategy: {old} → {name} ({strat['name']})")

        async def cmd_volscale(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            if not context.args:
                await update.message.reply_text(
                    f"Vol scale: {self._vol_scale_mode}\n\n"
                    f"/volscale off — no vol scaling (raw distances)\n"
                    f"/volscale up — scale UP only (increase distance in high vol)\n"
                    f"/volscale both — scale up AND down"
                )
                return
            mode = context.args[0].lower()
            if mode not in ("off", "up", "both"):
                await update.message.reply_text("Usage: /volscale off|up|both")
                return
            old = self._vol_scale_mode
            self._vol_scale_mode = mode
            logger.info("Vol scale: %s -> %s", old, mode)
            await update.message.reply_text(f"Vol scale: {old} → {mode}")

        async def cmd_mr(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            strat = self._strategies[self._active_strategy]
            current_mr = strat.get("mr_max", "N/A")
            if not context.args:
                await update.message.reply_text(
                    f"Strategy: {self._active_strategy}\n"
                    f"MR max: {current_mr}\n\n"
                    f"/mr 6 — set max MR to 6\n"
                    f"/mr 9 — set max MR to 9\n"
                    f"/mr 12 — set max MR to 12"
                )
                return
            try:
                new_mr = int(context.args[0])
                if not (1 <= new_mr <= 15):
                    await update.message.reply_text("Must be 1-15")
                    return
                strat["mr_max"] = new_mr
                logger.info("MR max: %s -> %s", current_mr, new_mr)
                await update.message.reply_text(f"{self._active_strategy} MR: {current_mr} → {new_mr}")
            except Exception as e:
                await update.message.reply_text(f"Error: {e}")

        async def cmd_momentum(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            strat = self._strategies[self._active_strategy]
            dv = strat.get("min_dist_vel", 0)
            accel = strat.get("require_accel", False)
            if not context.args:
                await update.message.reply_text(
                    f"Strategy: {self._active_strategy}\n"
                    f"Momentum (dist_vel): {'>' + str(dv) if dv > 0 else 'OFF'}\n"
                    f"Acceleration: {'ON' if accel else 'OFF'}\n\n"
                    f"/momentum on — momentum $5/min\n"
                    f"/momentum off — disable momentum\n"
                    f"/momentum 10 — set min $10/min\n"
                    f"/accel on — require acceleration\n"
                    f"/accel off — disable acceleration"
                )
                return
            cmd = context.args[0].lower()
            if cmd == "off":
                strat["min_dist_vel"] = 0
                await update.message.reply_text("Momentum: OFF")
            elif cmd == "on":
                strat["min_dist_vel"] = 5
                await update.message.reply_text("Momentum: ON (>$5/min)")
            else:
                try:
                    val = int(cmd)
                    strat["min_dist_vel"] = val
                    await update.message.reply_text(f"Momentum: >${val}/min")
                except:
                    await update.message.reply_text("Usage: /momentum on|off|N")

        async def cmd_accel(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            strat = self._strategies[self._active_strategy]
            if not context.args:
                accel = strat.get("require_accel", False)
                await update.message.reply_text(f"Acceleration: {'ON' if accel else 'OFF'}\n\n/accel on|off")
                return
            cmd = context.args[0].lower()
            if cmd == "on":
                strat["require_accel"] = True
                await update.message.reply_text("Acceleration: ON")
            elif cmd == "off":
                strat["require_accel"] = False
                await update.message.reply_text("Acceleration: OFF")
            else:
                await update.message.reply_text("Usage: /accel on|off")

        async def cmd_sr(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update):
                return
            strat = self._strategies[self._active_strategy]
            current_sr = strat.get("min_sr", 0.3)
            if not context.args:
                await update.message.reply_text(
                    f"Strategy: {self._active_strategy}\n"
                    f"Min SR: {current_sr}\n\n"
                    f"/sr 0.3 — default\n"
                    f"/sr 0.5 — stricter\n"
                    f"/sr 0.7 — much stricter\n"
                    f"/sr 1.0 — very strict"
                )
                return
            try:
                val = float(context.args[0])
                if not (0.1 <= val <= 5.0):
                    await update.message.reply_text("Must be 0.1-5.0")
                    return
                strat["min_sr"] = val
                await update.message.reply_text(f"{self._active_strategy} SR: {current_sr} → {val}")
            except Exception as e:
                await update.message.reply_text(f"Error: {e}")

        async def cmd_scan(update: Update, context: ContextTypes.DEFAULT_TYPE):
            """Current contract opportunity snapshot."""
            if not await _check(update):
                return
            try:
                btc_price = float(self.price_feed.get_brti_proxy())
            except Exception:
                await update.message.reply_text("No BTC price feed")
                return
            ticker = self._current_ticker
            strike = self._current_strike
            if not ticker or not strike:
                await update.message.reply_text("No active contract")
                return
            mr = self.compute_minutes_remaining()
            if mr is None:
                await update.message.reply_text("No active contract (no close time)")
                return
            distance = btc_price - strike
            abs_dist = abs(distance)
            side = "yes" if distance > 0 else "no"
            yes_bid = self.kalshi_ws.current_yes_bid
            yes_ask = self.kalshi_ws.current_yes_ask
            our_bid = yes_bid if side == "yes" else (1 - yes_ask if yes_ask else None)
            spread = (yes_ask - yes_bid) if (yes_ask and yes_bid) else None
            hour_utc = time.gmtime().tm_hour

            # evo:1 qualification check
            strat = self._strategies[self._active_strategy]
            candles = [float(c) for c in self.price_feed.candle_closes_1min][-6:]
            trend_status = []
            trends_aligned = 0
            for n in (1, 3, 5):
                if len(candles) > n:
                    btc_ago = candles[-(n+1)]
                    toward = (side == "yes" and btc_price < btc_ago) or (side == "no" and btc_price > btc_ago)
                    trend_status.append("❌" if toward else "✅")
                    if not toward:
                        trends_aligned += 1
                else:
                    trend_status.append("?")

            if strat.get("week1_vol20"):
                # /scan shows the deployed scanner rule's decision.
                # Scanner: MR 2-7, dist 25-75, bid 75-88c, trends >= 2/3, move_60 > $10
                mr_ok = 2 <= mr <= 7
                dist_ok = 25 <= abs_dist <= 75
                bid_ok = our_bid is not None and 0.75 <= our_bid <= 0.88
                trend_ok = trends_aligned >= 2
                # BTC moved > $10 toward winner in last 60s
                move_60 = None
                move_ok = False
                if len(candles) >= 2:
                    bp_60 = candles[-2]
                    sign = 1 if side == "yes" else -1
                    move_60 = sign * (btc_price - bp_60)
                    move_ok = move_60 > 10
                qualifies = mr_ok and dist_ok and bid_ok and trend_ok and move_ok
                decision = "🟢 ENTER" if qualifies else "🔴 SKIP"
                reason = []
                if not mr_ok: reason.append(f"MR {mr:.1f} out of [2,7]")
                if not dist_ok: reason.append(f"dist ${abs_dist:.0f} out of [25,75]")
                if not bid_ok and our_bid is not None: reason.append(f"bid {our_bid*100:.0f}c out of [75,88]")
                if not trend_ok: reason.append(f"trends {trends_aligned}/3 (need >=2)")
                if not move_ok:
                    if move_60 is None: reason.append("no BTC history")
                    else: reason.append(f"BTC move_60 ${move_60:+.0f} (need >$10 toward winner)")
                reason_str = " | ".join(reason) if reason else "all 5 conditions met"
            elif strat.get("bidaccel"):
                mr_ok = strat.get("mr_min", 0) <= mr <= strat.get("mr_max", 15)
                dist_ok = abs_dist >= strat.get("min_dist", 0)
                bid_ok = our_bid is not None and strat.get("min_bid", 0.10) <= our_bid <= strat.get("cap", 0.99)
                trend_ok = trends_aligned == 3
                # Check bid acceleration — read bids at now, -60, -120, -180s
                samples = [h for h in list(self._bid_history) if h[0] == self._current_ticker]
                accel_ok = False
                history_span_sec = 0
                if len(samples) >= 4:
                    history_span_sec = samples[-1][1] - samples[0][1]
                    if history_span_sec >= 180:
                        now_s = samples[-1][1]
                        def _bid_at(t):
                            c = min(samples, key=lambda s: abs(s[1] - t))
                            if abs(c[1] - t) > 20: return None
                            return c[2] if side == "yes" else c[3]
                        b_now = _bid_at(now_s)
                        b_60 = _bid_at(now_s - 60)
                        b_120 = _bid_at(now_s - 120)
                        b_180 = _bid_at(now_s - 180)
                        if None not in (b_now, b_60, b_120, b_180):
                            accel_ok = (b_now - b_60 >= 0.01 and
                                        b_60 - b_120 >= 0.01 and
                                        b_120 - b_180 >= 0.01)
                qualifies = mr_ok and dist_ok and bid_ok and trend_ok and accel_ok
                decision = "🟢 ENTER" if qualifies else "🔴 SKIP"
                reason = []
                if not mr_ok: reason.append("MR out of range")
                if not bid_ok: reason.append("bid out of [0.10,0.99]")
                if not trend_ok: reason.append(f"only {trends_aligned}/3 trends aligned")
                if not accel_ok: reason.append(f"bid not rising 3 bars (hist={history_span_sec}s, n={len(samples)})")
                reason_str = " | ".join(reason) if reason else "all conditions met"
            elif strat.get("evo1"):
                mr_ok = strat.get("mr_min", 1) <= mr <= strat.get("mr_max", 7)
                dist_ok = abs_dist >= strat.get("min_dist", 0)
                bid_ok = our_bid is not None and strat.get("min_bid", 0.55) <= our_bid <= strat.get("cap", 0.95)
                trend_ok = trends_aligned == 3
                qualifies = mr_ok and dist_ok and bid_ok and trend_ok
                decision = "🟢 ENTER" if qualifies else "🔴 SKIP"
                reason = []
                if not mr_ok: reason.append(f"MR out of [1,7]")
                if not bid_ok: reason.append(f"bid out of [0.55,0.95]")
                if not trend_ok: reason.append(f"only {trends_aligned}/3 trends aligned")
                reason_str = " | ".join(reason) if reason else "all conditions met"
            else:
                qualifies = False
                decision = f"n/a (active strategy: {self._active_strategy})"
                reason_str = ""

            lines = [
                f"📊 {ticker}",
                f"Strike: ${strike:,.0f} | BTC: ${btc_price:,.0f}",
                f"Distance: ${abs_dist:,.0f} {'↑' if distance>0 else '↓'} (side = {side.upper()})",
                f"MR: {mr:.1f}m | Hour: {hour_utc:02d} UTC",
            ]
            if our_bid is not None:
                lines.append(f"Our bid: {our_bid*100:.0f}c | Spread: {spread*100:.0f}c" if spread else f"Our bid: {our_bid*100:.0f}c")
                lines.append(f"Breakeven WR: {our_bid*100:.0f}%")
            lines.append(f"Trends (1m/3m/5m): {' '.join(trend_status)} ({trends_aligned}/3 aligned — evo:1 needs 3/3)")
            lines.append(f"Strategy: {self._active_strategy}")
            if strat.get("evo1") or strat.get("bidaccel") or strat.get("week1_vol20"):
                lines.append(f"Decision: {decision} — {reason_str}")
            await update.message.reply_text("\n".join(lines))

        app.add_handler(CommandHandler("scan", cmd_scan))

        async def cmd_auto(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update): return
            if not context.args:
                state = "ON" if self._auto_trade else "OFF"
                await update.message.reply_text(f"Auto-trade: {state}\n/auto on | /auto off")
                return
            arg = context.args[0].lower()
            if arg == "on":
                self._auto_trade = True
                await update.message.reply_text(
                    f"⚠️ Auto-trade: ON — bot will execute {self._active_strategy} trades automatically.\n"
                    f"This bypasses manual filling. Use /auto off to return to scanner-only.")
            elif arg == "off":
                self._auto_trade = False
                await update.message.reply_text("Auto-trade: OFF — scanner sends alerts, you fill manually on Kalshi.")
            else:
                await update.message.reply_text("Usage: /auto on | /auto off")

        async def cmd_alerts(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update): return
            if not context.args:
                state = "ON" if self._alerts_enabled else "OFF"
                await update.message.reply_text(f"Alerts: {state}\n/alerts on | /alerts off")
                return
            arg = context.args[0].lower()
            if arg == "on":
                self._alerts_enabled = True
                await update.message.reply_text(
                    "Alerts: ON\n"
                    "Entry: MR 2-7, dist 25-75, bid 75-88c, ≥2/3 trends, BTC +$10 toward winner in 60s\n"
                    "Exits (if position open):\n"
                    "  scalp at +5c | projected cross | momentum flipped | dist collapsing | crossed strike")
            elif arg == "off":
                self._alerts_enabled = False
                await update.message.reply_text("Alerts: OFF")
            else:
                await update.message.reply_text("Usage: /alerts on | /alerts off")

        async def cmd_signals(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update): return
            if not self._alert_history:
                await update.message.reply_text("No recent alerts.")
                return
            lines = [f"Last {len(self._alert_history)} alerts:"]
            for a in self._alert_history[-10:]:
                ts = time.strftime("%H:%M:%S", time.localtime(a["ts"]))
                lines.append(f"[{ts}] {a['type']}")
            await update.message.reply_text("\n".join(lines))

        async def cmd_manual_size(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not await _check(update): return
            if not context.args:
                await update.message.reply_text(
                    f"Suggested contracts in alerts: {self._manual_size}\n"
                    f"/manual_size N — set N contracts (e.g. /manual_size 30)")
                return
            try:
                n = int(context.args[0])
                if n < 1 or n > 500:
                    await update.message.reply_text("1-500 range"); return
                self._manual_size = n
                await update.message.reply_text(f"Manual size: {n} contracts")
            except ValueError:
                await update.message.reply_text("Usage: /manual_size N")

        app.add_handler(CommandHandler("auto", cmd_auto))
        app.add_handler(CommandHandler("alerts", cmd_alerts))
        app.add_handler(CommandHandler("signals", cmd_signals))
        app.add_handler(CommandHandler("manual_size", cmd_manual_size))

        app.add_handler(CommandHandler("mr", cmd_mr))
        app.add_handler(CommandHandler("momentum", cmd_momentum))
        app.add_handler(CommandHandler("accel", cmd_accel))
        app.add_handler(CommandHandler("sr", cmd_sr))
        app.add_handler(CommandHandler("strategy", cmd_strategy))
        app.add_handler(CommandHandler("volscale", cmd_volscale))
        app.add_handler(CommandHandler("cap", cmd_cap))
        app.add_handler(CommandHandler("help", cmd_help))
        await app.initialize()
        await app.start()
        await app.updater.start_polling(drop_pending_updates=True)
        self._telegram_app = app
        logger.info("B24 Maker Bot Telegram commands registered")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Trade or monitor Kalshi 15-minute BTC markets.")
    parser.add_argument("--dry-run", action="store_true", help="Simulate order placement.")
    parser.add_argument("--auto", action="store_true", help="Enable automatic entries on startup.")
    args = parser.parse_args()
    if args.dry_run:
        logger.info("DRY RUN MODE -- no real orders will be placed")
    bot = MakerBot(dry_run=args.dry_run, auto_trade=args.auto)
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        logger.info("Shutdown by keyboard")

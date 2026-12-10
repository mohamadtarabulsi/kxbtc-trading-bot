"""rules.py must reproduce the maker bot's original hard-coded strategies.

OldLogic below is the entry and cancel code from maker_bot.py as it was
before rules.py existed, copied verbatim and only wrapped in methods. Each
test feeds the same market state to the old code and to the new path
(MakerBot._evaluate_entry -> rules.evaluate, and rules.cancel_reason) and
expects the same answer, over thousands of seeded random cases and a set of
hand-picked edge cases.
"""

import random
from collections import deque
from decimal import Decimal
from types import SimpleNamespace

import pytest

import rules
from maker_bot import MakerBot

# The three strategies as rules.toml shipped them.
ORIGINAL_RULES = """
active = "trend_vol_floor"

[strategies.trend_vol_floor]
description = "Trend alignment + volatility floor"
minutes_remaining = [0, 7]
min_distance = 0
min_avg_move = 20
avg_move_window = 1500
trends = [1, 3, 5]
bid_range = [0.75, 0.94]
max_spread = 0.10

[strategies.bid_acceleration]
description = "Bid acceleration + trend alignment"
minutes_remaining = [0, 15]
min_distance = 0
trends = [1, 3, 5]
bid_range = [0.10, 0.99]
max_spread = 0.10
bid_rising_minutes = 3

[strategies.trend_wide_bid]
description = "Trend alignment, wide bid range"
minutes_remaining = [1, 7]
min_distance = 0
trends = [1, 3, 5]
bid_range = [0.55, 0.95]
max_spread = 0.10
"""
NEW_RULES = rules.parse_rules(ORIGINAL_RULES)

# The old hard-coded strategy dict, verbatim.
OLD_STRATEGIES = {
    "week1_vol20": {
        "name": "Trend alignment + volatility floor",
        "week1_vol20": True,
        "mr_min": 0, "mr_max": 7,
        "min_dist": 0,
        "cap": 0.94, "min_bid": 0.75,
        "min_vol": 20,
    },
    "bidaccel_trend3": {
        "name": "bidaccel + trend_min=3 (fallback)",
        "bidaccel": True,
        "mr_min": 0, "mr_max": 15,
        "min_dist": 0,
        "cap": 0.99, "min_bid": 0.10,
    },
    "evo1_verified": {
        "name": "evo:1 verified (trend-3, MR 1-7)",
        "evo1": True,
        "mr_min": 1, "mr_max": 7,
        "min_dist": 0,
        "cap": 0.95, "min_bid": 0.55,
    },
}
OLD_NAME = {
    "trend_vol_floor": "week1_vol20",
    "bid_acceleration": "bidaccel_trend3",
    "trend_wide_bid": "evo1_verified",
}

TICKER = "KXBTC15M-26DEC101215-15"
OLD_TICKER = "KXBTC15M-26DEC101200-00"
NOW_TS = 1_800_000_000


class OldLogic:
    """Old maker_bot.py entry/cancel checks, verbatim apart from the wrapping."""

    def __init__(self, active, candles, yes_bid, yes_ask, bid_history):
        self._strategies = OLD_STRATEGIES
        self._active_strategy = active
        self.price_feed = SimpleNamespace(candle_closes_1min=candles)
        self.kalshi_ws = SimpleNamespace(current_yes_bid=yes_bid, current_yes_ask=yes_ask)
        self._bid_history = bid_history
        self._current_ticker = TICKER
        self._auto_trade = True

    def _get_entry_bid(self, distance_sign):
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

    def would_enter(self, btc_price, strike, mr):
        """True where the old scan loop would have posted an entry order."""
        distance = btc_price - strike
        abs_dist = abs(distance)
        side = "yes" if distance > 0 else "no"
        distance_sign = 1 if distance > 0 else -1

        # --- verbatim from the old scan loop, step 12 ---
        strat = self._strategies.get(self._active_strategy, self._strategies["week1_vol20"])

        # Check if entry qualifies
        qualifies_now = False
        entry_cap = strat.get("cap", 0.85)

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
                        return True
        return False

    def cancel_reason(self, btc_price, strike):
        """The old resting-order re-check (after the btc_crossed test)."""
        distance = btc_price - strike
        side = "yes" if distance > 0 else "no"
        should_cancel = False
        cancel_reason = ""
        _strat_live = self._strategies.get(self._active_strategy, {})

        # --- verbatim from the old scan loop, step 11 ---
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
        return cancel_reason


# ---------------------------------------------------------------------------
# Scenario helpers
# ---------------------------------------------------------------------------

def make_case(btc_price, strike, mr, closes, yes_bid, yes_ask, bid_history=()):
    """Market state in the shapes the bot stores it."""
    return {
        "btc_price": btc_price,
        "strike": strike,
        "mr": mr,
        "candles": deque((Decimal(str(c)) for c in closes), maxlen=1500),
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "bid_history": deque(bid_history, maxlen=400),
    }


def new_bot(name, case):
    """A MakerBot with just the state _evaluate_entry reads."""
    bot = MakerBot.__new__(MakerBot)
    bot._strategies = dict(NEW_RULES.strategies)
    bot._active_strategy = name
    bot.price_feed = SimpleNamespace(candle_closes_1min=case["candles"])
    bot.kalshi_ws = SimpleNamespace(current_yes_bid=case["yes_bid"],
                                    current_yes_ask=case["yes_ask"])
    bot._bid_history = case["bid_history"]
    bot._current_ticker = TICKER
    return bot


def old_logic(name, case):
    return OldLogic(OLD_NAME[name], case["candles"], case["yes_bid"],
                    case["yes_ask"], case["bid_history"])


def assert_same_entry(name, case, label=""):
    expected = old_logic(name, case).would_enter(case["btc_price"], case["strike"], case["mr"])
    got, reasons, _ = new_bot(name, case)._evaluate_entry(
        case["btc_price"], case["strike"], case["mr"])
    assert got == expected, f"{name} {label}: old={expected} new={got} reasons={reasons}"
    assert got == (not reasons)
    return got


def assert_same_cancel(name, case, label=""):
    expected = old_logic(name, case).cancel_reason(case["btc_price"], case["strike"])
    side = "yes" if case["btc_price"] - case["strike"] > 0 else "no"
    closes = [float(c) for c in case["candles"]]
    got = rules.cancel_reason(NEW_RULES.strategies[name], side, case["btc_price"], closes) or ""
    assert got == expected, f"{name} {label}: old={expected!r} new={got!r}"
    return got


def random_closes(rng, btc_price, sign, good):
    """1-minute closes, oldest first. `good` makes them trend our way."""
    if good:
        n = rng.choice([6, 7, 30, 200, 1500])
    else:
        n = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 10, 30, 200, 1500])
    if rng.random() < 0.15:
        # Alternating closes: the average move is exactly `step`.
        step = rng.choice([19, 20, 20, 21])
        base = round(btc_price) - rng.choice([0, step, 2 * step]) * sign
        closes = [base + (step if i % 2 else 0) for i in range(n)]
    else:
        drift = rng.uniform(10, 40) if good else rng.uniform(-10, 40)
        noise = rng.choice([0, 5]) if good else rng.choice([0, 5, 15, 30])
        closes = [round(btc_price - drift * sign * k + rng.gauss(0, noise), 2)
                  for k in range(n, 0, -1)]
    if closes and rng.random() < 0.1:
        # A past close exactly equal to the current price.
        idx = rng.choice([2, 4, 6])
        if len(closes) >= idx:
            closes[-idx] = btc_price
    return closes


def random_book(rng, side, strategy, good):
    """(yes_bid, yes_ask) in dollars, built from cents like kalshi_ws does."""
    r = rng.random()
    low_c, high_c = (round(p * 100) for p in strategy.bid_range)
    if good:
        our_c = rng.randint(low_c, high_c)
        spread_c = rng.choice([0, 1, 2, 5, 9, 10])
    else:
        if rng.random() < 0.4:
            our_c = rng.choice([low_c, high_c, low_c - 1, high_c + 1, 0, 1, 99, 100])
        else:
            our_c = rng.randint(0, 100)
        spread_c = rng.choice([0, 1, 2, 5, 9, 10, 10, 11, 15, 30])
    if side == "yes":
        yes_bid_c, yes_ask_c = our_c, our_c + spread_c
    else:
        yes_ask_c = 100 - our_c
        yes_bid_c = yes_ask_c - spread_c
    yes_bid = max(0, min(100, yes_bid_c)) / 100.0
    yes_ask = max(0, min(100, yes_ask_c)) / 100.0
    if r < 0.03:
        return None, yes_ask
    if r < 0.06:
        return yes_bid, None
    if r < 0.08:
        return None, None
    return yes_bid, yes_ask


def bid_sample(ticker, ts, side, our_c, spread_c=2):
    """One bot bid-history sample (ticker, ts, yes_bid, no_bid)."""
    if side == "yes":
        yes_bid_c, yes_ask_c = our_c, our_c + spread_c
    else:
        yes_ask_c = 100 - our_c
        yes_bid_c = yes_ask_c - spread_c
    yes_ask = yes_ask_c / 100.0
    return (ticker, ts, yes_bid_c / 100.0, max(0.0, 1.0 - float(yes_ask)))


def random_bid_history(rng, side, good):
    """Bot-style 1-second bid samples, sometimes with gaps or a stale ticker."""
    if good:
        n = rng.choice([181, 200, 240, 400])
        rise_c = rng.choice([1, 1, 2])
    else:
        n = rng.choice([0, 1, 3, 4, 5, 60, 179, 181, 200, 240, 400])
        rise_c = rng.choice([0, 1, 1, 1, 2, -1])
    start_c = rng.randint(5, 80)
    noisy = not good and rng.random() < 0.3
    samples = []
    for i in range(n):
        our_c = start_c + rise_c * (i // 60) + (rng.choice([-1, 0, 1]) if noisy else 0)
        samples.append(bid_sample(TICKER, NOW_TS - (n - 1 - i), side, our_c))
    if samples and rng.random() < 0.2:
        cut = rng.randrange(len(samples))
        del samples[cut:cut + rng.randint(15, 40)]
    if samples and rng.random() < 0.15:
        k = rng.randint(1, len(samples))
        samples[:k] = [(OLD_TICKER,) + s[1:] for s in samples[:k]]
    return samples


def random_case(rng, strategy):
    """A random market state; about half are biased toward qualifying."""
    good = rng.random() < 0.5
    strike = round(rng.uniform(60000, 120000), 2)
    r = rng.random()
    if r < 0.08:
        distance = 0.0
    elif r < 0.6:
        distance = rng.uniform(-60, 60)
    else:
        distance = rng.uniform(-400, 400)
    btc_price = strike + distance
    side = "yes" if btc_price - strike > 0 else "no"
    sign = 1 if side == "yes" else -1
    low, high = strategy.minutes_remaining
    if rng.random() < 0.3:
        mr = rng.choice([0, 0.25, 0.999, 1, 1.001, 6.999, 7, 7.001, 14.999, 15, 15.001])
    elif good:
        mr = rng.uniform(low, high)
    else:
        mr = rng.uniform(0, 15.5)
    yes_bid, yes_ask = random_book(rng, side, strategy, good)
    return make_case(btc_price, strike, mr, random_closes(rng, btc_price, sign, good),
                     yes_bid, yes_ask, random_bid_history(rng, side, good))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

CASES_PER_STRATEGY = 4000


@pytest.mark.parametrize("seed, name", list(enumerate(OLD_NAME)))
def test_matches_old_logic_on_random_cases(seed, name):
    rng = random.Random(1000 + seed)
    strategy = NEW_RULES.strategies[name]
    entered = 0
    cancel_reasons = set()
    for i in range(CASES_PER_STRATEGY):
        case = random_case(rng, strategy)
        entered += assert_same_entry(name, case, f"case {i}")
        cancel_reasons.add(assert_same_cancel(name, case, f"case {i}"))

    # Both outcomes, and every cancel reason, must be well represented for
    # the comparison to mean much.
    assert 0.10 * CASES_PER_STRATEGY < entered < 0.90 * CASES_PER_STRATEGY
    assert "" in cancel_reasons and "trend_insufficient_history" in cancel_reasons
    assert {"1m_trend_reversed", "3m_trend_reversed", "5m_trend_reversed"} <= cancel_reasons
    if name == "trend_vol_floor":
        assert any(r.startswith("vol_dropped_") for r in cancel_reasons)


def rising_history(side, rises, n=240, spread_c=2):
    """Our-side bid stepping up by rises[k] cents at each minute mark back from now."""
    samples = []
    for i in range(n):
        age = n - 1 - i
        our_c = 50 - sum(rises[: (age + 59) // 60])
        samples.append(bid_sample(TICKER, NOW_TS - age, side, our_c, spread_c))
    return samples


def sparse_history(samples, side="yes"):
    """Bid samples only at the given (seconds ago, our bid in cents)."""
    return [bid_sample(TICKER, NOW_TS - age, side, our_c) for age, our_c in samples]


UP = [100.0, 99.0, 98.0, 97.0, 96.0, 95.0, 94.0]     # closes rising toward 100.5
DOWN = [94.0, 95.0, 96.0, 97.0, 98.0, 99.0, 100.0]   # closes falling toward 93.5

EDGE_CASES = {
    # (btc_price, strike, mr, closes, yes_bid, yes_ask, bid_history)
    "aligned yes": (100.5, 90.0, 3, UP[::-1], 0.80, 0.82, rising_history("yes", [1, 1, 1])),
    "aligned no": (93.5, 99.0, 3, DOWN[::-1], 0.18, 0.20, rising_history("no", [1, 1, 1])),
    "no history": (100.5, 90.0, 3, [], 0.80, 0.82, []),
    "five closes": (100.5, 90.0, 3, UP[::-1][-5:], 0.80, 0.82, []),
    "six closes": (100.5, 90.0, 3, UP[::-1][-6:], 0.80, 0.82, []),
    "two closes": (100.5, 90.0, 3, UP[::-1][-2:], 0.80, 0.82, []),
    "price equals 1m close": (99.0, 90.0, 3, UP[::-1], 0.80, 0.82, []),
    "1m against": (95.5, 90.0, 3, UP[::-1], 0.80, 0.82, []),
    "distance zero": (90.0, 90.0, 3, DOWN[::-1], 0.10, 0.12, []),
    "mr exactly 7": (100.5, 90.0, 7, UP[::-1], 0.80, 0.82, []),
    "mr exactly 0": (100.5, 90.0, 0, UP[::-1], 0.80, 0.82, []),
    "mr exactly 1": (100.5, 90.0, 1, UP[::-1], 0.80, 0.82, []),
    "mr exactly 15": (100.5, 90.0, 15, UP[::-1], 0.80, 0.82, []),
    "mr just over 7": (100.5, 90.0, 7.0000001, UP[::-1], 0.80, 0.82, []),
    "bid exactly 75c": (100.5, 90.0, 3, UP[::-1], 0.75, 0.77, []),
    "bid exactly 94c": (100.5, 90.0, 3, UP[::-1], 0.94, 0.96, []),
    "bid exactly 95c": (100.5, 90.0, 3, UP[::-1], 0.95, 0.97, []),
    "bid exactly 55c": (100.5, 90.0, 3, UP[::-1], 0.55, 0.57, []),
    "no bid exactly 75c": (93.5, 99.0, 3, DOWN[::-1], 0.20, 0.25, []),
    "spread 10c a": (100.5, 90.0, 3, UP[::-1], 0.80, 0.90, []),
    "spread 10c b": (100.5, 90.0, 3, UP[::-1], 0.55, 0.65, []),
    "spread 11c": (100.5, 90.0, 3, UP[::-1], 0.80, 0.91, []),
    "missing yes bid": (100.5, 90.0, 3, UP[::-1], None, 0.82, []),
    "missing yes ask": (100.5, 90.0, 3, UP[::-1], 0.80, None, []),
    "missing book": (100.5, 90.0, 3, UP[::-1], None, None, []),
    "bid 100c": (100.5, 90.0, 3, UP[::-1], 1.0, 1.0, []),
    "rise 2c each minute": (100.5, 90.0, 3, UP[::-1], 0.80, 0.82, rising_history("yes", [2, 2, 2])),
    "one flat minute": (100.5, 90.0, 3, UP[::-1], 0.80, 0.82, rising_history("yes", [1, 0, 1])),
    "short bid history": (100.5, 90.0, 3, UP[::-1], 0.80, 0.82,
                          rising_history("yes", [1, 1, 1], n=180)),
    "just enough bid history": (100.5, 90.0, 3, UP[::-1], 0.80, 0.82,
                                rising_history("yes", [1, 1, 1], n=181)),
    # The only sample near 60 s ago sits 20 s (still used) or 21 s (a gap) away.
    "bid sample 20s early": (100.5, 90.0, 3, UP[::-1], 0.80, 0.82,
                             sparse_history([(180, 50), (120, 52), (80, 54), (0, 56)])),
    "bid sample 20s late": (100.5, 90.0, 3, UP[::-1], 0.80, 0.82,
                            sparse_history([(180, 50), (120, 52), (40, 54), (0, 56)])),
    "bid sample 21s early": (100.5, 90.0, 3, UP[::-1], 0.80, 0.82,
                             sparse_history([(180, 50), (120, 52), (81, 54), (0, 56)])),
    "bid sample 21s late": (100.5, 90.0, 3, UP[::-1], 0.80, 0.82,
                            sparse_history([(180, 50), (120, 52), (39, 54), (0, 56)])),
    # 0.02 - 0.01 is exactly 0.01 in floats, so it counts as a 1c rise
    "bid rise exactly 1c": (100.5, 90.0, 3, UP[::-1], 0.80, 0.82,
                            sparse_history([(180, 1), (120, 2), (60, 4), (0, 6)])),
}


@pytest.mark.parametrize("name", OLD_NAME)
@pytest.mark.parametrize("label", EDGE_CASES)
def test_entry_matches_old_logic_on_edge_cases(name, label):
    case = make_case(*EDGE_CASES[label])
    assert_same_entry(name, case, label)
    assert_same_cancel(name, case, label)


def test_alternating_closes_hit_the_average_move_boundary():
    closes = [100 + (20 if i % 2 else 0) for i in range(30)]
    assert rules.average_move(closes) == 20.0
    for btc in (120.5, 140.0):
        case = make_case(btc, 90.0, 3, closes, 0.80, 0.82)
        assert_same_entry("trend_vol_floor", case)
        assert_same_cancel("trend_vol_floor", case)


def test_edge_cases_cover_both_outcomes():
    results = {label: assert_same_entry("trend_wide_bid", make_case(*EDGE_CASES[label]))
               for label in EDGE_CASES}
    assert results["aligned yes"] and results["aligned no"]
    assert not results["no history"] and not results["1m against"]
    rising = {label: assert_same_entry("bid_acceleration", make_case(*EDGE_CASES[label]))
              for label in ("aligned yes", "bid sample 20s early", "bid sample 20s late",
                            "bid sample 21s early", "bid sample 21s late",
                            "bid rise exactly 1c")}
    assert rising == {"aligned yes": True, "bid sample 20s early": True,
                      "bid sample 20s late": True, "bid sample 21s early": False,
                      "bid sample 21s late": False, "bid rise exactly 1c": True}

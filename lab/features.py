"""Model features, computed from the same rules.Snapshot the bot and the
backtest build.

Every feature is a small function registered under its own name. A model
config (model.toml) picks features by name, and the bot computes the same
functions from its live state, so training and trading use the same code.

    python -m lab train --list-features

prints every name with its description.

Conventions:

- "Our side" is the side in the money, the one the bot buys: YES when BTC is
  above the strike, NO otherwise.
- Signed features are positive when they favour our side. For example
  trend_5m is the BTC change over 5 minutes, positive when BTC moved up for
  YES or down for NO.
- `closes` are 1-minute BTC closes, oldest first. "n minutes ago" is
  closes[-(n + 1)], the same convention the rules' trends use.
- Dollar features are in dollars; prices and probabilities are in dollars
  per contract, from 0 to 1.
- A feature returns None when it cannot be computed (not enough BTC history,
  no order book, no time). Training skips such rows and the bot does not
  enter, since the model then has no probability.

Standard library only.
"""

import math
from datetime import datetime, timezone

import rules

FEATURES = {}
HISTORY_MINUTES = 61  # BTC closes the longest feature needs (60 one-minute moves)
MIN_VOLATILITY = 1e-6  # floor for volatility so a flat market cannot divide by zero


class FeatureError(ValueError):
    """An unknown feature name."""


def feature(function):
    """Register `function` as a feature under its own name."""
    FEATURES[function.__name__] = function
    return function


def describe(name):
    """A feature's docstring on one line."""
    return " ".join(FEATURES[name].__doc__.split())


def check_names(names):
    """Raise FeatureError for names that are not features."""
    unknown = [name for name in names if name not in FEATURES]
    if unknown:
        raise FeatureError(f"unknown feature(s): {', '.join(unknown)} "
                           f"(see python -m lab train --list-features)")


def compute(names, snap):
    """Values of the named features for `snap`, or None if any is missing."""
    values = []
    for name in names:
        value = FEATURES[name](snap)
        if value is None:
            return None
        values.append(float(value))
    return values


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _toward_us(snap, change):
    """A BTC change, positive when it favours our side."""
    return change if snap.side == "yes" else -change


def _strike(snap):
    return snap.btc_price - snap.distance if snap.side == "yes" else snap.btc_price + snap.distance


def _trend(snap, minutes):
    if len(snap.closes_1m) < minutes + 1:
        return None
    return _toward_us(snap, snap.btc_price - snap.closes_1m[-(minutes + 1)])


def _avg_move(snap, minutes):
    if len(snap.closes_1m) < minutes + 1:
        return None
    return rules.average_move(snap.closes_1m[-(minutes + 1):])


def _volatility(snap, minutes):
    """Root mean square of the last `minutes` 1-minute log returns."""
    closes = snap.closes_1m
    if len(closes) < minutes + 1:
        return None
    window = closes[-(minutes + 1):]
    returns = [math.log(window[i] / window[i - 1]) for i in range(1, len(window))]
    return math.sqrt(sum(r * r for r in returns) / len(returns))


def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _book(snap):
    """(our bid, our ask) in dollars, or None without both sides of the book."""
    if snap.yes_bid is None or snap.yes_ask is None:
        return None
    if snap.side == "yes":
        return snap.yes_bid, snap.yes_ask
    return 1.0 - snap.yes_ask, 1.0 - snap.yes_bid


def _bid_change(snap, minutes):
    history = snap.bid_history
    if not history:
        return None
    now = rules.bid_near(history, 0)
    then = rules.bid_near(history, 60 * minutes)
    if now is None or then is None:
        return None
    return now - then


def _hour(snap):
    """Hour of the day in UTC as a fraction, like 13.5 for 13:30."""
    if snap.ts is None:
        return None
    return (snap.ts % 86400) / 3600


# ---------------------------------------------------------------------------
# Time and distance
# ---------------------------------------------------------------------------

@feature
def minutes_remaining(snap):
    """Minutes left on the contract."""
    return snap.minutes_remaining


@feature
def distance(snap):
    """How far BTC is from the strike, in dollars."""
    return snap.distance


@feature
def distance_bps(snap):
    """How far BTC is from the strike, in basis points of the BTC price."""
    return 10000 * snap.distance / snap.btc_price


@feature
def z_score(snap):
    """Distance from the strike in expected moves: |ln(BTC / strike)| divided
    by volatility_60m x sqrt(minutes left)."""
    sigma = _volatility(snap, 60)
    if sigma is None:
        return None
    scale = max(sigma, MIN_VOLATILITY) * math.sqrt(max(snap.minutes_remaining, 0.01))
    return abs(math.log(snap.btc_price / _strike(snap))) / scale


@feature
def random_walk_prob(snap):
    """Chance our side wins if BTC moves like a random walk with
    volatility_60m: the normal CDF of z_score."""
    z = z_score(snap)
    return None if z is None else normal_cdf(z)


# ---------------------------------------------------------------------------
# BTC trend and volatility
# ---------------------------------------------------------------------------

@feature
def trend_1m(snap):
    """BTC change over the last minute in dollars, positive toward our side."""
    return _trend(snap, 1)


@feature
def trend_3m(snap):
    """BTC change over the last 3 minutes in dollars, positive toward our side."""
    return _trend(snap, 3)


@feature
def trend_5m(snap):
    """BTC change over the last 5 minutes in dollars, positive toward our side."""
    return _trend(snap, 5)


@feature
def trend_15m(snap):
    """BTC change over the last 15 minutes in dollars, positive toward our side."""
    return _trend(snap, 15)


@feature
def trend_60m(snap):
    """BTC change over the last 60 minutes in dollars, positive toward our side."""
    return _trend(snap, 60)


@feature
def avg_move_15m(snap):
    """Average absolute 1-minute BTC move over the last 15 minutes, in dollars."""
    return _avg_move(snap, 15)


@feature
def avg_move_60m(snap):
    """Average absolute 1-minute BTC move over the last 60 minutes, in dollars."""
    return _avg_move(snap, 60)


@feature
def move_ratio_15_60(snap):
    """avg_move_15m / avg_move_60m: above 1 when the last 15 minutes were busier."""
    recent, hour = _avg_move(snap, 15), _avg_move(snap, 60)
    if recent is None or hour is None:
        return None
    return recent / hour if hour > 0 else 1.0


@feature
def volatility_15m(snap):
    """Volatility of 1-minute log returns over the last 15 minutes (per minute)."""
    return _volatility(snap, 15)


@feature
def volatility_60m(snap):
    """Volatility of 1-minute log returns over the last 60 minutes (per minute)."""
    return _volatility(snap, 60)


@feature
def range_position_60m(snap):
    """Where BTC sits in its 60-minute high-low range: 1 at the end that
    favours our side, 0 at the other end, 0.5 if flat."""
    if len(snap.closes_1m) < 60:
        return None
    window = snap.closes_1m[-60:] + [snap.btc_price]
    low, high = min(window), max(window)
    if high <= low:
        return 0.5
    position = (snap.btc_price - low) / (high - low)
    return position if snap.side == "yes" else 1.0 - position


@feature
def strike_crossings_15m(snap):
    """How many times the 1-minute closes crossed the strike in the last 15 minutes."""
    if len(snap.closes_1m) < 16:
        return None
    strike = _strike(snap)
    window = snap.closes_1m[-16:]
    return sum(1 for a, b in zip(window, window[1:]) if (a - strike) * (b - strike) < 0)


# ---------------------------------------------------------------------------
# Time of day
# ---------------------------------------------------------------------------

@feature
def hour_sin(snap):
    """Time of day (UTC) on a circle: sine of the hour angle."""
    hour = _hour(snap)
    return None if hour is None else math.sin(2 * math.pi * hour / 24)


@feature
def hour_cos(snap):
    """Time of day (UTC) on a circle: cosine of the hour angle."""
    hour = _hour(snap)
    return None if hour is None else math.cos(2 * math.pi * hour / 24)


@feature
def weekend(snap):
    """1 on Saturday and Sunday (UTC), else 0."""
    if snap.ts is None:
        return None
    return 1 if datetime.fromtimestamp(snap.ts, tz=timezone.utc).weekday() >= 5 else 0


# ---------------------------------------------------------------------------
# Order book
# ---------------------------------------------------------------------------

@feature
def bid(snap):
    """Our side's best bid in dollars (YES: yes bid; NO: 1 - yes ask)."""
    book = _book(snap)
    return None if book is None else book[0]


@feature
def ask(snap):
    """Our side's best ask in dollars (YES: yes ask; NO: 1 - yes bid)."""
    book = _book(snap)
    return None if book is None else book[1]


@feature
def spread(snap):
    """Yes ask minus yes bid, in dollars."""
    book = _book(snap)
    return None if book is None else book[1] - book[0]


@feature
def market_prob(snap):
    """Mid of our side's bid and ask: the market's own chance that our side wins."""
    book = _book(snap)
    return None if book is None else min(max((book[0] + book[1]) / 2, 0.0), 1.0)


@feature
def bid_change_1m(snap):
    """Our bid now minus our bid 1 minute ago, in dollars."""
    return _bid_change(snap, 1)


@feature
def bid_change_3m(snap):
    """Our bid now minus our bid 3 minutes ago, in dollars."""
    return _bid_change(snap, 3)

"""Entry rules for the maker bot.

Strategies live in a TOML file: rules.toml next to this module, or the path
in the KXBTC_RULES environment variable. Each strategy is a set of
conditions, and the bot enters only when all of them hold. The bot and the
backtester both call evaluate(), so a rule means the same thing in both.

A strategy can also use a model trained with `python -m lab train`. The
caller asks model_probability() for the model's chance that our side wins,
stores it in Snapshot.model_prob, and evaluate() compares it with
min_model_prob. scikit-learn is only imported when a strategy has a model.

Check a rules file from the command line:

    python rules.py              # rules.toml
    python rules.py my_rules.toml
"""

import difflib
import importlib.util
import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

RULES_ENV_VAR = "KXBTC_RULES"
DEFAULT_RULES_PATH = Path(__file__).with_name("rules.toml")

BID_RISE_PER_MINUTE = 0.01  # dollars, for bid_rising_minutes
BID_SAMPLE_SLACK = 20       # seconds a bid sample may sit from each minute mark
MAX_BID_RISING_MINUTES = 6  # the bot keeps about 6.6 minutes of bid history


class RulesError(ValueError):
    """A rules file that is missing, malformed or invalid."""


@dataclass(frozen=True)
class Strategy:
    """One named entry strategy. rules.toml explains each field."""

    name: str
    minutes_remaining: tuple[float, float]
    bid_range: tuple[float, float]
    description: str = ""
    min_distance: float = 0
    min_avg_move: float = 0
    avg_move_window: int = 1500
    trends: tuple[int, ...] = ()
    max_spread: float = 0.10
    bid_rising_minutes: int = 0
    model: str | None = None
    min_model_prob: float | None = None


@dataclass(frozen=True)
class Rules:
    """All strategies from one rules file, and which one is active."""

    active: str
    strategies: dict[str, Strategy]
    source: Path = DEFAULT_RULES_PATH


@dataclass
class Snapshot:
    """Market state at one moment, seen from the side that is in the money."""

    side: str                 # "yes" if BTC is above the strike, else "no"
    minutes_remaining: float
    distance: float           # |BTC - strike| in dollars
    btc_price: float
    closes_1m: list[float]    # 1-minute BTC closes, oldest first
    bid: float | None         # best bid for our side in dollars
    yes_bid: float | None
    yes_ask: float | None
    # (seconds before the newest sample, our bid), oldest first
    bid_history: list[tuple[int, float | None]] = field(default_factory=list)
    model_prob: float | None = None
    ts: float | None = None   # Unix time of the snapshot, for time-of-day features


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------

def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _whole(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _pair(value, low, high):
    return (isinstance(value, list) and len(value) == 2
            and all(_number(v) for v in value)
            and low <= value[0] <= value[1] <= high)


def _trend_list(value):
    return (isinstance(value, list)
            and all(_whole(n) and n >= 1 for n in value)
            and len(set(value)) == len(value))


# key -> (check, what a valid value looks like)
_KEYS = {
    "description": (lambda v: isinstance(v, str), "a string"),
    "minutes_remaining": (lambda v: _pair(v, 0, 15),
                          "[low, high] with 0 <= low <= high <= 15"),
    "bid_range": (lambda v: _pair(v, 0.01, 0.99),
                  "[low, high] in dollars with 0.01 <= low <= high <= 0.99"),
    "min_distance": (lambda v: _number(v) and v >= 0, "a dollar amount >= 0"),
    "min_avg_move": (lambda v: _number(v) and v >= 0, "a dollar amount >= 0"),
    "avg_move_window": (lambda v: _whole(v) and v >= 3,
                        "a whole number of 1-minute closes >= 3"),
    "trends": (_trend_list, "a list of different whole minutes >= 1, like [1, 3, 5]"),
    "max_spread": (lambda v: _number(v) and 0 <= v <= 1, "a dollar amount from 0 to 1"),
    "bid_rising_minutes": (lambda v: _whole(v) and 0 <= v <= MAX_BID_RISING_MINUTES,
                           f"a whole number from 0 to {MAX_BID_RISING_MINUTES}"),
    "model": (lambda v: isinstance(v, str) and v.strip() != "", "a model file path"),
    "min_model_prob": (lambda v: _number(v) and 0 < v <= 1,
                       "a probability above 0 and at most 1"),
}
_REQUIRED = ("minutes_remaining", "bid_range")


def load_rules(path=None):
    """Load and validate a rules file.

    Uses `path`, else $KXBTC_RULES, else rules.toml next to this module.
    Raises RulesError with one readable message if anything is wrong.
    """
    path = Path(path or os.environ.get(RULES_ENV_VAR) or DEFAULT_RULES_PATH)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RulesError(f"{path}: cannot read rules file ({exc.strerror})") from None
    except UnicodeDecodeError:
        raise RulesError(f"{path}: the rules file is not valid UTF-8 text") from None
    return parse_rules(text, source=path)


def parse_rules(text, source="rules.toml"):
    """Parse and validate rules from TOML text. `source` names it in errors."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise RulesError(f"{source}: not valid TOML: {exc}") from None

    for key in data:
        if key not in ("active", "strategies"):
            raise RulesError(f'{source}: unknown top-level key "{key}" '
                             f"(allowed: active, strategies)")
    tables = data.get("strategies")
    if not isinstance(tables, dict) or not tables:
        raise RulesError(f"{source}: no strategies; add a [strategies.<name>] table")

    strategies = {name: _parse_strategy(name, table, source)
                  for name, table in tables.items()}
    names = ", ".join(strategies)
    active = data.get("active")
    if not isinstance(active, str):
        raise RulesError(f'{source}: set active = "<name>" to one of: {names}')
    if active not in strategies:
        raise RulesError(f'{source}: active = "{active}" but there is no '
                         f"[strategies.{active}] (available: {names})")
    return Rules(active=active, strategies=strategies, source=Path(source))


def _parse_strategy(name, table, source):
    where = f'{source}: strategy "{name}"'
    if not name.replace("_", "").isalnum() or not name.isascii() or name != name.lower():
        raise RulesError(f"{where}: use lowercase letters, digits and underscores in names")
    if not isinstance(table, dict):
        raise RulesError(f"{where}: must be a table")

    for key, value in table.items():
        if key not in _KEYS:
            hint = difflib.get_close_matches(key, _KEYS, n=1)
            hint = f'; did you mean "{hint[0]}"?' if hint else ""
            raise RulesError(f'{where}: unknown key "{key}"{hint} '
                             f"(allowed: {', '.join(_KEYS)})")
        check, expected = _KEYS[key]
        if not check(value):
            raise RulesError(f'{where}, key "{key}": expected {expected}, got {value!r}')
    for key in _REQUIRED:
        if key not in table:
            raise RulesError(f'{where}: missing required key "{key}"')
    if ("model" in table) != ("min_model_prob" in table):
        raise RulesError(f'{where}: "model" and "min_model_prob" must be set together')

    values = dict(table)
    for key in ("minutes_remaining", "bid_range", "trends"):
        if key in values:
            values[key] = tuple(values[key])
    return Strategy(name=name, **values)


def check_model(strategy, base_dir=".", source=None):
    """Raise RulesError if the strategy's model condition cannot be used.

    Loads the model, which also checks its .json info file. A relative
    model path is read from `base_dir`, normally the folder of the rules
    file. `source`, the rules file, starts the error message when given.
    Strategies without a model always pass.
    """
    if not strategy.model:
        return
    where = f'strategy "{strategy.name}", key "model"'
    if source:
        where = f"{source}: {where}"
    if importlib.util.find_spec("sklearn") is None:
        raise RulesError(f"{where}: requires scikit-learn (pip install -r requirements-ml.txt)")
    path = Path(base_dir) / strategy.model
    if not path.is_file():
        raise RulesError(f"{where}: model file not found: {path}")
    from lab import model as lab_model
    try:
        lab_model.load_cached(path)
    except lab_model.ModelError as exc:
        raise RulesError(f"{where}: {exc}") from None


def model_probability(strategy, snap, base_dir="."):
    """The strategy's model's chance that our side wins at `snap`.

    Returns None when the strategy has no model or one of the model's
    features cannot be computed. Loads the model on first use (see
    check_model); this needs scikit-learn.
    """
    if not strategy.model:
        return None
    from lab import model as lab_model
    return lab_model.load_cached(Path(base_dir) / strategy.model).probability(snap)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def our_bid(side, yes_bid, yes_ask):
    """Best bid in dollars for `side`, or None if missing or outside 1-99c.

    The NO bid is 1 - yes ask.
    """
    if yes_bid is None or yes_ask is None:
        return None
    bid = float(yes_bid) if side == "yes" else 1.0 - float(yes_ask)
    if bid < 0.01 or bid > 0.99:
        return None
    return bid


def snapshot_from_market(btc_price, strike, minutes_remaining, closes_1m,
                         yes_bid, yes_ask, bid_history=(), model_prob=None, ts=None):
    """Build a Snapshot from raw market data.

    `bid_history` holds (seconds_ago, yes_bid, no_bid) samples, oldest first,
    with seconds_ago counted back from the newest sample. `ts` is the Unix
    time of the snapshot.
    """
    distance = btc_price - strike
    side = "yes" if distance > 0 else "no"
    column = 1 if side == "yes" else 2
    return Snapshot(
        side=side,
        minutes_remaining=minutes_remaining,
        distance=abs(distance),
        btc_price=btc_price,
        closes_1m=closes_1m,
        bid=our_bid(side, yes_bid, yes_ask),
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        bid_history=[(sample[0], sample[column]) for sample in bid_history],
        model_prob=model_prob,
        ts=ts,
    )


def average_move(closes):
    """Mean absolute change between consecutive closes."""
    total = sum(abs(closes[i] - closes[i + 1]) for i in range(len(closes) - 1))
    return total / max(len(closes) - 1, 1)


def _trend_problem(strategy, side, btc_price, closes):
    """(log code, message) for the first trend against `side`, or None."""
    if not strategy.trends:
        return None
    need = max(strategy.trends) + 1
    if len(closes) < need:
        return ("trend_insufficient_history",
                f"need {need} BTC closes for the trend check, have {len(closes)}")
    for minutes in strategy.trends:
        past = closes[-(minutes + 1)]
        if (side == "yes" and btc_price < past) or (side == "no" and btc_price > past):
            return (f"{minutes}m_trend_reversed", f"{minutes}m BTC trend is against {side}")
    return None


def _avg_move_problem(strategy, closes):
    """(log code, message) if the average 1-minute move is too small, or None."""
    if strategy.min_avg_move <= 0:
        return None
    window = closes[-strategy.avg_move_window:]
    if len(window) < 3:
        return ("vol_insufficient_history",
                f"need 3 BTC closes for the average move, have {len(window)}")
    move = average_move(window)
    if move < strategy.min_avg_move:
        return (f"vol_dropped_{move:.0f}",
                f"average 1m move ${move:.1f} below ${strategy.min_avg_move}")
    return None


def bid_near(history, seconds_ago):
    """Our bid from the (seconds_ago, bid) sample closest to `seconds_ago`,
    or None if the closest one is more than BID_SAMPLE_SLACK seconds away."""
    closest = min(history, key=lambda sample: abs(sample[0] - seconds_ago))
    if abs(closest[0] - seconds_ago) > BID_SAMPLE_SLACK:
        return None
    return closest[1]


def _bid_rising_problem(strategy, history):
    """Message if our bid did not rise 1c in each of the last n minutes, or None."""
    minutes = strategy.bid_rising_minutes
    if not minutes:
        return None
    if len(history) < minutes + 1 or history[0][0] - history[-1][0] < 60 * minutes:
        return f"need {minutes} min of bid history"
    newest = history[-1][0]
    bids = [bid_near(history, newest + 60 * k) for k in range(minutes + 1)]
    if None in bids:
        return "gap in bid history"
    if not all(bids[k] - bids[k + 1] >= BID_RISE_PER_MINUTE for k in range(minutes)):
        return f"bid did not rise 1c in each of the last {minutes} min"
    return None


def evaluate(strategy, snap):
    """Check every condition of `strategy` against `snap`.

    Returns (qualifies, reasons). `reasons` lists each failed condition in
    plain words and is empty when the entry qualifies.
    """
    reasons = []
    low, high = strategy.minutes_remaining
    if not (low <= snap.minutes_remaining <= high):
        reasons.append(f"{snap.minutes_remaining:.1f} min left, outside {low}-{high}")
    if not (snap.distance >= strategy.min_distance):
        reasons.append(f"distance ${snap.distance:.0f} below ${strategy.min_distance}")

    for problem in (_avg_move_problem(strategy, snap.closes_1m),
                    _trend_problem(strategy, snap.side, snap.btc_price, snap.closes_1m)):
        if problem:
            reasons.append(problem[1])
    rising = _bid_rising_problem(strategy, snap.bid_history)
    if rising:
        reasons.append(rising)

    low, high = strategy.bid_range
    if snap.bid is None:
        reasons.append(f"no usable {snap.side} bid")
    elif not (low <= snap.bid <= high):
        reasons.append(f"bid {snap.bid * 100:.0f}c outside {low * 100:.0f}-{high * 100:.0f}c")
    if snap.yes_bid is None or snap.yes_ask is None:
        reasons.append("no order book")
    else:
        spread = abs(snap.yes_ask - snap.yes_bid)
        if not (spread <= strategy.max_spread):
            reasons.append(f"spread {spread * 100:.0f}c above {strategy.max_spread * 100:.0f}c")

    if strategy.model:
        if snap.model_prob is None:
            reasons.append("no model probability")
        elif not (snap.model_prob >= strategy.min_model_prob):
            reasons.append(f"model probability {snap.model_prob:.2f} below "
                           f"{strategy.min_model_prob:.2f}")
    return not reasons, reasons


def cancel_reason(strategy, side, btc_price, closes_1m):
    """Why a resting order should be cancelled under `strategy`, or None.

    Re-checks the conditions that can change while an order rests: the BTC
    trends, then the average move. Returns the short code the bot logs, such
    as "3m_trend_reversed" or "vol_dropped_14".
    """
    for problem in (_trend_problem(strategy, side, btc_price, closes_1m),
                    _avg_move_problem(strategy, closes_1m)):
        if problem:
            return problem[0]
    return None


def describe(strategy):
    """The strategy's conditions as short lines of text."""
    low, high = strategy.minutes_remaining
    bid_low, bid_high = strategy.bid_range
    lines = [f"{low}-{high} min left"]
    if strategy.min_distance:
        lines.append(f"distance >= ${strategy.min_distance}")
    if strategy.min_avg_move:
        lines.append(f"average 1m move >= ${strategy.min_avg_move} "
                     f"(last {strategy.avg_move_window} closes)")
    if strategy.trends:
        lookbacks = ", ".join(f"{n}m" for n in strategy.trends)
        lines.append(f"BTC trends {lookbacks} not against our side")
    if strategy.bid_rising_minutes:
        lines.append(f"bid up 1c+ in each of the last {strategy.bid_rising_minutes} min")
    lines.append(f"bid {bid_low * 100:.0f}-{bid_high * 100:.0f}c, "
                 f"spread <= {strategy.max_spread * 100:.0f}c")
    if strategy.model:
        lines.append(f"model {strategy.model} probability >= {strategy.min_model_prob}")
    return lines


def main(argv=None):
    """Validate a rules file and print its strategies."""
    args = sys.argv[1:] if argv is None else argv
    try:
        rules = load_rules(args[0] if args else None)
    except RulesError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{rules.source}: OK (active: {rules.active})")
    for name, strategy in rules.strategies.items():
        marker = "  <- active" if name == rules.active else ""
        print(f"\n{name}: {strategy.description}{marker}")
        for line in describe(strategy):
            print(f"  - {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

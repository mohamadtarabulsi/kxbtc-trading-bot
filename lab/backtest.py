"""Replay settled contracts minute by minute and test rules.toml strategies.

    python -m lab backtest                      # the active strategy
    python -m lab backtest --all --fill taker
    python -m lab backtest --strategy bid_acceleration --csv data/trades.csv

For each contract, every minute mark from one minute after the open to one
minute before the close is checked with rules.evaluate(), the same function
the bot uses. A strategy enters a contract at most once, at the first
qualifying minute that fills, and holds to settlement. Kalshi's own result
settles the trade.

Fill models, for one order of --contracts contracts:

    taker  buy at our side's ask at that minute (YES: yes ask; NO: 1 - yes bid).
    maker  post at our side's bid, rounded to the cent as the bot does. A
           post-only order at or above our side's ask would be rejected, so
           that minute posts nothing. Otherwise the order fills at its price
           if our side's ask falls to it or lower within the next
           --maker-wait minutes (and before the close). If not, the next
           qualifying minute posts again at the new bid, as the bot does
           while the rules hold.

Fees are Kalshi's quadratic fee, rounded up to the next cent per order:
round_up(rate x contracts x price x (1 - price)). The rates come from the
series record that fetch saves (series.json): see fee_rates(). --fee-rate
overrides them.

A strategy with a model (see `python -m lab train`) gets the model's
probability at each minute, computed from the same snapshot. The backtest
only runs a model on contracts that close after its training window: on
earlier ones it would know how they settled, or be fitted on later data.
--allow-overlap runs it anyway with a warning.

This is a minute-resolution approximation of a bot that reacts every 250 ms:
it sees one order book per minute, uses Coinbase prices instead of BRTI, and
the maker model ignores queue position.
"""

import csv
import dataclasses
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import rules

from . import data, features

HELP = "test rules.toml strategies on downloaded data"
FILLS = ("maker", "taker")
TAKER_RATE = 0.07    # Kalshi's general trading fee rate
MAKER_RATE = 0.0175  # the maker fee rate, on series that charge one
TRADE_COLUMNS = ["strategy", "ticker", "close_time", "entry_time", "minutes_remaining",
                 "side", "btc_price", "strike", "entry_price", "contracts", "fee",
                 "result", "won", "pnl"]


@dataclass
class Trade:
    strategy: str
    ticker: str
    close_ts: int
    entry_ts: int
    side: str
    btc_price: float
    strike: float
    entry_price: float
    contracts: int
    fee: float
    result: str

    @property
    def won(self):
        return self.side == self.result

    @property
    def pnl(self):
        """Dollars won or lost at settlement, after the fee."""
        payout = self.contracts if self.won else 0
        return payout - self.contracts * self.entry_price - self.fee


@dataclass
class Report:
    """The result of one strategy over the whole dataset."""

    strategy: str
    seen: int = 0             # contracts with Kalshi prices
    unfilled: int = 0         # contracts where maker orders were posted but never filled
    rejected: int = 0         # maker orders that would have crossed the ask (post-only)
    short_history: int = 0    # contracts with less BTC history than the rules use
    days_seen: dict = field(default_factory=lambda: defaultdict(int))
    trades: list = field(default_factory=list)

    @property
    def wins(self):
        return sum(t.won for t in self.trades)

    @property
    def total(self):
        return sum(t.pnl for t in self.trades)

    @property
    def fees(self):
        return sum(t.fee for t in self.trades)

    def worst_losing_streak(self):
        worst = streak = 0
        for trade in self.trades:
            streak = 0 if trade.won else streak + 1
            worst = max(worst, streak)
        return worst

    def by_day(self):
        """[(day, contracts, entries, wins, result)] by UTC close date."""
        trades = defaultdict(list)
        for trade in self.trades:
            trades[_day(trade.close_ts)].append(trade)
        return [(day, self.days_seen[day], len(trades[day]),
                 sum(t.won for t in trades[day]), sum(t.pnl for t in trades[day]))
                for day in sorted(self.days_seen)]


def _day(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _time(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def fee_rates(series):
    """({fill: rate}, explanation) from Kalshi's series record (series.json).

    Kalshi names a series' fee model in `fee_type`: "quadratic" charges the
    general fee on taker fills only, and "quadratic_with_maker_fees" also
    charges maker fills. `fee_multiplier` scales both. Without a record, or
    with another fee_type, both fills pay, which may overstate the fees.
    """
    series = series or {}
    fee_type = series.get("fee_type")
    multiplier = series.get("fee_multiplier", 1)
    if not isinstance(multiplier, (int, float)) or isinstance(multiplier, bool):
        multiplier = 1
    if fee_type == "quadratic":
        rates, why = {"taker": TAKER_RATE, "maker": 0.0}, "taker fills only"
    elif fee_type == "quadratic_with_maker_fees":
        rates, why = {"taker": TAKER_RATE, "maker": MAKER_RATE}, "taker and maker fills"
    else:
        found = f"fee_type {fee_type}" if fee_type else "no series.json"
        return ({"taker": TAKER_RATE, "maker": MAKER_RATE},
                f"{found}: assuming both fills pay; check Kalshi's fee schedule")
    rates = {fill: round(rate * multiplier, 6) for fill, rate in rates.items()}
    return rates, f"series.json: fee_type {fee_type} ({why}), fee_multiplier {multiplier}"


def kalshi_fee(rate, contracts, price):
    """round_up(rate x contracts x price x (1 - price)) to the next cent."""
    cents = round(rate * contracts * price * (1 - price) * 100, 6)
    return math.ceil(cents) / 100


def taker_price(side, minute):
    """Our side's ask at this minute, or None if nobody is selling."""
    if minute is None:
        return None
    if side == "yes":
        ask = minute.yes_ask
    else:
        ask = None if minute.yes_bid is None else round(1 - minute.yes_bid, 4)
    return ask if ask is not None and 0 < ask < 1 else None


def crosses_ask(snap, minute):
    """True if a post-only order at our bid, rounded to the cent, would be at
    or above our side's ask, so Kalshi would reject it. Above 90c and below
    10c prices move in 0.1c steps, so the rounded bid can reach the ask."""
    ask = taker_price(snap.side, minute)
    return ask is not None and round(snap.bid, 2) >= ask


def maker_fills(side, bid, minutes):
    """True if our side's ask reached `bid` in any of these minute candles."""
    for minute in minutes:
        if minute is None:
            continue
        if side == "yes":
            low = minute.yes_ask_low
        else:
            low = None if minute.yes_bid_high is None else round(1 - minute.yes_bid_high, 4)
        if low is not None and low <= round(bid, 4):
            return True
    return False


def history_needed(strategies):
    """How many BTC closes the strategies look at."""
    needed = 1
    for s in strategies:
        if s.min_avg_move > 0:
            needed = max(needed, s.avg_move_window)
        if s.trends:
            needed = max(needed, max(s.trends) + 1)
        if s.model:
            needed = max(needed, features.HISTORY_MINUTES)
    return needed


def _entry(strategy, market, ts, snap, prices, fill, fee_rate, contracts, maker_wait):
    """The Trade for entering at minute `ts`, or None if it would not fill."""
    if fill == "taker":
        price = taker_price(snap.side, prices.get(ts))
    else:
        order = round(snap.bid, 2)  # the bot posts at the bid rounded to the cent
        later = [prices.get(ts + 60 * k) for k in range(1, maker_wait + 1)
                 if ts + 60 * k <= market.close_ts]
        price = order if maker_fills(snap.side, order, later) else None
    if price is None:
        return None
    return Trade(strategy=strategy.name, ticker=market.ticker, close_ts=market.close_ts,
                 entry_ts=ts, side=snap.side, btc_price=snap.btc_price, strike=market.strike,
                 entry_price=price, contracts=contracts,
                 fee=kalshi_fee(fee_rate, contracts, price), result=market.result)


def _due(strategy, mr):
    return strategy.minutes_remaining[0] <= mr <= strategy.minutes_remaining[1]


def _contract_snapshots(dataset, market, strategies, history):
    """[(ts, snapshot)] for the minutes at which any strategy is due."""
    snaps = []
    for ts in data.entry_times(market):
        mr = (market.close_ts - ts) / 60
        if any(_due(s, mr) for s in strategies):
            snap = data.snapshot_at(dataset, market, ts, history)
            if snap is not None:
                snaps.append((ts, snap))
    return snaps


def run_backtest(dataset, strategies, fill="maker", fee_rate=None, contracts=1, maker_wait=1,
                 models=None):
    """Replay every contract in `dataset` for each strategy. Returns {name: Report}.

    `fee_rate` defaults to fee_rates() with no series record. `models` maps
    the name of each strategy that has a model to its loaded lab.model.Model.
    """
    if fill not in FILLS:
        raise ValueError(f"fill must be taker or maker, not {fill!r}")
    fee_rate = fee_rates(None)[0][fill] if fee_rate is None else fee_rate
    models = models or {}
    reports = {s.name: Report(s.name) for s in strategies}
    history = history_needed(strategies)

    for market in dataset.markets:
        prices = dataset.prices.get(market.ticker)
        if not prices:
            continue
        for report in reports.values():
            report.seen += 1
            report.days_seen[_day(market.close_ts)] += 1
        snaps = _contract_snapshots(dataset, market, strategies, history)
        probs = {name: m.probabilities([snap for _, snap in snaps])
                 for name, m in models.items()}
        waiting = list(strategies)
        posted, short = set(), False
        for i, (ts, snap) in enumerate(snaps):
            mr = (market.close_ts - ts) / 60
            due = [s for s in waiting if _due(s, mr)]
            if not due:
                continue
            short = short or len(snap.closes_1m) < history
            for strategy in due:
                checked = snap
                if strategy.name in probs:
                    checked = dataclasses.replace(snap, model_prob=probs[strategy.name][i])
                if not rules.evaluate(strategy, checked)[0]:
                    continue
                if fill == "maker" and crosses_ask(checked, prices.get(ts)):
                    reports[strategy.name].rejected += 1
                    continue
                posted.add(strategy.name)
                trade = _entry(strategy, market, ts, checked, prices, fill, fee_rate,
                               contracts, maker_wait)
                if trade:
                    reports[strategy.name].trades.append(trade)
                    waiting.remove(strategy)
            if not waiting:
                break
        for strategy in strategies:
            report = reports[strategy.name]
            report.short_history += short
            if fill == "maker" and strategy.name in posted and strategy in waiting:
                report.unfilled += 1
    return reports


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _money(value):
    return f"{'+' if value >= 0 else '-'}${abs(value):.2f}"


def format_report(report, strategy, fill, active=False):
    """Plain-text summary of one strategy's report."""
    entries = len(report.trades)
    title = f"{strategy.name}{'  (active)' if active else ''}"
    lines = [title, "-" * len(title)]
    if strategy.model:
        lines.append(f"  model                {strategy.model}, probability >= "
                     f"{strategy.min_model_prob}")
    lines.append(f"  contracts seen       {report.seen}")
    lines.append(f"  entries              {entries}")
    if fill == "maker":
        lines.append(f"  posted, not filled   {report.unfilled}")
        lines.append(f"  post-only rejected   {report.rejected}")
    if entries:
        rate = report.wins / entries
        average = sum(t.entry_price for t in report.trades) / entries
        lines += [
            f"  wins                 {report.wins} ({rate:.1%})",
            f"  average entry price  ${average:.3f}",
            f"  fees                 ${report.fees:.2f}",
            f"  result               {_money(report.total)} total, "
            f"{_money(report.total / entries)} per entry",
            f"  worst losing streak  {report.worst_losing_streak()}",
        ]
    lines += ["", "  day         contracts  entries  wins  result"]
    for day, seen, count, wins, result in report.by_day():
        lines.append(f"  {day}  {seen:9d}  {count:7d}  {wins:4d}  {_money(result):>8}")
    return "\n".join(lines)


def write_trades(path, reports):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(TRADE_COLUMNS)
        for report in reports.values():
            for t in report.trades:
                writer.writerow([
                    t.strategy, t.ticker, _time(t.close_ts), _time(t.entry_ts),
                    (t.close_ts - t.entry_ts) // 60, t.side, f"{t.btc_price:.2f}",
                    f"{t.strike:.2f}", f"{t.entry_price:.4f}", t.contracts, f"{t.fee:.2f}",
                    t.result, int(t.won), f"{t.pnl:.4f}"])


def load_models(strategies, base_dir, source=None):
    """{strategy name: Model} for the strategies that have a model.
    Raises rules.RulesError, naming the rules file `source`, if one cannot
    be used."""
    from . import model

    models = {}
    for strategy in strategies:
        if strategy.model:
            rules.check_model(strategy, base_dir, source)
            models[strategy.name] = model.load_cached(Path(base_dir) / strategy.model)
    return models


def leakage_check(models, dataset, allow_overlap=False):
    """Print each model's windows. False if a model would be tested on
    contracts that close before its training window ends and overlap is
    not allowed. Contracts after the window, its own test window included,
    are a fair test."""
    from . import model

    ok = True
    close_times = [m.close_ts for m in dataset.markets]
    for name, loaded in models.items():
        train, test = loaded.info["train"], loaded.info["test"]
        print(f"{name}: model {loaded.path.name} trained on contracts closing "
              f"{_time(train['first_close_ts'])} to {_time(train['last_close_ts'])} UTC, "
              f"tested on {_time(test['first_close_ts'])} to {_time(test['last_close_ts'])}")
        before, inside = model.not_after_training(loaded.info, close_times)
        if not before and not inside:
            continue
        reasons = []
        if inside:
            reasons.append(f"{len(inside)} inside {name}'s training window, so the model has "
                           f"already seen how they settled")
        if before:
            reasons.append(f"{len(before)} before {name}'s training window, so the model was "
                           f"fitted on later data")
        message = (f"{len(before) + len(inside)} of the {len(close_times)} contracts in this "
                   f"backtest are not out of sample: {'; '.join(reasons)}")
        after = datetime.fromtimestamp(train["last_close_ts"], tz=timezone.utc) + timedelta(days=1)
        if allow_overlap:
            print(f"WARNING: {message}. --allow-overlap is set: these results are NOT a fair "
                  f"test of the model.")
        else:
            print(f"error: {message}. Backtest later contracts, for example with --start "
                  f"{after:%Y-%m-%d}, or pass --allow-overlap to run it anyway.")
            ok = False
    if models:
        print()
    return ok


def add_arguments(parser):
    parser.add_argument("--data", default="data", help="data folder (default data)")
    parser.add_argument("--rules", help="rules file (default $KXBTC_RULES, else rules.toml)")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--strategy", help="strategy to test (default: the active one)")
    which.add_argument("--all", action="store_true", help="test every strategy")
    parser.add_argument("--fill", choices=FILLS, default="maker",
                        help="fill model (default maker)")
    parser.add_argument("--maker-wait", type=int, default=1, metavar="MIN",
                        help="minutes a maker order waits for a fill (default 1)")
    parser.add_argument("--fee-rate", type=float,
                        help="fee rate for every fill (default: from the data's series.json; "
                             "0 for no fees)")
    parser.add_argument("--contracts", type=int, default=1,
                        help="contracts per entry (default 1)")
    parser.add_argument("--start", metavar="YYYY-MM-DD", help="first UTC day to include")
    parser.add_argument("--end", metavar="YYYY-MM-DD", help="last UTC day to include")
    parser.add_argument("--csv", metavar="PATH", help="write every trade to a CSV file")
    parser.add_argument("--allow-overlap", action="store_true",
                        help="run a model on contracts it was trained on (results are "
                             "not a fair test)")


def run(args):
    if args.contracts < 1 or args.maker_wait < 1:
        print("error: --contracts and --maker-wait must be at least 1")
        return 2
    if args.fee_rate is not None and not args.fee_rate >= 0:
        print("error: --fee-rate must be 0 or more")
        return 2
    try:
        loaded = rules.load_rules(args.rules)
    except rules.RulesError as exc:
        print(f"error: {exc}")
        return 2
    if args.strategy and args.strategy not in loaded.strategies:
        print(f"error: no strategy {args.strategy!r} "
              f"(available: {', '.join(loaded.strategies)})")
        return 2
    if args.all:
        strategies = list(loaded.strategies.values())
    else:
        strategies = [loaded.strategies[args.strategy or loaded.active]]

    try:
        start_ts = data.parse_day(args.start) if args.start else None
        end_ts = data.parse_day(args.end) + 86400 if args.end else None
        dataset = data.load(args.data, start_ts, end_ts)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 2
    if not dataset.markets:
        print(f"error: no contracts in {args.data} for those dates")
        return 2

    try:
        models = load_models(strategies, loaded.source.parent, loaded.source)
    except rules.RulesError as exc:
        print(f"error: {exc}")
        return 2
    if not leakage_check(models, dataset, args.allow_overlap):
        plain = [name for name, s in loaded.strategies.items() if not s.model]
        if plain:
            print(f"Strategies without a model can still run on these dates, for example "
                  f"--strategy {plain[0]}.")
        return 2

    if args.fee_rate is None:
        rates, why = fee_rates(data.load_series(args.data))
        fee_rate = rates[args.fill]
    else:
        fee_rate, why = args.fee_rate, "--fee-rate"
    reports = run_backtest(dataset, strategies, fill=args.fill, fee_rate=fee_rate,
                           contracts=args.contracts, maker_wait=args.maker_wait,
                           models=models)
    first, last = dataset.markets[0].close_ts, dataset.markets[-1].close_ts
    print(f"Backtest of {loaded.source}: {len(dataset.markets)} contracts closing "
          f"{_time(first)} to {_time(last)} UTC")
    print(f"Fill: {args.fill}"
          + (f" (post-only at our bid; filled if our side's ask reaches it within "
             f"{args.maker_wait} min)" if args.fill == "maker" else " (pay our side's ask)")
          + f", {args.contracts} contract(s) per entry")
    print(f"Fee rate {fee_rate} for {args.fill} fills ({why})")
    print("Minute-resolution approximation; see lab/README.md for what it leaves out.\n")
    for strategy in strategies:
        print(format_report(reports[strategy.name], strategy, args.fill,
                            active=strategy.name == loaded.active))
        print()
    short = max(r.short_history for r in reports.values())
    if short:
        print(f"note: {short} contracts had less BTC history than the rules look at "
              f"({history_needed(strategies)} minutes); fetch with a longer --lookback "
              f"or a wider date range")
    if args.csv:
        try:
            write_trades(args.csv, reports)
        except OSError as exc:
            print(f"error: cannot write {args.csv}: {exc.strerror or exc}")
            return 2
        print(f"trades written to {args.csv}")
    return 0

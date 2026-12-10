"""Train your own model on downloaded data and score it on held-out contracts.

    python -m lab train                          # reads model.toml
    python -m lab train --config my_model.toml --name trend_gbm
    python -m lab train --list-features

Rows: each contract is sampled at the minutes left listed in the config.
A row describes the side in the money at that minute, which is the side the
bot buys (YES when BTC is above the strike, NO otherwise), and its label is
1 if that side won at settlement (Kalshi's result). Features only use data
up to the sample minute.

Split: by whole contract in time order. The earliest contracts train the
model and the latest `test_fraction` of them test it, so no contract has
rows on both sides and every test contract closes after every training one.

Report, on the held-out test rows only: Brier score and log loss for the
model, the training base rate, a random-walk probability and the market's
own probability (the mid of our side's bid and ask), and a calibration table.

Saves models/NAME.joblib and models/NAME.json. The saved model is the one
trained on the training contracts, so the scores describe it.
"""

import dataclasses
import difflib
import re
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import data, features, metrics, model

HELP = "train your own model on downloaded data"
DEFAULT_CONFIG = "model.toml"
MODELS_DIR = "models"
MODEL_TYPES = ("gradient_boosting", "logistic_regression")
FEW_TEST_CONTRACTS = 50


class ConfigError(ValueError):
    """A model config that is missing, malformed or invalid."""


@dataclass
class Config:
    """A parsed model.toml."""

    features: list
    minutes_remaining: list
    model: str
    params: dict = field(default_factory=dict)
    name: str = "my_model"
    data: str = "data"
    start: str | None = None
    end: str | None = None
    test_fraction: float = 0.3
    source: str = DEFAULT_CONFIG


@dataclass(frozen=True)
class Row:
    """One sampled minute of one contract."""

    ticker: str
    close_ts: int
    ts: int
    side: str
    values: tuple
    label: int
    random_walk: float
    market: float


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def _is_day(value):
    try:
        data.parse_day(value)
    except (TypeError, ValueError):
        return False
    return True


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_KEYS = {
    "name": (lambda v: isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9_-]+", v),
             "letters, digits, - and _"),
    "data": (lambda v: isinstance(v, str) and v != "", "a folder path"),
    "start": (_is_day, "a date like 2026-12-01"),
    "end": (_is_day, "a date like 2026-12-07"),
    "features": (lambda v: isinstance(v, list) and v and len(set(v)) == len(v)
                 and all(isinstance(n, str) for n in v),
                 "a list of different feature names"),
    "minutes_remaining": (lambda v: isinstance(v, list) and v and len(set(v)) == len(v)
                          and all(isinstance(n, int) and not isinstance(n, bool)
                                  and 1 <= n <= 14 for n in v),
                          "a list of different whole minutes from 1 to 14"),
    "test_fraction": (lambda v: _number(v) and 0 < v < 1, "a number between 0 and 1"),
    "model": (lambda v: v in MODEL_TYPES, " or ".join(f'"{t}"' for t in MODEL_TYPES)),
}
_TABLES = MODEL_TYPES
_REQUIRED = ("features", "minutes_remaining", "model")


def load_config(path=DEFAULT_CONFIG):
    """Read and check a model config file."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read config ({exc.strerror})") from None
    return parse_config(text, source=str(path))


def parse_config(text, source=DEFAULT_CONFIG):
    """Parse and check a model config from TOML text."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{source}: not valid TOML: {exc}") from None
    allowed = list(_KEYS) + list(_TABLES)
    for key, value in raw.items():
        if key not in allowed:
            hint = difflib.get_close_matches(key, allowed, n=1)
            hint = f'; did you mean "{hint[0]}"?' if hint else ""
            raise ConfigError(f'{source}: unknown key "{key}"{hint} '
                              f'(allowed: {", ".join(allowed)})')
        if key in _TABLES:
            if not isinstance(value, dict):
                raise ConfigError(f"{source}: [{key}] must be a table of parameters")
            continue
        check, expected = _KEYS[key]
        if not check(value):
            raise ConfigError(f'{source}, key "{key}": expected {expected}, got {value!r}')
    for key in _REQUIRED:
        if key not in raw:
            raise ConfigError(f'{source}: missing required key "{key}"')
    try:
        features.check_names(raw["features"])
    except features.FeatureError as exc:
        raise ConfigError(f"{source}: {exc}") from None
    values = {key: value for key, value in raw.items() if key in _KEYS}
    return Config(**values, params=dict(raw.get(raw["model"], {})), source=source)


# ---------------------------------------------------------------------------
# Rows and split
# ---------------------------------------------------------------------------

def build_rows(dataset, config):
    """Labelled rows for every contract in `dataset`. Returns (rows, skipped).

    A row is skipped when a feature, the random-walk probability or the
    market probability cannot be computed at that minute (not enough BTC
    history, or no order book).
    """
    rows, skipped = [], 0
    for market in dataset.markets:
        for minutes in sorted(config.minutes_remaining, reverse=True):
            ts = market.close_ts - 60 * minutes
            snap = data.snapshot_at(dataset, market, ts, history=features.HISTORY_MINUTES)
            if snap is None:
                skipped += 1
                continue
            values = features.compute(config.features, snap)
            random_walk = features.random_walk_prob(snap)
            market_prob = features.market_prob(snap)
            if values is None or random_walk is None or market_prob is None:
                skipped += 1
                continue
            rows.append(Row(ticker=market.ticker, close_ts=market.close_ts, ts=ts,
                            side=snap.side, values=tuple(values),
                            label=int(snap.side == market.result),
                            random_walk=random_walk, market=market_prob))
    return rows, skipped


def split_by_contract(rows, test_fraction):
    """(train, test): the latest `test_fraction` of contracts are the test set.

    Contracts closing at the same time as the first test contract also go to
    the test set, so every training contract closes before every test one.
    """
    closes = sorted({(row.close_ts, row.ticker) for row in rows})
    n_test = max(1, round(len(closes) * test_fraction))
    if len(closes) - n_test < 1:
        raise ValueError("need rows from at least two contracts to split")
    boundary = closes[len(closes) - n_test][0]
    train = [row for row in rows if row.close_ts < boundary]
    test = [row for row in rows if row.close_ts >= boundary]
    if not train:
        raise ValueError("all contracts close at the same time; cannot split by time")
    return train, test


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def make_estimator(kind, params):
    """A scikit-learn classifier of the given kind. Imports scikit-learn."""
    try:
        if kind == "gradient_boosting":
            from sklearn.ensemble import GradientBoostingClassifier
            return GradientBoostingClassifier(**params)
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(**params))
    except TypeError as exc:
        raise ConfigError(f"[{kind}]: {exc}") from None


def fit(config, train):
    """Fit the configured estimator on the training rows."""
    if len({row.label for row in train}) < 2:
        raise ValueError("the training rows all have the same outcome; use more data")
    estimator = make_estimator(config.model, config.params)
    estimator.fit([list(row.values) for row in train], [row.label for row in train])
    return estimator


def importances(estimator, names):
    """[(feature, weight)] from the estimator, largest first, or []."""
    if hasattr(estimator, "feature_importances_"):
        weights = estimator.feature_importances_
    elif hasattr(estimator, "steps") and hasattr(estimator.steps[-1][1], "coef_"):
        weights = estimator.steps[-1][1].coef_[0]
    else:
        return []
    return sorted(zip(names, (float(w) for w in weights)), key=lambda p: -abs(p[1]))


def score(test, model_probs, base_rate):
    """{predictor: {"brier": ..., "log_loss": ...}} on the test rows."""
    labels = [row.label for row in test]
    predictors = {
        "model": model_probs,
        "base_rate": [base_rate] * len(test),
        "random_walk": [row.random_walk for row in test],
        "market_mid": [row.market for row in test],
    }
    return {name: {"brier": metrics.brier_score(probs, labels),
                   "log_loss": metrics.log_loss(probs, labels)}
            for name, probs in predictors.items()}


def window(rows):
    """Summary of a set of rows for the report and the info file."""
    first, last = min(row.close_ts for row in rows), max(row.close_ts for row in rows)
    return {
        "first_close_ts": first,
        "last_close_ts": last,
        "first_close": _time(first),
        "last_close": _time(last),
        "contracts": len({row.ticker for row in rows}),
        "rows": len(rows),
        "base_rate": sum(row.label for row in rows) / len(rows),
    }


def _time(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

LABELS = {"model": "model", "base_rate": "base rate (train)",
          "random_walk": "random walk", "market_mid": "market mid"}


def format_report(info, calibration, weights):
    lines = []
    for part in ("train", "test"):
        w = info[part]
        lines.append(f"  {part + ':':6} {w['contracts']:5d} contracts, {w['rows']:6d} rows, "
                     f"closing {w['first_close']} to {w['last_close']} UTC, "
                     f"our side won {w['base_rate']:.1%}")
    lines += ["", "Held-out test rows        Brier   log loss"]
    for name, scores in info["metrics"].items():
        lines.append(f"  {LABELS[name]:20} {scores['brier']:8.4f}  {scores['log_loss']:8.4f}")
    lines += ["Lower is better. The model is only useful where it beats the market mid.",
              "", "Calibration of the model on the test rows:",
              "  predicted   rows   mean predicted   won"]
    for b in calibration:
        lines.append(f"  {b.lower:.1f}-{b.upper:.1f}  {b.count:6d}   {b.mean_predicted:14.3f}"
                     f"   {b.observed_rate:.3f}")
    if weights:
        if info["model"] == "gradient_boosting":
            lines += ["", "Feature importance:"]
            lines += [f"  {name:22} {weight:.3f}" for name, weight in weights]
        else:
            lines += ["", "Coefficients (features scaled to mean 0, standard deviation 1):"]
            lines += [f"  {name:22} {weight:+.3f}" for name, weight in weights]
    if info["test"]["contracts"] < FEW_TEST_CONTRACTS:
        lines += ["", f"note: only {info['test']['contracts']} test contracts; "
                      "the scores are noisy. Fetch more days."]
    return "\n".join(lines)


def list_features():
    for name in features.FEATURES:
        print(f"  {name:22} {features.describe(name)}")


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------

def add_arguments(parser):
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help=f"model config (default {DEFAULT_CONFIG})")
    parser.add_argument("--name", help="model name (default: name in the config)")
    parser.add_argument("--data", help="data folder (default: data in the config)")
    parser.add_argument("--start", metavar="YYYY-MM-DD", help="first UTC day (overrides config)")
    parser.add_argument("--end", metavar="YYYY-MM-DD", help="last UTC day (overrides config)")
    parser.add_argument("--models-dir", default=MODELS_DIR,
                        help=f"where to save the model (default {MODELS_DIR})")
    parser.add_argument("--list-features", action="store_true",
                        help="list every feature and exit")


def run(args):
    if args.list_features:
        list_features()
        return 0
    try:
        config = load_config(args.config)
        for key in ("name", "data", "start", "end"):
            value = getattr(args, key)
            if value is not None:
                if not _KEYS[key][0](value):
                    raise ConfigError(f"--{key}: expected {_KEYS[key][1]}, got {value!r}")
                setattr(config, key, value)
        start_ts = data.parse_day(config.start) if config.start else None
        end_ts = data.parse_day(config.end) + 86400 if config.end else None
        dataset = data.load(config.data, start_ts, end_ts)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 2
    try:
        import sklearn  # noqa: F401
    except ImportError:
        print("error: training needs scikit-learn: pip install -r requirements-ml.txt")
        return 2

    rows, skipped = build_rows(dataset, config)
    if not rows:
        print(f"error: no usable rows in {config.data} for those dates; "
              f"run python -m lab fetch first or widen the dates")
        return 2
    minutes = ", ".join(str(m) for m in sorted(config.minutes_remaining))
    print(f"Training {config.name} ({config.model}) on {config.data}: "
          f"{len(dataset.markets)} contracts")
    print(f"Rows: each contract at {minutes} min left, for the side in the money; "
          f"label 1 if it won. {len(rows)} rows, {skipped} skipped "
          f"(missing BTC history or order book).")
    try:
        train, test = split_by_contract(rows, config.test_fraction)
        estimator = fit(config, train)
    except (ConfigError, ValueError) as exc:
        print(f"error: {exc}")
        return 2

    model_probs = [float(p) for p in
                   estimator.predict_proba([list(row.values) for row in test])[:, 1]]
    labels = [row.label for row in test]
    info = {
        "name": config.name,
        "model": config.model,
        "params": config.params,
        "features": config.features,
        "minutes_remaining": sorted(config.minutes_remaining),
        "side": "in the money at the sample minute (the side the bot buys)",
        "label": "1 if that side won at settlement",
        "config": {"source": config.source, "data": config.data, "start": config.start,
                   "end": config.end, "test_fraction": config.test_fraction},
        "skipped_rows": skipped,
        "train": window(train),
        "test": window(test),
    }
    info["metrics"] = score(test, model_probs, info["train"]["base_rate"])
    calibration = metrics.calibration_table(model_probs, labels)
    info["calibration"] = [dataclasses.asdict(b) for b in calibration]
    print(format_report(info, calibration, importances(estimator, config.features)))

    path = Path(args.models_dir) / f"{config.name}.joblib"
    model.save(estimator, info, path)
    print(f"\nSaved {path} and {model.info_path(path)}")
    print(f'Use it in a rules.toml strategy: model = "{path.as_posix()}" '
          f"and min_model_prob = <threshold>")
    return 0

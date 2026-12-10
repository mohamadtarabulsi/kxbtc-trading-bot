"""Model files, the model condition in rules, the backtest's leakage guard
and the bot's use of a model (lab/model.py, rules.py, lab/backtest.py).

Tests that train or load a real model need scikit-learn and are skipped
without it.
"""

import json
import logging
import os
import subprocess
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

import rules
from lab import backtest, data, model, train
from lab.__main__ import main
from maker_bot import MakerBot
from tests.lab_synthetic import make_dataset, write_csv

FEATURES = ["minutes_remaining", "distance", "random_walk_prob", "market_prob"]
CONFIG = f"""
name = "test_model"
features = {json.dumps(FEATURES)}
minutes_remaining = [2, 4, 7, 10]
model = "logistic_regression"
"""


def write_info(path, **changes):
    info = {"format": model.FORMAT, "features": FEATURES, "sha256": "0" * 64,
            "train": {"first_close_ts": 100, "last_close_ts": 200},
            "test": {"first_close_ts": 300, "last_close_ts": 400}}
    info.update(changes)
    model.info_path(path).write_text(json.dumps(info))


def trained(tmp_path, contracts=96):
    """Train and save a small model on synthetic data. Returns its path."""
    pytest.importorskip("sklearn")
    ds = make_dataset(contracts=contracts)
    config = train.parse_config(CONFIG)
    rows, _ = train.build_rows(ds, config)
    train_rows, test_rows = train.split_by_contract(rows, 0.3)
    estimator = train.fit(config, train_rows)
    path = tmp_path / "models" / "test_model.joblib"
    model.save(estimator, {"features": FEATURES, "train": train.window(train_rows),
                           "test": train.window(test_rows)}, path)
    return path


# ---------------------------------------------------------------------------
# Info file checks, before anything is unpickled
# ---------------------------------------------------------------------------

def test_bot_and_lab_do_not_import_scikit_learn_until_a_model_is_used():
    code = ("import sys, maker_bot, rules, lab.backtest, lab.features, lab.model, lab.train\n"
            "print(sorted(m for m in ('sklearn', 'joblib') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent.parent, check=True).stdout
    assert out.strip() == "[]"


def test_info_file_is_required(tmp_path):
    path = tmp_path / "m.joblib"
    path.write_bytes(b"not a model")
    with pytest.raises(model.ModelError, match="no info file"):
        model.load(path)


@pytest.mark.parametrize("changes, message", [
    ({"format": "something else"}, "not a model info file"),
    ({"features": []}, "lists no features"),
    ({"features": ["distance", "nope"]}, "unknown feature"),
    ({"train": None}, "no train window"),
])
def test_info_file_checks(tmp_path, changes, message):
    path = tmp_path / "m.joblib"
    write_info(path, **changes)
    with pytest.raises(model.ModelError, match=message):
        model.read_info(path)


def test_hash_mismatch_is_refused_before_unpickling(tmp_path, monkeypatch):
    path = tmp_path / "m.joblib"
    path.write_bytes(b"not a model")
    write_info(path)
    monkeypatch.setitem(sys.modules, "joblib", None)   # importing it would fail
    with pytest.raises(model.ModelError, match="does not match the sha256"):
        model.load(path)


def test_not_after_training():
    info = {"train": {"first_close_ts": 100, "last_close_ts": 200}}
    assert model.not_after_training(info, [50, 100, 150, 200, 250]) == ([50], [100, 150, 200])
    assert model.not_after_training(info, [201, 300]) == ([], [])


def test_check_model_reports_a_bad_info_file(tmp_path, monkeypatch):
    monkeypatch.setattr(rules.importlib.util, "find_spec", lambda name: object())
    strategy = rules.parse_rules('active = "m"\n[strategies.m]\nminutes_remaining = [1, 5]\n'
                                 'bid_range = [0.5, 0.9]\nmodel = "m.joblib"\n'
                                 "min_model_prob = 0.8\n").strategies["m"]
    (tmp_path / "m.joblib").write_bytes(b"")
    with pytest.raises(rules.RulesError, match='key "model": no info file'):
        rules.check_model(strategy, tmp_path)


# ---------------------------------------------------------------------------
# Saving and loading a real model
# ---------------------------------------------------------------------------

def test_save_and_load_round_trip(tmp_path):
    path = trained(tmp_path)
    printed = []
    loaded = model.load(path, log=printed.append)
    assert "only load model files you trained yourself" in printed[0]
    assert loaded.features == FEATURES

    ds = make_dataset(contracts=4, seed=11)
    market = ds.markets[0]
    snaps = [data.snapshot_at(ds, market, market.close_ts - 300, history=1500),
             data.snapshot_at(ds, market, market.close_ts - 300, history=10)]
    probs = loaded.probabilities(snaps)
    assert 0 < probs[0] < 1
    assert probs[1] is None   # random_walk_prob needs 61 closes
    assert loaded.probability(snaps[0]) == probs[0]


def test_load_cached_reloads_a_changed_file(tmp_path):
    path = trained(tmp_path)
    first = model.load_cached(path, log=lambda _: None)
    assert model.load_cached(path, log=lambda _: None) is first
    trained(tmp_path, contracts=80)   # retrain into the same files
    stat = path.stat()   # make sure the time stamp moves on coarse file systems
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert model.load_cached(path, log=lambda _: None) is not first


def test_edited_model_file_is_refused(tmp_path):
    path = trained(tmp_path)
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(model.ModelError, match="does not match"):
        model.load(path)


def test_other_scikit_learn_version_gets_one_note(tmp_path):
    path = trained(tmp_path)
    info = json.loads(model.info_path(path).read_text())
    info["sklearn_version"] = "0.1"
    model.info_path(path).write_text(json.dumps(info))
    printed = []
    model.load(path, log=printed.append)
    assert len(printed) == 2 and "trained with scikit-learn 0.1" in printed[1]


def test_a_model_that_cannot_be_unpickled_is_a_model_error(tmp_path):
    sklearn = pytest.importorskip("sklearn")
    path = tmp_path / "models" / "m.joblib"
    path.parent.mkdir()
    path.write_bytes(b"not a pickle")
    write_info(path, sha256=model.file_hash(path), sklearn_version=sklearn.__version__)
    with pytest.raises(model.ModelError, match="cannot load .*m.joblib"):
        model.load(path, log=lambda _: None)

    # The bot gets a readable rules error instead of a traceback.
    rules_path = rules_file(tmp_path, "models/m.joblib")
    with pytest.raises(rules.RulesError, match="rules.toml: strategy \"with_model\".*cannot load"):
        MakerBot.__new__(MakerBot)._load_rules(rules_path)


def test_rules_model_probability(tmp_path):
    path = trained(tmp_path)
    (tmp_path / "rules.toml").write_text(
        'active = "m"\n[strategies.m]\nminutes_remaining = [1, 10]\n'
        f'bid_range = [0.5, 0.99]\nmodel = "models/{path.name}"\nmin_model_prob = 0.7\n')
    loaded = rules.load_rules(tmp_path / "rules.toml")
    strategy = loaded.strategies["m"]
    rules.check_model(strategy, tmp_path)

    ds = make_dataset(contracts=4, seed=11)
    snap = data.snapshot_at(ds, ds.markets[1], ds.markets[1].close_ts - 240, history=1500)
    prob = rules.model_probability(strategy, snap, tmp_path)
    assert prob == model.load_cached(path).probability(snap)
    snap.model_prob = prob
    ok, reasons = rules.evaluate(strategy, snap)
    assert (prob >= 0.7) == ("model probability" not in " ".join(reasons))
    assert rules.model_probability(rules.Strategy("x", (1, 5), (0.5, 0.9)), snap) is None


# ---------------------------------------------------------------------------
# Backtests with a model, and the leakage guard
# ---------------------------------------------------------------------------

def rules_file(folder, model_path, threshold=0.8):
    path = folder / "rules.toml"
    path.write_text(f"""
active = "with_model"

[strategies.with_model]
minutes_remaining = [2, 10]
bid_range = [0.50, 0.95]
model = "{model_path}"
min_model_prob = {threshold}

[strategies.without_model]
minutes_remaining = [2, 10]
bid_range = [0.50, 0.95]
""")
    return path


def test_backtest_enters_only_above_the_threshold(tmp_path):
    trained(tmp_path)
    rules_path = rules_file(tmp_path, "models/test_model.joblib", threshold=0.8)
    loaded = rules.load_rules(rules_path)
    strategies = list(loaded.strategies.values())
    later = make_dataset(contracts=40, seed=21, start=1_800_000_000 - 1_800_000_000 % 86400)
    models = backtest.load_models(strategies, tmp_path)
    reports = backtest.run_backtest(later, strategies, fill="taker", models=models)

    # Every model entry has a probability of at least 0.8, and the model
    # holds some entries back that the same rules without it take earlier.
    with_model = {t.ticker: t for t in reports["with_model"].trades}
    without = {t.ticker: t for t in reports["without_model"].trades}
    assert with_model and set(with_model) <= set(without)
    assert any(with_model[t].entry_ts > without[t].entry_ts for t in with_model)
    by_ticker = {m.ticker: m for m in later.markets}
    for trade in with_model.values():
        snap = data.snapshot_at(later, by_ticker[trade.ticker], trade.entry_ts, history=1500)
        assert models["with_model"].probability(snap) >= 0.8


def test_command_line_train_then_backtest_with_leakage_guard(tmp_path, capsys):
    pytest.importorskip("sklearn")
    write_csv(make_dataset(contracts=180), tmp_path)   # closing 2027-01-01 01:45 to 01-02 22:45
    config = tmp_path / "model.toml"
    config.write_text(CONFIG)
    assert main(["train", "--config", str(config), "--data", str(tmp_path),
                 "--end", "2027-01-01", "--models-dir", str(tmp_path / "models")]) == 0
    capsys.readouterr()
    rules_path = rules_file(tmp_path, "models/test_model.joblib")
    base = ["backtest", "--data", str(tmp_path), "--rules", str(rules_path), "--fill", "taker"]

    assert main(base + ["--start", "2027-01-02"]) == 0
    out = capsys.readouterr().out
    assert "with_model: model test_model.joblib trained on contracts closing" in out
    assert "error" not in out and "WARNING" not in out
    assert "models/test_model.joblib, probability >= 0.8" in out

    assert main(base) == 2
    out = capsys.readouterr().out
    assert "inside with_model's training window" in out
    assert "--start 2027-01-02" in out
    assert "--strategy without_model" in out   # the strategy without a model can still run

    assert main(base + ["--allow-overlap"]) == 0
    assert "WARNING" in capsys.readouterr().out

    assert main(base + ["--strategy", "without_model"]) == 0   # no model, no guard
    capsys.readouterr()

    # A model trained on later contracts is not a fair test on earlier ones either.
    assert main(["train", "--config", str(config), "--data", str(tmp_path), "--name", "later",
                 "--start", "2027-01-02", "--models-dir", str(tmp_path / "models")]) == 0
    rules_path = rules_file(tmp_path, "models/later.joblib")
    assert main(base + ["--end", "2027-01-01", "--strategy", "with_model"]) == 2
    out = capsys.readouterr().out
    assert "before with_model's training window, so the model was fitted on later data" in out
    assert "inside" not in out


# ---------------------------------------------------------------------------
# The bot
# ---------------------------------------------------------------------------

MODEL_STRATEGY = rules.Strategy("with_model", (0, 15), (0.5, 0.95), model="m.joblib",
                                min_model_prob=0.8)


def bot_with(strategy, tmp_path):
    """A MakerBot with just enough state for _evaluate_entry."""
    bot = MakerBot.__new__(MakerBot)
    bot._rules = rules.Rules(active=strategy.name, strategies={strategy.name: strategy},
                             source=tmp_path / "rules.toml")
    bot._strategies = dict(bot._rules.strategies)
    bot._active_strategy = strategy.name
    bot._current_ticker = "T"
    bot._bid_history = deque([("T", 1000, 0.70, 0.28), ("T", 1060, 0.72, 0.26)])
    bot._last_model_error = None
    bot.price_feed = SimpleNamespace(candle_closes_1min=deque([100.0 + k for k in range(70)]))
    bot.kalshi_ws = SimpleNamespace(current_yes_bid=0.72, current_yes_ask=0.74)
    return bot


def test_bot_uses_the_model_probability(tmp_path, monkeypatch):
    bot = bot_with(MODEL_STRATEGY, tmp_path)
    seen = []

    def fake(strategy, snap, base_dir):
        seen.append((strategy.name, snap.ts is not None, base_dir))
        return 0.85

    monkeypatch.setattr(rules, "model_probability", fake)
    qualifies, reasons, snap = bot._evaluate_entry(170.5, 100.0, 4.0)
    assert qualifies and snap.model_prob == 0.85
    assert seen == [("with_model", True, tmp_path)]

    monkeypatch.setattr(rules, "model_probability", lambda *args: 0.75)
    qualifies, reasons, _ = bot._evaluate_entry(170.5, 100.0, 4.0)
    assert not qualifies and reasons == ["model probability 0.75 below 0.80"]


def test_bot_does_not_enter_when_the_model_fails(tmp_path, monkeypatch, caplog):
    bot = bot_with(MODEL_STRATEGY, tmp_path)

    def broken(*args):
        raise RuntimeError("bad model")

    monkeypatch.setattr(rules, "model_probability", broken)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            qualifies, reasons, snap = bot._evaluate_entry(170.5, 100.0, 4.0)
            assert not qualifies and reasons == ["no model probability"]
    assert sum("bad model" in r.message for r in caplog.records) == 1


def test_bot_skips_the_model_for_strategies_without_one(tmp_path, monkeypatch):
    bot = bot_with(rules.Strategy("plain", (0, 15), (0.5, 0.95)), tmp_path)
    monkeypatch.setattr(rules, "model_probability", lambda *args: pytest.fail("called"))
    qualifies, _, snap = bot._evaluate_entry(170.5, 100.0, 4.0)
    assert qualifies and snap.model_prob is None


def test_bot_loads_and_uses_a_trained_model(tmp_path):
    trained(tmp_path)
    path = rules_file(tmp_path, "models/test_model.joblib", threshold=0.5)
    bot = bot_with(rules.Strategy("plain", (0, 15), (0.5, 0.95)), tmp_path)
    bot._load_rules(path)   # checks and loads the active strategy's model
    assert bot._active_strategy == "with_model"
    bot.price_feed.candle_closes_1min = deque(60_000.0 + 5 * k for k in range(70))
    qualifies, reasons, snap = bot._evaluate_entry(60_350.0, 60_000.0, 4.0)
    assert 0 < snap.model_prob < 1
    assert qualifies == (snap.model_prob >= 0.5)

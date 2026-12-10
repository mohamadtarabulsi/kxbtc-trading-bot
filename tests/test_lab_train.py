"""Training your own model (lab/train.py, lab/metrics.py).

Config, rows, split and scores run on the standard library. The tests that
fit a model need scikit-learn and are skipped without it.
"""

import json
from pathlib import Path

import pytest

from lab import metrics, model, train
from lab.__main__ import main
from tests.lab_synthetic import make_dataset, write_csv

REPO_CONFIG = Path(__file__).resolve().parent.parent / "model.toml"

SMALL = """
name = "small"
features = ["minutes_remaining", "distance", "market_prob"]
minutes_remaining = [2, 5, 10]
model = "logistic_regression"
"""


def config(text=SMALL):
    return train.parse_config(text, source="test.toml")


def error_for(text):
    with pytest.raises(train.ConfigError) as info:
        config(text)
    return str(info.value)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_shipped_config_is_valid():
    shipped = train.load_config(REPO_CONFIG)
    assert shipped.model in train.MODEL_TYPES
    assert shipped.params and shipped.features and shipped.minutes_remaining


def test_defaults_and_model_parameters():
    c = config(SMALL + "[logistic_regression]\nC = 0.5\n[gradient_boosting]\nmax_depth = 2\n")
    assert (c.name, c.data, c.start, c.end, c.test_fraction) == ("small", "data", None, None, 0.3)
    assert c.params == {"C": 0.5}   # only the chosen model's table


@pytest.mark.parametrize("extra, message", [
    ('featurs = ["distance"]\n', 'unknown key "featurs"; did you mean "features"?'),
    ('start = "2026-13-01"\n', 'key "start": expected a date'),
    ("test_fraction = 1\n", 'key "test_fraction"'),
    ("gradient_boosting = 3\n", "[gradient_boosting] must be a table"),
])
def test_config_errors(extra, message):
    assert message in error_for(SMALL + extra)


def test_config_checks_features_minutes_and_model():
    assert "unknown feature(s): nope" in error_for(SMALL.replace('"distance"', '"nope"'))
    assert 'key "minutes_remaining"' in error_for(SMALL.replace("[2, 5, 10]", "[0, 5]"))
    assert 'key "minutes_remaining"' in error_for(SMALL.replace("[2, 5, 10]", "[5, 5]"))
    assert 'key "model"' in error_for(SMALL.replace("logistic_regression", "forest"))
    assert 'missing required key "model"' in error_for(SMALL.replace(
        'model = "logistic_regression"', ""))


# ---------------------------------------------------------------------------
# Rows and split
# ---------------------------------------------------------------------------

def test_rows_describe_the_side_in_the_money():
    ds = make_dataset(contracts=12)
    rows, skipped = train.build_rows(ds, config())
    assert skipped == 0 and len(rows) == 12 * 3
    by_ticker = {m.ticker: m for m in ds.markets}
    for row in rows:
        market = by_ticker[row.ticker]
        price = ds.btc.close_at(row.ts)
        assert row.side == ("yes" if price > market.strike else "no")
        assert row.label == int(row.side == market.result)
        assert row.close_ts - row.ts in (120, 300, 600)
        assert row.values[0] == (row.close_ts - row.ts) / 60
        assert 0 <= row.random_walk <= 1 and 0 <= row.market <= 1


def test_rows_without_a_book_are_skipped():
    ds = make_dataset(contracts=4)
    first = ds.markets[0]
    del ds.prices[first.ticker][first.close_ts - 120]
    rows, skipped = train.build_rows(ds, config())
    assert skipped == 1 and len(rows) == 11


def test_split_by_whole_contract_in_time_order():
    rows, _ = train.build_rows(make_dataset(contracts=20), config())
    trained, tested = train.split_by_contract(rows, 0.3)
    assert len({r.ticker for r in tested}) == 6
    assert max(r.close_ts for r in trained) < min(r.close_ts for r in tested)
    assert not {r.ticker for r in trained} & {r.ticker for r in tested}
    with pytest.raises(ValueError):
        train.split_by_contract(rows[:3], 0.3)   # one contract


def test_window_summary():
    rows, _ = train.build_rows(make_dataset(contracts=3), config())
    w = train.window(rows)
    assert w["contracts"] == 3 and w["rows"] == 9
    assert w["first_close_ts"] == rows[0].close_ts and w["first_close"].startswith("2027-01-01")


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def test_brier_and_log_loss():
    assert metrics.brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert metrics.brier_score([0.5, 0.5], [1, 0]) == 0.25
    assert metrics.log_loss([0.5], [1]) == pytest.approx(0.6931, abs=1e-4)
    assert metrics.log_loss([0.0], [1]) == pytest.approx(13.8155, abs=1e-3)   # clipped
    with pytest.raises(ValueError):
        metrics.brier_score([1.2], [1])
    with pytest.raises(ValueError):
        metrics.log_loss([0.5], [2])


def test_calibration_table():
    table = metrics.calibration_table([0.05, 0.15, 0.95, 1.0], [0, 1, 1, 1], bins=10)
    assert [(b.lower, b.count, b.observed_rate) for b in table] == [
        (0.0, 1, 0.0), (0.1, 1, 1.0), (0.9, 2, 1.0)]
    assert table[2].mean_predicted == pytest.approx(0.975)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def test_list_features_needs_no_scikit_learn(capsys):
    assert main(["train", "--list-features"]) == 0
    out = capsys.readouterr().out
    assert "market_prob" in out and "random_walk_prob" in out


def test_command_line_errors(tmp_path, capsys):
    assert main(["train", "--config", str(tmp_path / "missing.toml")]) == 2
    assert "cannot read config" in capsys.readouterr().out
    path = tmp_path / "m.toml"
    path.write_text(SMALL)
    assert main(["train", "--config", str(path), "--data", str(tmp_path)]) == 2
    assert "python -m lab fetch" in capsys.readouterr().out
    assert main(["train", "--config", str(path), "--name", "bad name"]) == 2
    assert "--name" in capsys.readouterr().out


@pytest.mark.parametrize("kind", train.MODEL_TYPES)
def test_train_saves_model_and_info(tmp_path, capsys, kind):
    pytest.importorskip("sklearn")
    write_csv(make_dataset(contracts=120), tmp_path)
    path = tmp_path / "m.toml"
    path.write_text(SMALL.replace("logistic_regression", kind)
                    + "[gradient_boosting]\nn_estimators = 20\nrandom_state = 1\n")
    models = tmp_path / "models"
    code = main(["train", "--config", str(path), "--data", str(tmp_path),
                 "--models-dir", str(models), "--name", "mine"])
    out = capsys.readouterr().out
    assert code == 0, out
    for heading in ("model", "base rate (train)", "random walk", "market mid",
                    "Calibration of the model", "Saved"):
        assert heading in out

    info = json.loads((models / "mine.json").read_text())
    assert info["format"] == model.FORMAT and info["model"] == kind
    assert info["features"] == ["minutes_remaining", "distance", "market_prob"]
    assert info["minutes_remaining"] == [2, 5, 10]
    assert info["train"]["contracts"] == 84 and info["test"]["contracts"] == 36
    assert info["train"]["last_close_ts"] < info["test"]["first_close_ts"]
    assert set(info["metrics"]) == {"model", "base_rate", "random_walk", "market_mid"}
    assert info["sha256"] == model.file_hash(models / "mine.joblib")
    assert info["sklearn_version"]


def test_training_is_reproducible(tmp_path):
    pytest.importorskip("sklearn")
    ds = make_dataset(contracts=60)
    c = config(SMALL.replace("logistic_regression", "gradient_boosting")
               + "[gradient_boosting]\nn_estimators = 10\nsubsample = 0.5\nrandom_state = 3\n")
    rows, _ = train.build_rows(ds, c)
    trained, tested = train.split_by_contract(rows, 0.3)
    first, second = train.fit(c, trained), train.fit(c, trained)
    values = [list(r.values) for r in tested]
    assert (first.predict_proba(values) == second.predict_proba(values)).all()


def test_bad_model_parameters(tmp_path, capsys):
    pytest.importorskip("sklearn")
    write_csv(make_dataset(contracts=30), tmp_path)
    path = tmp_path / "m.toml"
    path.write_text(SMALL + "[logistic_regression]\nC = 1\nmax_iterations = 5\n")
    assert main(["train", "--config", str(path), "--data", str(tmp_path),
                 "--models-dir", str(tmp_path / "models")]) == 2
    assert "max_iterations" in capsys.readouterr().out
    assert not (tmp_path / "models").exists()

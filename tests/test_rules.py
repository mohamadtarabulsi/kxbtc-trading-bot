"""Loading, validating and evaluating entry rules (rules.py).

These tests use their own rules text, so editing rules.toml never breaks
them; the repository's rules.toml only has to parse.
"""

from pathlib import Path

import pytest

import kalshi_client
import rules
from maker_bot import MakerBot

REPO_RULES = Path(__file__).resolve().parent.parent / "rules.toml"

MINIMAL = """
active = "simple"

[strategies.simple]
minutes_remaining = [1, 5]
bid_range = [0.60, 0.90]
"""


def rules_with(extra, name="simple"):
    """TOML text for one strategy with extra lines added."""
    return (f'active = "{name}"\n\n[strategies.{name}]\n'
            "minutes_remaining = [1, 5]\nbid_range = [0.60, 0.90]\n" + extra)


def error_for(text):
    with pytest.raises(rules.RulesError) as info:
        rules.parse_rules(text, source="test.toml")
    return str(info.value)


def snapshot(**changes):
    """A snapshot that passes MINIMAL's simple strategy unless changed."""
    values = dict(side="yes", minutes_remaining=3.0, distance=50.0, btc_price=100.5,
                  closes_1m=[94.0, 95.0, 96.0, 97.0, 98.0, 99.0, 100.0],
                  bid=0.80, yes_bid=0.80, yes_ask=0.82)
    values.update(changes)
    return rules.Snapshot(**values)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def test_repo_rules_file_parses():
    # Only parsing: a model named there may not exist in a fresh clone or CI.
    loaded = rules.load_rules(REPO_RULES)
    assert loaded.active in loaded.strategies


def test_minimal_strategy_uses_defaults():
    strategy = rules.parse_rules(MINIMAL).strategies["simple"]
    assert strategy.minutes_remaining == (1, 5)
    assert strategy.bid_range == (0.60, 0.90)
    assert strategy.trends == ()
    assert strategy.min_avg_move == 0
    assert strategy.max_spread == 0.10
    assert strategy.bid_rising_minutes == 0
    assert strategy.model is None


def test_load_rules_reads_env_var(tmp_path, monkeypatch):
    path = tmp_path / "mine.toml"
    path.write_text(MINIMAL)
    monkeypatch.setenv("KXBTC_RULES", str(path))
    loaded = rules.load_rules()
    assert loaded.active == "simple"
    assert loaded.source == path


def test_load_rules_defaults_to_repo_file(monkeypatch):
    monkeypatch.delenv("KXBTC_RULES", raising=False)
    assert rules.load_rules().source == REPO_RULES


def test_missing_file_is_a_rules_error(tmp_path):
    with pytest.raises(rules.RulesError, match="cannot read rules file"):
        rules.load_rules(tmp_path / "nope.toml")


def test_file_that_is_not_utf8_is_a_rules_error(tmp_path):
    path = tmp_path / "rules.toml"
    path.write_bytes(b'active = "simple"\n# \xff\xfe\n')
    with pytest.raises(rules.RulesError, match="not valid UTF-8"):
        rules.load_rules(path)


# ---------------------------------------------------------------------------
# Validation: one readable message naming the strategy and key
# ---------------------------------------------------------------------------

def test_bad_toml():
    assert "not valid TOML" in error_for("active = \n")


def test_unknown_top_level_key():
    assert 'unknown top-level key "strategy"' in error_for("strategy = 1\n" + MINIMAL)


def test_no_strategies():
    assert "no strategies" in error_for('active = "x"\n')


def test_unknown_active_strategy():
    message = error_for(MINIMAL.replace('active = "simple"', 'active = "fancy"'))
    assert 'active = "fancy"' in message and "available: simple" in message


def test_missing_active():
    assert "set active" in error_for(MINIMAL.replace('active = "simple"', ""))


def test_unknown_key_suggests_a_fix():
    message = error_for(rules_with("min_distnace = 10\n"))
    assert 'strategy "simple"' in message
    assert 'unknown key "min_distnace"' in message
    assert 'did you mean "min_distance"' in message


def test_missing_required_key():
    text = 'active = "simple"\n[strategies.simple]\nbid_range = [0.6, 0.9]\n'
    assert 'missing required key "minutes_remaining"' in error_for(text)


@pytest.mark.parametrize("line, key", [
    ('min_distance = "10"', "min_distance"),
    ("min_distance = -1", "min_distance"),
    ("min_distance = true", "min_distance"),
    ("min_avg_move = nan", "min_avg_move"),
    ("avg_move_window = 2", "avg_move_window"),
    ("avg_move_window = 30.5", "avg_move_window"),
    ("trends = [1, 1]", "trends"),
    ("trends = [0, 3]", "trends"),
    ("trends = 5", "trends"),
    ("max_spread = 1.5", "max_spread"),
    ("bid_rising_minutes = 7", "bid_rising_minutes"),
    ("bid_rising_minutes = 1.0", "bid_rising_minutes"),
    ("description = 5", "description"),
])
def test_wrong_types_and_ranges(line, key):
    message = error_for(rules_with(line + "\n"))
    assert f'strategy "simple", key "{key}": expected' in message


@pytest.mark.parametrize("value", ["[5, 1]", "[0, 16]", "[-1, 3]", "[1]", '["1", 3]'])
def test_bad_minutes_remaining(value):
    text = rules_with("").replace("minutes_remaining = [1, 5]", f"minutes_remaining = {value}")
    assert 'key "minutes_remaining": expected' in error_for(text)


@pytest.mark.parametrize("value", ["[0.9, 0.6]", "[0, 0.9]", "[0.5, 1.0]", "[60, 90]"])
def test_bad_bid_range(value):
    text = rules_with("").replace("bid_range = [0.60, 0.90]", f"bid_range = {value}")
    assert 'key "bid_range": expected' in error_for(text)


def test_bad_strategy_name():
    assert "lowercase letters" in error_for(rules_with("", name="Big-One"))


def test_model_keys_go_together():
    assert "set together" in error_for(rules_with('model = "models/m.joblib"\n'))
    assert "set together" in error_for(rules_with("min_model_prob = 0.9\n"))
    message = error_for(rules_with('model = "m.joblib"\nmin_model_prob = 1.5\n'))
    assert 'key "min_model_prob"' in message


def test_model_strategy_parses():
    loaded = rules.parse_rules(rules_with('model = "models/m.joblib"\nmin_model_prob = 0.9\n'))
    strategy = loaded.strategies["simple"]
    assert strategy.model == "models/m.joblib" and strategy.min_model_prob == 0.9


# ---------------------------------------------------------------------------
# Model condition: errors only when a strategy uses one
# ---------------------------------------------------------------------------

MODEL_RULES = rules_with('model = "models/m.joblib"\nmin_model_prob = 0.9\n')


def test_check_model_needs_scikit_learn(monkeypatch, tmp_path):
    monkeypatch.setattr(rules.importlib.util, "find_spec", lambda name: None)
    strategy = rules.parse_rules(MODEL_RULES).strategies["simple"]
    with pytest.raises(rules.RulesError, match="requires scikit-learn"):
        rules.check_model(strategy, tmp_path)


def test_check_model_needs_the_file_and_its_info(monkeypatch, tmp_path):
    monkeypatch.setattr(rules.importlib.util, "find_spec", lambda name: object())
    strategy = rules.parse_rules(MODEL_RULES).strategies["simple"]
    with pytest.raises(rules.RulesError, match="model file not found"):
        rules.check_model(strategy, tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.joblib").write_bytes(b"")
    with pytest.raises(rules.RulesError, match="no info file"):
        rules.check_model(strategy, tmp_path)


def test_check_model_ignores_strategies_without_one(monkeypatch):
    monkeypatch.setattr(rules.importlib.util, "find_spec", lambda name: None)
    rules.check_model(rules.parse_rules(MINIMAL).strategies["simple"])


def test_check_model_errors_can_name_the_rules_file(monkeypatch, tmp_path):
    monkeypatch.setattr(rules.importlib.util, "find_spec", lambda name: None)
    strategy = rules.parse_rules(MODEL_RULES).strategies["simple"]
    with pytest.raises(rules.RulesError, match=r"^my\.toml: strategy \"simple\", key \"model\""):
        rules.check_model(strategy, tmp_path, source="my.toml")


def test_model_probability_condition():
    strategy = rules.parse_rules(MODEL_RULES).strategies["simple"]
    assert rules.evaluate(strategy, snapshot()) == (False, ["no model probability"])
    ok, reasons = rules.evaluate(strategy, snapshot(model_prob=0.85))
    assert not ok and "below 0.90" in reasons[0]
    assert rules.evaluate(strategy, snapshot(model_prob=0.9)) == (True, [])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def test_evaluate_passes_and_lists_every_failure():
    text = rules_with("min_distance = 10\ntrends = [1, 3]\n")
    strategy = rules.parse_rules(text).strategies["simple"]
    assert rules.evaluate(strategy, snapshot()) == (True, [])
    ok, reasons = rules.evaluate(strategy, snapshot(minutes_remaining=6.5, distance=5.0,
                                                    bid=0.95, yes_bid=0.70, yes_ask=0.95))
    assert not ok
    assert len(reasons) == 4
    assert "6.5 min left, outside 1-5" in reasons
    assert "distance $5 below $10" in reasons
    assert "bid 95c outside 60-90c" in reasons
    assert "spread 25c above 10c" in reasons


def test_evaluate_reports_trend_and_missing_book():
    strategy = rules.parse_rules(rules_with("trends = [1, 3, 5]\n")).strategies["simple"]
    ok, reasons = rules.evaluate(strategy, snapshot(btc_price=98.5, bid=None,
                                                    yes_bid=None, yes_ask=None))
    assert not ok
    assert reasons == ["1m BTC trend is against yes", "no usable yes bid", "no order book"]
    ok, reasons = rules.evaluate(strategy, snapshot(closes_1m=[99.0, 100.0]))
    assert reasons == ["need 6 BTC closes for the trend check, have 2"]


def test_average_move_window():
    text = rules_with("min_avg_move = 10\navg_move_window = 3\n")
    strategy = rules.parse_rules(text).strategies["simple"]
    calm_then_busy = [100.0] * 50 + [110.0, 120.0, 130.0]
    assert rules.evaluate(strategy, snapshot(closes_1m=calm_then_busy)) == (True, [])
    assert rules.cancel_reason(strategy, "yes", 135.0, calm_then_busy) is None
    wide = rules.parse_rules(rules_with("min_avg_move = 10\n")).strategies["simple"]
    assert rules.cancel_reason(wide, "yes", 135.0, calm_then_busy) == "vol_dropped_1"


def test_bid_rising_with_seconds_ago_history():
    strategy = rules.parse_rules(rules_with("bid_rising_minutes = 2\n")).strategies["simple"]
    rising = [(120, 0.50), (60, 0.52), (0, 0.54)]
    assert rules.evaluate(strategy, snapshot(bid_history=rising)) == (True, [])
    flat = [(120, 0.50), (60, 0.52), (0, 0.52)]
    assert not rules.evaluate(strategy, snapshot(bid_history=flat))[0]
    gap = [(120, 0.50), (30, 0.52), (0, 0.54)]  # nothing within 20s of 60s ago
    assert rules.evaluate(strategy, snapshot(bid_history=gap))[1] == ["gap in bid history"]
    short = [(100, 0.50), (60, 0.52), (0, 0.54)]
    assert rules.evaluate(strategy, snapshot(bid_history=short))[1] == ["need 2 min of bid history"]


def test_bid_samples_may_sit_20_seconds_from_a_minute_mark():
    strategy = rules.parse_rules(rules_with("bid_rising_minutes = 2\n")).strategies["simple"]
    for at in (80, 40):    # exactly 20 s from 60 s ago, with nothing closer
        history = [(120, 0.50), (at, 0.52), (0, 0.54)]
        assert rules.evaluate(strategy, snapshot(bid_history=history)) == (True, [])
    for at in (81, 39):
        history = [(120, 0.50), (at, 0.52), (0, 0.54)]
        assert rules.evaluate(strategy, snapshot(bid_history=history))[1] == ["gap in bid history"]


def test_bid_rise_of_one_cent_is_compared_in_floats():
    text = rules_with("bid_rising_minutes = 1\n").replace("[0.60, 0.90]", "[0.01, 0.99]")
    strategy = rules.parse_rules(text).strategies["simple"]
    # 0.02 - 0.01 is exactly 0.01, which counts as a 1c rise ...
    assert rules.evaluate(strategy, snapshot(bid=0.02, bid_history=[(60, 0.01), (0, 0.02)]))[0]
    # ... while 0.03 - 0.02 is just below 0.01 in floats, as in the original bot
    assert not rules.evaluate(strategy, snapshot(bid=0.03,
                                                 bid_history=[(60, 0.02), (0, 0.03)]))[0]


def test_snapshot_from_market_picks_our_side():
    history = [(60, 0.40, 0.55), (0, 0.41, 0.56)]
    snap = rules.snapshot_from_market(btc_price=99.0, strike=100.0, minutes_remaining=4,
                                      closes_1m=[1.0], yes_bid=0.40, yes_ask=0.44,
                                      bid_history=history)
    assert snap.side == "no" and snap.distance == 1.0
    assert snap.bid == pytest.approx(0.56)
    assert snap.bid_history == [(60, 0.55), (0, 0.56)]
    assert rules.snapshot_from_market(100.0, 100.0, 4, [], 0.4, 0.44).side == "no"


def test_our_bid_limits():
    assert rules.our_bid("yes", 0.5, 0.52) == 0.5
    assert rules.our_bid("no", 0.5, 0.52) == pytest.approx(0.48)
    assert rules.our_bid("yes", None, 0.52) is None
    assert rules.our_bid("yes", 1.0, 1.0) is None
    assert rules.our_bid("no", 0.0, 1.0) is None


def test_describe_mentions_each_condition():
    text = rules_with("min_distance = 25\nmin_avg_move = 20\ntrends = [1, 3, 5]\n"
                      "bid_rising_minutes = 3\nmodel = \"models/m.joblib\"\n"
                      "min_model_prob = 0.9\n")
    lines = "\n".join(rules.describe(rules.parse_rules(text).strategies["simple"]))
    for part in ("1-5 min left", "distance >= $25", "average 1m move >= $20 (last 1500 closes)",
                 "1m, 3m, 5m", "each of the last 3 min", "bid 60-90c", "spread <= 10c",
                 "models/m.joblib probability >= 0.9"):
        assert part in lines


def test_cli_reports_ok_and_errors(tmp_path, capsys):
    good = tmp_path / "good.toml"
    good.write_text(MINIMAL)
    assert rules.main([str(good)]) == 0
    assert "OK (active: simple)" in capsys.readouterr().out
    bad = tmp_path / "bad.toml"
    bad.write_text(rules_with("bid_rising = 3\n"))
    assert rules.main([str(bad)]) == 1
    assert 'unknown key "bid_rising"' in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Bot wiring
# ---------------------------------------------------------------------------

def test_bot_stops_on_bad_rules_before_connecting(tmp_path, monkeypatch):
    bad = tmp_path / "bad.toml"
    bad.write_text(MINIMAL.replace('"simple"', '"other"', 1))

    def no_client(*args, **kwargs):
        raise AssertionError("created a Kalshi client before loading rules")

    monkeypatch.setattr(kalshi_client, "KalshiClient", no_client)
    monkeypatch.setenv("KXBTC_RULES", str(bad))
    with pytest.raises(rules.RulesError, match='active = "other"'):
        MakerBot(dry_run=True)


def test_bot_rejects_active_model_strategy_without_support(tmp_path, monkeypatch):
    path = tmp_path / "model.toml"
    path.write_text(MODEL_RULES)
    monkeypatch.setattr(rules.importlib.util, "find_spec", lambda name: None)
    bot = MakerBot.__new__(MakerBot)
    with pytest.raises(rules.RulesError, match="requires scikit-learn"):
        bot._load_rules(path)


def test_bot_reload_keeps_old_rules_on_error(tmp_path):
    good = tmp_path / "good.toml"
    good.write_text(MINIMAL)
    bot = MakerBot.__new__(MakerBot)
    bot._load_rules(good)
    assert bot._active_strategy == "simple" and list(bot._strategies) == ["simple"]
    good.write_text(rules_with("oops = 1\n"))
    with pytest.raises(rules.RulesError):
        bot._load_rules(good)
    assert bot._active_strategy == "simple" and bot._rules.source == good


def test_cancel_needs_three_closes_for_the_average_move():
    strategy = rules.parse_rules(rules_with("min_avg_move = 1\n")).strategies["simple"]
    assert rules.cancel_reason(strategy, "yes", 100.0, [99.0, 100.0]) == "vol_insufficient_history"
    assert rules.cancel_reason(strategy, "yes", 100.0, [97.0, 98.5, 100.0]) is None

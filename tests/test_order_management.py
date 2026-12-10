import pytest
from maker_bot import OrderTracker, StatsTracker

def test_order_tracker_single_fill():
    t = OrderTracker("ord1", "KXBTC15M-...", "yes", 0.70, "early", "T1", 100.0)
    t.record_fill(price=0.70, count=4, cost=2.80)
    assert t.total_filled == 4
    assert t.avg_entry() == 0.70
    assert t.is_filled()

def test_order_tracker_partial_fills():
    t = OrderTracker("ord1", "KXBTC15M-...", "yes", 0.65, "early", "T1", 100.0)
    t.record_fill(price=0.65, count=3, cost=1.95)
    t.record_fill(price=0.67, count=2, cost=1.34)
    assert t.total_filled == 5
    assert abs(t.avg_entry() - 0.658) < 0.001

def test_order_tracker_no_fills():
    t = OrderTracker("ord1", "KXBTC15M-...", "yes", 0.70, "early", "T1", 100.0)
    assert t.avg_entry() == 0
    assert not t.is_filled()

def test_stats_record_trade():
    s = StatsTracker()
    s.record_trade(mode="early", won=True, pnl=5.0, fill_price=0.65)
    assert s.wins == 1
    assert s.losses == 0
    assert s.early_count == 1
    assert s.session_pnl == 5.0

def test_stats_mode_split():
    s = StatsTracker()
    s.record_trade(mode="early", won=True, pnl=5.0, fill_price=0.65)
    s.record_trade(mode="normal", won=True, pnl=3.0, fill_price=0.75)
    s.record_trade(mode="early", won=False, pnl=-8.0, fill_price=0.62)
    assert s.early_count == 2
    assert s.normal_count == 1
    assert abs(s.early_avg_price - 0.635) < 0.01
    assert abs(s.normal_avg_price - 0.75) < 0.01

def test_stats_daily_limit():
    s = StatsTracker()
    s.daily_start_balance = 5000
    s.peak_balance = 5000
    assert not s.daily_limit_hit(balance=4500)  # -10% from peak < 25%
    # Peak stays at 5000
    assert not s.daily_limit_hit(balance=3800)  # -24% < 25%
    assert s.daily_limit_hit(balance=3700)  # -26% > 25%

def test_stats_daily_limit_tracks_peak():
    s = StatsTracker()
    s.daily_start_balance = 5000
    s.peak_balance = 5000
    # Balance goes up — peak should update
    assert not s.daily_limit_hit(balance=7000)  # peak now 7000
    assert s.peak_balance == 7000
    # Now 25% drawdown from 7000 = 5250
    assert not s.daily_limit_hit(balance=5300)  # -24.3% < 25%
    assert s.daily_limit_hit(balance=5200)  # -25.7% > 25%

def test_stats_daily_limit_no_balance():
    s = StatsTracker()
    s.daily_start_balance = 0
    s.peak_balance = 0
    assert not s.daily_limit_hit(balance=100)

def test_stats_aggregate_fills():
    s = StatsTracker()
    for i in range(1010):
        s.record_trade(mode="early", won=True, pnl=1.0, fill_price=0.70)
    assert s.wins == 1010
    assert s.avg_fill_price == pytest.approx(0.70)

def test_stats_are_session_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stats = StatsTracker()
    stats.record_trade(mode="early", won=True, pnl=5.0, fill_price=0.65)

    assert stats.wins == 1
    assert StatsTracker().wins == 0
    assert list(tmp_path.iterdir()) == []


def test_stats_fill_rate():
    s = StatsTracker()
    assert s.orders_posted == 0
    assert s.orders_filled == 0
    s.orders_posted = 10
    s.orders_filled = 7
    fr = s.orders_filled / s.orders_posted * 100
    assert fr == 70.0

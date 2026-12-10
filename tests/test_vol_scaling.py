import pytest
from maker_bot import compute_vol_ewma_abs, check_tier_qualification, compute_vol_scale, compute_sizing, compute_maker_fee

def test_vol_ewma_abs_stable():
    prices = {str(1000 + i*60): 68000 + (i % 2) * 5 for i in range(35)}
    vol = compute_vol_ewma_abs(prices, 1000 + 34*60)
    assert 3 < vol < 15

def test_vol_ewma_abs_volatile():
    prices = {str(1000 + i*60): 68000 + (i % 2) * 50 for i in range(35)}
    vol = compute_vol_ewma_abs(prices, 1000 + 34*60)
    assert vol > 30

def test_vol_ewma_abs_minimum():
    prices = {str(1000): 68000}
    vol = compute_vol_ewma_abs(prices, 1000)
    assert vol == 10

def test_vol_scale_low():
    assert compute_vol_scale(15) == 0.5

def test_vol_scale_normal():
    assert compute_vol_scale(30) == 1.0

def test_vol_scale_high():
    assert compute_vol_scale(90) == 3.0

def test_vol_scale_extreme():
    assert compute_vol_scale(200) == 3.0

def test_t1_qualifies():
    ok, tier = check_tier_qualification(dist=150, mr=8, bid=0.70, vol_scale=1.0)
    assert ok and tier == "T1"

def test_t1_fails_distance():
    ok, tier = check_tier_qualification(dist=90, mr=8, bid=0.70, vol_scale=1.0)
    assert not ok

def test_t2_qualifies():
    ok, tier = check_tier_qualification(dist=100, mr=6, bid=0.80, vol_scale=1.0)
    assert ok and tier == "T2"

def test_t3_qualifies():
    ok, tier = check_tier_qualification(dist=75, mr=3, bid=0.80, vol_scale=1.0)
    assert ok and tier == "T3"

def test_vol_scaled_t1_low_vol():
    ok, tier = check_tier_qualification(dist=75, mr=8, bid=0.70, vol_scale=0.5)
    assert ok and tier == "T1"

def test_vol_scaled_t1_high_vol():
    ok, _ = check_tier_qualification(dist=200, mr=8, bid=0.70, vol_scale=3.0)
    assert not ok

def test_bid_cap_t1():
    ok, _ = check_tier_qualification(dist=200, mr=8, bid=0.90, vol_scale=1.0)
    assert not ok

def test_sizing_normal():
    pct, reason = compute_sizing(vol_per_min=40, balance=5000)
    assert pct == 0.10
    assert "normal" in reason.lower()

def test_sizing_low_vol():
    pct, reason = compute_sizing(vol_per_min=20, balance=5000)
    assert pct == 0.15
    assert "low" in reason.lower()

def test_maker_fee():
    fee = compute_maker_fee(price=0.70, contracts=100)
    expected = 0.0175 * 100 * 0.70 * 0.30
    assert abs(fee - expected) < 0.01

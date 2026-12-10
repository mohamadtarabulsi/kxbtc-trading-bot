"""Tests for kalshi_ws — Kalshi WebSocket client."""

import base64
import time
from unittest.mock import patch, MagicMock

import pytest

from kalshi_ws import (
    KalshiWS,
    parse_ticker_msg,
    parse_fill_msg,
    parse_orderbook_msg,
    parse_order_update_msg,
)


# ---------------------------------------------------------------------------
# parse_ticker_msg
# ---------------------------------------------------------------------------

class TestParseTickerMsg:
    def test_extracts_yes_bid_ask_ticker(self):
        msg = {
            "type": "ticker",
            "msg": {
                "market_ticker": "KXBTC15M-26APR06-T1200-B83500",
                "yes_bid": 42,
                "yes_ask": 45,
            },
        }
        result = parse_ticker_msg(msg)
        assert result["yes_bid"] == 42
        assert result["yes_ask"] == 45
        assert result["market_ticker"] == "KXBTC15M-26APR06-T1200-B83500"

    def test_types_are_correct(self):
        msg = {
            "type": "ticker",
            "msg": {
                "market_ticker": "KXBTC15M-26APR06-T1200-B83500",
                "yes_bid": 50,
                "yes_ask": 53,
            },
        }
        result = parse_ticker_msg(msg)
        assert isinstance(result["yes_bid"], float)
        assert isinstance(result["yes_ask"], float)
        assert isinstance(result["market_ticker"], str)

    def test_string_prices_converted_to_float(self):
        """WS may send string prices like '0.65'; parse_ticker_msg must return float."""
        msg = {
            "type": "ticker",
            "msg": {
                "market_ticker": "KXBTC15M-26APR070200-00",
                "yes_bid": "0.65",
                "yes_ask": "0.67",
            },
        }
        result = parse_ticker_msg(msg)
        assert isinstance(result["yes_bid"], float)
        assert result["yes_bid"] == 0.65
        assert isinstance(result["yes_ask"], float)
        assert result["yes_ask"] == 0.67

    def test_returns_none_on_bad_msg(self):
        assert parse_ticker_msg({}) is None
        assert parse_ticker_msg({"type": "other"}) is None
        assert parse_ticker_msg({"type": "ticker"}) is None


# ---------------------------------------------------------------------------
# parse_fill_msg
# ---------------------------------------------------------------------------

class TestParseFillMsg:
    def test_extracts_order_id_count_price(self):
        msg = {
            "type": "fill",
            "msg": {
                "order_id": "abc-123",
                "count": 10,
                "yes_price": 45,
                "no_price": 55,
                "trade_id": "t-999",
            },
        }
        result = parse_fill_msg(msg)
        assert result["order_id"] == "abc-123"
        assert result["count"] == 10
        assert result["yes_price"] == 45
        assert result["no_price"] == 55

    def test_returns_none_on_bad_msg(self):
        assert parse_fill_msg({}) is None
        assert parse_fill_msg({"type": "fill"}) is None


# ---------------------------------------------------------------------------
# parse_orderbook_msg
# ---------------------------------------------------------------------------

class TestParseOrderbookMsg:
    def test_extracts_delta_fields(self):
        """Live format: orderbook_delta has price_dollars, delta_fp, side."""
        msg = {
            "type": "orderbook_delta",
            "msg": {
                "market_ticker": "KXBTC15M-26APR06-T1200-B83500",
                "price_dollars": "0.44",
                "delta_fp": "-32.91",
                "side": "no",
            },
        }
        result = parse_orderbook_msg(msg)
        assert result["market_ticker"] == "KXBTC15M-26APR06-T1200-B83500"
        assert result["snapshot"] is False
        assert result["price"] == 0.44
        assert result["delta"] == -32.91
        assert result["side"] == "no"

    def test_returns_none_on_bad_msg(self):
        assert parse_orderbook_msg({}) is None
        assert parse_orderbook_msg({"type": "orderbook_delta"}) is None


# ---------------------------------------------------------------------------
# parse_order_update_msg
# ---------------------------------------------------------------------------

class TestParseOrderUpdateMsg:
    def test_extracts_status_and_order_id(self):
        msg = {
            "type": "user_orders",
            "msg": {
                "order_id": "order-xyz",
                "status": "resting",
                "market_ticker": "KXBTC15M-26APR06-T1200-B83500",
            },
        }
        result = parse_order_update_msg(msg)
        assert result["order_id"] == "order-xyz"
        assert result["status"] == "resting"

    def test_returns_none_on_bad_msg(self):
        assert parse_order_update_msg({}) is None
        assert parse_order_update_msg({"type": "user_orders"}) is None


# ---------------------------------------------------------------------------
# ticker_age / orderbook_age staleness tracking
# ---------------------------------------------------------------------------

class TestStalenessTracking:
    def _make_ws(self):
        """Create a KalshiWS without triggering real key loading."""
        with patch.dict("os.environ", {
            "KALSHI_API_KEY_ID": "test-key",
            "KALSHI_PRIVATE_KEY_B64": "",
            "USE_DEMO": "true",
        }):
            ws = KalshiWS(skip_auth=True)
        return ws

    def test_ticker_age_returns_seconds(self):
        ws = self._make_ws()
        ws._last_ticker_ts = time.time() - 5.0
        age = ws.ticker_age()
        assert 4.5 <= age <= 6.0

    def test_orderbook_age_returns_seconds(self):
        ws = self._make_ws()
        ws._last_orderbook_ts = time.time() - 12.0
        age = ws.orderbook_age()
        assert 11.5 <= age <= 13.0

    def test_age_inf_when_never_received(self):
        ws = self._make_ws()
        assert ws.ticker_age() == float("inf")
        assert ws.orderbook_age() == float("inf")


# ---------------------------------------------------------------------------
# Auth header generation
# ---------------------------------------------------------------------------

class TestAuthHeaders:
    def test_generates_required_headers(self):
        """Auth headers must contain the three required keys."""
        # Generate a throwaway RSA key for testing
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.hazmat.primitives import serialization as ser

        private_key = rsa.generate_private_key(
            public_exponent=65537, key_size=2048,
        )
        pem_bytes = private_key.private_bytes(
            encoding=ser.Encoding.PEM,
            format=ser.PrivateFormat.PKCS8,
            encryption_algorithm=ser.NoEncryption(),
        )
        b64_key = base64.b64encode(pem_bytes).decode()

        with patch.dict("os.environ", {
            "KALSHI_API_KEY_ID": "my-api-key",
            "KALSHI_PRIVATE_KEY_B64": b64_key,
            "USE_DEMO": "true",
        }):
            ws = KalshiWS()

        headers = ws._build_auth_headers()
        assert "KALSHI-ACCESS-KEY" in headers
        assert "KALSHI-ACCESS-TIMESTAMP" in headers
        assert "KALSHI-ACCESS-SIGNATURE" in headers
        assert headers["KALSHI-ACCESS-KEY"] == "my-api-key"
        # Timestamp should be a numeric string (milliseconds)
        assert headers["KALSHI-ACCESS-TIMESTAMP"].isdigit()
        # Signature should be base64-decodable
        base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])


class TestFieldNameFallback:
    """Verify parse functions handle both _dollars/_fp and plain field names."""

    def test_ticker_dollars_suffix(self):
        """Kalshi sends yes_bid_dollars (fixed-point migration format)."""
        msg = {"type": "ticker", "msg": {
            "market_ticker": "KXBTC15M-26APR070200-00",
            "yes_bid_dollars": "0.65",
            "yes_ask_dollars": "0.67",
        }}
        result = parse_ticker_msg(msg)
        assert result is not None
        assert result["yes_bid"] == 0.65
        assert result["yes_ask"] == 0.67
        assert result["_bid_field"] == "yes_bid_dollars"

    def test_ticker_plain_names(self):
        """Kalshi sends yes_bid (plain format)."""
        msg = {"type": "ticker", "msg": {
            "market_ticker": "KXBTC15M-26APR070200-00",
            "yes_bid": "0.65",
            "yes_ask": "0.67",
        }}
        result = parse_ticker_msg(msg)
        assert result is not None
        assert result["yes_bid"] == 0.65
        assert result["_bid_field"] == "yes_bid"

    def test_ticker_dollars_preferred(self):
        """If both present, _dollars version wins."""
        msg = {"type": "ticker", "msg": {
            "market_ticker": "KXBTC15M-26APR070200-00",
            "yes_bid_dollars": "0.65",
            "yes_bid": "999",
            "yes_ask_dollars": "0.67",
            "yes_ask": "999",
        }}
        result = parse_ticker_msg(msg)
        assert result["yes_bid"] == 0.65
        assert result["_bid_field"] == "yes_bid_dollars"

    def test_fill_count_fp(self):
        """Fill message with count_fp (fixed-point)."""
        msg = {"type": "fill", "msg": {
            "order_id": "abc",
            "count_fp": "4.00",
            "yes_price_dollars": "0.72",
        }}
        result = parse_fill_msg(msg)
        assert result is not None
        assert result["count"] == 4.0
        assert result["yes_price"] == 0.72
        assert result["_count_field"] == "count_fp"

    def test_fill_plain_count(self):
        """Fill message with plain count."""
        msg = {"type": "fill", "msg": {
            "order_id": "abc",
            "count": "4",
            "yes_price": "0.72",
        }}
        result = parse_fill_msg(msg)
        assert result is not None
        assert result["count"] == 4.0
        assert result["yes_price"] == 0.72
        assert result["_count_field"] == "count"


class TestOrderbookFormats:
    """Verify orderbook parsing handles both snapshot and delta formats."""

    def test_orderbook_snapshot(self):
        """Kalshi sends orderbook_snapshot with yes_dollars_fp arrays."""
        msg = {"type": "orderbook_snapshot", "sid": 2, "seq": 1, "msg": {
            "market_ticker": "KXBTC15M-26APR070630-30",
            "yes_dollars_fp": [["0.5100", "85.00"], ["0.5000", "200.00"]],
            "no_dollars_fp": [["0.4400", "100.00"]],
        }}
        result = parse_orderbook_msg(msg)
        assert result is not None
        assert result["snapshot"] is True
        assert len(result["yes"]) == 2
        assert len(result["no"]) == 1

    def test_orderbook_delta(self):
        """Kalshi sends orderbook_delta with price_dollars + delta_fp + side."""
        msg = {"type": "orderbook_delta", "sid": 2, "seq": 2, "msg": {
            "market_ticker": "KXBTC15M-26APR070630-30",
            "price_dollars": "0.4400",
            "delta_fp": "-32.91",
            "side": "no",
        }}
        result = parse_orderbook_msg(msg)
        assert result is not None
        assert result["snapshot"] is False
        assert result["side"] == "no"
        assert result["price"] == 0.44
        assert result["delta"] == -32.91

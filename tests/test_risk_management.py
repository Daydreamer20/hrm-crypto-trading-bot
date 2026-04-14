"""Unit tests for risk_management.py."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from risk_management import (
    Position,
    RiskConfig,
    RiskManager,
    max_drawdown,
    sharpe_ratio,
)


def test_risk_config_validates_bounds():
    with pytest.raises(ValueError):
        RiskConfig(risk_per_trade=0)
    with pytest.raises(ValueError):
        RiskConfig(risk_per_trade=1.5)
    with pytest.raises(ValueError):
        RiskConfig(max_positions=0)
    with pytest.raises(ValueError):
        RiskConfig(max_drawdown=0)
    with pytest.raises(ValueError):
        RiskConfig(stop_loss_pct=0)


def test_initial_equity_must_be_positive():
    with pytest.raises(ValueError):
        RiskManager(initial_equity=-100)


def test_position_sizing_respects_risk_per_trade():
    # Risk $100 at a 2% stop from price $100: risk_per_unit = $2 → size = 50
    # units. Notional ($5000) is well below the 99% cash cap so sizing is
    # driven purely by risk_per_trade, not by cash.
    rm = RiskManager(
        10_000,
        RiskConfig(risk_per_trade=0.01, stop_loss_pct=0.02, commission=0, slippage=0),
    )
    size = rm.position_size(price=100.0)
    assert size == pytest.approx(50.0)


def test_position_sizing_capped_by_cash():
    rm = RiskManager(1_000, RiskConfig(risk_per_trade=0.5, stop_loss_pct=0.01))
    # Risk-based size would require 50k, but cash only supports ~10 units.
    size = rm.position_size(price=100.0)
    assert size * 100.0 <= 1_000


def test_open_and_close_position_tracks_pnl():
    rm = RiskManager(10_000, RiskConfig(
        risk_per_trade=0.02, stop_loss_pct=0.02, take_profit_pct=0.04,
        commission=0.0, slippage=0.0,
    ))
    pos = rm.open_position("BTC", "long", price=100.0)
    assert pos is not None
    assert "BTC" in rm.positions
    assert pos.stop_loss == pytest.approx(98.0)
    assert pos.take_profit == pytest.approx(104.0)

    trade = rm.close_position("BTC", price=110.0, reason="signal")
    assert trade is not None
    assert trade["pnl"] > 0
    assert "BTC" not in rm.positions


def test_stop_loss_triggers_exit():
    rm = RiskManager(10_000, RiskConfig(
        risk_per_trade=0.02, stop_loss_pct=0.02, take_profit_pct=0.04,
        commission=0.0, slippage=0.0,
    ))
    rm.open_position("BTC", "long", price=100.0)
    exits = rm.check_exits({"BTC": 97.0})
    assert len(exits) == 1
    assert exits[0]["reason"] == "stop_loss"
    assert "BTC" not in rm.positions


def test_take_profit_triggers_exit():
    rm = RiskManager(10_000, RiskConfig(
        risk_per_trade=0.02, stop_loss_pct=0.02, take_profit_pct=0.04,
        commission=0.0, slippage=0.0,
    ))
    rm.open_position("BTC", "long", price=100.0)
    exits = rm.check_exits({"BTC": 105.0})
    assert len(exits) == 1
    assert exits[0]["reason"] == "take_profit"


def test_max_positions_limit():
    rm = RiskManager(100_000, RiskConfig(max_positions=2, risk_per_trade=0.01))
    assert rm.open_position("A", "long", price=10.0) is not None
    assert rm.open_position("B", "long", price=10.0) is not None
    assert rm.open_position("C", "long", price=10.0) is None  # blocked


def test_cannot_open_same_symbol_twice():
    rm = RiskManager(10_000, RiskConfig())
    rm.open_position("BTC", "long", price=100.0)
    assert rm.open_position("BTC", "long", price=100.0) is None


def test_drawdown_halts_trading():
    rm = RiskManager(10_000, RiskConfig(max_drawdown=0.1, risk_per_trade=0.5, stop_loss_pct=0.01))
    rm.open_position("BTC", "long", price=100.0)
    # Crash the price to force a huge unrealized loss.
    rm.close_position("BTC", price=50.0)
    assert rm.current_drawdown() > 0.1
    assert not rm.can_open("ETH")
    assert rm.halted


def test_commission_reduces_pnl():
    rm = RiskManager(10_000, RiskConfig(commission=0.01, slippage=0.0, risk_per_trade=0.02))
    rm.open_position("BTC", "long", price=100.0)
    trade = rm.close_position("BTC", price=100.0, reason="signal")
    assert trade is not None
    assert trade["pnl"] < 0  # round-trip commission


def test_sharpe_ratio_zero_for_constant_returns():
    assert sharpe_ratio([0.01] * 10) == 0.0
    assert sharpe_ratio([]) == 0.0


def test_max_drawdown_basic():
    assert max_drawdown([100, 120, 90, 110]) == pytest.approx((120 - 90) / 120)
    assert max_drawdown([]) == 0.0
    assert max_drawdown([100, 100, 100]) == 0.0


def test_position_should_exit_long():
    p = Position("BTC", "long", 1.0, 100.0, 98.0, 104.0)
    assert p.should_exit(97.0) == "stop_loss"
    assert p.should_exit(105.0) == "take_profit"
    assert p.should_exit(100.0) is None

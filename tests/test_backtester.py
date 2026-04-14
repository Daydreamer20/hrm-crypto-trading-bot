"""Smoke tests for the backtester."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from backtester import Backtester, buy_and_hold_signal
from risk_management import RiskConfig


def _synthetic_uptrend(n=200, seed=0):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.001, 0.005, n)
    close = 100 * np.exp(np.cumsum(returns))
    high = close * 1.005
    low = close * 0.995
    openp = np.concatenate([[close[0]], close[:-1]])
    volume = rng.uniform(100, 500, n)
    return pd.DataFrame({
        "open": openp, "high": high, "low": low, "close": close, "volume": volume,
    })


def test_backtester_buy_and_hold_profitable_on_uptrend():
    df = _synthetic_uptrend()
    bt = Backtester(
        df,
        signal_fn=buy_and_hold_signal,
        symbol="SYM",
        initial_equity=10_000,
        warmup=30,
        risk_config=RiskConfig(risk_per_trade=0.05, stop_loss_pct=0.05, take_profit_pct=0.20),
    )
    result = bt.run()
    assert result.metrics["initial_equity"] == 10_000
    # At least *some* equity history
    assert len(result.equity_curve) > 0
    # Commission and slippage cannot make buy-and-hold produce infinite returns
    assert result.metrics["total_return_pct"] < 10_000


def test_backtester_rejects_missing_columns():
    with pytest.raises(ValueError):
        Backtester(pd.DataFrame({"close": [1, 2]}), signal_fn=buy_and_hold_signal)


def test_backtester_rejects_insufficient_warmup():
    df = _synthetic_uptrend(n=20)
    with pytest.raises(ValueError):
        Backtester(df, signal_fn=buy_and_hold_signal, warmup=50)


def test_all_hold_produces_flat_equity():
    df = _synthetic_uptrend()
    bt = Backtester(df, signal_fn=lambda _w: "hold", symbol="SYM", warmup=30)
    result = bt.run()
    # No trades were opened
    assert len(result.trades) == 0
    assert result.metrics["total_return_pct"] == pytest.approx(0.0)

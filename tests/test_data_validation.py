"""Tests for OHLCV validation."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from tradingview_data import validate_ohlcv


def _frame(**overrides):
    base = pd.DataFrame({
        "open": [100.0, 101.0, 102.0, 103.0],
        "high": [101.0, 102.0, 103.0, 104.0],
        "low":  [99.0, 100.0, 101.0, 102.0],
        "close": [100.5, 101.5, 102.5, 103.5],
        "volume": [10.0, 20.0, 30.0, 40.0],
    })
    for k, v in overrides.items():
        base[k] = v
    return base


def test_valid_frame_passes():
    df = _frame()
    out = validate_ohlcv(df, "BTC")
    assert len(out) == len(df)


def test_empty_frame_raises():
    with pytest.raises(ValueError):
        validate_ohlcv(pd.DataFrame(), "BTC")


def test_missing_column_raises():
    df = _frame().drop(columns=["volume"])
    with pytest.raises(ValueError):
        validate_ohlcv(df, "BTC")


def test_drops_negative_prices():
    df = _frame()
    df.loc[1, "close"] = -1.0
    out = validate_ohlcv(df, "BTC")
    assert len(out) == 3


def test_drops_nan_rows():
    df = _frame()
    df.loc[2, "high"] = np.nan
    out = validate_ohlcv(df, "BTC")
    assert len(out) == 3


def test_drops_invariant_violations():
    df = _frame()
    df.loc[0, "high"] = 50.0  # high < low
    out = validate_ohlcv(df, "BTC")
    assert len(out) == 3


def test_raises_when_all_rows_invalid():
    df = _frame()
    df["close"] = -1.0
    with pytest.raises(ValueError):
        validate_ohlcv(df, "BTC")

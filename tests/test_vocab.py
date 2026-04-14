"""Tests for CryptoTradingVocabulary encoding."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

# The adapter imports torch/HRM which is heavy; skip if unavailable.
pytest.importorskip("torch")

from crypto_trading_adapter import CryptoTradingVocabulary


@pytest.fixture
def vocab():
    return CryptoTradingVocabulary()


def test_price_tokens_are_monotonic_in_direction(vocab):
    # Strong up != strong down, etc.
    assert vocab.encode_price_change(10.0) == vocab.PRICE_TOKENS["price_up_strong"]
    assert vocab.encode_price_change(3.0) == vocab.PRICE_TOKENS["price_up_med"]
    assert vocab.encode_price_change(1.0) == vocab.PRICE_TOKENS["price_up_weak"]
    assert vocab.encode_price_change(0.1) == vocab.PRICE_TOKENS["price_up_tiny"]
    assert vocab.encode_price_change(-0.1) == vocab.PRICE_TOKENS["price_down_tiny"]
    assert vocab.encode_price_change(-1.0) == vocab.PRICE_TOKENS["price_down_weak"]
    assert vocab.encode_price_change(-3.0) == vocab.PRICE_TOKENS["price_down_med"]
    assert vocab.encode_price_change(-10.0) == vocab.PRICE_TOKENS["price_down_strong"]


def test_volume_tokens(vocab):
    assert vocab.encode_volume(3.0) == vocab.VOLUME_TOKENS["volume_very_high"]
    assert vocab.encode_volume(1.5) == vocab.VOLUME_TOKENS["volume_high"]
    assert vocab.encode_volume(0.0) == vocab.VOLUME_TOKENS["volume_normal"]
    assert vocab.encode_volume(-1.5) == vocab.VOLUME_TOKENS["volume_low"]
    assert vocab.encode_volume(-3.0) == vocab.VOLUME_TOKENS["volume_very_low"]


def test_action_tokens_all_unique(vocab):
    ids = list(vocab.ACTION_TOKENS.values())
    assert len(ids) == len(set(ids))


def test_all_token_ids_within_vocab_size(vocab):
    buckets = [
        vocab.PRICE_TOKENS, vocab.VOLUME_TOKENS, vocab.INDICATOR_TOKENS,
        vocab.MARKET_TOKENS, vocab.ACTION_TOKENS,
    ]
    for bucket in buckets:
        for tok in bucket.values():
            assert 0 <= tok < vocab.vocab_size

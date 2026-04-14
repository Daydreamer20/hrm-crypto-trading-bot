#!/usr/bin/env python3
"""
Realistic backtester for the HRM Crypto Trading Bot.

Previously the evaluation in ``train_crypto_trader.evaluate_trading_performance``
traded at mid-prices with zero costs and ignored stop-loss / take-profit,
which produced wildly optimistic Sharpe and return numbers. This module
replaces that with a proper event-driven loop that:

- Uses the :class:`RiskManager` for sizing, stops, and drawdown halts
- Charges commission and slippage on every fill
- Derives bar-level volatility for volatility-adjusted position sizing
- Emits an equity curve and a standard set of performance metrics
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from risk_management import RiskConfig, RiskManager, max_drawdown, sharpe_ratio


# A signal callback takes a window of bars and returns one of the action
# strings the adapter emits: 'buy_strong', 'buy_weak', 'hold', 'sell_weak',
# 'sell_strong', 'stop_loss', 'take_profit'.
SignalFn = Callable[[pd.DataFrame], str]


@dataclass
class BacktestResult:
    equity_curve: List[float]
    trades: List[Dict]
    metrics: Dict[str, float]

    def print_summary(self) -> None:
        print("📊 Backtest results")
        print("-" * 40)
        for k, v in self.metrics.items():
            if isinstance(v, float):
                print(f"  {k:<22} {v:>12.4f}")
            else:
                print(f"  {k:<22} {v!s:>12}")
        print(f"  trades                 {len(self.trades):>12d}")


class Backtester:
    """Event-driven backtester with realistic costs and risk controls."""

    def __init__(
        self,
        data: pd.DataFrame,
        signal_fn: SignalFn,
        symbol: str = "BTC-USD",
        initial_equity: float = 10_000.0,
        warmup: int = 64,
        risk_config: Optional[RiskConfig] = None,
        volatility_window: int = 20,
    ):
        required = {"open", "high", "low", "close"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"data missing columns: {missing}")
        if len(data) <= warmup:
            raise ValueError("not enough bars for warmup")

        self.data = data.reset_index(drop=False)
        self.signal_fn = signal_fn
        self.symbol = symbol
        self.warmup = warmup
        self.volatility_window = volatility_window
        self.risk = RiskManager(initial_equity, risk_config or RiskConfig())

        # Pre-compute rolling return std as a volatility proxy.
        returns = self.data["close"].pct_change()
        self.data["_vol"] = returns.rolling(volatility_window).std().fillna(
            returns.std() if returns.std() == returns.std() else 0.02  # NaN guard
        )

    def run(self) -> BacktestResult:
        equity_curve: List[float] = []

        for i in range(self.warmup, len(self.data)):
            window = self.data.iloc[: i + 1]
            bar = self.data.iloc[i]
            price = float(bar["close"])
            high = float(bar["high"])
            low = float(bar["low"])
            vol = float(bar["_vol"]) if not np.isnan(bar["_vol"]) else 0.02

            # 1) Intrabar stop/target hits use bar extremes rather than close.
            #    This is a common approximation that avoids the look-ahead of
            #    "what did close do" while still being conservative.
            if self.symbol in self.risk.positions:
                pos = self.risk.positions[self.symbol]
                worst_fill = low if pos.side == "long" else high
                reason = pos.should_exit(worst_fill)
                if reason:
                    exit_price = pos.stop_loss if reason == "stop_loss" else pos.take_profit
                    self.risk.close_position(self.symbol, exit_price, reason=reason)

            # 2) Ask the strategy for a signal on the *closed* bar.
            action = self.signal_fn(window)

            if action in ("buy_strong", "buy_weak"):
                # If short, flip; otherwise open long.
                if self.symbol in self.risk.positions and self.risk.positions[self.symbol].side == "short":
                    self.risk.close_position(self.symbol, price, reason="signal")
                if self.symbol not in self.risk.positions:
                    self.risk.open_position(self.symbol, "long", price, volatility=vol)

            elif action in ("sell_strong", "sell_weak"):
                # Close long on sell signal. Shorting is disabled by default
                # because spot crypto venues usually cannot short.
                if self.symbol in self.risk.positions and self.risk.positions[self.symbol].side == "long":
                    self.risk.close_position(self.symbol, price, reason="signal")

            elif action in ("stop_loss", "take_profit"):
                if self.symbol in self.risk.positions:
                    self.risk.close_position(self.symbol, price, reason=action)

            # 3) Mark-to-market and record equity.
            equity_curve.append(self.risk.equity({self.symbol: price}))

        # Close any leftover position at the final close so metrics are honest.
        if self.symbol in self.risk.positions:
            final_price = float(self.data.iloc[-1]["close"])
            self.risk.close_position(self.symbol, final_price, reason="eod")
            equity_curve[-1] = self.risk.equity()

        metrics = self._compute_metrics(equity_curve)
        return BacktestResult(equity_curve=equity_curve, trades=self.risk.closed_trades, metrics=metrics)

    def _compute_metrics(self, equity_curve: List[float]) -> Dict[str, float]:
        if not equity_curve:
            return {}

        initial = self.risk.initial_equity
        final = equity_curve[-1]
        total_return = (final - initial) / initial

        returns: List[float] = []
        for a, b in zip(equity_curve[:-1], equity_curve[1:]):
            if a > 0:
                returns.append((b - a) / a)

        winning = [t for t in self.risk.closed_trades if t["pnl"] > 0]
        losing = [t for t in self.risk.closed_trades if t["pnl"] <= 0]
        win_rate = len(winning) / len(self.risk.closed_trades) if self.risk.closed_trades else 0.0
        avg_win = np.mean([t["pnl"] for t in winning]) if winning else 0.0
        avg_loss = np.mean([t["pnl"] for t in losing]) if losing else 0.0
        profit_factor = (
            sum(t["pnl"] for t in winning) / abs(sum(t["pnl"] for t in losing))
            if losing and sum(t["pnl"] for t in losing) != 0
            else float("inf") if winning else 0.0
        )

        return {
            "initial_equity": initial,
            "final_equity": final,
            "total_return_pct": total_return * 100,
            "sharpe_ratio": sharpe_ratio(returns, periods_per_year=365 * 24),  # hourly default
            "max_drawdown_pct": max_drawdown(equity_curve) * 100,
            "win_rate_pct": win_rate * 100,
            "avg_win": float(avg_win),
            "avg_loss": float(avg_loss),
            "profit_factor": float(profit_factor),
        }


def buy_and_hold_signal(_window: pd.DataFrame) -> str:
    """Benchmark strategy: always want to be long."""
    return "buy_strong"


def evaluate_with_hrm(trader, data: pd.DataFrame, **kwargs) -> BacktestResult:
    """Run the backtester against a :class:`CryptoHRMTrader` instance.

    The HRM model consumes pre-tokenized sequences, so for each window we
    re-use ``trader.prepare_training_data`` on the prefix and ask it to score
    only the most recent sequence. This is slow but correct; for speed use
    :meth:`run_cached` on a precomputed list of sequences.
    """
    seq_len = trader.config.seq_len

    def signal(window: pd.DataFrame) -> str:
        if len(window) < seq_len + 20:
            return "hold"
        sequences = trader.prepare_training_data(window.tail(seq_len + 20))
        if not sequences:
            return "hold"
        action_token = trader.predict_action(sequences[-1]["inputs"])
        return trader.decode_action(action_token)

    bt = Backtester(data=data, signal_fn=signal, warmup=seq_len + 20, **kwargs)
    return bt.run()

#!/usr/bin/env python3
"""
Risk Management for HRM Crypto Trading Bot

Provides the building blocks that were missing from the trading loop:
- Volatility-adjusted position sizing (fixed-fractional with ATR scaling)
- Stop-loss and take-profit tracking for open positions
- Max-drawdown and max-concurrent-position circuit breakers
- A tiny portfolio accounting layer used by the live loop and the backtester

All amounts are expressed in quote currency (e.g. USD). Inputs are assumed to
already be sanitized by the data layer; the RiskManager raises ValueError for
obviously invalid state so bugs surface loudly instead of silently trading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class RiskConfig:
    """Configuration for the risk manager.

    Attributes:
        risk_per_trade: Fraction of equity risked on a single trade (0.0 - 1.0).
            With a stop-loss set this is the maximum $ loss; without a
            stop-loss it is the fraction of equity allocated.
        max_positions: Maximum number of simultaneously open positions.
        max_drawdown: Trading halts if equity drops by this fraction from peak.
        stop_loss_pct: Default stop-loss distance from entry (e.g. 0.02 = 2%).
        take_profit_pct: Default take-profit distance from entry.
        min_trade_notional: Minimum trade notional in quote currency.
        commission: Per-side commission rate (e.g. 0.001 = 10bps).
        slippage: Per-side slippage assumption (e.g. 0.0005 = 5bps).
    """

    risk_per_trade: float = 0.02
    max_positions: int = 3
    max_drawdown: float = 0.25
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.04
    min_trade_notional: float = 10.0
    commission: float = 0.001
    slippage: float = 0.0005

    def __post_init__(self) -> None:
        if not 0 < self.risk_per_trade <= 1:
            raise ValueError("risk_per_trade must be in (0, 1]")
        if self.max_positions < 1:
            raise ValueError("max_positions must be >= 1")
        if not 0 < self.max_drawdown <= 1:
            raise ValueError("max_drawdown must be in (0, 1]")
        if self.stop_loss_pct <= 0 or self.take_profit_pct <= 0:
            raise ValueError("stop_loss_pct and take_profit_pct must be > 0")


@dataclass
class Position:
    """A single open position."""

    symbol: str
    side: str  # "long" or "short"
    size: float  # base currency units
    entry_price: float
    stop_loss: float
    take_profit: float
    opened_at: datetime = field(default_factory=datetime.utcnow)

    def unrealized_pnl(self, price: float) -> float:
        if self.side == "long":
            return (price - self.entry_price) * self.size
        return (self.entry_price - price) * self.size

    def should_exit(self, price: float) -> Optional[str]:
        """Return 'stop_loss', 'take_profit', or None."""
        if self.side == "long":
            if price <= self.stop_loss:
                return "stop_loss"
            if price >= self.take_profit:
                return "take_profit"
        else:  # short
            if price >= self.stop_loss:
                return "stop_loss"
            if price <= self.take_profit:
                return "take_profit"
        return None


class RiskManager:
    """Enforces position sizing and risk limits.

    This class is intentionally small and synchronous so it can be used from
    both the async FastAPI trading loop and the backtester.
    """

    def __init__(self, initial_equity: float, config: Optional[RiskConfig] = None):
        if initial_equity <= 0:
            raise ValueError("initial_equity must be positive")
        self.config = config or RiskConfig()
        self.initial_equity = initial_equity
        self.cash = initial_equity
        self.peak_equity = initial_equity
        self.halted = False
        self.positions: Dict[str, Position] = {}
        self.closed_trades: List[Dict] = []

    # ------------------------------------------------------------------ state

    def equity(self, prices: Optional[Dict[str, float]] = None) -> float:
        """Current equity = cash + mark-to-market of open positions."""
        prices = prices or {}
        value = self.cash
        for sym, pos in self.positions.items():
            price = prices.get(sym, pos.entry_price)
            value += pos.size * price if pos.side == "long" else pos.unrealized_pnl(price) + pos.size * pos.entry_price
        return value

    def current_drawdown(self, prices: Optional[Dict[str, float]] = None) -> float:
        eq = self.equity(prices)
        self.peak_equity = max(self.peak_equity, eq)
        if self.peak_equity <= 0:
            return 0.0
        return max(0.0, (self.peak_equity - eq) / self.peak_equity)

    # ------------------------------------------------------------------ sizing

    def position_size(
        self,
        price: float,
        stop_distance: Optional[float] = None,
        volatility: Optional[float] = None,
        equity: Optional[float] = None,
    ) -> float:
        """Compute position size (base units) for a new trade.

        If ``stop_distance`` is provided, the size is chosen so that a stop-loss
        hit costs exactly ``risk_per_trade * equity``. If only ``volatility`` is
        provided (as a fractional std, e.g. 0.03 for 3%), it is used as the
        stop distance. Otherwise the bot falls back to the static
        ``stop_loss_pct`` from config.
        """
        if price <= 0:
            raise ValueError("price must be positive")

        eq = equity if equity is not None else self.equity()
        risk_dollars = eq * self.config.risk_per_trade

        if stop_distance is None:
            stop_distance = volatility if volatility and volatility > 0 else self.config.stop_loss_pct

        # Guard against a pathologically small stop that would lever us to the moon.
        stop_distance = max(stop_distance, 1e-4)
        risk_per_unit = price * stop_distance
        size = risk_dollars / risk_per_unit

        notional = size * price
        if notional < self.config.min_trade_notional:
            return 0.0

        # Never use more cash than we have (no implicit leverage).
        max_affordable = (self.cash * 0.99) / price
        return max(0.0, min(size, max_affordable))

    # ------------------------------------------------------------------ gates

    def can_open(self, symbol: str, prices: Optional[Dict[str, float]] = None) -> bool:
        if self.halted:
            return False
        if symbol in self.positions:
            return False
        if len(self.positions) >= self.config.max_positions:
            return False
        if self.current_drawdown(prices) >= self.config.max_drawdown:
            self.halted = True
            return False
        return True

    # ----------------------------------------------------------------- trading

    def open_position(
        self,
        symbol: str,
        side: str,
        price: float,
        volatility: Optional[float] = None,
        timestamp: Optional[datetime] = None,
    ) -> Optional[Position]:
        if side not in ("long", "short"):
            raise ValueError("side must be 'long' or 'short'")
        if not self.can_open(symbol):
            return None

        size = self.position_size(price=price, volatility=volatility)
        if size <= 0:
            return None

        stop_pct = self.config.stop_loss_pct
        tp_pct = self.config.take_profit_pct
        if side == "long":
            stop_loss = price * (1 - stop_pct)
            take_profit = price * (1 + tp_pct)
        else:
            stop_loss = price * (1 + stop_pct)
            take_profit = price * (1 - tp_pct)

        fill_price = self._apply_slippage(price, side, opening=True)
        cost = size * fill_price
        commission = cost * self.config.commission
        if cost + commission > self.cash:
            return None

        self.cash -= cost + commission
        position = Position(
            symbol=symbol,
            side=side,
            size=size,
            entry_price=fill_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            opened_at=timestamp or datetime.utcnow(),
        )
        self.positions[symbol] = position
        return position

    def close_position(
        self,
        symbol: str,
        price: float,
        reason: str = "signal",
        timestamp: Optional[datetime] = None,
    ) -> Optional[Dict]:
        position = self.positions.pop(symbol, None)
        if position is None:
            return None

        fill_price = self._apply_slippage(price, position.side, opening=False)
        proceeds = position.size * fill_price
        commission = proceeds * self.config.commission

        if position.side == "long":
            self.cash += proceeds - commission
            pnl = (fill_price - position.entry_price) * position.size - commission
        else:
            # For a short, cash was reserved at entry. Simplified: P&L vs entry.
            pnl = (position.entry_price - fill_price) * position.size - commission
            self.cash += proceeds + pnl

        trade = {
            "symbol": symbol,
            "side": position.side,
            "size": position.size,
            "entry_price": position.entry_price,
            "exit_price": fill_price,
            "pnl": pnl,
            "reason": reason,
            "opened_at": position.opened_at.isoformat() if position.opened_at else None,
            "closed_at": (timestamp or datetime.utcnow()).isoformat(),
        }
        self.closed_trades.append(trade)
        return trade

    def check_exits(self, prices: Dict[str, float]) -> List[Dict]:
        """Evaluate stop-loss / take-profit for each open position."""
        closed: List[Dict] = []
        for symbol in list(self.positions.keys()):
            price = prices.get(symbol)
            if price is None:
                continue
            reason = self.positions[symbol].should_exit(price)
            if reason:
                trade = self.close_position(symbol, price, reason=reason)
                if trade:
                    closed.append(trade)
        return closed

    # ------------------------------------------------------------------ utils

    def _apply_slippage(self, price: float, side: str, opening: bool) -> float:
        """Worst-case fill: buy higher, sell lower."""
        slip = self.config.slippage
        if (side == "long" and opening) or (side == "short" and not opening):
            return price * (1 + slip)
        return price * (1 - slip)

    def summary(self, prices: Optional[Dict[str, float]] = None) -> Dict:
        eq = self.equity(prices)
        return {
            "equity": eq,
            "cash": self.cash,
            "open_positions": len(self.positions),
            "peak_equity": self.peak_equity,
            "drawdown": self.current_drawdown(prices),
            "total_return_pct": (eq - self.initial_equity) / self.initial_equity * 100,
            "closed_trades": len(self.closed_trades),
            "halted": self.halted,
        }


def sharpe_ratio(returns: List[float], periods_per_year: int = 252) -> float:
    """Annualized Sharpe ratio from a series of periodic returns."""
    if len(returns) < 2:
        return 0.0
    mean = sum(returns) / len(returns)
    variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    std = math.sqrt(max(variance, 0.0))
    # Treat near-zero std as zero to avoid returning astronomical Sharpe
    # ratios from floating-point noise on a constant return series.
    if std < 1e-12:
        return 0.0
    return mean / std * math.sqrt(periods_per_year)


def max_drawdown(equity_curve: List[float]) -> float:
    """Maximum drawdown from an equity curve, as a positive fraction."""
    if not equity_curve:
        return 0.0
    peak = equity_curve[0]
    worst = 0.0
    for v in equity_curve:
        peak = max(peak, v)
        if peak > 0:
            worst = max(worst, (peak - v) / peak)
    return worst

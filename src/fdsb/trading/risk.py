"""Pre-trade risk checks, kill switch and position sizing.

``RiskManager.check(order, state)`` returns ``(ok, reason)``; orders that
violate a limit are rejected *before* they reach any broker (backtest,
paper or live). Once a hard loss limit is breached the kill switch latches:
only position-reducing orders are accepted until ``reset_kill_switch()``.

Limits (all optional, ``None`` disables):
max_position_lots     absolute net position after the order
max_order_lots        size of a single order
max_gross_exposure    notional after the order / equity  (e.g. 3.0 = 3x)
max_margin_utilisation  margin after the order / equity, margin = notional * margin_rate
max_daily_loss        loss since the start of the trading day, currency
max_drawdown          peak-to-trough equity fraction (e.g. 0.20)
stop_loss / take-profit are strategy exits, sized with ``atr_position_size``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RiskLimits:
    max_position_lots: float | None = 10
    max_order_lots: float | None = 10
    max_gross_exposure: float | None = 5.0
    margin_rate: float = 0.12                 # assumed initial margin / notional (configurable)
    max_margin_utilisation: float | None = 0.8
    max_daily_loss: float | None = None
    max_drawdown: float | None = None


@dataclass
class RiskState:
    equity: float
    position_lots: float
    price: float
    day_start_equity: float
    peak_equity: float


@dataclass
class RiskManager:
    limits: RiskLimits = field(default_factory=RiskLimits)
    killed: bool = False
    kill_reason: str = ""
    rejections: dict = field(default_factory=dict)

    def _reject(self, reason):
        self.rejections[reason] = self.rejections.get(reason, 0) + 1
        return False, reason

    def update(self, state: RiskState):
        """Latch the kill switch when a loss limit is breached."""
        lim = self.limits
        if self.killed:
            return
        if lim.max_daily_loss is not None and state.day_start_equity - state.equity >= lim.max_daily_loss:
            self.killed, self.kill_reason = True, "max_daily_loss"
        elif lim.max_drawdown is not None and state.peak_equity > 0 and \
                1 - state.equity / state.peak_equity >= lim.max_drawdown:
            self.killed, self.kill_reason = True, "max_drawdown"

    def kill(self, reason="manual"):
        self.killed, self.kill_reason = True, reason

    def reset_kill_switch(self):
        self.killed, self.kill_reason = False, ""

    def check(self, side: int, lots: float, state: RiskState, contract) -> tuple[bool, str]:
        lim = self.limits
        if lots <= 0 or side not in (1, -1):
            return self._reject("invalid_order")
        new_pos = state.position_lots + side * lots
        reducing = abs(new_pos) < abs(state.position_lots) and np.sign(new_pos) in (0, np.sign(state.position_lots))
        if self.killed and not reducing:
            return self._reject(f"kill_switch:{self.kill_reason}")
        if reducing:
            return True, ""
        if lim.max_order_lots is not None and lots > lim.max_order_lots:
            return self._reject("max_order_lots")
        if lim.max_position_lots is not None and abs(new_pos) > lim.max_position_lots:
            return self._reject("max_position_lots")
        notional = abs(contract.notional(state.price, new_pos))
        if state.equity <= 0:
            return self._reject("non_positive_equity")
        if lim.max_gross_exposure is not None and notional / state.equity > lim.max_gross_exposure:
            return self._reject("max_gross_exposure")
        if lim.max_margin_utilisation is not None and \
                notional * lim.margin_rate / state.equity > lim.max_margin_utilisation:
            return self._reject("max_margin_utilisation")
        return True, ""


def atr_position_size(equity, risk_per_trade, atr, stop_atr_mult, contract, max_lots=None) -> int:
    """Lots such that a stop at ``stop_atr_mult`` x ATR loses ~``risk_per_trade`` x equity."""
    risk_per_lot = stop_atr_mult * atr * contract.lot_size * contract.multiplier
    if not np.isfinite(risk_per_lot) or risk_per_lot <= 0:
        return 0
    lots = int(np.floor(equity * risk_per_trade / risk_per_lot))
    return min(lots, int(max_lots)) if max_lots is not None else lots


def vol_target_lots(equity, target_vol, price_vol_annual, price, contract, max_lots=None) -> int:
    """Lots so that annualised P&L volatility ~= target_vol x equity."""
    dollar_vol_per_lot = price * price_vol_annual * contract.lot_size * contract.multiplier
    if not np.isfinite(dollar_vol_per_lot) or dollar_vol_per_lot <= 0:
        return 0
    lots = int(np.floor(equity * target_vol / dollar_vol_per_lot))
    return min(lots, int(max_lots)) if max_lots is not None else lots

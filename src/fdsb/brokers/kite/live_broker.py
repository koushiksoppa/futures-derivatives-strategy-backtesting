"""Guarded Kite live broker. DISABLED by default.

Real orders are possible only when *all* of these hold at construction time:
  1. ``allow_live=True`` is passed explicitly in code/config,
  2. environment variable FDSB_TRADING_MODE == "LIVE",
  3. environment variable FDSB_LIVE_CONFIRM == "I_UNDERSTAND_REAL_MONEY".
Otherwise construction raises ``LiveTradingDisabled``. The paper trader
never constructs this class. Nothing in this repository enables it.

``to_kite_params`` (pure, tested) maps an internal ``Order`` to documented
Kite order parameters; quantity is sent in units = lots x lot_size.
"""

from __future__ import annotations

import os

from fdsb.trading.orders import Order, OrderStatus, OrderType

LIVE_ENV, CONFIRM_ENV, CONFIRM_VALUE = "FDSB_TRADING_MODE", "FDSB_LIVE_CONFIRM", "I_UNDERSTAND_REAL_MONEY"
KITE_STATUS = {"COMPLETE": OrderStatus.FILLED, "CANCELLED": OrderStatus.CANCELLED,
               "REJECTED": OrderStatus.REJECTED, "OPEN": OrderStatus.OPEN,
               "TRIGGER PENDING": OrderStatus.OPEN, "VALIDATION PENDING": OrderStatus.NEW,
               "OPEN PENDING": OrderStatus.NEW, "CANCEL PENDING": OrderStatus.OPEN}


class LiveTradingDisabled(RuntimeError):
    pass


def live_trading_enabled(allow_live: bool, environ=None) -> bool:
    env = os.environ if environ is None else environ
    return bool(allow_live) and env.get(LIVE_ENV) == "LIVE" and env.get(CONFIRM_ENV) == CONFIRM_VALUE


def to_kite_params(order: Order, contract, product="NRML", exchange="NFO", validity="DAY") -> dict:
    err = order.validate()
    if err:
        raise ValueError(err)
    params = {"tradingsymbol": order.symbol, "exchange": exchange,
              "transaction_type": "BUY" if order.side > 0 else "SELL",
              "order_type": {OrderType.MARKET: "MARKET", OrderType.LIMIT: "LIMIT",
                             OrderType.STOP: "SL-M"}[order.order_type],
              "quantity": int(round(order.lots * contract.lot_size)), "product": product,
              "validity": validity}
    if order.order_type == OrderType.LIMIT:
        params["price"] = order.limit_price
    if order.order_type == OrderType.STOP:
        params["trigger_price"] = order.stop_price
    if order.tag:
        params["tag"] = order.tag[:20]
    return params


class KiteLiveBroker:
    def __init__(self, rest, contracts: dict, allow_live=False, product="NRML", environ=None):
        if not live_trading_enabled(allow_live, environ):
            raise LiveTradingDisabled(
                "live trading is disabled. It requires allow_live=True and environment variables "
                f"{LIVE_ENV}=LIVE and {CONFIRM_ENV}={CONFIRM_VALUE}. Use the PaperBroker.")
        self.rest, self.contracts, self.product = rest, contracts, product
        self._orders: dict[int, Order] = {}

    def submit(self, order: Order) -> Order:
        params = to_kite_params(order, self.contracts[order.symbol], self.product)
        order.broker_order_id = self.rest.place_order("regular", **params)
        order.status = OrderStatus.OPEN
        self._orders[order.id] = order
        return order

    def cancel(self, order_id: int):
        o = self._orders.get(order_id)
        if o is not None and o.broker_order_id:
            self.rest.cancel_order("regular", o.broker_order_id)
        return o

    def open_orders(self):
        return [o for o in self._orders.values() if not o.is_terminal]

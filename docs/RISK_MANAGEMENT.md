# Risk Management

`fdsb.trading.risk.RiskManager` checks **every** order before any broker sees it: candle
backtester, paper broker, and the (disabled) live broker path. Rejections carry a reason and
are counted.

| Control | Parameter | Behaviour |
|---|---|---|
| Position limit | `max_position_lots` | reject if \|position after order\| exceeds it |
| Order size | `max_order_lots` | reject larger single orders |
| Exposure | `max_gross_exposure` | reject if notional / equity after the order exceeds it |
| Margin | `margin_rate`, `max_margin_utilisation` | assumed margin = notional x margin_rate (default 12%, an assumption, not SPAN) |
| Daily loss | `max_daily_loss` | **kill switch** when equity falls this far below the trade-day start |
| Drawdown | `max_drawdown` | **kill switch** at this peak-to-trough fraction |
| Stop-loss / take-profit | strategy `Signal.stop/target` | enforced by the engine (intrabar in backtests, per tick in paper) |
| Sizing | `vol_target_lots`, `atr_position_size` | volatility targeting or fixed risk per trade, capped by limits |
| Risk of ruin | `fdsb.simulation.monte_carlo` | Monte Carlo probability of touching a stated equity floor |

## Kill switch
* **Triggers:**
  * a loss limit is breached;
  * a `kill_file` appears (paper trader);
  * `kill()` is called;
  * too many consecutive strategy errors (paper trader).
* **Effects:** latches; cancels working entries; flattens the position; afterwards only
  position-reducing orders pass. `reset_kill_switch()` is manual.

## Assumptions to review before real use
* The margin rate is a flat percentage, while NSE/CME margins are SPAN + exposure margins
  and change daily.
* The daily-loss reference is equity at the first tick or bar of the trade date.
* Limits are per strategy instance; there is no portfolio-level aggregation across strategies.

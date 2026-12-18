"""The research platform must work without broker SDKs or network clients.

Each check runs in a fresh interpreter where ``websockets`` and ``requests``
cannot be imported (as on an install without the ``kite`` extra).
"""

import subprocess
import sys
import textwrap

BLOCK = "import sys\nfor m in ('websockets', 'requests'):\n    sys.modules[m] = None\n"


def _run(code):
    proc = subprocess.run([sys.executable, "-c", BLOCK + textwrap.dedent(code)],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout


def test_core_imports_and_cli_without_broker_dependencies():
    out = _run("""
        import fdsb.events, fdsb.events.adapters, fdsb.events.raw, fdsb.events.calendar
        import fdsb.events.store, fdsb.events.quality, fdsb.india.calendar, fdsb.india.contracts
        import fdsb.events.vendor_csv, fdsb.india.nse_hist, fdsb.tick.databento_adapter
        import fdsb.events.replay, fdsb.india.nse_book, fdsb.execution, fdsb.tick.matcher
        import fdsb.options.strategy, fdsb.options.payoff, fdsb.options.risk, fdsb.options.settlement
        import fdsb.options.costs, fdsb.options.execution
        import fdsb.brokers.kite.snapshot_adapter          # reading recorded frames needs no websockets
        import fdsb.tick, fdsb.tick.storage, fdsb.trading.backtest, fdsb.options.black76
        import fdsb.simulation, fdsb.analytics.metrics, fdsb.india.instruments
        import fdsb.pipelines, fdsb.__main__
        print('ok')
    """)
    assert out.strip() == "ok"


def test_event_core_does_not_load_broker_or_market_modules():
    out = _run("""
        import sys
        import fdsb.events, fdsb.events.adapters, fdsb.events.raw, fdsb.events.calendar, fdsb.tick
        import fdsb.events.store, fdsb.events.quality, fdsb.events.vendor_csv, fdsb.events.replay
        import fdsb.execution, fdsb.tick.matcher
        print(sorted(m for m in sys.modules if m.startswith(('fdsb.brokers', 'fdsb.india'))))
    """)
    assert out.strip() == "[]"


def test_tick_backtest_runs_without_broker_dependencies():
    out = _run("""
        from fdsb.microstructure.ticks import generate_ticks
        from fdsb.tick import TickBacktester, synthetic_events, validate_events
        from fdsb.tick.strategies import ImbalanceStrategy
        ev = validate_events(synthetic_events(generate_ticks(n_days=1, session_hours=0.05, seed=1), seed=1),
                             gap_threshold_s=60)[0]
        print(TickBacktester(ev, ImbalanceStrategy(), 'ES=F').run().stats['events'] > 0)
    """)
    assert out.strip() == "True"


def test_risk_volatility_and_simulation_do_not_load_broker_or_market_modules():
    out = _run("""
        import sys
        import fdsb.risk, fdsb.risk.accounting, fdsb.risk.portfolio, fdsb.risk.var, fdsb.risk.backtest
        import fdsb.risk.stress, fdsb.risk.tail, fdsb.volatility, fdsb.volatility.garch, fdsb.volatility.ewma
        import fdsb.volatility.evaluation, fdsb.simulation.paths, fdsb.simulation.pricing
        import fdsb.simulation.calibration, fdsb.simulation.validation, fdsb.simulation.convergence
        print(sorted(m for m in sys.modules if m.startswith(('fdsb.brokers', 'fdsb.india'))))
    """)
    assert out.strip() == "[]"


def test_risk_command_is_registered_outside_all():
    out = _run("""
        from fdsb import pipelines
        from fdsb.pipelines_risk import RISK_PIPELINES
        import fdsb.__main__
        print(sorted(RISK_PIPELINES), 'risk' in pipelines.PIPELINES)
    """)
    assert out.strip() == "['risk'] False"

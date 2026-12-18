"""Command line interface: ``python -m fdsb <command>``."""

import argparse
import time

from fdsb import pipelines
from fdsb.pipelines_risk import RISK_PIPELINES      # separate registry: not run by `all`


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fdsb", description="Futures & Derivatives Strategy Backtesting")
    parser.add_argument("command", choices=[*pipelines.PIPELINES, *RISK_PIPELINES, "all", "download"])
    args = parser.parse_args(argv)

    t0 = time.time()
    if args.command == "download":
        from fdsb.data import download
        close = download()
        print(f"Downloaded {close.shape[1]} contracts, {len(close)} days")
    elif args.command == "all":
        for name, fn in pipelines.PIPELINES.items():
            print(f"\n>>> {name}")
            print(fn())
    elif args.command in RISK_PIPELINES:
        print(RISK_PIPELINES[args.command]())
    else:
        print(pipelines.PIPELINES[args.command]())
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

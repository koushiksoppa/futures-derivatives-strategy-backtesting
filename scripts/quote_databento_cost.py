"""Free cost / volume quotation for a Databento historical request.

Uses only Databento's metadata endpoints (``get_record_count``,
``get_billable_size``, ``get_cost``), which Databento documents as free of
charge. This script never requests time-series data, so it cannot incur
data charges or download market data.

The API key is read from the environment variable ``DATABENTO_API_KEY``
and is never printed, logged or written to disk.

    # PowerShell
    $env:DATABENTO_API_KEY = "<your key>"      # set in your own terminal
    python scripts/quote_databento_cost.py --symbols ESZ6 --start 2026-11-30 --end 2026-12-05
    python scripts/quote_databento_cost.py --symbols ESZ6 --start 2026-10-26 --end 2026-12-05 --csv quote_30.csv

``--end`` is exclusive (Databento convention).
"""

import argparse
import os
import sys

DEFAULT_SCHEMAS = ["mbp-10", "trades", "definition", "statistics", "status"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="GLBX.MDP3")
    ap.add_argument("--symbols", nargs="+", required=True, help="raw symbols, e.g. ESZ6 ESH7")
    ap.add_argument("--stype-in", default="raw_symbol")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True, help="exclusive")
    ap.add_argument("--schemas", nargs="+", default=DEFAULT_SCHEMAS)
    ap.add_argument("--csv", help="optional output file for the quote table")
    args = ap.parse_args(argv)

    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        sys.exit("DATABENTO_API_KEY is not set (set it in your own shell; it is never printed)")
    try:
        import databento as db
    except ImportError:
        sys.exit("pip install databento")

    client = db.Historical(key)
    del key
    rows = []
    for schema in args.schemas:
        kw = dict(dataset=args.dataset, symbols=args.symbols, stype_in=args.stype_in,
                  schema=schema, start=args.start, end=args.end)
        records = client.metadata.get_record_count(**kw)
        size = client.metadata.get_billable_size(**kw)
        cost = client.metadata.get_cost(**kw)
        rows.append((schema, records, size / 1e9, cost))

    print(f"Quote for {args.dataset} {' '.join(args.symbols)} [{args.start}, {args.end}) "
          "- metadata endpoints only, no data requested")
    print(f"{'schema':<12}{'records':>16}{'billable GB':>14}{'cost USD':>12}")
    for s, r, g, c in rows:
        print(f"{s:<12}{r:>16,}{g:>14.3f}{c:>12.2f}")
    print(f"{'TOTAL':<12}{sum(r for _, r, _, _ in rows):>16,}"
          f"{sum(g for _, _, g, _ in rows):>14.3f}{sum(c for *_, c in rows):>12.2f}")
    if args.csv:
        with open(args.csv, "w", encoding="utf-8") as f:
            f.write("schema,records,billable_gb,cost_usd\n")
            for s, r, g, c in rows:
                f.write(f"{s},{r},{g:.6f},{c:.4f}\n")


if __name__ == "__main__":
    main()

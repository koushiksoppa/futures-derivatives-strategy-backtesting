"""Fetch NSE's official sample files for F&O historical order & trade data.

``Sample_FOsegment.zip`` ("Sample Files for F&O Order & Trade Data") is
published by NSE Data & Analytics on the historical-data subscription page
next to the technical specification. It holds the first 300,000 records of
an F&O orders file and of a trades file (full version). The archive is
checked against a pinned SHA-256 and extracted to
``tests/fixtures/nse/FAO/`` - git-ignored: exchange data, even sample data,
is never committed to this repository.

    python scripts/fetch_nse_samples.py                       # download from NSE
    python scripts/fetch_nse_samples.py --zip path/to/Sample_FOsegment.zip
"""

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://nsearchives.nseindia.com/web/sites/default/files/inline-files/Sample_FOsegment.zip"
PAGE = "https://www.nseindia.in/static/market-data/eod-historical-data-subscription"
SHA256 = "9d3eb704a03935b8a3c831c62a161a6070228dd17cce4f7320f400ab63062f85"   # downloaded 2026-12-18
MEMBERS = {"FAO/FAO_Orders_DDMMYYYY_XX.txt": 33_900_000, "FAO/FAO_Trades_DDMMYYYY_XX.txt": 37_500_000}
DEST = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "nse"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", help="use an already downloaded Sample_FOsegment.zip")
    args = ap.parse_args()
    if args.zip:
        data = Path(args.zip).read_bytes()
    else:
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        sys.exit(f"SHA-256 {digest} does not match the pinned {SHA256} - NSE may have replaced the sample; "
                 "inspect it before updating the pin")
    DEST.mkdir(parents=True, exist_ok=True)
    zpath = DEST / "Sample_FOsegment.zip"
    zpath.write_bytes(data)
    with zipfile.ZipFile(zpath) as z:
        sizes = {i.filename: i.file_size for i in z.infolist() if not i.is_dir()}
        if sizes != MEMBERS:
            sys.exit(f"unexpected archive contents {sizes}")
        z.extractall(DEST)
    (DEST / "SOURCE.json").write_text(json.dumps({
        "source": URL, "listed_on": PAGE,
        "title": "Sample Files for F&O Order & Trade Data (NSE Data & Analytics)",
        "sha256": SHA256, "members": MEMBERS,
        "note": "Official NSE sample; used only by tests; not redistributed in this repository."},
        indent=2), encoding="utf-8")
    print(f"extracted {len(MEMBERS)} files to {DEST}")


if __name__ == "__main__":
    main()

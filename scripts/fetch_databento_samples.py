"""Download Databento's public GLBX.MDP3 test fixtures (ES, 2020-12-28).

These tiny files ship with the open-source ``databento-python`` client
(Apache-2.0) and need no API key. They are saved under
``tests/fixtures/databento/GLBX.MDP3/`` which is git-ignored: market data,
even sample data, is never committed to this repository.

    python scripts/fetch_databento_samples.py
"""

import json
import sys
import urllib.request
from pathlib import Path

REPO = "databento/databento-python"
REMOTE_DIR = "tests/data/GLBX.MDP3"
SCHEMAS = ["trades", "mbp-10", "mbo", "definition", "statistics", "status"]
DEST = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "databento" / "GLBX.MDP3"


def fetch(name):
    url = f"https://api.github.com/repos/{REPO}/contents/{REMOTE_DIR}/{name}?ref=main"
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github.raw",
                                               "User-Agent": "fdsb-fixture-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    got = {}
    for s in SCHEMAS:
        name = f"test_data.{s}.dbn.zst"
        data = fetch(name)
        if data[:4] != b"\x28\xb5\x2f\xfd":
            sys.exit(f"{name}: not a zstd file - aborting")
        (DEST / name).write_bytes(data)
        got[name] = len(data)
    (DEST / "SOURCE.json").write_text(json.dumps({
        "source": f"https://github.com/{REPO}/tree/main/{REMOTE_DIR}",
        "license": "Apache-2.0 (databento-python repository)",
        "content": "Databento GLBX.MDP3 sample records for ESH1, 2020-12-28",
        "files": got}, indent=2), encoding="utf-8")
    print(f"saved {len(got)} files to {DEST}")


if __name__ == "__main__":
    main()

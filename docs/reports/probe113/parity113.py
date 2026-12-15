"""Parity of decision.js with the reference on the product records (prompt 113, section 3).

    python docs/reports/probe113/parity113.py results/decision/release_records.h5 SCRATCH

Converts the product records with ``configs/decision/page.yaml`` into
``SCRATCH/data``, then runs ``tests/js/parity.mjs`` with the reference's
answers for the test's fixed set of states, written from the batch file
itself (``tests/test_decision_page.py``): once on ``decision.js`` as it is and
once on each of the four planted copies. The record is
``records/parity_product.json``; ``tables113.py`` makes table T3 from it.
"""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import page_data  # noqa: E402 -- scripts/ is not a package; path set above

from tests import test_decision_page as t  # noqa: E402 -- follows sys.path.insert


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument(
        "--out", type=Path, default=HERE / "records" / "parity_product.json"
    )
    args = parser.parse_args()
    spec = page_data.load_page_spec(ROOT / "configs" / "decision" / "page.yaml")
    data = t.converted(args.records, spec, args.scratch / "data")
    runs = {"clean": t.run_parity(data, args.records, args.scratch / "clean")}
    for name, (old, new) in sorted(t.JS_PLANTS.items()):
        copy = t.planted_copy(t.DECISION_JS, args.scratch / f"plant_{name}", old, new)
        runs[name] = t.run_parity(
            data, args.records, args.scratch / f"run_{name}", copy
        )
    for name, summary in runs.items():
        print(name, summary["exit"], summary["compared"], summary["differences"])
    node = subprocess.run(
        [t.NODE, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    record = {
        "records": "results/decision/release_records.h5",
        "records_sha256": page_data.file_sha256(args.records),
        "data_sha256": page_data.hashlib.sha256(data.read_bytes()).hexdigest(),
        "data_bytes": data.stat().st_size,
        "node": node,
        "platform": platform.platform(),
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

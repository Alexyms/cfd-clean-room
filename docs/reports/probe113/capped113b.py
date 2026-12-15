"""Spots called longer than the run, against the runs that reached the cap (prompt 113b).

    python docs/reports/probe113/capped113b.py results/decision/release_records.h5

The page words a spot's clean time "longer than N minutes", and counts such
spots, only where the reference's clean time is infinite. That claim needs
each such spot's run to have reached the cap. Inside the records' range of
sizes the batch's stop rule should give it: a run stops early only once every
air cell has held below the class limit over the largest size. Checked here
at both ends of the range and at one unit, with the release sizes above the
range that review 113 B2 named beside them for contrast (the page now
refuses those). The record is ``records/capped.json``; ``tables113.py`` makes
table T9 from it.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert
from src.release_batch import file_sha256  # noqa: E402 -- follows sys.path.insert


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    records = dr.read_records(args.records)
    with h5py.File(args.records, "r") as handle:
        capped = handle["spot_capped"][()].astype(bool)
    low, high = records.size_range
    rows = []
    for size, inside in [(low, True), (1.0, True), (high, True), (500.0, False)]:
        clean = dr.clean_times(records, size)
        never = np.isinf(clean)
        rows.append(
            {
                "size": size,
                "inside": inside,
                "longer_than_the_run": int(never.sum()),
                "of_which_the_run_stopped_early": int((never & ~capped).sum()),
            }
        )
    record = {
        "records": str(args.records.as_posix()),
        "records_sha256": file_sha256(args.records),
        "spots": int(capped.size),
        "capped_runs": int(capped.sum()),
        "size_range": [low, high],
        "rows": rows,
        "holds": all(
            row["of_which_the_run_stopped_early"] == 0 for row in rows if row["inside"]
        ),
    }
    (HERE / "records" / "capped.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()

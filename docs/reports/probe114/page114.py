"""Prompt 114's page record: the stands below the lowest stand left out (preamble e).

    python docs/reports/probe114/page114.py

From the product records (``results/decision/release_records.h5``), with the
reference (``src/decision_reference.py``): ``records/candidates.json``, the
candidates the records hold, the stands below the lowest stand left out
(found here from the placement's own surfaces through
``release_batch.stand_only``), and, at the default floor and one unit, the
best four's share and its points' heights with every candidate allowed and
with the stands left out.
"""

import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert
from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert

PAGE = ROOT / "configs" / "decision" / "page.yaml"
RECORDS_PATH = ROOT / "results" / "decision" / "release_records.h5"
BATCH = ROOT / "configs" / "decision" / "release_batch.yaml"


def main() -> int:
    lowest = dr.lowest_stand(PAGE)
    records = dr.read_records(RECORDS_PATH)
    config = rb.room_config(rb.load_spec(BATCH))
    with h5py.File(RECORDS_PATH, "r") as handle:
        cells = handle["point_cell"][()]
    stand_only = rb.stand_only(config, Mesh(config), cells)
    usable = dr.usable_candidates(records, stand_only, lowest)
    every = np.nonzero(~records.point_configured)[0]
    floor = records.default_floor
    best_all = dr.greedy(records, 4, floor, 1.0)
    best = dr.greedy(records, 4, floor, 1.0, candidates=usable)
    heights = records.point_centre[:, 1]
    record = {
        "purpose_built": {
            "source": "product, 320x120",
            "candidates": int(every.size),
            "left_out": int(every.size - usable.size),
            "lowest_stand": lowest,
            "best4_every_candidate": {
                "share": best_all.shares[-1],
                "heights": [float(heights[p]) for p in best_all.sensors],
            },
            "best4_without_low_stands": {
                "share": best.shares[-1],
                "heights": [float(heights[p]) for p in best.sensors],
            },
        }
    }
    (HERE / "records" / "candidates.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Prompt 114's page records: the candidates left out, the comparison and the data's sizes.

    python docs/reports/probe114/page114.py

From the purpose-built room's product records and the adapted room's 80x30
trial (``trial114.py``), with the reference (``src/decision_reference.py``):

- ``records/candidates.json``: per room, the candidates the records hold, the
  stands below the lowest stand left out (found here from the placement's own
  surfaces through ``release_batch.stand_only``), and, at the default floor
  and one unit, the best four's share and its points with every candidate
  allowed and with the stands left out (preamble e).
- ``records/comparison.json``: each room's comparison measures at the page's
  default (one unit, the default floor), the counts and times of
  ``configs/decision/page.yaml``, on the candidates the page uses.
- ``records/data.json``: each room's data file in ``site/decision_tools/data``,
  its size and its SHA-256 as written beside it.
"""

import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert
from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert

PAGE = ROOT / "configs" / "decision" / "page.yaml"
ROOMS = {
    "purpose_built": (
        ROOT / "results" / "decision" / "release_records.h5",
        ROOT / "configs" / "decision" / "release_batch.yaml",
        "product, 320x120",
    ),
    "adapted": (
        ROOT / "results" / "builder114" / "trial" / "records.h5",
        HERE / "trial_adapted_80x30.yaml",
        "trial, 80x30, 30 s runs",
    ),
}
DATA = ROOT / "site" / "decision_tools" / "data"


def write(name: str, record: object) -> None:
    (HERE / "records" / name).write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )


def main() -> int:
    page = yaml.safe_load(PAGE.read_text(encoding="utf-8"))["page"]
    lowest = dr.lowest_stand(PAGE)
    counts = int(page["comparison"]["counts"])
    within = [float(t) for t in page["comparison"]["within"]]
    candidates_rows, comparison_rows, data_rows = {}, {}, {}
    for room, (records_path, batch, source) in ROOMS.items():
        records = dr.read_records(records_path)
        config = rb.room_config(rb.load_spec(batch))
        with h5py.File(records_path, "r") as handle:
            cells = handle["point_cell"][()]
        stand_only = rb.stand_only(config, Mesh(config), cells)
        usable = dr.usable_candidates(records, stand_only, lowest)
        every = np.nonzero(~records.point_configured)[0]
        floor = records.default_floor
        best_all = dr.greedy(records, 4, floor, 1.0)
        best = dr.greedy(records, 4, floor, 1.0, candidates=usable)
        heights = records.point_centre[:, 1]
        candidates_rows[room] = {
            "source": source,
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
        keep = np.sort(
            np.concatenate([usable, np.nonzero(records.point_configured)[0]])
        )
        cut = dr.ReleaseRecords(
            **{
                **records.__dict__,
                "first_reach": records.first_reach[:, keep, :],
                "peak": records.peak[:, keep],
                "peak_time": records.peak_time[:, keep],
                "point_configured": records.point_configured[keep],
                "point_centre": records.point_centre[keep],
            }
        )
        m = dr.room_measures(cut, floor, 1.0, counts, within)
        comparison_rows[room] = {
            "source": source,
            "spots": int(m.clean.size),
            "class_limit": records.class_limit,
            "shares": list(m.shares),
            "never_share": m.never_share,
            "not_shown_share": m.not_shown_share,
            "not_shown_bound": m.not_shown_bound,
            "median": m.median,
            "within": dict(zip([str(t) for t in within], m.within, strict=True)),
        }
        path = DATA / f"room_{room}.js"
        data_rows[room] = {
            "file": f"site/decision_tools/data/{path.name}",
            "megabytes": path.stat().st_size / 1.0e6,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "stated": (DATA / f"room_{room}.sha256").read_text().split()[0],
        }
    write("candidates.json", candidates_rows)
    write(
        "comparison.json", {"floor": "default", "size": 1.0, "rooms": comparison_rows}
    )
    write("data.json", data_rows)
    print(json.dumps([candidates_rows, comparison_rows, data_rows], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

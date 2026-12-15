"""Score prompt 112's predictions (b) to (d) from the product records (prompt 113, section 4).

    python docs/reports/probe113/score113.py results/decision/release_records.h5

The predictions are the text committed in 7994a98
(``docs/reports/phase7_decision_batch.md``), not edited. Each is scored with
the reference (``src/decision_reference.py``) on the full product records:

- (b) the coverage of the configured four and of prompt 110's searched layout
  (``configs/display/visualize.yaml``, each sensor at the record's point whose
  cell centre is nearest) at the default floor and the unit release;
- (c) where the longest clean times and the capped spots lie, at the largest
  release size, as prompt 112's trial ranked them, each spot placed in the
  regions named below by its centre;
- (d) the share of spots the batch flags as capped.

The regions of (c) are this script's reading of the prediction's words, stated
here so the score can be checked against them:

- ``above the bench``: the pocket above the hood bench at the right wall, and
  the supply's right part above the bench: x at or right of the bench's left
  edge and y at or above its top;
- ``beside the bench``: between the bench's right end and the right wall,
  below the bench's top (under the exhaust), which the prediction does not name;
- ``upper corners``: beyond the supply's span (x left of its start or right of
  its end) and near the ceiling (y at or above 2 m, the tools' height);
- ``elsewhere``: any other spot.

The record is ``records/score.json``; ``tables113.py`` makes table T4 from it.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert

LONGEST = 20
NEAR_CEILING = 2.0


def regions(base: dict) -> dict:
    """The bench and the supply's span, from the room's configuration."""
    (bench,) = [o for o in base["obstacles"] if o["name"] == "hood_bench"]
    supply = base["boundaries"]["hepa_supply"]
    return {
        "bench": (bench["x_start"], bench["x_end"], bench["y_end"]),
        "supply": (supply["x_start"], supply["x_end"]),
        "width": base["domain"]["width"],
    }


def place(x: float, y: float, room: dict) -> str:
    """The region of (c) a spot's centre lies in."""
    bx0, bx1, btop = room["bench"]
    sx0, sx1 = room["supply"]
    if x >= bx0 and y >= btop:
        return "above the bench"
    if x >= bx1 and y < btop:
        return "beside the bench"
    if (x < sx0 or x > sx1) and y >= NEAR_CEILING:
        return "upper corners"
    return "elsewhere"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "records" / "score.json")
    args = parser.parse_args()
    records = dr.read_records(args.records)
    base = yaml.safe_load(
        (ROOT / "configs" / "clean_room_default.yaml").read_text(encoding="utf-8")
    )
    display = yaml.safe_load(
        (ROOT / "configs" / "display" / "visualize.yaml").read_text(encoding="utf-8")
    )
    room = regions(base)
    with h5py.File(args.records, "r") as handle:
        names = [
            n.decode() if isinstance(n, bytes) else str(n)
            for n in handle["spot_name"][()]
        ]
        centres = handle["point_centre"][()]
        capped = handle["spot_capped"][()].astype(bool)
    floor = records.default_floor
    configured = np.nonzero(records.point_configured)[0].tolist()
    searched = []
    for sensor in display["searched_layout"]["sensors"]:
        gap = np.hypot(centres[:, 0] - sensor["x"], centres[:, 1] - sensor["y"])
        searched.append(
            {
                "name": sensor["name"],
                "point": int(np.argmin(gap)),
                "distance": float(gap.min()),
            }
        )
    b = {
        "floor": floor,
        "size": 1.0,
        "configured": dr.coverage(records, configured, floor, 1.0).share,
        "searched": dr.coverage(
            records, [s["point"] for s in searched], floor, 1.0
        ).share,
        "searched_points": searched,
    }
    largest = records.size_range[1]
    clean = dr.clean_times(records, largest)
    order = np.argsort(-np.where(np.isfinite(clean), clean, 1.0e12), kind="stable")
    spots = records.spot_centre
    ranked = [
        {
            "spot": names[i],
            "x": float(spots[i, 0]),
            "y": float(spots[i, 1]),
            "clean_seconds": float(clean[i]),
            "capped": bool(capped[i]),
            "region": place(spots[i, 0], spots[i, 1], room),
        }
        for i in order
    ]
    capped_regions: dict[str, int] = {}
    for row in ranked:
        if row["capped"]:
            capped_regions[row["region"]] = capped_regions.get(row["region"], 0) + 1
    finite = [row for row in ranked if not row["capped"]][:LONGEST]
    finite_regions: dict[str, int] = {}
    for row in finite:
        finite_regions[row["region"]] = finite_regions.get(row["region"], 0) + 1
    c = {
        "size": largest,
        "room": room,
        "near_ceiling": NEAR_CEILING,
        "capped_by_region": capped_regions,
        "longest_uncapped": finite,
        "longest_uncapped_by_region": finite_regions,
        "inf_not_flagged": int(np.sum(np.isinf(clean) & ~capped)),
        "flagged_not_inf": int(np.sum(np.isfinite(clean) & capped)),
    }
    d = {
        "capped": int(capped.sum()),
        "spots": len(names),
        "share": float(capped.mean()),
    }
    record = {
        "records": "results/decision/release_records.h5",
        "predictions": "docs/reports/phase7_decision_batch.md at 7994a98",
        "b": b,
        "c": c,
        "d": d,
    }
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "b": {k: v for k, v in b.items() if k != "searched_points"},
                "c": {
                    k: c[k]
                    for k in (
                        "capped_by_region",
                        "longest_uncapped_by_region",
                        "inf_not_flagged",
                        "flagged_not_inf",
                    )
                },
                "d": d,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()

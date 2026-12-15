"""The reference's values for the page's default state (prompt 113, DoD 4; REQ-U01).

    python docs/reports/probe113/default113.py results/decision/release_records.h5

The page's default state: the configured four, the default floor, a release of
one unit, no budget, uniform weights, the records' tolerance and size range,
the four best sensors, and the tracing demonstration's release at the first of
prompt 110's release positions (the extra spots) that sets off the most of the
configured four at the ladder size nearest one unit. Every value here comes
from ``src/decision_reference.py``; the page's own rule for the release is
written again here from its description. The record is
``records/default_state.json``; ``tables113.py`` sets it beside the sentences
the browser showed (table T5).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    records = dr.read_records(args.records)
    with h5py.File(args.records, "r") as handle:
        extra = handle["spot_extra"][()].astype(bool)
        names = [
            n.decode() if isinstance(n, bytes) else str(n)
            for n in handle["spot_name"][()]
        ]
        cap = float(handle.attrs["cap"])
    floor = records.default_floor
    configured = np.nonzero(records.point_configured)[0].tolist()
    sizes = dr.ladder_sizes(records, floor, records.size_range)
    k, size_k = min(sizes, key=lambda pair: (abs(math.log(pair[1])), pair[1]))
    fired = {
        s: int(np.isfinite(records.first_reach[s, configured, k]).sum())
        for s in np.nonzero(extra)[0]
    }
    spot = max(fired, key=lambda s: (fired[s], -s))
    detections = {
        int(p): float(records.first_reach[spot, p, k])
        for p in configured
        if math.isfinite(records.first_reach[spot, p, k])
    }
    traced = dr.backtrack(
        records, configured, detections, floor, records.size_range, records.tolerance
    )
    clean = dr.clean_times(records, 1.0)
    ordered = np.sort(clean)
    record = {
        "floor": floor,
        "size": 1.0,
        "coverage_configured": dr.coverage(records, configured, floor, 1.0).share,
        "missed_configured": int(
            (~dr.coverage(records, configured, floor, 1.0).detected).sum()
        ),
        "greedy_4": dr.greedy(records, 4, floor, 1.0).shares[-1],
        "release_spot": names[spot],
        "release_centre": records.spot_centre[spot].tolist(),
        "demonstration_size": size_k,
        "fired": len(detections),
        "consistent": int(traced.consistent.sum()),
        "true_spot_consistent": bool(traced.consistent[spot]),
        "clean_at_release_spot": float(clean[spot]),
        "clean_median": float(ordered[(ordered.size - 1) // 2]),
        "clean_longer_than_the_run": int(np.isinf(clean).sum()),
        "cap_minutes": cap / 60.0,
        "spots": len(names),
    }
    (HERE / "records" / "default_state.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()

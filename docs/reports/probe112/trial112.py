"""Summarise the 80x30 trial batch that informed prompt 112's predictions.

    python docs/reports/probe112/trial112.py RECORDS.h5 SPOTS.jsonl

The trial ran ``docs/reports/probe112/trial80_spec.yaml`` (the product batch's
configuration on 80x30, the compiled core on the CPU, at a 0.8 m spacing) with
``scripts/run_release_batch.py`` on prompt 108's 80x30 flow state
(``results/builder108/runs/core/dust_80x30.h5``). It is a coarse look at the
answers before the predictions, not a record of the product: its summary goes
to ``records/trial80.json``.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert

# Prompt 110's searched layout (configs/display/visualize.yaml), metres.
SEARCHED = ((0.138, 0.113), (0.062, 0.562), (3.188, 2.038), (3.738, 2.038))


def main(argv: list[str]) -> int:
    """Write the summary; 0."""
    path, log = Path(argv[0]), Path(argv[1])
    records = dr.read_records(path)
    with h5py.File(path, "r") as handle:
        names = [
            n.decode() if isinstance(n, bytes) else str(n)
            for n in handle["spot_name"][()]
        ]
        point_names = [
            n.decode() if isinstance(n, bytes) else str(n)
            for n in handle["point_name"][()]
        ]
        centres = handle["point_centre"][()]
        capped = handle["spot_capped"][()]
    floor = records.default_floor
    configured = [i for i, n in enumerate(point_names) if n]
    searched = [
        int(np.argmin(np.hypot(centres[:, 0] - x, centres[:, 1] - y)))
        for x, y in SEARCHED
    ]
    clean = dr.clean_times(records, records.size_range[1])
    order = np.argsort(-np.where(np.isfinite(clean), clean, 1.0e9))
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    summary = {
        "spots": len(names),
        "default_floor": floor,
        "coverage_configured": dr.coverage(records, configured, floor, 1.0).share,
        "coverage_searched_nearest_points": dr.coverage(
            records, searched, floor, 1.0
        ).share,
        "greedy_shares": list(dr.greedy(records, 8, floor, 1.0).shares),
        "longest_clean_at_the_largest_size": [
            {
                "spot": names[i],
                "clean_seconds": float(clean[i]),
                "capped": bool(capped[i]),
            }
            for i in order[:6]
        ],
        "capped_share": float(capped.mean()),
        "runs_per_spot": dict(
            sorted(Counter(len(r["segments"]) for r in rows).items())
        ),
        "wall_seconds_total": float(sum(r["wall_seconds"] for r in rows)),
    }
    (HERE / "records").mkdir(exist_ok=True)
    (HERE / "records" / "trial80.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

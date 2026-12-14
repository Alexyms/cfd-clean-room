"""What thinning the candidates would lose, measured with the reference (prompt 113, section 1).

    python docs/reports/probe113/loss113.py results/decision/release_records.h5

For each spacing (none, then 0.05, 0.075 and 0.1 m) the converter's own
``kept_points`` chooses the candidates, and ``render`` gives the page data's
size. The reference (``src/decision_reference.py``) is run on the full records
and on the records cut to the kept points, at the default floor and the unit
release: the configured four's coverage, greedy's layout and coverage for 1 to
8 sensors, and the share of spots some candidate detects. The cut is made
here, by indexing the record's own arrays, not through the page data. The
record is ``records/loss.json``; ``tables113.py`` makes table T1 from it.
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import page_data  # noqa: E402 -- scripts/ is not a package; path set above

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert

SPACINGS = (None, 0.05, 0.075, 0.1)
COUNT = 8
LIMIT_MB = 20.0
LIMIT_DROP = 0.02


def cut(records: dr.ReleaseRecords, keep: np.ndarray) -> dr.ReleaseRecords:
    """The records with only the kept points, every other field as it is."""
    return replace(
        records,
        first_reach=records.first_reach[:, keep, :],
        peak=records.peak[:, keep],
        peak_time=records.peak_time[:, keep],
        point_configured=records.point_configured[keep],
    )


def answers(records: dr.ReleaseRecords, floor: float) -> dict:
    """The configured four's coverage, greedy's for 1 to 8, and any candidate's share."""
    configured = np.nonzero(records.point_configured)[0].tolist()
    found = dr.greedy(records, COUNT, floor, 1.0)
    cands = np.nonzero(~records.point_configured)[0].tolist()
    some = np.isfinite(dr.detection_times(records, cands, floor, 1.0)).any(axis=1)
    return {
        "configured": dr.coverage(records, configured, floor, 1.0).share,
        "greedy_shares": list(found.shares),
        "greedy_sensors": list(found.sensors),
        "some_candidate": float(some.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "records" / "loss.json")
    args = parser.parse_args()
    spec = page_data.load_page_spec(ROOT / "configs" / "decision" / "page.yaml")
    full = dr.read_records(args.records)
    floor = full.default_floor
    with h5py.File(args.records, "r") as handle:
        centres = handle["point_centre"][()]
    base = answers(full, floor)
    rows = []
    for spacing in SPACINGS:
        meta, blob = page_data.build(args.records, replace(spec, spacing=spacing))
        size = len(page_data.render(meta, blob)) / 1e6
        keep = np.asarray(build_keep(args.records, spec, spacing), dtype=np.int64)
        thinned = answers(cut(full, keep), floor)
        # greedy's sensors are indices into the cut records: give them as
        # the record's own points, and as positions, to compare with the full.
        record_sensors = [int(keep[i]) for i in thinned["greedy_sensors"]]
        drops = [
            a - b
            for a, b in zip(
                base["greedy_shares"], thinned["greedy_shares"], strict=True
            )
        ]
        rows.append(
            {
                "spacing": spacing,
                "candidates_kept": meta["thinning"]["candidates_kept"],
                "candidates": meta["thinning"]["candidates"],
                "size_mb": size,
                "configured": thinned["configured"],
                "greedy_shares": thinned["greedy_shares"],
                "greedy_sensors": record_sensors,
                "greedy_positions": [centres[i].tolist() for i in record_sensors],
                "some_candidate": thinned["some_candidate"],
                "largest_drop": max(drops),
                "within": max(drops) <= LIMIT_DROP + 1e-12 and size <= LIMIT_MB,
            }
        )
        print(spacing, rows[-1]["candidates_kept"], f"{size:.2f} MB", max(drops))
    record = {
        "records": str(args.records.resolve().relative_to(ROOT)).replace("\\", "/"),
        "records_sha256": page_data.file_sha256(args.records),
        "floor": floor,
        "size": 1.0,
        "full": {
            **base,
            "greedy_positions": [centres[i].tolist() for i in base["greedy_sensors"]],
        },
        "rows": rows,
        "limit_mb": LIMIT_MB,
        "limit_drop": LIMIT_DROP,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def build_keep(
    records: Path, spec: page_data.PageSpec, spacing: float | None
) -> list[int]:
    """The converter's kept points at a spacing, from its own functions."""
    batch = page_data.rb.load_spec(spec.batch)
    config = page_data.rb.room_config(batch)
    mesh = page_data.Mesh(config)
    with h5py.File(records, "r") as handle:
        cells = handle["point_cell"][()]
        configured = handle["point_configured"][()].astype(bool)
    bits = page_data.surface_bits(config, mesh, cells)
    dx = float(mesh.x[1] - mesh.x[0])
    dy = float(mesh.y[1] - mesh.y[0])
    return page_data.kept_points(cells, configured, bits, spacing, (dx, dy)).tolist()


if __name__ == "__main__":
    main()

"""The release spots the raised bench's full runs cover, each with its reasons (prompt 128).

    python docs/reports/probe128/spots.py            # writes spots.json
    python docs/reports/probe128/spots.py --check    # exit 1 if it is stale
    python docs/reports/probe128/spots.py --names    # the names, for run_release_batch.py --only

The list is made before any full run, from the designed room's full batch
(``results/decision/release_records_vents.h5``) and the two estimates, of the
room as designed and of the raised bench (``results/room_states/``,
``results/bench_fix/``), all local. Times are seconds from the release's start,
null for a spot not shown clean.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]

import bench  # noqa: E402 -- follows sys.path

from src import decision_reference as dr  # noqa: E402 -- bench puts the root on sys.path

qe, rb, rs = bench.qe, bench.rb, bench.rs
VALUES = HERE / "spots.json"
BATCH = HERE / "release_batch_raised_20.yaml"
DESIGNED_RECORDS = bench.ROOT / "results" / "decision" / "release_records_vents.h5"
LATE = 120.0  # s: a clean time past this is late
SLOWER = 20.0  # s: a clean time this much longer than before is slower
LIMIT = 110  # the prompt's: more spots than this and the work stops
# A spot's reasons, in the prompt's order.
WAS_LATE = "late or not shown clean before"
MADE_LATE = "estimated late with the bench raised"
MADE_SLOWER = "estimated slower with the bench raised"
UNDER = "under the raised bench"
ON_TOP = "on the raised bench's top"


def finite(value: float) -> float | None:
    """A time for JSON: null for never."""
    return float(value) if math.isfinite(value) else None


def full_clean(records: Path, boxes: np.ndarray) -> np.ndarray:
    """[spots] float64, a full batch's clean time of a release of one unit in each box.

    Raises
    ------
    KeyError
        If the batch has no spot with that box.
    """
    read = dr.read_records(records)
    times = dr.clean_times(read, 1.0)
    at = {tuple(np.round(c, 6)): n for n, c in enumerate(read.spot_centre)}
    centres = np.column_stack([boxes[:, :2].mean(axis=1), boxes[:, 2:].mean(axis=1)])
    return times[[at[tuple(np.round(c, 6))] for c in centres]]


def reasons(
    designed: bool,
    full_before: float,
    before: float,
    after: float,
    y_start: float,
) -> list[str]:
    """Why a spot is run; empty when it is not.

    Parameters
    ----------
    designed : bool
        Whether the room as designed has the spot.
    full_before, before, after : float
        The clean time in the designed room's full batch, in its estimate and in
        the raised bench's estimate, s; the first two unused for a new spot.
    y_start : float
        The box's lower edge, m.
    """
    if not designed:
        return [ON_TOP if y_start > 1.0 else UNDER]
    found = []
    if full_before > LATE:
        found.append(WAS_LATE)
    if after > LATE:
        found.append(MADE_LATE)
    if after > before + SLOWER:
        found.append(MADE_SLOWER)
    return found


def compute() -> dict:
    """The list, and how many of the designed room's late spots the bench covers."""
    spec = qe.load_states(rs.STATES)
    designed = rb.setup(rb.load_spec(spec.batch))
    raised = rb.setup(rb.load_spec(BATCH))
    names = {
        tuple(np.round(b, 6)): n
        for b, n in zip(raised.spots.boxes, raised.spots.names, strict=True)
    }
    before = rs.read(rs.record_path(rs.OUT, spec.normal), spec).estimate.clean
    full = full_clean(DESIGNED_RECORDS, designed.spots.boxes)
    with h5py.File(bench.OUT / f"estimate_{bench.TESTED}.h5", "r") as handle:
        boxes, index = handle["boxes"][()], handle["designed"][()]
        after, covered = handle["clean"][()], handle["covered"][()]
    spots = []
    for box, n, late in zip(boxes, index, after, strict=True):
        known = n >= 0
        why = reasons(known, full[n], before[n], late, box[2])
        if why:
            spots.append(
                {
                    "name": names[tuple(np.round(box, 6))],
                    "x": round(float(box[0]), 4),
                    "y": round(float(box[2]), 4),
                    "reasons": why,
                    "designed": bool(known),
                    "full_before": finite(full[n]) if known else None,
                    "estimate_before": finite(before[n]) if known else None,
                    "estimate_after": finite(late),
                }
            )
    return {
        "late_before": int((full > LATE).sum()),
        "late_before_covered": int((full[covered] > LATE).sum()),
        "never_before": int(np.isinf(full).sum()),
        "never_before_covered": int(np.isinf(full[covered]).sum()),
        "spots": spots,
    }


def main(argv: list[str]) -> int:
    """Write the list, check it or print its names; the exit status."""
    if "--names" in argv:
        read = json.loads(VALUES.read_text(encoding="utf-8"))
        print(" ".join(s["name"] for s in read["spots"]))
        return 0
    values = compute()
    if len(values["spots"]) > LIMIT:
        raise ValueError(f"{len(values['spots'])} spots, over {LIMIT}: stop and report")
    text = json.dumps(values, indent=1) + "\n"
    if "--check" in argv:
        current = VALUES.is_file() and VALUES.read_text(encoding="utf-8") == text
        print("current" if current else f"stale: {VALUES.name}")
        return int(not current)
    VALUES.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""Write the website's figures from the release records and one run file.

    python scripts/site_figures.py --records FILE            # writes site_figures.json
    python scripts/site_figures.py --records FILE --check    # exit 1 if it is not current

Every number is a function of the batch file, the page's candidate rules
(``configs/decision/page.yaml``) and ``src/decision_reference.py``, at the
default noise floor and a release of one unit; the convergence figure's data
is the product flow's record in a run file (REQ-V04). No solver runs. The
sections of the JSON:

- ``spots``: each release spot's position, and whether the original four
  sensors detect it;
- ``original``: the original four, each with the spots it detects;
- ``best``: the first sensors chosen one at a time (REQ-D04), each with the
  spots it detects alone, not only those it adds;
- ``coverage``: the share detected in sample for each number of sensors, and
  the most any set of permitted positions can reach;
- ``held_out``: 5-fold cross-validation, 20 repeats, as table T4b of
  ``docs/reports/probe122/tables122.md``, for each layout size traced;
- ``clean``: each spot's clean time at one unit, null where the run ended
  before the room was shown clean;
- ``tracing``: the backtracking demonstration on each layout size;
- ``example``: one release traced on the best four; both of a release of
  ``traced_release_units``, the size on the records' ladder nearest one unit,
  whose delays are recorded, not interpolated;
- ``convergence``: the residual at every outer iteration, the values the rule
  read at the stop and their limits.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import page_data  # noqa: E402 -- follows sys.path.insert

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert
from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert
from src.boundary_staggered import (  # noqa: E402 -- follows sys.path.insert
    StaggeredBoundary,
)
from src.config import SimConfig  # noqa: E402 -- follows sys.path.insert
from src.io_manager import RunFile  # noqa: E402 -- follows sys.path.insert
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert
from src.pressure import PressureCorrector  # noqa: E402 -- follows sys.path.insert
from src.solver_staggered import (  # noqa: E402 -- follows sys.path.insert
    ConvergenceRecord,
)

RECORDS = ROOT / "results" / "decision" / "release_records_122.h5"
RUN = ROOT / "results" / "builder121" / "runs" / "dust_320x120.h5"
PAGE = ROOT / "configs" / "decision" / "page.yaml"
BATCH = ROOT / "configs" / "decision" / "release_batch.yaml"
OUT = ROOT / "docs" / "reports" / "probe123" / "site_figures.json"
SIZE = 1.0  # units: the page's default release
LISTED = 12  # sensors listed with the spots each detects
MOST = 16  # sensors the in-sample curve runs to
COUNTS = (4, 8, 12)  # the layouts held out and traced
# Table T4b's draw: the same folds, so its best four's row is this one's.
SEED, FOLDS, REPEATS = 122, 5, 20
EXAMPLE = (3.05, 1.65)  # metres along and up: the page's demonstration spot
SAME_SPOT = 0.01  # metres: a spot this close to EXAMPLE is it
RESIDUAL_DIGITS = 6  # significant figures of a residual, for a plotted curve


# The points no rule reads: outside the candidates of the room the rules are read in.
NOT_A_CANDIDATE = "not_a_candidate"


@dataclass(frozen=True)
class RoomRecords:
    """One room's batch with its candidate rules applied, as the site's scripts read it.

    Parameters
    ----------
    config : SimConfig
        The room the releases were run in.
    records : ReleaseRecords
        With ``point_usable`` set.
    cells : np.ndarray
        [points, 2] int, (j, i).
    left_out : dict[str, np.ndarray]
        [points] bool per rule, by its name in ``CANDIDATE_RULES``; under
        another room's rules also ``NOT_A_CANDIDATE``, the points that room
        does not have.
    attrs : dict[str, object]
        The batch file's attributes.
    """

    config: SimConfig
    records: dr.ReleaseRecords
    cells: np.ndarray
    left_out: dict[str, np.ndarray]
    attrs: dict[str, object]


def room_records(
    path: Path, batch: Path, rules_from: Path | None = None
) -> RoomRecords:
    """Read a batch file and apply the page's candidate rules to its points.

    Parameters
    ----------
    path : Path
        The release batch's file.
    batch : Path
        The batch configuration it was made under.
    rules_from : Path or None
        A batch configuration whose room the rules are read in, when that is
        not the batch's own (prompt 124: the failed room is judged with the
        places usable in the room as designed). A point that is no candidate
        there is not usable.

    Returns
    -------
    RoomRecords

    Raises
    ------
    ValueError
        If the file was not made under ``batch``.
    """
    spec = rb.load_spec(batch)
    config = rb.room_config(spec)
    with h5py.File(path, "r") as handle:
        cells = handle["point_cell"][()]
        attrs = dict(handle.attrs)
    made = {"batch_sha256": spec.sha256, "base_sha256": rb.file_sha256(spec.base)}
    for name, value in made.items():
        if str(attrs[name]) != value:
            raise ValueError(f"{path} was not made under {batch}: {name} differs")
    judged = config if rules_from is None else rb.room_config(rb.load_spec(rules_from))
    mesh = Mesh(judged)
    rules = page_data.load_page_spec(PAGE).rules
    excluded = rb.candidate_exclusions(
        judged,
        mesh,
        cells,
        rules.door_segments,
        rules.narrowest,
        rules.door_clearance,
    )
    records = dr.read_records(path)
    if rules_from is not None:
        there = {tuple(c) for c in rb.record_points(judged, mesh).cells.tolist()}
        excluded[NOT_A_CANDIDATE] = np.array(
            [tuple(c) not in there for c in cells.tolist()]
        )
    return RoomRecords(
        config,
        dr.with_candidate_rule(records, excluded, PAGE),
        cells,
        dr.left_out(
            records.point_centre, records.point_configured, excluded, rules.lowest
        ),
        attrs,
    )


def carried(
    source: dr.ReleaseRecords, target: dr.ReleaseRecords, points: Sequence[int]
) -> list[int]:
    """The points of another room's records at the places of ``points``.

    A point is known by its position and by whether it is one of the room's own
    sensors. A cell does not name one: where a sensor of the configuration sits
    in a candidate's cell the records hold two points there, at one position.

    Parameters
    ----------
    source, target : decision_reference.ReleaseRecords
        The records ``points`` index, and those of the other room; both with
        ``point_centre``, at the same cell size.
    points : sequence of int
        Point indices into ``source``.

    Returns
    -------
    list of int
        The same places' indices into ``target``, in the order of ``points``.

    Raises
    ------
    ValueError
        If the records hold no positions, or a point is not in ``target``
        exactly once.
    """
    if source.point_centre is None or target.point_centre is None:
        raise ValueError("a layout is carried by position, which the records lack")
    found = []
    for p in points:
        same = (target.point_centre == source.point_centre[p]).all(axis=1)
        same &= target.point_configured == source.point_configured[p]
        (at,) = np.nonzero(same)
        if at.size != 1:
            raise ValueError(
                f"the point at {source.point_centre[p].tolist()} is in the other "
                f"room's records {at.size} times"
            )
        found.append(int(at[0]))
    return found


def _seconds(value: float) -> float | None:
    """A time for JSON: null for never."""
    return float(value) if math.isfinite(value) else None


def _placed(records: dr.ReleaseRecords, point: int) -> dict[str, float]:
    """A point's position, metres."""
    x, y = records.point_centre[point]
    return {"x": float(x), "y": float(y)}


def _alone(records: dr.ReleaseRecords, point: int, floor: float) -> list[int]:
    """The spots one sensor detects, as indices into ``spots``."""
    seen = dr.coverage(records, [point], floor, SIZE).detected
    return [int(s) for s in np.nonzero(seen)[0]]


def held_out(
    records: dr.ReleaseRecords, counts: Sequence[int], floor: float
) -> list[dict]:
    """Greedy layouts' shares on spots they were not chosen on (table T4b's draw).

    Parameters
    ----------
    records : ReleaseRecords
        With the candidate rule applied.
    counts : Sequence[int]
        The layouts' sensors. The greedy search adds one sensor at a time, so
        a fold's smaller layouts are the first sensors of its largest.
    floor : float
        Particles per cubic metre.

    Returns
    -------
    list[dict]
        For each count, the mean, standard deviation and range over every
        fold of every repeat, and the mean share on the spots each was
        chosen on.
    """
    rng = np.random.default_rng(SEED)
    spots = records.spot_centre.shape[0]
    held: dict[int, list[float]] = {count: [] for count in counts}
    trained: dict[int, list[float]] = {count: [] for count in counts}
    for _ in range(REPEATS):
        for fold in np.array_split(rng.permutation(spots), FOLDS):
            test = np.zeros(spots)
            test[fold] = 1.0
            chosen = dr.greedy(records, max(counts), floor, SIZE, weights=1.0 - test)
            for count in counts:
                layout = chosen.sensors[:count]
                found = dr.coverage(records, layout, floor, SIZE, weights=test)
                held[count].append(found.share)
                trained[count].append(chosen.shares[count - 1])
    return [
        {
            "sensors": count,
            "mean": float(np.mean(held[count])),
            "sd": float(np.std(held[count], ddof=1)),
            "lowest": float(np.min(held[count])),
            "highest": float(np.max(held[count])),
            "in_training": float(np.mean(trained[count])),
        }
        for count in counts
    ]


def traced_size(records: dr.ReleaseRecords, floor: float) -> tuple[int, float]:
    """The release the demonstration traces: the ladder's size nearest one unit.

    Parameters
    ----------
    records : ReleaseRecords
    floor : float
        Particles per cubic metre.

    Returns
    -------
    tuple[int, float]
        Its level's index, and the size in units.
    """
    return min(
        dr.ladder_sizes(records, floor, records.size_range),
        key=lambda pair: (abs(math.log(pair[1] / SIZE)), pair[1]),
    )


def traced(
    records: dr.ReleaseRecords, layout: tuple[int, ...], spot: int, floor: float
) -> tuple[dict[int, float], dr.Backtrack] | None:
    """The page's demonstration: a release at SPOT, traced from its own detections.

    Parameters
    ----------
    records : ReleaseRecords
    layout : tuple[int, ...]
        The sensors' point indices.
    spot : int
        The release's spot.
    floor : float
        Particles per cubic metre.

    Returns
    -------
    tuple[dict[int, float], Backtrack] or None
        The sensors that detect it with their delays, seconds, and what is
        consistent with them; None where none does. The release is of the
        batch's own size nearest one unit (``traced_size``), whose delays
        are recorded, and the watch runs to the end of the spot's run.
    """
    level, _ = traced_size(records, floor)
    delays = records.first_reach[spot, list(layout), level]
    seen = {
        p: float(d) for p, d in zip(layout, delays, strict=True) if math.isfinite(d)
    }
    if not seen:
        return None
    window = float(records.run_end[spot]) - min(seen.values())
    found = dr.backtrack(
        records, layout, seen, floor, records.size_range, records.tolerance, window
    )
    return seen, found


def tracing(records: dr.ReleaseRecords, layout: tuple[int, ...], floor: float) -> dict:
    """The demonstration at every spot a layout detects, summed up.

    Parameters
    ----------
    records : ReleaseRecords
    layout : tuple[int, ...]
    floor : float

    Returns
    -------
    dict
        The detections, how many one sensor alone made, and the median count
        and spread (metres) of the spots that match.
    """
    alone, counts, spreads = 0, [], []
    for spot in range(records.spot_centre.shape[0]):
        result = traced(records, layout, spot, floor)
        if result is None:
            continue
        seen, found = result
        alone += len(seen) == 1
        counts.append(int(found.consistent.sum()))
        spreads.append(dr.region_spread(records, found.consistent))
    return {
        "sensors": len(layout),
        "detections": len(counts),
        "one_sensor_alone": alone,
        "matching_median": float(np.median(counts)),
        "spread_median": float(np.median(spreads)),
    }


def example(records: dr.ReleaseRecords, layout: tuple[int, ...], floor: float) -> dict:
    """The worked example: the release at EXAMPLE on the best four.

    Parameters
    ----------
    records : ReleaseRecords
    layout : tuple[int, ...]
    floor : float

    Returns
    -------
    dict
        The release, its detections, and the spots that match with their
        spread and how long before the first detection, at least and at
        most, seconds, the release can have been.

    Raises
    ------
    ValueError
        If no spot is at EXAMPLE, or the layout does not detect it.
    """
    gaps = np.hypot(*(records.spot_centre - np.array(EXAMPLE)).T)
    spot = int(np.argmin(gaps))
    if gaps[spot] > SAME_SPOT:
        raise ValueError(f"no release spot is within {SAME_SPOT} m of {EXAMPLE}")
    result = traced(records, layout, spot, floor)
    if result is None:
        raise ValueError(f"the layout does not detect the release at {EXAMPLE}")
    seen, found = result
    earliest, latest = dr.release_interval(found)
    first = min(seen.values())
    return {
        "spot": spot,
        "x": float(records.spot_centre[spot, 0]),
        "y": float(records.spot_centre[spot, 1]),
        "detections": [
            {"sensor": layout.index(p) + 1, "seconds": d} for p, d in seen.items()
        ],
        "matching": [int(s) for s in np.nonzero(found.consistent)[0]],
        "spread": dr.region_spread(records, found.consistent),
        "released_before_first_detection": [first - latest, first - earliest],
        "true_spot_kept": bool(found.consistent[spot]),
    }


def convergence(record: ConvergenceRecord, stop: str | None, config: SimConfig) -> dict:
    """The convergence figure's data (REQ-V04).

    Parameters
    ----------
    record : ConvergenceRecord
        The flow's.
    stop : str or None
        The state's stop reason.
    config : SimConfig
        The room's, for the rule's limits.

    Returns
    -------
    dict
        The residual at every outer iteration to six significant figures; at
        the stop, each value the rule read beside its limit, both as the rule
        compares them; the consecutive iterations they had to hold for.
    """
    mesh = Mesh(config)
    scale = PressureCorrector(mesh, config, StaggeredBoundary(mesh, config)).flux_scale
    reading, error = record.readings, config.iteration_error_tol
    imbalance = config.mass_imbalance_tol
    return {
        "stop": stop,
        "rule": record.stopping_rule,
        "rule_version": record.rule_version,
        "held_for": config.hold,
        "outer_iterations": len(record.residual_history),
        "read_at_stop": [
            {"what": what, "value": value, "limit": limit}
            for what, value, limit in (
                ("velocity error, relative", reading["estimate"], error),
                (
                    "eddy viscosity error, relative",
                    reading["viscosity_estimate"],
                    error,
                ),
                (
                    "summed imbalance, relative to the through-flow",
                    reading["absolute_sum"] / scale,
                    error,
                ),
                (
                    "worst cell imbalance, kg/s per metre",
                    reading["worst"],
                    imbalance,
                ),
                (
                    "net imbalance, kg/s per metre",
                    abs(reading["signed_sum"]),
                    imbalance,
                ),
            )
        ],
        "residual": [
            float(f"{r:.{RESIDUAL_DIGITS}g}") for r in record.residual_history
        ],
    }


def build(records_path: Path, run_path: Path) -> str:
    """The figures' JSON from a batch file and a run file.

    Parameters
    ----------
    records_path : Path
        The release batch's file.
    run_path : Path
        A run file holding the batch's own flow.

    Returns
    -------
    str
        The JSON, one top-level section to a line group.

    Raises
    ------
    KeyError
        If the run file does not hold the flow the batch was released in.
    ValueError
        If that flow has no convergence record, or the batch file was not made
        under ``BATCH``.
    """
    room = room_records(records_path, BATCH)
    config, records = room.config, room.records
    commit = str(room.attrs["commit"])
    fingerprint = str(room.attrs["flow_fingerprint"])
    floor = records.default_floor
    run = RunFile(run_path)
    flow = run.read_flow_state(fingerprint)
    if flow.convergence is None:
        raise ValueError(f"{run_path} holds no convergence record for {fingerprint}")

    original = [int(p) for p in np.nonzero(records.point_configured)[0]]
    usable = [int(p) for p in np.nonzero(records.point_usable)[0]]
    best = dr.greedy(records, MOST, floor, SIZE)
    seen = dr.coverage(records, original, floor, SIZE)
    clean = dr.clean_times(records, SIZE)
    figures = {
        "source": {
            "records": records_path.name,
            "records_sha256": page_data.file_sha256(records_path),
            "records_commit": commit,
            "flow_fingerprint": fingerprint,
            "run": run_path.name,
            "run_commit": run.read_config().commit,
        },
        "noise_floor_per_m3": floor,
        "release_units": SIZE,
        "traced_release_units": traced_size(records, floor)[1],
        "spots": [
            {"x": float(x), "y": float(y), "original": bool(d)}
            for (x, y), d in zip(records.spot_centre, seen.detected, strict=True)
        ],
        "original": [
            {**_placed(records, p), "detects": _alone(records, p, floor)}
            for p in original
        ],
        "best": [
            {
                **_placed(records, p),
                "share": share,
                "detects": _alone(records, p, floor),
            }
            for p, share in zip(
                best.sensors[:LISTED], best.shares[:LISTED], strict=True
            )
        ],
        "coverage": {
            "original": seen.share,
            "in_sample": list(best.shares),
            "largest": dr.coverage(records, usable, floor, SIZE).share,
        },
        "held_out": held_out(records, COUNTS, floor),
        "clean": {
            "seconds": [_seconds(t) for t in clean],
            "unfinished": int(np.isinf(clean).sum()),
            "median": _seconds(dr.median(clean)),
            "nine_in_ten": _seconds(dr.percentile(clean, 90)),
        },
        "tracing": [tracing(records, best.sensors[:count], floor) for count in COUNTS],
        "example": example(records, best.sensors[: COUNTS[0]], floor),
        "convergence": convergence(flow.convergence, flow.state.stop_reason, config),
    }
    # A section to a line: a diff names what changed, and 6,000 residuals
    # do not take 6,000 lines.
    lines = [f"{json.dumps(k)}: {json.dumps(v)}" for k, v in figures.items()]
    return "{\n" + ",\n".join(lines) + "\n}\n"


def main(argv: list[str] | None = None) -> int:
    """The command line: write the figures, or check the file against them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = build(args.records, args.run)
    if args.check:
        if not args.out.exists() or args.out.read_text(encoding="utf-8") != text:
            print(
                f"{args.out} is not what {args.records} and {args.run} give",
                file=sys.stderr,
            )
            return 1
        print(f"{args.out} is current")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

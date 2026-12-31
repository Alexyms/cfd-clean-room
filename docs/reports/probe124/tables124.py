"""The tables of docs/reports/failed_room.md, from the three rooms' release batches (prompt 124).

    python docs/reports/probe124/tables124.py            # writes rooms.json and the tables
    python docs/reports/probe124/tables124.py --check    # exit 1 if either is stale
    python docs/reports/probe124/tables124.py --render   # the tables again, from rooms.json

``rooms.json`` holds every number, computed from the batch files by
``src/decision_reference.py`` through the reader the website's scripts use
(``scripts/site_figures.py``, ``room_records``); the report's tables sit between
markers and are written from it, so a test without the batch files still checks
the report against the numbers.

Both venting rooms are judged with the places usable in the room as designed.
Everything is at the default noise floor and a release of one unit, every spot
weighted alike; times are seconds from the release's start.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import page_data  # noqa: E402 -- follows sys.path
import site_data  # noqa: E402 -- follows sys.path
import site_figures as sf  # noqa: E402 -- follows sys.path

from src import decision_reference as dr  # noqa: E402 -- follows sys.path
from src.boundary_staggered import StaggeredBoundary  # noqa: E402 -- follows sys.path
from src.io_manager import RunFile  # noqa: E402 -- follows sys.path
from src.mesh import Mesh  # noqa: E402 -- follows sys.path
from src.staggered import to_cell_centers  # noqa: E402 -- follows sys.path

HERE = Path(__file__).resolve().parent
VALUES = HERE / "rooms.json"
REPORT = ROOT / "docs" / "reports" / "failed_room.md"
ROOMS = ("default", "designed", "failed")
TITLES = {
    "default": "Default room",
    "designed": "With vents, as designed",
    "failed": "After two failures",
}
FREE_COUNTS = (1, 2, 4, 8, 12, 16)
RULES = {
    dr.BELOW_HEIGHT: "at least half a metre up",
    dr.ON_FLOOR_RETURNS: "no stand on a floor return",
    dr.ON_DOOR_LEAVES: "nothing on the door",
    dr.IN_NARROW_GAPS: "out of gaps under half a metre",
    dr.STANDS_NEAR_DOORS: "no stand within a metre of the door",
    dr.ON_MACHINE_VENTS: "nothing on a machine's vent",
}
# The gaps between the machines whose returns the failures block: the walls' x, metres.
GAPS = {
    "Server rack to litho tool": (2.3, 3.2),
    "Litho tool to etch chamber": (4.5, 5.0),
}
GAP_TOP = 2.0  # m, the top of the machines on either side
LOWER = 1.0  # m, the height the mean speed is taken over, from the floor
# The predictions' centres and ranges (predictions.md): (centre, low, high).
PREDICTED = {
    "designed": {
        "best_four": (0.44, 0.40, 0.49),
        "configured_four": (0.20, 0.16, 0.25),
        "median": (40.5, 38.0, 43.5),
        "not_clean": (16, 12, 24),
    },
    "failed": {
        "best_four": (0.66, 0.58, 0.73),
        "configured_four": (0.42, 0.33, 0.52),
        "median": (72.0, 55.0, 90.0),
        "not_clean": (90, 75, 110),
    },
}
QUANTITIES = {
    "best_four": "Best four's in-sample coverage",
    "configured_four": "Configured four's coverage",
    "median": "Median clean time",
    "not_clean": "Spots not shown clean",
}


def region(x: float, y: float) -> str:
    """The part of the room a spot is in, in words.

    The machines stand on the floor at x 1.5 to 2.3, 3.2 to 4.5, 5.0 to 5.6
    (2.0 m high) and 6.4 to 7.6 m (0.9 m high), in every one of the rooms.
    """
    if y >= 2.0:
        return "above the machines (y 2 m and up)"
    if x < 1.5:
        return "beside the door (x under 1.5 m)"
    if x < 3.2:
        return "aisle, server rack to litho tool (x 2.3 to 3.2 m)"
    if x < 5.0:
        return "aisle, litho tool to etch chamber (x 4.5 to 5.0 m)"
    if x < 6.4:
        return "aisle, etch chamber to hood bench (x 5.6 to 6.4 m)"
    if y < 0.9:
        return "gap behind the hood bench (x over 7.6 m, y under 0.9 m)"
    return "over the hood bench (y 0.9 to 2 m)"


def finite(value: float) -> float | None:
    """A time for JSON: null for never."""
    return float(value) if math.isfinite(value) else None


def gap_flow(
    mesh: Mesh, u: np.ndarray, v: np.ndarray, x_start: float, x_end: float
) -> dict[str, float]:
    """The air a gap between two machines takes from above, and its speed near the floor.

    Parameters
    ----------
    mesh : Mesh
        The room's mesh; the gap's walls and both heights lie on its faces.
    u, v : np.ndarray
        The flow's face velocities, m/s, [ny, nx+1] and [ny+1, nx].
    x_start, x_end : float
        The gap's walls, m.

    Returns
    -------
    dict
        ``entering`` and ``leaving``, the downward and the upward flow through
        the gap's top, each m^2/s and not negative, and ``speed``, the mean
        speed at the cell centres of the gap's lower metre, by area, m/s.

    Raises
    ------
    ValueError
        If a wall or a height is not on a face of the mesh.
    """

    def face(faces: np.ndarray, at: float) -> int:
        n = int(np.argmin(np.abs(faces - at)))
        if not math.isclose(faces[n], at, abs_tol=1e-9):
            raise ValueError(f"{at} m is not on a face of the mesh")
        return n

    across = slice(face(mesh.x, x_start), face(mesh.x, x_end))
    lower = slice(0, face(mesh.y, LOWER))
    width = mesh.dx_cell[across]
    down = -v[face(mesh.y, GAP_TOP), across]
    speed = np.hypot(*to_cell_centers(u, v))[lower, across]
    area = np.outer(mesh.dy_cell[lower], width)
    return {
        "entering": float((np.maximum(down, 0.0) * width).sum()),
        "leaving": float((np.maximum(-down, 0.0) * width).sum()),
        "speed": float((speed * area).sum() / area.sum()),
    }


def flow_of(name: str, read: sf.RoomRecords) -> dict:
    """The room's flow: its stop, its openings' numbers and its air changes."""
    config = read.config
    stop = RunFile(site_data.ROOMS[name].run).read_flow_state(
        str(read.attrs["flow_fingerprint"])
    )
    mesh = Mesh(config)
    boundary = StaggeredBoundary(mesh, config)
    # The floor returns state no velocity, so they share one.
    (speed,) = {
        round(boundary.fixed_flow_velocities()[name], 12)
        for name, b in config.boundaries.items()
        if b.location == "bottom" and b.type != "wall" and b.velocity is None
    }
    return {
        "outer": int(read.attrs["flow_outer"]),
        "stop": str(stop.state.stop_reason),
        "rule_version": int(read.attrs["flow_rule_version"]),
        "cap": int(config.max_simple_iter),
        "air_changes": page_data.air_changes(config),
        "return_speed": speed,
        "commit": str(read.attrs["commit"]),
        "gaps": {
            gap: gap_flow(mesh, stop.state.u, stop.state.v, *walls)
            for gap, walls in GAPS.items()
        },
    }


def room_values(
    name: str, designed: tuple[dr.ReleaseRecords, list[int]] | None
) -> tuple[dict, tuple[dr.ReleaseRecords, list[int]]]:
    """Every number of one room's columns, and its records with their best four.

    ``designed`` is the room as designed's own second value, whose best four is
    then scored in this room too.
    """
    room = site_data.ROOMS[name]
    read = sf.room_records(room.records, room.batch, room.designed)
    records, floor, size = read.records, read.records.default_floor, sf.SIZE
    spots = records.spot_centre.shape[0]
    configured = [int(p) for p in np.nonzero(records.point_configured)[0]]
    candidates = np.nonzero(~records.point_configured)[0]
    absent = read.left_out.get(sf.NOT_A_CANDIDATE)
    if absent is None:
        absent = np.zeros(records.point_configured.shape[0], dtype=bool)
    offered = candidates[~absent[candidates]]
    seen = np.isfinite(dr.detection_times(records, offered, floor, size))

    def most(left_out: list[np.ndarray]) -> tuple[int, int]:
        """The points some rules allow, and the spots all of them together detect."""
        allowed = np.ones(offered.size, dtype=bool)
        for mask in left_out:
            allowed &= ~mask[offered]
        return int(allowed.sum()), int(seen[:, allowed].any(axis=1).sum())

    rules = {k: read.left_out[k] for k in dr.CANDIDATE_RULES}
    limits = {"all": most(list(rules.values())), "none": most([])}
    for k in rules:
        limits[k] = most([m for j, m in rules.items() if j != k])
    best = dr.greedy(records, max(FREE_COUNTS), floor, size)
    free = dr.greedy(records, max(FREE_COUNTS), floor, size, candidates=offered)
    clean = dr.clean_times(records, size)
    where: dict[str, list[int]] = {}
    for (x, y), t in zip(records.spot_centre, clean, strict=True):
        row = where.setdefault(region(float(x), float(y)), [0, 0])
        row[0] += int(np.isinf(t))
        row[1] += 1
    values = {
        "flow": flow_of(name, read),
        "spots": spots,
        "points": int(offered.size),
        "usable": int(records.point_usable.sum()),
        "rule_points": {k: int(m[offered].sum()) for k, m in rules.items()},
        "coverage": {
            "configured_four": dr.coverage(records, configured, floor, size).share,
            "best": list(best.shares),
            "best_positions": [
                [round(float(v), 4) for v in records.point_centre[p]]
                for p in best.sensors[:8]
            ],
            "best_cells": [read.cells[p].tolist() for p in best.sensors[:4]],
            "held_out": sf.held_out(records, (4,), floor)[0],
            "configured_alone": [
                [
                    *(round(float(v), 4) for v in records.point_centre[p]),
                    dr.coverage(records, [p], floor, size).share,
                ]
                for p in configured
            ],
        },
        "limits": {k: list(v) for k, v in limits.items()},
        "free": [free.shares[n - 1] for n in FREE_COUNTS],
        "clean": {
            "median": finite(dr.median(clean)),
            "nine_in_ten": finite(dr.percentile(clean, 90)),
            "not_clean": int(np.isinf(clean).sum()),
            "where": where,
        },
    }
    if designed is not None:
        moved = sf.carried(designed[0], records, designed[1])
        values["designed_best_four"] = dr.coverage(records, moved, floor, size).share
    # The spots by name, to compare the rooms on the ones they share.
    detected = {
        "configured_four": dr.coverage(records, configured, floor, size).detected,
        "best_four": dr.coverage(records, best.sensors[:4], floor, size).detected,
    }
    values["by_spot"] = {
        f"{x:.4f},{y:.4f}": [
            int(detected["configured_four"][s]),
            int(detected["best_four"][s]),
            finite(clean[s]),
        ]
        for s, (x, y) in enumerate(records.spot_centre)
    }
    return values, (records, list(best.sensors[:4]))


def compute() -> dict:
    """The rooms' numbers, and the comparison on the spots all three share."""
    rooms: dict[str, dict] = {}
    best: dict[str, tuple[dr.ReleaseRecords, list[int]]] = {}
    for name in ROOMS:
        rooms[name], best[name] = room_values(
            name, best["designed"] if name == "failed" else None
        )
    held = {name: rooms[name].pop("by_spot") for name in ROOMS}
    shared = [s for s in held["default"] if all(s in held[n] for n in ROOMS)]
    for name in ROOMS:
        rows = [held[name][s] for s in shared]
        times = np.array([math.inf if r[2] is None else r[2] for r in rows])
        rooms[name]["shared"] = {
            "spots": len(shared),
            "configured_four": sum(r[0] for r in rows) / len(rows),
            "best_four": sum(r[1] for r in rows) / len(rows),
            "median": finite(dr.median(times)),
            "not_clean": int(np.isinf(times).sum()),
        }
    return rooms


def percent(share: float) -> str:
    """A share as a percentage to a tenth."""
    return f"{100.0 * share:.1f}%"


def seconds(value: float | None) -> str:
    """A time to a tenth of a second, or that the runs do not show it."""
    return "not shown clean" if value is None else f"{value:.1f} s"


def table(head: list[str], rows: list[list[str]]) -> str:
    """A Markdown table."""
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def measured(room: dict, quantity: str) -> float:
    """A predicted quantity's value in the records."""
    return {
        "best_four": room["coverage"]["best"][3],
        "configured_four": room["coverage"]["configured_four"],
        "median": math.inf
        if room["clean"]["median"] is None
        else room["clean"]["median"],
        "not_clean": room["clean"]["not_clean"],
    }[quantity]


def shown(quantity: str, value: float) -> str:
    """A predicted quantity's value in its own unit."""
    if quantity == "not_clean":
        return f"{int(value)}"
    return percent(value) if value < 1.0 else seconds(finite(value))


def render(rooms: dict) -> dict[str, str]:
    """Each table of the report, by its marker's name."""
    titles = [TITLES[n] for n in ROOMS]
    each = [rooms[n] for n in ROOMS]

    def rows(*lines: tuple[str, object]) -> list[list[str]]:
        return [[name, *(read(r) for r in each)] for name, read in lines]

    out = {
        "flows": table(
            ["", *titles],
            rows(
                ("Outer iterations", lambda r: f"{r['flow']['outer']:,}"),
                (
                    "Cap",
                    lambda r: f"{r['flow']['cap']:,}",
                ),
                ("Stop", lambda r: f"`{r['flow']['stop']}`"),
                ("Stopping rule's version", lambda r: str(r["flow"]["rule_version"])),
                (
                    "Air changes an hour",
                    lambda r: f"{r['flow']['air_changes']:.1f}",
                ),
                (
                    "Speed into the floor returns",
                    lambda r: f"{r['flow']['return_speed']:.2f} m/s",
                ),
                ("Batch's commit", lambda r: f"`{r['flow']['commit']}`"),
            ),
        ),
        "coverage": table(
            ["Share of the spots detected", *titles],
            rows(
                ("Release spots", lambda r: str(r["spots"])),
                ("Usable places", lambda r: f"{r['usable']:,}"),
                (
                    "Configured four",
                    lambda r: percent(r["coverage"]["configured_four"]),
                ),
                ("Best four, in sample", lambda r: percent(r["coverage"]["best"][3])),
                ("Best eight, in sample", lambda r: percent(r["coverage"]["best"][7])),
                (
                    "Best four, held out: mean",
                    lambda r: percent(r["coverage"]["held_out"]["mean"]),
                ),
                (
                    "Best four, held out: standard deviation",
                    lambda r: percent(r["coverage"]["held_out"]["sd"]),
                ),
                (
                    "Best four, held out: lowest to highest fold",
                    lambda r: (
                        f"{percent(r['coverage']['held_out']['lowest'])} to "
                        f"{percent(r['coverage']['held_out']['highest'])}"
                    ),
                ),
            ),
        ),
        "positions": table(
            ["Sensor", *titles],
            [
                [
                    str(n + 1),
                    *(
                        "({:.2f}, {:.2f}) m".format(*r["coverage"]["best_positions"][n])
                        for r in each
                    ),
                ]
                for n in range(8)
            ],
        ),
        "shared": table(
            [f"On the {each[0]['shared']['spots']} spots all three share", *titles],
            rows(
                ("Configured four", lambda r: percent(r["shared"]["configured_four"])),
                ("Best four", lambda r: percent(r["shared"]["best_four"])),
                ("Median clean time", lambda r: seconds(r["shared"]["median"])),
                ("Not shown clean", lambda r: str(r["shared"]["not_clean"])),
            ),
        ),
        "clean": table(
            ["Clean time from the release's start, one unit", *titles],
            rows(
                ("Median", lambda r: seconds(r["clean"]["median"])),
                ("90th percentile", lambda r: seconds(r["clean"]["nine_in_ten"])),
                (
                    "Not shown clean",
                    lambda r: f"{r['clean']['not_clean']} of {r['spots']}",
                ),
            ),
        ),
    }
    places = sorted({w for r in each for w in r["clean"]["where"]})
    out["where"] = table(
        ["Spots not shown clean, of the spots there", *titles],
        [
            [
                w,
                *("{} of {}".format(*r["clean"]["where"].get(w, [0, 0])) for r in each),
            ]
            for w in places
        ],
    )

    def reach(r: dict, k: str) -> str:
        points, spots = r["limits"][k]
        return f"{percent(spots / r['spots'])} ({points:,} places)"

    out["limits"] = table(
        ["The most any set of sensors detects", *titles],
        [
            ["Under every rule", *(reach(r, "all") for r in each)],
            *(
                [f'Without "{words}"', *(reach(r, k) for r in each)]
                for k, words in RULES.items()
            ),
            ["Under no rule", *(reach(r, "none") for r in each)],
        ],
    )
    out["free"] = table(
        ["Sensors chosen one at a time under no rule", *titles],
        [
            [str(n), *(percent(r["free"][m]) for r in each)]
            for m, n in enumerate(FREE_COUNTS)
        ],
    )
    out["alone"] = table(
        ["Configured sensor, alone", *titles],
        [
            [
                "({:.2f}, {:.2f}) m".format(*sensor[:2]),
                *(percent(r["coverage"]["configured_alone"][n][2]) for r in each),
            ]
            for n, sensor in enumerate(each[0]["coverage"]["configured_alone"])
        ],
    )
    failed = rooms["failed"]
    pair = ("designed", "failed")
    out["gaps"] = table(
        ["Gap between machines", *(TITLES[n] for n in pair)],
        [
            [f"{gap}: {words}", *(read(rooms[n]["flow"]["gaps"][gap]) for n in pair)]
            for gap in GAPS
            for words, read in (
                (
                    "air entering from above, at y 2.0 m",
                    lambda g: f"{g['entering']:.3f} m^2/s",
                ),
                (
                    "mean speed in the lower metre",
                    lambda g: f"{g['speed']:.4f} m/s",
                ),
            )
        ],
    )
    out["moved"] = table(
        ["Layout, scored in the room after two failures", "Share detected"],
        [
            [
                "Best four of the room as designed",
                percent(failed["designed_best_four"]),
            ],
            ["Best four of the failed room", percent(failed["coverage"]["best"][3])],
            ["Configured four", percent(failed["coverage"]["configured_four"])],
        ],
    )
    scored = []
    number = 0
    for name in ("designed", "failed"):
        for quantity, words in QUANTITIES.items():
            number += 1
            centre, low, high = PREDICTED[name][quantity]
            value = measured(rooms[name], quantity)
            scored.append(
                [
                    f"P{number}",
                    f"{words}, {TITLES[name].lower()}",
                    f"{shown(quantity, centre)}, "
                    f"{shown(quantity, low)} to {shown(quantity, high)}",
                    shown(quantity, value),
                    "holds" if low <= value <= high else "MISSES",
                ]
            )
    out["predictions"] = table(
        ["#", "Quantity", "Predicted, and its range", "Measured", "Verdict"], scored
    )
    return out


def with_tables(report: str, tables: dict[str, str]) -> str:
    """The report with each table between its markers.

    Raises
    ------
    ValueError
        If a table's markers are not in the report exactly once.
    """
    for name, text in tables.items():
        start, end = f"<!-- table {name} -->\n", f"<!-- end {name} -->"
        if report.count(start) != 1 or report.count(end) != 1:
            raise ValueError(f"the report must hold one table {name}")
        before, rest = report.split(start)
        report = before + start + text + "\n" + end + rest.split(end)[1]
    return report


def main(argv: list[str]) -> int:
    """Write the numbers and the tables, or check them; the exit status."""
    if "--render" in argv:
        rooms = json.loads(VALUES.read_text(encoding="utf-8"))
    else:
        rooms = compute()
    values = json.dumps(rooms, indent=1) + "\n"
    report = REPORT.read_text(encoding="utf-8")
    text = with_tables(report, render(rooms))
    if "--check" in argv:
        stale = [
            path.name
            for path, content in ((VALUES, values), (REPORT, text))
            if path.read_text(encoding="utf-8") != content
        ]
        print(f"stale: {', '.join(stale)}" if stale else "current")
        return int(bool(stale))
    VALUES.write_text(values, encoding="utf-8", newline="\n")
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

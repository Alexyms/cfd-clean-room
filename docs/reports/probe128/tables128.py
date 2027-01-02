"""The tables of docs/reports/bench_fix.md (prompt 128).

    python docs/reports/probe128/tables128.py            # writes bench_fix.json and the tables
    python docs/reports/probe128/tables128.py --check    # exit 1 if either is stale
    python docs/reports/probe128/tables128.py --render   # the tables again, from the JSON files

``bench_fix.json`` holds what the changes' estimates (``results/bench_fix/``,
local) and the raised bench's full runs (``results/bench_fix/full/``, local)
say; ``held_out.json`` and ``spots.json`` are their own scripts'. The report's
tables sit between markers and are written from the three, so a test without
the local files still checks the report against the numbers.

Times are seconds from the release's start, for a release of one unit; null is
a spot not shown clean.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]

import bench  # noqa: E402 -- follows sys.path
import held_out as ho  # noqa: E402 -- follows sys.path
import spots as listed  # noqa: E402 -- follows sys.path

from src import decision_reference as dr  # noqa: E402 -- follows sys.path

qe, rb, rs, t124 = bench.qe, bench.rb, bench.rs, ho.t126.t124
VALUES = HERE / "bench_fix.json"
REPORT = bench.ROOT / "docs" / "reports" / "bench_fix.md"
FULL = bench.OUT / "full"
LATE, SLOWER = listed.LATE, listed.SLOWER
NEAR_X, NEAR_TOP = 6.2, 2.0  # m: "near the bench" (predictions_full_runs.md)
GROUPS = {
    "a": "Late or not shown clean before, not covered by the bench",
    "b": "Put late or slower by the estimate",
    "c": "Under the raised bench",
    "d": "On the raised bench's top",
}
LAYOUT_WORDS = {"chosen": "planned", "normal": "normal"}
ROOMS = ho.t126.TITLES
percent, seconds, table, finite = t124.percent, t124.seconds, t124.table, listed.finite


def near_bench(x: float, y: float) -> bool:
    """Whether a spot's corner is near the bench, as the predictions define it."""
    return x >= NEAR_X and y < NEAR_TOP


def group_of(spot: dict) -> list[str]:
    """The prompt's groups a listed spot is in."""
    why = set(spot["reasons"])
    return [
        name
        for name, marks in (
            ("a", {listed.WAS_LATE}),
            ("b", {listed.MADE_LATE, listed.MADE_SLOWER}),
            ("c", {listed.UNDER}),
            ("d", {listed.ON_TOP}),
        )
        if why & marks
    ]


# ---------------------------------------------------------------------------
# The changes, by the quick estimate


def layout_shares(detected: np.ndarray) -> dict[str, float]:
    """Each layout of four's share, from [spots, sensors] with one layout after the other."""
    count = detected.shape[1] // len(bench.LAYOUTS)
    return {
        LAYOUT_WORDS[name]: float(
            detected[:, n * count : (n + 1) * count].any(axis=1).mean()
        )
        for n, name in enumerate(bench.LAYOUTS)
    }


def readings(clean: np.ndarray, detected: np.ndarray) -> dict:
    """The counts, the median and the layouts' shares of some spots' estimate."""
    return {
        "never": int(np.isinf(clean).sum()),
        "late": int((clean > LATE).sum()),
        "median": finite(dr.median(clean)),
        "shares": layout_shares(detected),
    }


def change_values() -> dict:
    """Each change beside the room as designed, on the spots both have."""
    spec = qe.load_states(rs.STATES)
    setup = rb.setup(rb.load_spec(spec.batch))
    designed = rs.read(rs.record_path(rs.OUT, spec.normal), spec).estimate
    cells = {tuple(c): n for n, c in enumerate(setup.points.cells.tolist())}
    points = [cells[tuple(c)] for c in bench.layout_cells(setup.mesh).tolist()]
    before = qe.Estimate(designed.detected[:, points], designed.clean)
    values = {
        "designed": {
            "words": "As designed",
            "spots": len(before.clean),
            "after": readings(before.clean, before.detected),
        }
    }
    for name, change in bench.load_changes().items():
        with h5py.File(bench.OUT / f"estimate_{name}.h5", "r") as handle:
            index = handle["designed"][()]
            clean, detected = handle["clean"][()], handle["detected"][()]
            outer, stop = (handle.attrs[k] for k in ("outer", "stop_reason"))
        kept = index >= 0
        index, boxes = index[kept], setup.spots.boxes
        was, now = before.clean[index], clean[kept]
        values[name] = {
            "words": change.words,
            "outer": int(outer),
            "stop_reason": str(stop),
            "spots": int(kept.sum()),
            "before": readings(was, before.detected[index]),
            "after": readings(now, detected[kept]),
            "slower": [
                {
                    "x": round(float(boxes[n][0]), 4),
                    "y": round(float(boxes[n][2]), 4),
                    "before": finite(was[i]),
                    "after": finite(now[i]),
                }
                for i, n in enumerate(index)
                if now[i] > was[i] + SLOWER
            ],
            "freed": [finite(t) for t in clean[~kept]],
        }
    return values


# ---------------------------------------------------------------------------
# The raised bench, by full runs


def called_right(spot: dict, full: float) -> bool | None:
    """Whether the full runs show what the estimate says of a spot; None when it says nothing."""
    why = set(spot["reasons"])
    checks = []
    if listed.MADE_LATE in why:
        checks.append(full > LATE)
    if listed.MADE_SLOWER in why:
        before = spot["full_before"]
        checks.append(before is not None and full > before + SLOWER)
    return all(checks) if checks else None


def shown_clean(record: rb.SpotRecord, sizes: np.ndarray, hold: float) -> float:
    """A spot record's clean time for a release of one unit; inf when not shown clean."""
    (k,) = np.flatnonzero(sizes == 1.0)
    since = float(record.room_clean_since[k])
    return since if record.run_end - since >= hold else math.inf


def full_values(folder: Path = FULL) -> list[dict]:
    """Each listed spot with its full run's clean time and the estimate's call."""
    setup = rb.setup(rb.load_spec(listed.BATCH))
    key = setup.key
    sizes = rb.clean_sizes(setup.spec)
    found = []
    for spot in json.loads(listed.VALUES.read_text(encoding="utf-8"))["spots"]:
        record = rb.read_spot(folder / "records" / f"{spot['name']}.h5", key)
        clean = shown_clean(record, sizes, setup.spec.hold)
        found.append(
            {
                **spot,
                "groups": group_of(spot),
                "full_after": finite(clean),
                "run_end": record.run_end,
                "called_right": called_right(spot, clean),
            }
        )
    return found


def unrun(estimates: list[dict], run: set[tuple[float, float]]) -> dict:
    """What the estimate says of the raised bench's spots that no full run covered.

    Parameters
    ----------
    estimates : list of dict
        Every spot of the raised bench's room: ``x``, ``y``, and ``before`` and
        ``after``, its estimates; ``before`` None for a spot the designed room
        does not have, which is always run.
    run : set of (float, float)
        The corners of the spots that were run.
    """
    left = [s for s in estimates if (s["x"], s["y"]) not in run]
    return {
        "spots": len(left),
        "slowest": max(s["after"] for s in left),
        "largest_loss": max(s["after"] - s["before"] for s in left),
    }


def unrun_values(full: list[dict]) -> dict:
    """``unrun`` of the local estimates."""
    spec = qe.load_states(rs.STATES)
    before = rs.read(rs.record_path(rs.OUT, spec.normal), spec).estimate.clean
    with h5py.File(bench.OUT / f"estimate_{bench.TESTED}.h5", "r") as handle:
        boxes, index = handle["boxes"][()], handle["designed"][()]
        after = handle["clean"][()]
    estimates = [
        {
            "x": round(float(box[0]), 4),
            "y": round(float(box[2]), 4),
            "before": float(before[n]) if n >= 0 else None,
            "after": float(time),
        }
        for box, n, time in zip(boxes, index, after, strict=True)
    ]
    return unrun(estimates, {(s["x"], s["y"]) for s in full})


def compute() -> dict:
    """Every number this script holds."""
    full = full_values()
    return {"changes": change_values(), "full": full, "unrun": unrun_values(full)}


# ---------------------------------------------------------------------------
# The predictions


def predictions(path: Path, kind: str) -> dict[str, list[str]]:
    """A predictions file's rows by number, from its own tables; ``kind`` the letters they start with.

    Raises
    ------
    ValueError
        If a number is given twice.
    """
    rows: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not re.match(rf"\| [{kind}]\d+ \|", line):
            continue
        number, *cells = (c.strip() for c in line.strip("|\n ").split("|"))
        if number in rows:
            raise ValueError(f"{path.name}: {number} is given twice")
        rows[number] = cells
    return rows


def bounds(text: str) -> tuple[float, float]:
    """The two ends of a range as the predictions write it, a sign kept."""
    low, high = (float(n) for n in re.findall(r"[+-]?[0-9.]*[0-9]", text))
    return low, high


def verdict(value: float, text: str) -> str:
    """Whether a value is in a written range, its ends included; the value is not rounded first."""
    low, high = bounds(text)
    return "holds" if low <= value <= high else "MISSES"


def measured_full(full: list[dict]) -> dict[str, tuple[float, str]]:
    """What each prediction of the full runs names: its value and its words."""
    worst = {
        s["name"]: math.inf if s["full_after"] is None else s["full_after"]
        for s in full
    }

    def slowest(of: Callable[[dict], bool]) -> tuple[float, str]:
        spot = max((s for s in full if of(s)), key=lambda s: worst[s["name"]])
        time = worst[spot["name"]]
        return time, f"{seconds(finite(time))}, at ({spot['x']:g}, {spot['y']:g})"

    never = [s for s in full if s["designed"] and s["full_before"] is None]
    still = sum(s["full_after"] is None for s in never)
    calls = [s["called_right"] for s in full if s["called_right"] is not None]
    missed = sum(
        worst[s["name"]] > LATE
        and s["estimate_after"] is not None
        and s["estimate_after"] <= LATE
        for s in full
    )
    early = [
        s for s in full if s["full_before"] is not None and s["full_before"] <= LATE
    ]
    lost = max(early, key=lambda s: worst[s["name"]] - s["full_before"])
    loss = worst[lost["name"]] - lost["full_before"]
    return {
        "F1": (still, f"{still} of {len(never)}"),
        "F2": slowest(lambda s: near_bench(s["x"], s["y"])),
        "F3": (sum(calls), f"{sum(calls)} of {len(calls)}"),
        "F4": (missed, str(missed)),
        "F5": slowest(lambda s: "c" in s["groups"]),
        "F6": (loss, f"{loss:.1f} s, at ({lost['x']:g}, {lost['y']:g})"),
        "F7": slowest(lambda s: True),
    }


def full_prediction_rows(full: list[dict]) -> list[list[str]]:
    """The full runs' predictions, each beside what the runs gave."""
    rows = []
    measured = measured_full(full)
    for number, (quantity, centre, reach) in predictions(
        HERE / "predictions_full_runs.md", "F"
    ).items():
        value, words = measured[number]
        rows.append([number, quantity, centre, reach, words, verdict(value, reach)])
    return rows


def held_out_prediction_rows(values: dict) -> list[list[str]]:
    """The held-out shares' predictions, each beside its mean over the parts."""
    path, rows = HERE / "predictions_held_out.md", []
    for number, cells in predictions(path, "HD").items():
        if number.startswith("H"):
            room, count, layout, _, centre, reach = cells
            mean = values["held_out"][count][room][layout]["mean"]
            what = f"{layout}, {count} sensors, {room}"
            got = f"{100.0 * mean:.2f}%"
        else:
            room, count, _, centre, reach = cells
            mean = values["held_out"][count][room]["gain"]["mean"]
            what = f"planned less normal, {count} sensors, {room}, points"
            got = f"{100.0 * mean:+.2f}"
        rows.append([number, what, centre, reach, got, verdict(100.0 * mean, reach)])
    return rows


# ---------------------------------------------------------------------------
# The tables


def change_table(changes: dict) -> str:
    """Each change beside the room as designed on the same spots."""
    rows = []
    for c in changes.values():
        now = c["after"]
        was = c.get("before")

        def pair(
            read: Callable[[dict], str], now: dict = now, was: dict | None = was
        ) -> str:
            return read(now) if was is None else f"{read(was)} to {read(now)}"

        rows.append(
            [
                c["words"],
                f"{c['outer']:,}" if "outer" in c else "",
                str(c["spots"]),
                pair(lambda r: str(r["never"])),
                pair(lambda r: str(r["late"])),
                pair(lambda r: seconds(r["median"]).removesuffix(" s")) + " s",
                "" if was is None else str(len(c["slower"])),
                pair(lambda r: percent(r["shares"]["planned"])),
                pair(lambda r: percent(r["shares"]["normal"])),
            ]
        )
    return table(
        [
            "Room (every figure but the iterations an estimate)",
            "Iterations to the stop",
            "Spots",
            "Never clean",
            "Over 120 s",
            "Median clean time",
            "Spots over 20 s slower",
            "Planned four, scored on the releases it was chosen on",
            "Normal four, scored on the releases it was chosen on",
        ],
        rows,
    )


def slower_table(changes: dict) -> str:
    """Every spot a change makes more than 20 s slower."""
    rows = [
        [
            c["words"],
            f"({s['x']:g}, {s['y']:g})",
            seconds(s["before"]),
            seconds(s["after"]),
        ]
        for c in changes.values()
        for s in c.get("slower", [])
    ]
    return table(
        ["Change", "Spot, m", "Estimate as designed", "Estimate with the change"], rows
    )


def group_table(full: list[dict]) -> str:
    """Each group of spots before and after, by the full runs and the estimate."""
    rows = []
    for name, words in GROUPS.items():
        spots = [s for s in full if name in s["groups"]]

        def cell(key: str, spots: list[dict] = spots) -> str:
            known = [s for s in spots if s["designed"] or "after" in key]
            if not known:
                return "no such spot"
            times = np.array([math.inf if s[key] is None else s[key] for s in known])
            return (
                f"{np.isinf(times).sum()}; {seconds(finite(dr.median(times)))}; "
                f"{seconds(finite(times.max()))}"
            )

        rows.append(
            [
                f"({name}) {words}",
                str(len(spots)),
                *(cell(k) for k in ("full_before", "full_after", "estimate_after")),
            ]
        )
    return table(
        [
            "Group",
            "Spots",
            "Full, as designed: not shown clean; median; slowest",
            "Full, bench raised",
            "Estimate, bench raised",
        ],
        rows,
    )


def spot_table(full: list[dict]) -> str:
    """Every spot that was run: full runs and estimates, before and after."""
    calls = {None: "", True: "right", False: "wrong"}
    rows = [
        [
            f"({s['x']:g}, {s['y']:g})",
            ", ".join(s["groups"]),
            *(
                seconds(s[k]) if s["designed"] or "after" in k else "-"
                for k in (
                    "full_before",
                    "full_after",
                    "estimate_before",
                    "estimate_after",
                )
            ),
            calls[s["called_right"]],
        ]
        for s in full
    ]
    return table(
        [
            "Spot, m",
            "Groups",
            "Full, as designed",
            "Full, bench raised",
            "Estimate, as designed",
            "Estimate, bench raised",
            "The estimate's call",
        ],
        rows,
    )


def unrun_table(values: dict) -> str:
    """What stands for the spots that were not run."""
    late = max(
        values["full"],
        key=lambda s: (
            math.inf
            if s["full_after"] is None
            else s["full_after"] - s["estimate_after"]
        ),
    )
    by = (
        math.inf
        if late["full_after"] is None
        else late["full_after"] - late["estimate_after"]
    )
    rest = values["unrun"]
    return table(
        ["The raised bench's room", ""],
        [
            ["Spots not run in full", str(rest["spots"])],
            ["The slowest of them, by the estimate", seconds(rest["slowest"])],
            [
                "The largest loss among them, by the estimate",
                f"{rest['largest_loss']:.1f} s",
            ],
            [
                f"The most a full run was later than the estimate, of the {len(values['full'])} run",
                f"{by:.1f} s, at ({late['x']:g}, {late['y']:g})",
            ],
        ],
    )


def held_out_table(values: dict) -> str:
    """Both layouts on releases kept out of their choice, then on those they were chosen on."""
    rows = []

    def spread(s: dict, read: Callable[[float], str]) -> str:
        low, high = read(s["lowest"]), read(s["highest"])
        return f"{read(s['mean'])} ({100.0 * s['sd']:.1f}; {low} to {high})"

    for count, rooms in values["held_out"].items():
        for room, r in rooms.items():
            own = values["in_sample"][count][room]
            rows.append(
                [
                    ROOMS[room],
                    count,
                    spread(r["planned"], percent),
                    spread(r["normal"], percent),
                    spread(r["gain"], lambda g: f"{100.0 * g:+.1f}"),
                    f"{r['planned_ahead']} of {values['parts']}",
                    f"{percent(own['planned'])}, {percent(own['normal'])}",
                ]
            )
    return table(
        [
            "Room",
            "Sensors",
            "Planned layout, releases kept out: mean (sd; range)",
            "Normal layout, releases kept out",
            "Planned less normal, points",
            "Parts where the planned one leads",
            "Planned, normal: scored on the releases they were chosen on",
        ],
        rows,
    )


def render(values: dict, held: dict) -> dict[str, str]:
    """Each table of the report, by its marker's name."""
    head = ["#", "Quantity", "Predicted", "Range", "Measured", "Verdict"]
    return {
        "changes": change_table(values["changes"]),
        "slower": slower_table(values["changes"]),
        "groups": group_table(values["full"]),
        "unrun": unrun_table(values),
        "predictions full": table(head, full_prediction_rows(values["full"])),
        "held out": held_out_table(held),
        "predictions held out": table(head, held_out_prediction_rows(held)),
        "spots": spot_table(values["full"]),
    }


def main(argv: list[str]) -> int:
    """Write the numbers and the tables, or check them; the exit status."""
    if "--render" in argv:
        values = json.loads(VALUES.read_text(encoding="utf-8"))
    else:
        values = compute()
    text = json.dumps(values, indent=1) + "\n"
    held = json.loads(ho.VALUES.read_text(encoding="utf-8"))
    report = t124.with_tables(REPORT.read_text(encoding="utf-8"), render(values, held))
    if "--check" in argv:
        stale = [
            path.name
            for path, content in ((VALUES, text), (REPORT, report))
            if not path.is_file() or path.read_text(encoding="utf-8") != content
        ]
        print(f"stale: {', '.join(stale)}" if stale else "current")
        return int(bool(stale))
    VALUES.write_text(text, encoding="utf-8", newline="\n")
    REPORT.write_text(report, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

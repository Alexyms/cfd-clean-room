"""The tables of docs/reports/planned_failures.md, from the estimates and the full batches (prompt 126).

    python docs/reports/probe126/tables126.py            # writes states.json and the tables
    python docs/reports/probe126/tables126.py --check    # exit 1 if either is stale
    python docs/reports/probe126/tables126.py --render   # the tables again, from states.json

``states.json`` holds every number: from the estimates ``scripts/room_states.py``
wrote (``results/room_states/``, local) and the three rooms' release batches
(``results/decision/``, local). The report's tables sit between markers and are
written from it, so a test without the local files still checks the report
against the numbers.

Every layout is chosen among the places usable in the room as designed, on the
release spots all three batches share. A share from an estimate is an estimate;
only the table ``full`` holds shares of full batches.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import room_states as rs  # noqa: E402 -- follows sys.path
import site_data  # noqa: E402 -- follows sys.path
import site_figures as sf  # noqa: E402 -- follows sys.path

from src import decision_reference as dr  # noqa: E402 -- follows sys.path
from src import quick_estimate as qe  # noqa: E402 -- follows sys.path

HERE = Path(__file__).resolve().parent
VALUES = HERE / "states.json"
REPORT = ROOT / "docs" / "reports" / "planned_failures.md"
PREDICTIONS = HERE / "predictions.md"


def _tables124() -> ModuleType:
    """Prompt 124's tables script, for its table and marker writers."""
    path = HERE.parent / "probe124" / "tables124.py"
    spec = importlib.util.spec_from_file_location("tables124", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t124 = _tables124()

# Each full batch's room, and the state whose estimate stands beside it.
ROOMS = {"default": "vents_off", "designed": "normal", "failed": rs.FAILED}
# What the predictions name, and the layout of four whose share it is.
PREDICTED = {
    "Chosen over the planned states": "chosen",
    "Chosen for normal running": "normal",
}
TITLES = {
    "default": "Every machine vent off (the default room)",
    "designed": "Normal running (the room as designed)",
    "failed": "Returns 2 and 3 blocked, filters missing over x 3.4 to 4.8 m",
}


def predictions(path: Path = PREDICTIONS) -> list[tuple[str, str, str, list[float]]]:
    """The predictions as committed: number, state, layout, and centre, low and high.

    Read from the file's own table, so the ranges scored are the ones written
    before the flows were solved.

    Raises
    ------
    ValueError
        If a row is not one the script scores.
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| P"):
            continue
        number, state, layout, centre, reach = (
            c.strip() for c in line.split("|")[1:-1]
        )
        if layout not in PREDICTED:
            raise ValueError(f"{path.name}: {number} predicts {layout!r}")
        read = [float(n) / 100.0 for n in re.findall(r"[0-9.]+", f"{centre} {reach}")]
        if len(read) != 3 or not read[1] <= read[0] <= read[2]:
            raise ValueError(f"{path.name}: {number} is not a centre and its range")
        rows.append((number, state, PREDICTED[layout], read))
    return rows


def prediction_table(values: dict, count: str) -> str:
    """The held-back states' predictions, each beside its measured share."""
    states = {s["words"]: s for s in (values["states"] | values["unanswered"]).values()}
    words = {v: k for k, v in PREDICTED.items()}
    rows = []
    for number, state, layout, (centre, low, high) in predictions():
        shares = states[state].get("shares")
        share = None if shares is None else shares[count][layout]
        rows.append(
            [
                number,
                state,
                words[layout],
                f"{percent(centre)}, {percent(low)} to {percent(high)}",
                "no answer" if share is None else percent(share),
                "not scored"
                if share is None
                else ("holds" if low <= share <= high else "MISSES"),
            ]
        )
    return table(
        [
            "#",
            "State held back",
            f"Layout of {count}",
            "Predicted, and its range",
            "Estimated",
            "Verdict",
        ],
        rows,
    )


class Rooms:
    """The three full batches on one set of spots and usable places."""

    def __init__(self) -> None:
        room = site_data.ROOMS["designed"]
        self.designed = sf.room_records(room.records, room.batch, room.designed).records
        assert self.designed.point_usable is not None
        self.usable = np.flatnonzero(self.designed.point_usable)
        self.configured = np.flatnonzero(self.designed.point_configured)
        self.spots = self.designed.spot_centre
        self.full = {name: self._full(name) for name in ROOMS}

    def _full(self, name: str) -> qe.Estimate:
        """A full batch in the estimate's form, on the usable places then the configured."""
        room = site_data.ROOMS[name]
        records = sf.room_records(room.records, room.batch, room.designed).records
        points = sf.carried(
            self.designed, records, [*self.usable.tolist(), *self.configured.tolist()]
        )
        at = {
            (round(float(x), 6), round(float(y), 6)): n
            for n, (x, y) in enumerate(records.spot_centre)
        }
        spots = [at[round(float(x), 6), round(float(y), 6)] for x, y in self.spots]
        times = dr.detection_times(records, points, records.default_floor, sf.SIZE)
        return qe.Estimate(
            detected=np.isfinite(times)[spots],
            clean=dr.clean_times(records, sf.SIZE)[spots],
        )

    def estimated(self, record: rs.Record) -> qe.Estimate:
        """An estimate on the same places, in the same order."""
        points = np.concatenate([self.usable, self.configured])
        made = record.estimate
        return qe.Estimate(made.detected[:, points], made.clean)

    def position(self, place: int) -> list[float]:
        """A usable place's position, metres."""
        assert self.designed.point_centre is not None
        return [
            round(float(v), 4) for v in self.designed.point_centre[self.usable[place]]
        ]


def gate(rooms: Rooms, spec: qe.StatesSpec, out: Path) -> dict:
    """The gate's readings in each room, and those of the planted coarse grid."""
    values = {}
    many = rooms.usable.size
    configured = list(range(many, many + rooms.configured.size))
    pairs = [*((name, name, state) for name, state in ROOMS.items())]
    pairs.append((rs.COARSE, "designed", rs.COARSE))
    for name, room, state in pairs:
        full = rooms.full[room]
        made = rooms.estimated(rs.read(rs.record_path(out, state), spec))
        reading = qe.compare(
            qe.Estimate(full.detected[:, :many], full.clean),
            qe.Estimate(made.detected[:, :many], made.clean),
            spec.gate,
        )
        values[name] = {
            **dataclasses.asdict(reading),
            "configured_full": qe.share(full.detected, configured),
            "configured_estimate": qe.share(made.detected, configured),
        }
    return values


def layout_values(rooms: Rooms, choice: qe.Choice) -> dict:
    """A chosen layout for the numbers: its places' positions and its mean share."""
    return {
        "positions": [rooms.position(p) for p in choice.places],
        "mean": choice.share,
    }


def flow_seconds(record: rs.Record, capped: dict | None) -> float | None:
    """The time of a state's flow solve, seconds; None when a part of it was not timed.

    A continued flow's file times the continuation alone, so the time to the cap
    is added from the state's entry in ``capped.json``. That time is None there
    when an earlier call of ``scripts/room_states.py`` had taken the flow to the
    cap, and then the whole is not known.
    """
    if capped is None:
        return record.flow_seconds
    first = capped["seconds"]
    return None if first is None else record.flow_seconds + first


def compute(out: Path = rs.OUT) -> dict:
    """Every number of the report.

    Raises
    ------
    FileNotFoundError
        If a planned or held-back state has no estimate: a state without an
        answer is the report's to name, not this script's to leave out.
    """
    spec = qe.load_states(rs.STATES)
    rooms = Rooms()
    many = rooms.usable.size
    records: dict[str, rs.Record] = {}
    capped, unanswered = rs.read_capped(out), {}
    for state in spec.states:
        path = rs.record_path(out, state.name)
        if path.is_file():
            records[state.name] = rs.read(path, spec)
        elif state.name in capped and not capped[state.name]["settled"]:
            unanswered[state.name] = {
                "words": state.words,
                "group": state.group,
                **{key: capped[state.name][key] for key in ("outer", "fall")},
            }
        else:
            raise FileNotFoundError(f"{state.name} has no estimate in {out}")
    seen = {n: rooms.estimated(r).detected[:, :many] for n, r in records.items()}
    planned = [s.name for s in spec.group(qe.PLANNED) if s.name in records]
    values: dict = {
        "gate": gate(rooms, spec, out),
        "spots": len(rooms.spots),
        "places": int(many),
        "unanswered": unanswered,
        "states": {},
        "layouts": {},
        "full": {},
        "left_out": {},
        "pair": {},
    }
    over = [seen[n] for n in planned]
    weights = [spec.normal_weight if n == spec.normal else 1.0 for n in planned]
    layouts: dict[int, dict[str, qe.Choice]] = {}
    for count in spec.counts:
        layouts[count] = {
            "chosen": qe.choose(over, count),
            "normal": qe.choose([seen[spec.normal]], count),
            "weighted": qe.choose(over, count, weights),
        }
        values["layouts"][str(count)] = {
            name: layout_values(rooms, choice)
            for name, choice in layouts[count].items()
        }
    for state in spec.states:
        if state.name not in records:
            continue
        record, detected = records[state.name], seen[state.name]
        clean = record.estimate.clean
        values["states"][state.name] = {
            "words": state.words,
            "group": state.group,
            "outer": record.outer,
            "flow_seconds": flow_seconds(record, capped.get(state.name)),
            "estimate_seconds": record.matrix_seconds + record.march_seconds,
            "threads": record.threads,
            "median": t124.finite(dr.median(clean)),
            "not_clean": int(np.isinf(clean).sum()),
            "shares": {
                str(count): {
                    **{n: qe.share(detected, c.places) for n, c in by_name.items()},
                    "best": qe.choose([detected], count).share,
                }
                for count, by_name in layouts.items()
            },
        }
    for name in ROOMS:
        detected = rooms.full[name].detected[:, :many]
        values["full"][name] = {
            str(count): {
                **{n: qe.share(detected, c.places) for n, c in by_name.items()},
                "best": qe.choose([detected], count).share,
            }
            for count, by_name in layouts.items()
        }
    for name in planned:
        rest = [seen[n] for n in planned if n != name]
        if name == spec.normal:
            continue
        values["left_out"][name] = {
            str(count): {
                "without": qe.share(seen[name], qe.choose(rest, count).places),
                "with": qe.share(seen[name], by_name["chosen"].places),
                "normal": qe.share(seen[name], by_name["normal"].places),
            }
            for count, by_name in layouts.items()
        }
    # Two sensors, where every pair can be tried: the search's answer beside it.
    values["pair"] = {
        "search": qe.choose(over, 2).share,
        "every_pair": best_pair(over),
    }
    return values


def best_pair(states: list[np.ndarray]) -> float:
    """The largest mean share any two places detect over the states, from every pair."""
    total = np.zeros((states[0].shape[1],) * 2)
    for detected in states:
        counted = detected.astype(np.float64)
        alone = counted.sum(axis=0)
        both = counted.T @ counted
        total += (alone[:, None] + alone[None, :] - both) / len(detected)
    return float(total.max() / len(states))


percent, seconds, table = t124.percent, t124.seconds, t124.table


def points(share: float) -> str:
    """A difference of shares in points, signed, to a tenth."""
    return f"{100.0 * share:+.1f}"


def gate_table(values: dict, spec: qe.StatesSpec) -> str:
    """Table (a): each criterion, its limit and its reading in each room."""
    names = [*ROOMS, rs.COARSE]
    each = [values["gate"][n] for n in names]
    fails = [
        qe.GateReading(
            **{f.name: r[f.name] for f in dataclasses.fields(qe.GateReading)}
        ).fails(spec.gate)
        for r in each
    ]
    limits = spec.gate

    def marked(key: str, cells: list[str]) -> list[str]:
        return [
            f"{c} FAILS" if key in f else c for c, f in zip(cells, fails, strict=True)
        ]

    rows = [
        [
            "Place and release pairs that agree",
            f"at least {percent(limits.pairs_agree)}",
            *marked("pairs_agree", [f"{100 * r['pairs_agree']:.2f}%" for r in each]),
        ],
        [
            f"Layout share, estimate less full, mean over {limits.layouts} layouts, points",
            f"within {100 * limits.share_mean:g}",
            *marked("share_mean", [points(r["share_mean"]) for r in each]),
        ],
        [
            "The same, standard deviation, points",
            f"at most {100 * limits.share_sd:g}",
            *marked("share_sd", [f"{100 * r['share_sd']:.1f}" for r in each]),
        ],
        [
            "Median clean time, estimate for full",
            f"within {100 * limits.median:g}%",
            *marked(
                "median",
                [
                    f"{r['median_estimate']:.1f} for {r['median_full']:.1f} s"
                    for r in each
                ],
            ),
        ],
        [
            "Spots not shown clean, estimate for full",
            f"within {limits.not_clean}",
            *marked(
                "not_clean",
                [f"{r['not_clean_estimate']} for {r['not_clean_full']}" for r in each],
            ),
        ],
        [
            "Configured four, estimate for full (no limit)",
            "",
            *(
                f"{percent(r['configured_estimate'])} for {percent(r['configured_full'])}"
                for r in each
            ),
        ],
    ]
    head = [
        "Quantity",
        "Limit",
        "Default room",
        "As designed",
        "After two failures",
        "As designed, 160x60 (planted defect)",
    ]
    return table(head, rows)


def share_table(values: dict, group: str, count: str) -> str:
    """Table (b): one group's states, each with the three layouts' shares."""
    rows = []
    for state in values["states"].values():
        if state["group"] != group:
            continue
        s = state["shares"][count]
        rows.append(
            [
                state["words"],
                percent(s["chosen"]),
                percent(s["normal"]),
                points(s["chosen"] - s["normal"]),
                percent(s["best"]),
            ]
        )
    held = [
        s["shares"][count] for s in values["states"].values() if s["group"] == group
    ]
    if held:
        means = {k: sum(s[k] for s in held) / len(held) for k in held[0]}
        rows.append(
            [
                "**Mean**",
                percent(means["chosen"]),
                percent(means["normal"]),
                points(means["chosen"] - means["normal"]),
                percent(means["best"]),
            ]
        )
        rows.append(
            [
                "**Worst state**",
                *(percent(min(s[k] for s in held)) for k in ("chosen", "normal")),
                points(min(s["chosen"] for s in held) - min(s["normal"] for s in held)),
                percent(min(s["best"] for s in held)),
            ]
        )
    return table(
        [
            "State (shares are estimates)",
            "Chosen over the planned states",
            "Chosen for normal running",
            "Difference, points",
            "Best for that state alone",
        ],
        rows,
    )


def render(values: dict) -> dict[str, str]:
    """Each table of the report, by its marker's name."""
    spec = qe.load_states(rs.STATES)
    counts = [str(c) for c in spec.counts]
    out = {
        "gate": gate_table(values, spec),
        "predictions": prediction_table(values, counts[0]),
    }
    for count in counts:
        out[f"planned {count}"] = share_table(values, qe.PLANNED, count)
        out[f"held back {count}"] = share_table(values, qe.HELD_BACK, count)
    out["layouts"] = table(
        ["Layout", "Positions, metres along and up"],
        [
            [
                f"{count} sensors, {words}",
                "; ".join(
                    "({:.2f}, {:.2f})".format(*p)
                    for p in values["layouts"][count][name]["positions"]
                ),
            ]
            for count in counts
            for name, words in (
                ("chosen", "over the planned states"),
                ("normal", "for normal running"),
                ("weighted", f"normal running counted {spec.normal_weight:g} times"),
            )
        ],
    )
    out["full"] = table(
        [
            "Full batch",
            "Sensors",
            "Chosen over the planned states",
            "Chosen for normal running",
            "Difference, points",
            "Best on that batch",
        ],
        [
            [
                TITLES[name],
                count,
                percent(s["chosen"]),
                percent(s["normal"]),
                points(s["chosen"] - s["normal"]),
                percent(s["best"]),
            ]
            for count in counts
            for name, s in ((n, values["full"][n][count]) for n in ROOMS)
        ],
    )
    first = counts[0]
    out["left out"] = table(
        [
            f"Failure left out, {first} sensors (shares are estimates)",
            "Chosen without it",
            "Chosen with it",
            "Chosen for normal running",
            "Without it less normal, points",
        ],
        [
            [
                values["states"][name]["words"],
                percent(row[first]["without"]),
                percent(row[first]["with"]),
                percent(row[first]["normal"]),
                points(row[first]["without"] - row[first]["normal"]),
            ]
            for name, row in values["left_out"].items()
        ],
    )
    out["weights"] = table(
        [
            "State (shares are estimates)",
            *(
                f"{count} sensors, {words}"
                for count in counts
                for words in ("every state alike", f"normal x{spec.normal_weight:g}")
            ),
        ],
        [
            [
                state["words"],
                *(
                    percent(state["shares"][count][name])
                    for count in counts
                    for name in ("chosen", "weighted")
                ),
            ]
            for state in values["states"].values()
            if state["group"] == qe.PLANNED
        ],
    )
    out["times"] = table(
        [
            "State",
            "Outer iterations",
            "Flow, s",
            "Estimate, s",
            "Median clean time (estimate)",
            "Spots not shown clean (estimate)",
        ],
        [
            [
                state["words"],
                f"{state['outer']:,}",
                "not timed"
                if state["flow_seconds"] is None
                else f"{state['flow_seconds']:.0f}",
                f"{state['estimate_seconds']:.0f}",
                seconds(state["median"]),
                f"{state['not_clean']} of {values['spots']}",
            ]
            for state in values["states"].values()
        ],
    )
    out["unanswered"] = table(
        [
            "State",
            "Outer iterations",
            "Fall of the residual over the last of them, times",
            "Share",
        ],
        [
            [
                state["words"],
                f"{state['outer']:,}",
                f"{state['fall']:.1f}",
                "no answer",
            ]
            for state in values["unanswered"].values()
        ],
    )
    return out


def main(argv: list[str]) -> int:
    """Write the numbers and the tables, or check them; the exit status."""
    if "--render" in argv:
        values = json.loads(VALUES.read_text(encoding="utf-8"))
    else:
        values = compute()
    text = json.dumps(values, indent=1) + "\n"
    report = t124.with_tables(REPORT.read_text(encoding="utf-8"), render(values))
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

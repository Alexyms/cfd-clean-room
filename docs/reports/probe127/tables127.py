"""What one lost sensor costs, from the three rooms' full batches (prompt 127, section 2).

    python docs/reports/probe127/tables127.py            # writes lost_sensor.json and the tables
    python docs/reports/probe127/tables127.py --check    # exit 1 if any of them is stale
    python docs/reports/probe127/tables127.py --render   # the tables again, from the JSON
    python docs/reports/probe127/tables127.py --suites   # suites.json from this pass's test runs

The layout is the four sensors chosen for normal running (prompt 126), its
positions read from ``docs/reports/probe126/states.json``. Each sensor is taken
away in turn, the other three stay where they are, and the share of the releases
detected is read again in each room's release batch (``results/decision/``,
local), on the release spots all three rooms share. No share here is an estimate.

``lost_sensor.json`` holds every number. The table is written from it into
``tables127.md`` and, between its markers, into the Phase 7 report, so a test
without the local files still checks both against the numbers. ``suites.json``
does the same for the test runs, the validation rows and the coverage of this
pass (``results/builder127/``, local).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VALUES = HERE / "lost_sensor.json"
SUITES = HERE / "suites.json"
RUNS = ROOT / "results" / "builder127"
TABLES = HERE / "tables127.md"
REPORT = ROOT / "docs" / "reports" / "phase7_gate_report.md"
SENSORS = "4"
BY_THE_RULE = "error_estimate_and_continuity"
BACKENDS = {
    "reference": "Reference",
    "core": "Compiled core",
    "cuda": "Device",
}
# The JUnit records of each suite, by the name the report gives it.
SUITE_FILES = {
    "Windows": "windows_*.xml",
    "WSL2, without the device": "linux_[!c]*.xml",
    "WSL2, the device's": "linux_cuda.xml",
    "CTest, all but the device's": "ctest_core.xml",
    "CTest, the `cuda` label": "ctest_cuda.xml",
}
# docs/reports/probe108/tables108.md, R1's last row.
PHASE_6_COVERAGE = (8395, 8395, 2996, 2996, 19)


def _tables126() -> ModuleType:
    """Prompt 126's tables script, which reads the three batches on one set of spots."""
    path = HERE.parent / "probe126" / "tables126.py"
    spec = importlib.util.spec_from_file_location("tables126", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t126 = _tables126()
# The three rooms, in the order the table gives them, under plain names.
ROOMS = {
    "designed": "Room as designed",
    "default": "Every machine vent off",
    "failed": "After two failures",
}
HEADER = """# What one lost sensor costs

Written by `docs/reports/probe127/tables127.py` from `lost_sensor.json`; do not edit by hand.

The layout is the four sensors chosen for normal running (`docs/reports/planned_failures.md`).
Each sensor is taken away in turn and the other three stay. A share is the part of the simulated
releases that at least one sensor detects, in that room's full release batch, on the release
spots all three rooms share. Points lost are the four's share less the three's.

"""


def losses(detected: np.ndarray, layout: list[int]) -> dict:
    """The share a layout detects, and what is left of it without each of its sensors.

    Parameters
    ----------
    detected : np.ndarray
        [spots, places] bool: which place detects which release.
    layout : list of int
        The layout's places.

    Returns
    -------
    dict
        ``all``, the layout's share, and ``without``, one share per sensor in
        the layout's order, that sensor taken away and the others kept.
    """
    share = t126.qe.share
    return {
        "all": share(detected, layout),
        "without": [
            share(detected, layout[:n] + layout[n + 1 :]) for n in range(len(layout))
        ],
    }


def compute() -> dict:
    """Every number of the table, from the three batches.

    Raises
    ------
    ValueError
        If a position of the layout is not one usable place of the designed room.
    """
    states = json.loads(t126.VALUES.read_text(encoding="utf-8"))
    positions = states["layouts"][SENSORS]["normal"]["positions"]
    rooms = t126.Rooms()
    at = [rooms.position(p) for p in range(rooms.usable.size)]
    layout = []
    for position in positions:
        if at.count(position) != 1:
            raise ValueError(f"{position} is not one usable place")
        layout.append(at.index(position))
    return {
        "positions": positions,
        "spots": len(rooms.spots),
        "rooms": {name: losses(rooms.full[name].detected, layout) for name in ROOMS},
    }


def outcomes(paths: list[Path]) -> dict[str, str]:
    """Each test of some JUnit records and its outcome; a test in two records is refused."""
    found: dict[str, str] = {}
    for path in paths:
        for case in ET.parse(path).iter("testcase"):
            name = f"{case.get('classname')}::{case.get('name')}"
            if name in found:
                raise ValueError(f"{name} is in two records")
            kinds = [c.tag for c in case if c.tag in ("failure", "error", "skipped")]
            found[name] = kinds[0] if kinds else "passed"
    return found


def tiers(path: Path) -> dict[str, list[str]]:
    """The tests of each tier, from ``pytest --collect-only -q -m TIER`` one after another."""
    found: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("tier "):
            found[line.split()[1]] = []
        elif line.startswith("tests/") and "::" in line:
            file, _, rest = line.partition("::")
            test, bracket, case = rest.partition("[")
            *classes, name = test.split("::")
            module = file.removesuffix(".py").replace("/", ".")
            where = ".".join([module, *classes])
            found[next(reversed(found))].append(f"{where}::{name}{bracket}{case}")
    return found


def tally(got: list[str]) -> dict[str, int]:
    """How many of some outcomes are of each kind."""
    kinds = {"passed": "passed", "failed": "failure", "errors": "error"}
    counts = {word: got.count(kind) for word, kind in kinds.items()}
    return {"tests": len(got), **counts, "skipped": got.count("skipped")}


def row_of(path: Path) -> dict:
    """What the report states of one harness row, which each run of it repeats."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    answers = {(r["accuracy"]["value"], r["work"]["outer_iterations"]) for r in rows}
    if len(answers) != 1:
        raise ValueError(f"{path}: the row's runs differ: {sorted(answers)}")
    row = rows[0]
    return {
        "commit": row["git_commit"],
        "passed": row["accuracy"].get("passed"),
        "metric": row["accuracy"]["metric"],
        "value": row["accuracy"]["value"],
        "stop": row["outcome"]["stop_reason"],
        "outer": row["work"]["outer_iterations"],
        "minutes": row["time"]["wall_seconds"] / 60.0,
    }


def collect() -> dict:
    """The test runs, the validation rows and the coverage of this pass, from its records."""
    suites, folder = [], RUNS / "suites"
    for name, pattern in SUITE_FILES.items():
        paths = sorted(folder.glob(pattern))
        if paths:
            suites.append({"name": name, **tally(list(outcomes(paths).values()))})
    device = outcomes([folder / "linux_cuda.xml"])
    parity = [got for test, got in device.items() if "test_core_cuda_" in test]
    suites.append({"name": "Of the device's, its parity modules", **tally(parity)})
    by_tier = {}
    for system in ("linux", "windows"):
        got = outcomes(sorted(folder.glob(f"{system}_*.xml")))
        collected = tiers(folder / f"{system}.tiers")
        absent = [n for names in collected.values() for n in names if n not in got]
        if absent:
            raise ValueError(f"{system}: {len(absent)} not run, first {absent[0]}")
        by_tier[system] = {
            tier: tally([got[name] for name in names])
            for tier, names in collected.items()
        }
    rows = {}
    for path in sorted((RUNS / "rows").glob("*.jsonl")):
        backend, _, rest = path.stem.partition("_")
        case, _, method = rest.rpartition("_")
        rows.setdefault(f"{case} {method}", {})[backend] = row_of(path)
    covered = json.loads((folder / "combined.json").read_text(encoding="utf-8"))
    totals = covered["totals"]
    return {
        "commit": (folder / "linux.commit").read_text(encoding="utf-8").strip(),
        "suites": suites,
        "tiers": by_tier,
        "rows": rows,
        "coverage": {
            key: totals[key]
            for key in (
                "covered_lines",
                "num_statements",
                "covered_branches",
                "num_branches",
                "excluded_lines",
            )
        },
    }


def render_suites(record: dict) -> dict[str, str]:
    """The tables of this pass's runs, by their markers' names."""
    kinds = ("tests", "passed", "failed", "errors", "skipped")
    suites = [[s["name"], *(f"{s[k]:,}" for k in kinds)] for s in record["suites"]]
    by_tier = [
        [tier, system, *(f"{counts[k]:,}" for k in kinds)]
        for system, words in (("linux", "WSL2"), ("windows", "Windows"))
        for tier, counts in record["tiers"][system].items()
        for system in (words,)
    ]
    rows = []
    for name, backends in record["rows"].items():
        case, method = name.split(" ")
        cells = []
        for backend in BACKENDS:
            row = backends.get(backend)
            if row is None:
                cells.append("not run")
                continue
            verdict = {True: "PASS", False: "FAIL", None: "reported"}[row["passed"]]
            stop = "" if row["stop"] == BY_THE_RULE else f", {row['stop']}"
            cells.append(f"{verdict}, {row['value']:.6g}, {row['outer']:,}{stop}")
        metric = next(iter(backends.values()))["metric"]
        rows.append([f"VAL-{case[3:6]}", case, method, metric, *cells])
    c, was = record["coverage"], PHASE_6_COVERAGE
    cover = [
        [
            name,
            f"{lines:,} of {all_lines:,}",
            f"{100 * lines / all_lines:.2f}",
            f"{arms:,} of {all_arms:,}",
            f"{100 * arms / all_arms:.2f}",
            str(out),
        ]
        for name, lines, all_lines, arms, all_arms, out in (
            ("Phase 6's gate", *was),
            (
                "This branch",
                c["covered_lines"],
                c["num_statements"],
                c["covered_branches"],
                c["num_branches"],
                c["excluded_lines"],
            ),
        )
    ]
    table = t126.table
    return {
        "suites": table(
            ["Suite", "Tests", "Passed", "Failed", "Errors", "Skipped"], suites
        ),
        "tiers": table(
            ["Tier", "On", "Tests", "Passed", "Failed", "Errors", "Skipped"], by_tier
        ),
        "validation": table(
            ["ID", "Case", "Method", "Measure", *BACKENDS.values()], rows
        ),
        "coverage": table(
            [
                "Measurement",
                "Statements",
                "Per cent",
                "Branches",
                "Per cent",
                "Lines excluded",
            ],
            cover,
        ),
    }


def render(values: dict) -> dict[str, str]:
    """The table, by its marker's name."""
    rows = [
        [
            "None, all four working",
            *(t126.percent(values["rooms"][name]["all"]) for name in ROOMS),
        ]
    ]
    for n, (x, y) in enumerate(values["positions"]):
        cells = []
        for name in ROOMS:
            room = values["rooms"][name]
            left = room["without"][n]
            cells.append(
                f"{t126.percent(left)}, {100.0 * (room['all'] - left):.1f} lost"
            )
        rows.append([f"({x:.2f}, {y:.2f})", *cells])
    head = [
        "Sensor taken away, metres along and up",
        *(f"{words}, {values['spots']} releases" for words in ROOMS.values()),
    ]
    return {"lost sensor": t126.table(head, rows)}


def outputs(values: dict) -> dict[Path, str]:
    """Each file the script writes, and its text."""
    tables = render(values)
    report = dict(tables)
    if SUITES.is_file():
        report |= render_suites(json.loads(SUITES.read_text(encoding="utf-8")))
    return {
        VALUES: json.dumps(values, indent=1) + "\n",
        TABLES: HEADER + "\n\n".join(tables.values()) + "\n",
        REPORT: t126.t124.with_tables(REPORT.read_text(encoding="utf-8"), report),
    }


def main(argv: list[str]) -> int:
    """Write the numbers and the table, or check them; the exit status."""
    if "--suites" in argv:
        text = json.dumps(collect(), indent=1) + "\n"
        SUITES.write_text(text, encoding="utf-8", newline="\n")
    if "--render" in argv:
        values = json.loads(VALUES.read_text(encoding="utf-8"))
    else:
        values = compute()
    files = outputs(values)
    if "--check" in argv:
        stale = [
            path.name
            for path, text in files.items()
            if not path.is_file() or path.read_text(encoding="utf-8") != text
        ]
        print(f"stale: {', '.join(stale)}" if stale else "current")
        return int(bool(stale))
    for path, text in files.items():
        path.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

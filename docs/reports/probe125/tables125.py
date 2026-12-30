"""The tables of prompt 125's report, from the records in results/builder125/.

    python docs/reports/probe125/tables125.py           # write them into the report
    python docs/reports/probe125/tables125.py --check   # compare, write nothing

Every measured number in ``docs/reports/phase8_speed_probe.md`` stands in one of
these tables, between ``<!-- table NAME -->`` and ``<!-- end NAME -->``. The records
are the JSON lines the probe's programs write, one file for each part of
``queue125.sh``, and the device's clock log of the long run. A rate is the median of
its stretches.
"""

import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder125"
REPORT = ROOT / "docs" / "reports" / "phase8_speed_probe.md"

Record = dict

SIZES = {"160": "5 cm", "320": "2.5 cm", "480": "1.67 cm"}
SCHEMES = {"ab2": "Two-step", "rk3": "Three-stage"}
PRECISIONS = ("single", "double")

# The share of the largest stable Courant number the answer runs at (prompt 125,
# section 4d), the simulated time it is for, s, and the quantities carried.
SAFETY = 0.8
SIMULATED = 600.0
CARRIED = 3
# The limited scheme's bound on the Courant number of one of its passes (ADR-011 B).
CARRIED_BOUND = 0.5
# The tolerance section 4b chose, and the solver the solver table chose.
RTOL = "1e-4"

# The gate's thresholds (the report, "How the gate is scored").
LEAST_ORDER = 1.8
SINGLE_WITHIN = 0.10
MASS_LIMIT = 1.0e-4
LARGEST_CELL = 1.0e-3
# Growth over a Courant run (the report, "How the Courant limit is read").
ENERGY_GROWTH = 1.10
SPEED_GROWTH = 1.25


def load(part: str) -> list[Record]:
    """Read one part's records, all of them made at one commit."""
    path = RESULTS / f"{part}.jsonl"
    records = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    commits = {r["commit"] for r in records}
    if len(commits) != 1 or "" in commits:
        raise ValueError(f"{path.name}: records of the commits {sorted(commits)}")
    return records


def pick(records: list[Record], mode: str, **options: object) -> list[Record]:
    """Return the records of a mode whose options have these values."""
    return [
        r
        for r in records
        if r["mode"] == mode
        and all(r.get(f"option_{k}") == str(v) for k, v in options.items())
    ]


def one(records: list[Record], mode: str, **options: object) -> Record:
    """Return the only record that `pick` finds."""
    found = pick(records, mode, **options)
    if len(found) != 1:
        raise ValueError(f"{len(found)} records of {mode} {options}")
    return found[0]


def median(values: list[float]) -> float:
    """Return the median of a record's stretches."""
    return statistics.median(values)


def table(head: list[str], rows: list[list[str]]) -> str:
    """Return a Markdown table."""
    lines = [head, ["---"] * len(head), *rows]
    return "".join("| " + " | ".join(line) + " |\n" for line in lines)


def sci(value: float | None) -> str:
    """Return a number in scientific form, or "not finite" for a record's null."""
    return "not finite" if value is None else f"{value:.1e}"


def ms(seconds: float) -> str:
    """Return a time in milliseconds to three figures."""
    value = 1e3 * seconds
    return f"{value:.0f}" if value >= 100 else f"{value:.3g}"


def orders(errors: list[float | None]) -> list[float]:
    """Return the observed order of each halving of the cell size."""
    return [
        math.log2(a / b) if a and b else float("nan")
        for a, b in zip(errors, errors[1:], strict=False)
    ]


def flow_errors(records: list[Record], scheme: str, precision: str) -> dict:
    """Return the errors over 32, 64 and 128 cells, by check and orientation."""
    errors = {}
    for o in (0, 1, 2):
        errors[f"a, orientation {o}"] = [
            one(
                records,
                "vortex",
                cells=n,
                orientation=o,
                scheme=scheme,
                precision=precision,
            )["error_rms"]
            for n in (32, 64, 128)
        ]
    errors["b"] = [
        one(records, "advection", cells=n, scheme=scheme, precision=precision)[
            "error_rms"
        ]
        for n in (32, 64, 128)
    ]
    return errors


def flow_holds(errors: list[float], reference: list[float] | None = None) -> bool:
    """Whether a flow check holds; `reference` is double's errors for single's."""
    if reference is None:
        return all(p >= LEAST_ORDER for p in orders(errors))
    return orders(errors)[0] >= LEAST_ORDER and all(
        abs(e / r - 1.0) <= SINGLE_WITHIN
        for e, r in zip(errors[:2], reference[:2], strict=True)
    )


def mass_holds(record: Record) -> bool:
    """Whether check d holds of a room's record."""
    summed = record["summed_imbalance_over_supply"]
    if summed is None:
        return False
    return (
        summed <= MASS_LIMIT
        and abs(record["supplied_less_leaving_over_supply"]) <= MASS_LIMIT
        and record["largest_imbalance_over_supply"] / cell_share(record) <= LARGEST_CELL
    )


def cell_share(record: Record) -> float:
    """Return the share of the supply that enters by one ceiling cell."""
    return 1.0 / (record["grid"][0] * record["grid"][1])


def yes(holds: bool) -> str:
    """Return a verdict's word."""
    return "holds" if holds else "**fails**"

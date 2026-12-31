"""The tables of prompt 125's report, from the records in results/builder125/.

    python docs/reports/probe125/tables125.py           # write them into the report
    python docs/reports/probe125/tables125.py --check   # compare, write nothing
    python docs/reports/probe125/tables125.py --setting NAME ...   # for queue125.sh

A setting is a value that one part's records choose for the parts after it:
``tolerance``, ``courant CELLS SCHEME``, ``solver`` or ``scheme``.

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
from itertools import pairwise, product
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
# The two pressure solvers, and the sweeps on each side of a coarser level that the
# program is fixed at.
SOLVERS = {"cg": "Conjugate gradients", "mg": "Multigrid alone"}
SWEEPS = 2
# The tolerances tried, loosest first, and the share of the mass limit the chosen
# one may leave (the report, "How it is scored").
TOLERANCES = ("1e-3", "1e-4", "1e-6")
MASS_MARGIN = 0.1

# The Courant number at which central differences with the three-stage scheme stop
# being stable in a uniform flow, where every cell has the largest speed: sqrt(3).
UNIFORM_LIMIT = math.sqrt(3.0)
# The memory rate prediction P1 was made with, bytes per s.
PREDICTED_RATE = 230.0e9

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
    return [math.log2(a / b) if a and b else float("nan") for a, b in pairwise(errors)]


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


def grown(record: Record) -> bool:
    """Whether the flow of a Courant run grew."""
    if record["blown_up"]:
        return True
    return (
        record["energy_by_quarter"][-1] > ENERGY_GROWTH * record["start_energy"]
        or record["speed_sum_by_quarter"][-1] > SPEED_GROWTH * record["start_speed_sum"]
    )


def courant_limit(records: list[Record], cells: str, scheme: str) -> float:
    """Return a scheme's largest Courant number with no growth, single precision.

    The limit is below every tried number at which the flow grew.
    """
    runs = pick(records, "courant", cells=cells, scheme=scheme, precision="single")
    tried = sorted((float(r["option_courant"]), grown(r)) for r in runs)
    worst = min((c for c, grew in tried if grew), default=math.inf)
    return max(c for c, _ in tried if c < worst)


def chosen_tolerance(records: list[Record]) -> str:
    """Return the loosest tolerance that keeps the margin in every run of it."""
    for rtol in TOLERANCES:
        left = [
            r["summed_imbalance_over_supply"]
            for r in pick(records, "tolerance", rtol=rtol)
        ]
        if left and all(x is not None and x <= MASS_MARGIN * MASS_LIMIT for x in left):
            return rtol
    raise ValueError("no tolerance keeps the margin")


def chosen_courant(records: list[Record], cells: str, scheme: str) -> float:
    """Return the Courant number a size and scheme are timed at.

    The largest grid takes the lower of the two smaller grids' limits: finding its
    own would cost more device time than the rest of the section.
    """
    sizes = ("160", "320") if cells == "480" else (cells,)
    return SAFETY * min(courant_limit(records, size, scheme) for size in sizes)


def chosen_solver(records: list[Record]) -> str:
    """Return the faster solver: the lower product of its times at the three sizes."""
    return min(
        SOLVERS,
        key=lambda solver: math.prod(
            one(records, "tolerance", cells=n, solver=solver, sweeps=SWEEPS)[
                "pressure_seconds_per_step"
            ]
            for n in SIZES
        ),
    )


def chosen_scheme(times: list[Record]) -> str:
    """Return the scheme with fewer hours at 2.5 cm, single, three carried."""
    return min(
        SCHEMES,
        key=lambda scheme: answer(
            one(times, "time", cells="320", precision="single", scheme=scheme)
        )["carried_hours"],
    )


def setting(name: str, *of: str) -> str:
    """Return one of the values `queue125.sh` asks for."""
    if name == "tolerance":
        return chosen_tolerance(load("tolerance"))
    if name == "courant":
        return f"{chosen_courant(load('courant'), *of):.4g}"
    if name == "solver":
        return chosen_solver(load("solver"))
    if name == "scheme":
        return chosen_scheme(load("time"))
    raise ValueError(f"no setting {name}")


def parts_of(record: Record) -> dict[str, float]:
    """Return a timing record's medians, s, by part of a step."""
    names = ("momentum", "eddy", "pressure", "correction")
    return {name: median(record[f"{name}_seconds"]) for name in names}


def passes_of(record: Record) -> int:
    """Return the passes the limited scheme needs in one step of a timing run."""
    return math.ceil(float(record["option_courant"]) / CARRIED_BOUND - 1e-9)


def answer(record: Record) -> dict[str, float]:
    """Return section 4d's numbers for one size, precision and scheme."""
    steps = SIMULATED / record["dt"]
    flow = median(record["step_seconds"])
    carried = passes_of(record) * median(record["carried_pass_seconds"])
    return {
        "steps": steps,
        "flow_hours": steps * flow / 3600.0,
        "carried_hours": steps * (flow + CARRIED * carried) / 3600.0,
    }


def clock_log(path: Path) -> list[tuple[float, float, float, float]]:
    """Return the long run's samples: date, s; clock, MHz; power, W; heat, C."""
    samples = []
    for line in path.read_text("utf-8").splitlines():
        fields = [f.strip() for f in line.split(",")]
        stamp = datetime.strptime(fields[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
        clock, power, heat = (float(f.split()[0]) for f in fields[1:4])
        samples.append((stamp, clock, power, heat))
    return samples


def gate_tables(
    gate: list[Record], alone: list[Record], times: list[Record]
) -> dict[str, str]:
    """Return the gate's tables."""
    rows, floor, pressure, carried = [], [], [], []
    for precision in PRECISIONS[::-1]:
        for scheme, name in SCHEMES.items():
            errors = flow_errors(gate, scheme, precision)
            double = flow_errors(gate, scheme, "double")
            for check, e in errors.items():
                reference = double[check] if precision == "single" else None
                rows.append(
                    [
                        check,
                        name,
                        precision,
                        *(sci(x) for x in e),
                        ", ".join(f"{p:.2f}" for p in orders(e)),
                        yes(flow_holds(e, reference)),
                    ]
                )
    floor_errors = [
        one(
            gate,
            "vortex",
            cells=n,
            orientation=0,
            scheme="ab2",
            precision="single",
        )["error_rms"]
        for n in (32, 64, 128, 256, 512)
    ]
    for n, e, p in zip(
        (32, 64, 128, 256, 512),
        floor_errors,
        [None, *orders(floor_errors)],
        strict=True,
    ):
        floor.append([str(n), sci(e), "" if p is None else f"{p:.2f}"])
    asked = product(SOLVERS, SIZES, PRECISIONS, ("1e-4", "1e-6"))
    for solver, cells, precision, rtol in asked:
        r = one(
            gate if solver == "cg" else alone,
            "pressure",
            cells=cells,
            precision=precision,
            rtol=rtol,
        )
        scored = precision == "double" or rtol == "1e-4"
        pressure.append(
            [
                SOLVERS[solver],
                SIZES[cells],
                precision,
                rtol,
                str(r["cycles"]),
                sci(r["residual_in_solve"]),
                sci(r["residual_of_answer"]),
                sci(r["error_rms"]),
                yes(r["residual_of_answer"] <= float(rtol)) if scored else "not scored",
            ]
        )
    for precision in PRECISIONS:
        runs = [
            one(gate, "carried", cells=n, precision=precision) for n in (32, 64, 128)
        ]
        errors = [r["error_rms"] for r in runs]
        carried.append(
            [
                precision,
                *(sci(e) for e in errors),
                ", ".join(f"{p:.2f}" for p in orders(errors)),
                sci(max(abs(r["total_change"]) for r in runs)),
                f"{min(r['least'] for r in runs):.4f} to "
                f"{max(r['most'] for r in runs):.4f}",
            ]
        )
    time_order = []
    for scheme, name in SCHEMES.items():
        d = one(gate, "time", scheme=scheme)["differences"]
        time_order.append([name, sci(d[0]), sci(d[1]), f"{math.log2(d[0] / d[1]):.2f}"])
    mass = [
        [
            SIZES[r["option_cells"]],
            r["option_precision"],
            SCHEMES[r["option_scheme"]],
            sci(r["largest_imbalance_over_supply"]),
            sci(r["largest_imbalance_over_supply"] / cell_share(r)),
            sci(r["summed_imbalance_over_supply"]),
            sci(r["supplied_less_leaving_over_supply"]),
            yes(mass_holds(r)),
        ]
        for r in times
    ]
    return {
        "gate_flow": table(
            [
                "Check",
                "Scheme",
                "Precision",
                "32 cells",
                "64",
                "128",
                "Orders",
                "Verdict",
            ],
            rows,
        ),
        "gate_floor": table(["Cells a side", "Error", "Order"], floor),
        "gate_pressure": table(
            [
                "Solver",
                "Cell",
                "Precision",
                "Asked",
                "Cycles",
                "Residual, in the solve",
                "Residual, of the answer",
                "Error",
                "Verdict",
            ],
            pressure,
        ),
        "gate_mass": table(
            [
                "Cell",
                "Precision",
                "Scheme",
                "Worst cell, of the supply",
                "Worst cell, of one ceiling cell's supply",
                "Summed, of the supply",
                "Supplied less leaving, of the supply",
                "Verdict",
            ],
            mass,
        ),
        "gate_time": table(
            ["Scheme", "Step against half", "Half against quarter", "Order"], time_order
        ),
        "gate_carried": table(
            [
                "Precision",
                "32 cells",
                "64",
                "128",
                "Orders",
                "Change of the total",
                "Range",
            ],
            carried,
        ),
    }


def fault_table(faults: list[Record]) -> str:
    """Return which check fails for each planted fault."""
    names = {
        "1": "Advection times 0.9",
        "2": "Viscosity times 0.9",
        "3": "No pressure gradient in direction 1",
    }
    rows = []
    for fault, name in names.items():
        mine = [r for r in faults if r["option_fault"] == fault]
        errors = flow_errors(mine, "ab2", "double")
        a = [e for check, e in errors.items() if check != "b"]
        c = one(mine, "pressure", cells=160)
        d = one(mine, "tolerance", cells=160)
        cells = [
            f"{yes(all(flow_holds(e) for e in a))} "
            f"({min(min(orders(e)) for e in a):.2f})",
            f"{yes(flow_holds(errors['b']))} ({min(orders(errors['b'])):.2f})",
            yes(c["residual_of_answer"] <= float(c["option_rtol"])),
            yes(mass_holds(d)),
        ]
        rows.append([name, *cells])
    return table(
        ["Planted fault", "a (least order)", "b (least order)", "c", "d"], rows
    )


def work_tables(records: dict[str, list[Record]]) -> dict[str, str]:
    """Return the tables of the pressure solve's work and the Courant runs."""
    solver, tolerance, courant = [], [], []
    for cells, size in SIZES.items():
        for name, label in SOLVERS.items():
            row = [size, label]
            for sweeps in (1, 2, 3):
                r = one(
                    records["solver"],
                    "tolerance",
                    cells=cells,
                    solver=name,
                    sweeps=sweeps,
                )
                row.append(
                    f"{r['cycles_per_step']:.1f}, {ms(r['pressure_seconds_per_step'])}"
                )
            solver.append(row)
        for precision in PRECISIONS:
            for rtol in ("1e-3", "1e-4", "1e-6"):
                r = one(
                    records["tolerance"],
                    "tolerance",
                    cells=cells,
                    precision=precision,
                    rtol=rtol,
                )
                tolerance.append(
                    [
                        size,
                        precision,
                        rtol,
                        f"{r['cycles_per_step']:.1f}",
                        str(r["most_cycles_in_a_solve"]),
                        sci(r["largest_imbalance_worst"]),
                        sci(r["largest_imbalance_worst"] / cell_share(r)),
                        sci(r["summed_imbalance_worst"]),
                    ]
                )
    for r in records["courant"]:
        blown = bool(r["blown_up"])
        courant.append(
            [
                SIZES[r["option_cells"]],
                r["option_precision"],
                SCHEMES[r["option_scheme"]],
                r["option_courant"],
                f"{r['steps']:,}",
                ""
                if blown
                else f"{r['energy_by_quarter'][-1] / r['start_energy']:.3f}",
                ""
                if blown
                else f"{r['speed_sum_by_quarter'][-1] / r['start_speed_sum']:.2f}",
                "" if blown else f"{r['mean_courant']:.2f}",
                "blew up" if blown else "grew" if grown(r) else "steady",
            ]
        )
    return {
        "solver": table(
            ["Cell", "Solver", "1 sweep: cycles, ms", "2 sweeps", "3 sweeps"], solver
        ),
        "tolerance": table(
            [
                "Cell",
                "Precision",
                "Tolerance",
                "Cycles a step",
                "Most in a solve",
                "Worst cell, of the supply",
                "Worst cell, of one ceiling cell's supply",
                "Summed, of the supply",
            ],
            tolerance,
        ),
        "courant": table(
            [
                "Cell",
                "Precision",
                "Scheme",
                "Courant number asked",
                "Steps",
                "Energy, end over start",
                "Largest speed, end over start",
                "Courant number, mean of the run",
                "The flow",
            ],
            courant,
        ),
    }


def time_tables(times: list[Record]) -> dict[str, str]:
    """Return the tables of a step's time and of section 4d's answer."""
    steps, hours, memory = [], [], []
    for r in times:
        whole = median(r["step_seconds"])
        part = parts_of(r)
        size = SIZES[r["option_cells"]]
        name, precision = SCHEMES[r["option_scheme"]], r["option_precision"]
        spread = (max(r["step_seconds"]) - min(r["step_seconds"])) / whole
        steps.append(
            [
                size,
                precision,
                name,
                ms(whole),
                f"{100 * spread:.0f}%",
                ms(part["momentum"]),
                ms(part["eddy"]),
                ms(part["pressure"]),
                ms(part["correction"]),
                f"{100 * part['pressure'] / sum(part.values()):.0f}%",
                f"{median(r['cycles_per_step']):.0f}",
                ms(median(r["carried_pass_seconds"])),
            ]
        )
        a = answer(r)
        hours.append(
            [
                size,
                precision,
                name,
                f"{float(r['option_courant']):.2f}",
                f"{1e3 * r['dt']:.2f}",
                f"{a['steps']:,.0f}",
                str(passes_of(r)),
                f"{a['flow_hours']:.2f}",
                f"{a['carried_hours']:.2f}",
            ]
        )
        if r["option_scheme"] == "ab2":
            cells = math.prod(r["grid"])
            memory.append(
                [
                    size,
                    precision,
                    " x ".join(str(n) for n in r["grid"]),
                    f"{cells:,}",
                    f"{r['bytes_per_cell']:.0f}",
                    f"{r['bytes_per_cell'] * cells / 2**30:.2f}",
                    f"{r['free_bytes_at_start'] / 2**30:.2f}",
                ]
            )
    return {
        "steps": table(
            [
                "Cell",
                "Precision",
                "Scheme",
                "Step, ms",
                "Spread",
                "Advection and viscosity",
                "Eddy viscosity",
                "Pressure",
                "Correction",
                "Pressure's share",
                "Cycles",
                "Carried quantity, one pass",
            ],
            steps,
        ),
        "answer": table(
            [
                "Cell",
                "Precision",
                "Scheme",
                "Courant number",
                "Time step, ms",
                "Steps",
                "Passes a step for each carried quantity",
                "Hours, flow alone",
                "Hours, with three carried quantities",
            ],
            hours,
        ),
        "memory": table(
            [
                "Cell",
                "Precision",
                "Grid",
                "Cells",
                "Bytes per cell",
                "Held, GiB",
                "Free at the start, GiB",
            ],
            memory,
        ),
    }


def long_tables(run: Record, samples: list[tuple]) -> dict[str, str]:
    """Return the long run's rate and the device's clock through it."""
    rows = []
    dates, ends = run["window_date"], run["window_end"]
    begun = dates[0]
    for first in range(0, math.ceil(ends[-1] / 60.0), 2):
        windows = [
            m for m, d in enumerate(dates) if first <= (d - begun) / 60.0 < first + 2
        ]
        inside = [s for s in samples if first <= (s[0] - begun) / 60.0 < first + 2]
        if not windows or not inside:
            continue
        rows.append(
            [
                f"{first} to {first + 2}",
                ms(median([run["window_step_seconds"][m] for m in windows])),
                ms(max(run["window_step_seconds"][m] for m in windows)),
                f"{median([s[1] for s in inside]):.0f}",
                f"{min(s[1] for s in inside):.0f}",
                f"{median([s[2] for s in inside]):.0f}",
                f"{min(s[2] for s in inside):.0f}",
                f"{max(s[3] for s in inside):.0f}",
                f"{median([run['window_speed_sum'][m] for m in windows]):.2f}",
            ]
        )
    rate = run["window_step_seconds"]
    whole = [
        [
            f"{run['wall_seconds'] / 60:.1f}",
            f"{run['steps']:,.0f}",
            f"{run['simulated_seconds']:.0f}",
            f"{ms(run['wall_seconds'] / run['steps'])}",
            f"{100 * (max(rate) / min(rate) - 1):.0f}%",
            f"{SIMULATED / run['simulated_seconds'] * run['wall_seconds'] / 3600:.2f}",
        ]
    ]
    return {
        "long": table(
            [
                "Minutes",
                "Step, ms, median",
                "Slowest 15 s",
                "Clock, MHz, median",
                "Clock, lowest",
                "Power, W, median",
                "Power, lowest",
                "Hottest, C",
                "Largest speed, m/s",
            ],
            rows,
        ),
        "long_whole": table(
            [
                "Minutes",
                "Steps",
                "Simulated, s",
                "Step, ms, over the run",
                "Slowest window over fastest",
                "Hours for ten simulated minutes at this rate",
            ],
            whole,
        ),
    }


def block_table(blocks: list[Record]) -> str:
    """Return the cubes' times beside the one grid's."""
    rows = []
    for r in blocks:
        difference = max(r["largest_difference_u_v_w_x"])
        for name, label in (
            ("momentum", "Advection and viscosity"),
            ("sweep", "Pressure sweep"),
        ):
            grid = median(r[f"grid_{name}_seconds"])
            cube = median(r[f"cube_{name}_seconds"])
            copies = median(r[f"cube_{name}_copy_seconds"])
            rows.append(
                [
                    r["option_side"],
                    r["option_border"],
                    label,
                    ms(grid),
                    ms(cube),
                    ms(copies),
                    f"{100 * (cube / grid - 1):.0f}%",
                    f"{r['values_per_cell']:.2f}",
                    f"{difference:g}",
                ]
            )
    return table(
        [
            "Cube",
            "Border",
            "Pass",
            "One grid, ms",
            "Cubes, ms",
            "Of it copies alone",
            "Cost of cubes",
            "Values held per cell",
            "Largest difference",
        ],
        rows,
    )


def prediction_table(times: list[Record], blocks: list[Record]) -> str:
    """Return the predictions beside what was measured."""

    def at(precision: str, scheme: str) -> Record:
        return next(
            r
            for r in times
            if r["option_cells"] == "320"
            and r["option_precision"] == precision
            and r["option_scheme"] == scheme
        )

    single, double = at("single", "ab2"), at("double", "ab2")
    step = median(single["step_seconds"])
    part = parts_of(single)
    share = part["pressure"] / sum(part.values())
    ratio = median(double["step_seconds"]) / step
    best = min(answer(at("single", s))["flow_hours"] for s in SCHEMES)
    costs = {
        side: [
            r[f"{name}_ratio"] - 1.0
            for r in blocks
            if r["option_side"] == side and r["option_border"] == "1"
            for name in ("momentum", "sweep")
        ]
        for side in ("40", "16")
    }

    def verdict(holds: bool) -> str:
        return "held" if holds else "**missed**"

    cost_text = {
        side: " and ".join(f"{100 * c:.0f}%" for c in costs[side]) for side in costs
    }
    return table(
        ["", "Predicted", "Measured", "Score"],
        [
            [
                "P1",
                "0.05 to 0.25 s a step",
                f"{step:.3f} s",
                verdict(0.05 <= step <= 0.25),
            ],
            [
                "P2",
                "Pressure over half",
                f"{100 * share:.0f}%",
                verdict(share > 0.5),
            ],
            [
                "P3",
                "Single 2 to 4 times faster",
                f"{ratio:.2f} times",
                verdict(2.0 <= ratio <= 4.0),
            ],
            [
                "P4",
                "1 to 3 hours",
                f"{best:.2f} hours",
                verdict(1.0 <= best <= 3.0),
            ],
            [
                "P5",
                "Cubes of 40 under 30%, cubes of 16 more",
                f"40: {cost_text['40']}; 16: {cost_text['16']}",
                verdict(
                    max(costs["40"]) < 0.30 and min(costs["16"]) > max(costs["40"])
                ),
            ],
        ],
    )


def limit_table(courant: list[Record]) -> str:
    """Return each scheme's Courant limit and the next number tried above it."""
    rows = []
    for cells in ("160", "320"):
        for scheme, name in SCHEMES.items():
            limit = courant_limit(courant, cells, scheme)
            runs = pick(
                courant, "courant", cells=cells, scheme=scheme, precision="single"
            )
            above = [c for r in runs if (c := float(r["option_courant"])) > limit]
            rows.append(
                [
                    SIZES[cells],
                    name,
                    f"{limit:g}",
                    f"{min(above):g}" if above else "none",
                    f"{SAFETY * limit:.2f}",
                ]
            )
    head = ["Cell", "Scheme", "Largest without growth", "Grew at", "Timed at"]
    return table(head, rows)


def moved_table(times: list[Record]) -> str:
    """Return the bytes a step can move at the rate prediction P1 assumed."""
    r = one(times, "time", cells="320", precision="single", scheme="ab2")
    step, part = median(r["step_seconds"]), parts_of(r)
    cells = math.prod(r["grid"])
    rows = [
        [name, ms(seconds), f"{seconds * PREDICTED_RATE / cells:,.0f}"]
        for name, seconds in (("The step", step), ("Its pressure", part["pressure"]))
    ]
    return table(["2.5 cm, single, two-step", "ms", "Bytes per cell"], rows)


def busy_table(first: list[Record], again: list[Record]) -> str:
    """Return the pressure's time while other programs used the processor, and after."""
    rows = []
    for cells, size in SIZES.items():
        for solver, name in SOLVERS.items():
            busy, quiet = (
                one(records, "tolerance", cells=cells, solver=solver, sweeps=SWEEPS)[
                    "pressure_seconds_per_step"
                ]
                for records in (first, again)
            )
            rows.append([size, name, ms(busy), ms(quiet), f"{busy / quiet:.2f}"])
    return table(["Cell", "Solver", "Busy, ms", "Quiet, ms", "Ratio"], rows)


def margin_table(times: list[Record], first: list[Record], again: list[Record]) -> str:
    """Return the hours the decision is read from, and the same made worse."""
    slow = max(
        one(first, "tolerance", cells=n, solver=s, sweeps=SWEEPS)[
            "pressure_seconds_per_step"
        ]
        / one(again, "tolerance", cells=n, solver=s, sweeps=SWEEPS)[
            "pressure_seconds_per_step"
        ]
        for n in SIZES
        for s in SOLVERS
    )
    held = SAFETY * UNIFORM_LIMIT
    measured, lower = [], []
    for precision in PRECISIONS:
        r = one(times, "time", cells="320", precision=precision, scheme="rk3")
        low = {
            **r,
            "option_courant": str(held),
            "dt": r["dt"] * held / float(r["option_courant"]),
        }
        measured.append(answer(r)["carried_hours"])
        lower.append(answer(low)["carried_hours"])
    cases = [
        ("As measured", measured),
        ("At 80 percent of a uniform flow's Courant limit", lower),
        (
            f"That, slowed {slow:.2f} times, the busy machine's worst",
            [slow * h for h in lower],
        ),
    ]
    return table(
        ["2.5 cm, three-stage, three carried quantities: hours", *PRECISIONS],
        [[name, *(f"{h:.2f}" for h in hours)] for name, hours in cases],
    )


def tight_table(times: list[Record], tight: list[Record]) -> str:
    """Return the chosen form's leftover and hours at 1e-3 and at 1e-4."""
    rows = []
    for r in tight:
        loose = one(
            times,
            "time",
            cells=r["option_cells"],
            precision=r["option_precision"],
            scheme=r["option_scheme"],
        )
        for record in (loose, r):
            rows.append(
                [
                    SIZES[record["option_cells"]],
                    SCHEMES[record["option_scheme"]],
                    record["option_rtol"],
                    f"{median(record['cycles_per_step']):.0f}",
                    sci(record["summed_imbalance_over_supply"]),
                    ms(median(record["step_seconds"])),
                    f"{answer(record)['carried_hours']:.2f}",
                ]
            )
    return table(
        [
            "Cell",
            "Scheme",
            "Tolerance",
            "Cycles a step",
            "Summed, of the supply",
            "Step, ms",
            "Hours, with three carried quantities",
        ],
        rows,
    )


def device_table() -> str:
    """Return the device's time by part."""
    rows, total = [], 0.0
    for line in (RESULTS / "seconds.txt").read_text("utf-8").splitlines():
        part, begun, ended = line.split()
        minutes = (float(ended) - float(begun)) / 60.0
        total += minutes
        rows.append([part, f"{minutes:.1f}"])
    return table(["Part", "Minutes"], [*rows, ["all", f"{total:.0f}"]])


def render() -> dict[str, str]:
    """Return every table by name."""
    names = (
        "gate alone faults solver_first solver tolerance courant time blocks long tight"
    )
    records = {part: load(part) for part in names.split()}
    times = records["time"]
    return {
        **gate_tables(records["gate"], records["alone"], times),
        "faults": fault_table(records["faults"]),
        **work_tables(records),
        **time_tables(times),
        **long_tables(records["long"][0], clock_log(RESULTS / "clock.csv")),
        "blocks": block_table(records["blocks"]),
        "predictions": prediction_table(times, records["blocks"]),
        "limits": limit_table(records["courant"]),
        "moved": moved_table(times),
        "busy": busy_table(records["solver_first"], records["solver"]),
        "tight": tight_table(times, records["tight"]),
        "margin": margin_table(times, records["solver_first"], records["solver"]),
        "device": device_table(),
    }


def with_tables(report: str, tables: dict[str, str]) -> str:
    """Return the report with every table in its place."""
    for name, text in tables.items():
        start, end = f"<!-- table {name} -->\n", f"<!-- end {name} -->"
        if report.count(start) != 1 or report.count(end) != 1:
            raise ValueError(f"the report has no single place for the table {name}")
        head, rest = report.split(start)
        report = head + start + text + end + rest.split(end)[1]
    return report


def main(argv: list[str]) -> int:
    """Write the tables into the report, or check them; the exit status."""
    if argv[:1] == ["--setting"]:
        print(setting(*argv[1:]))
        return 0
    report = REPORT.read_text(encoding="utf-8")
    text = with_tables(report, render())
    if "--check" in argv:
        print("current" if text == report else "stale")
        return int(text != report)
    REPORT.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

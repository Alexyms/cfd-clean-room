"""Prompt 103's tables, generated from the records in results/builder103/.

    python docs/reports/probe103/tables103.py           # writes tables103.md
    python docs/reports/probe103/tables103.py --check   # regenerates and compares

Every number in ``docs/reports/phase6_device_pressure.md``'s results is a cell of
these tables. The predictions are scored here by the rules committed before the
runs (the report's "How they are scored"). A record that names the commit it
was made at is refused when that is not one of its group's commits of record
(``COMMITS``). The code, its wiring and its tests are ``CODE_COMMIT``'s, where
CTest ran; the probe's commit adds the probe alone, and the plants' commit
corrects one plant's text alone.
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder103"
OUT = HERE / "tables103.md"
GRIDS = ("80x30", "160x60", "320x120")
PROCESSES = (1, 2, 3)
WAYS = ("core", "device", "device_host")
FORMS = ("device", "device_host")
FORM_NAMES = {
    "device": "the device (its default form)",
    "device_host": "the device, the coarsest pseudo-inverse by the CPU core (the option)",
}
# The commits the records were made at. The replay at the probe's; the runs'
# queue started there and the plants' correction was committed while it ran, so
# a run's record names either; everything after at the plants' correction.
CODE_COMMIT = "ecf691a"
PROBE_COMMIT = "6ae96fc"
PLANTS_COMMIT = "32dd71c"
COMMITS = {
    "replay": (PROBE_COMMIT,),
    "runs": (PROBE_COMMIT, PLANTS_COMMIT),
    "later": (PLANTS_COMMIT,),
}
D_RATIO = 2.0
STAGES = ["march", "pressure"]


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def record_commit(record: dict) -> str:
    environment = record.get("environment", record)
    return str(environment.get("commit", ""))


def check_commits() -> list[str]:
    """The records made at another commit than their group's."""
    wrong = []
    groups = {"replay.json": "replay"}
    for name in (
        "compare.json",
        "capture.json",
        "levels.json",
        "parts.json",
        "plants.json",
    ):
        groups[name] = "later"
    for process in PROCESSES:
        groups[f"timing_{process}.json"] = "later"
    for name, group in groups.items():
        made = record_commit(read_json(name))
        if not made.startswith(COMMITS[group]):
            wrong.append(f"{name}: {made}")
    for side in ("core", "cuda", "restart"):
        for path in sorted((RESULTS / "runs" / side).glob("*.json")):
            made = record_commit(json.loads(path.read_text(encoding="utf-8")))
            if not made.startswith(COMMITS["runs"]):
                wrong.append(f"{path.relative_to(RESULTS)}: {made}")
    return wrong


def junit(name: str) -> dict[str, int]:
    """A JUnit file's counts: tests, failures, errors, skipped."""
    root = ET.parse(RESULTS / name).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    out = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for suite in suites:
        for key in out:
            out[key] += int(suite.get(key, 0) or 0)
    return out


def ms(seconds: float) -> str:
    return f"{seconds * 1e3:.3f}"


def us(seconds: float) -> str:
    return f"{seconds * 1e6:.1f}"


# ---------------------------------------------------------------------------


def t1() -> list[str]:
    lines = [
        "## T1. The tests",
        "",
        "The commits in the table are written by hand, not read from the files.",
        "",
        "| Suite | Where | Tests | Failed | Errors | Skipped |",
        "|---|---|---|---|---|---|",
    ]
    for name, where in [
        (
            "ctest.xml",
            f"CTest, the CUDA build, `CFD_REQUIRE_CUDA=1` (at {CODE_COMMIT})",
        ),
        (
            "parity_cuda.xml",
            "the device's parity modules, WSL2, the device required (at a3ab174)",
        ),
        (
            "linux.xml",
            "the whole suite, WSL2, the core and the device required (at a3ab174)",
        ),
        ("windows.xml", "the whole suite, Windows (at a3ab174)"),
    ]:
        c = junit(name)
        lines.append(
            f"| `{name}` | {where} | {c['tests']} | {c['failures']} | {c['errors']} | "
            f"{c['skipped']} |"
        )
    return [*lines, ""]


def t2(replay: dict) -> tuple[list[str], bool]:
    lines = [
        "## T2. Prompt 93's captured corrections replayed (prediction b)",
        "",
        "Each call handed to the CPU core's corrector and to the device's in its two forms; "
        "a call is equal when its CG count, cap flag, products and the residual's norm are the "
        "same and u, v, p and p' are equal in every bit.",
        "",
        "| Case | Cells | Preconditioner | Closed | Calls | CG iterations | Equal, default form "
        "| Equal, the option |",
        "|---|---|---|---|---|---|---|---|",
    ]
    total = 0
    equal = dict.fromkeys(FORMS, 0)
    for case in replay["cases"]:
        calls = case["calls"]
        its = [c["device"]["counts"]["iterations"][0] for c in calls]
        for form in FORMS:
            equal[form] += sum(c[form]["equal"] for c in calls)
        total += len(calls)
        lines.append(
            f"| {case['case']} | {case['shape'][1]}x{case['shape'][0]} | "
            f"{case['preconditioner']} | {'yes' if case['closed'] else 'no'} | {len(calls)} | "
            f"{min(its)} to {max(its)} | {sum(c['device']['equal'] for c in calls)} | "
            f"{sum(c['device_host']['equal'] for c in calls)} |"
        )
    lines.append(
        f"| all | | | | {total} | | {equal['device']} | {equal['device_host']} |"
    )
    holds = total == 50 and equal["device"] == total
    return [*lines, ""], holds


def t3(
    compare: dict,
    title: str = "## T3. The scenario runs under `cuda` against their `core` runs (prediction c)",
) -> tuple[list[str], bool]:
    lines = [
        title,
        "",
        "Every dataset and attribute compared; the measured attributes listed apart and not "
        "read. A flow state's outer count is an attribute of its group in the file, compared with "
        "the rest, and shown here per flow state.",
        "",
        "| Run | Datasets | Differing datasets | Differing attributes | Measured attributes "
        "differing | Stage lists (cuda, core) | Flow states' outer iterations (cuda / core) "
        "| Sweeps equal | Holds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in compare["c"]:
        outer = " / ".join(", ".join(str(n) for n in side) for side in p["flow states"])
        lines.append(
            f"| {p['name']} | {p['datasets']} | {', '.join(p['differing datasets']) or 'none'} "
            f"| {', '.join(p['differing attributes']) or 'none'} | "
            f"{p['measured attributes differing']} | {p['stages'][0]}, {p['stages'][1]} | "
            f"{outer} | {'yes' if p['sweeps']['equal'] else 'no'} | "
            f"{'yes' if p['holds'] else 'NO'} |"
        )
    r = compare["restart"]
    lines += [
        "",
        "The door leak on 80x30 under `cuda`, restarted from its checkpoint at step "
        f"{r['checkpoint step']} after a stop past it, against the uninterrupted run: "
        f"{r['datasets']} datasets, differing datasets "
        f"{', '.join(r['differing datasets']) or 'none'}, differing attributes "
        f"{', '.join(r['differing attributes']) or 'none'}, "
        f"{r['measured attributes differing']} measured attributes differing, sweeps equal "
        f"{'yes' if r['sweeps']['equal'] else 'no'}, stage list {r['stages']}: "
        f"{'holds' if r['holds'] else 'FAILS'}.",
        "",
    ]
    holds = (
        all(p["holds"] for p in compare["c"]) and len(compare["c"]) == 10 and r["holds"]
    )
    return lines, holds


def runs_wall() -> list[str]:
    lines = [
        "## T3b. The runs' wall time, s (not scored; three processes at once, two on 320x120)",
        "",
        "| Run | `core` | `cuda` | Exit codes |",
        "|---|---|---|---|",
    ]
    names = sorted(
        {p.stem for p in (RESULTS / "runs" / "core").glob("*.json")},
        key=lambda n: (int("320" in n), n),
    )
    for name in names:
        rec = {
            side: json.loads((RESULTS / "runs" / side / f"{name}.json").read_text())
            for side in ("core", "cuda")
        }
        lines.append(
            f"| {name} | {rec['core']['wall_seconds']:.1f} | {rec['cuda']['wall_seconds']:.1f} "
            f"| {rec['core']['exit']}, {rec['cuda']['exit']} |"
        )
    return [*lines, ""]


def timing_records() -> list[dict]:
    return [read_json(f"timing_{p}.json") for p in PROCESSES]


def t4(records: list[dict]) -> tuple[list[str], bool, list[float]]:
    lines = [
        "## T4. A correction's time, ms: the CPU core against the device (prediction d)",
        "",
        "Each way's median over its rounds of the median of its calls (probe90's `timed`), the "
        "device held busy for a second before each timed device call, the ways in rounds with "
        "their order rotated; the device's time is the host's from the call to its return, "
        "every crossing in it. The ratio is the CPU core's time over the device's.",
        "",
        "| Process | Grid | CPU core | Device, default | Device, the option | Ratio, default | "
        "Ratio, the option | Bits equal (default, option) | CG iterations |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    ratios = []
    for r in records:
        for grid in GRIDS:
            g = r["grids"][grid]
            m = g["median_s"]
            lines.append(
                f"| {r['process']} | {grid} | {ms(m['core'])} | {ms(m['device'])} | "
                f"{ms(m['device_host'])} | {g['ratio']['device']:.2f} | "
                f"{g['ratio']['device_host']:.2f} | {g['equal']['device']}, "
                f"{g['equal']['device_host']} | {g['iterations']} |"
            )
        ratios.append(r["grids"]["320x120"]["ratio"]["device"])
    holds = all(x >= D_RATIO for x in ratios)
    return [*lines, ""], holds, ratios


def t4b(records: list[dict]) -> list[str]:
    lines = [
        "## T4b. The rounds on 320x120, ms (each round's median of its calls)",
        "",
        "| Process | Round | Order | CPU core | Device, default | Device, the option |",
        "|---|---|---|---|---|---|",
    ]
    for r in records:
        for i, row in enumerate(r["grids"]["320x120"]["rounds"]):
            lines.append(
                f"| {r['process']} | {i + 1} | {', '.join(row['order'])} | "
                f"{ms(row['core']['median_s'])} | {ms(row['device']['median_s'])} | "
                f"{ms(row['device_host']['median_s'])} |"
            )
    return [*lines, ""]


def t5(records: list[dict]) -> list[str]:
    parts = (
        "upload",
        "equation",
        "build",
        "pseudo_inverse",
        "solve",
        "apply",
        "download",
    )
    lines = [
        "## T5. The device's own clock, ms: the graph and its parts, the crossings apart",
        "",
        "Process 1's. `graph` is one replay of the correction's graph by CUDA events (its "
        "copies to and from the pinned buffers in it); each part is timed alone outside the "
        "graph. `build` is the hierarchy with the coarsest pseudo-inverse's kernel in it, and "
        "`pseudo_inverse` that kernel alone, timed in both forms though under the option the "
        "correction does not run it (the CPU core forms the pseudo-inverse instead, between "
        "two graphs, so the option has no one graph to time). `host` is the default form's call "
        "less its graph: the copies into and out of the pinned buffers, the binding, the launch "
        "and the wait.",
        "",
        "| Grid | Form | Call (host) | Graph | " + " | ".join(parts) + " | Host |",
        "|---|---|---|---|" + "---|" * len(parts) + "---|",
    ]
    r = records[0]
    for grid in GRIDS:
        g = r["grids"][grid]
        for form in FORMS:
            c = g["device_clock"][form]
            call = g["median_s"][form]
            graph = c["graph_s"] if form == "device" else float("nan")
            host = call - c["graph_s"] if form == "device" else float("nan")
            lines.append(
                f"| {grid} | {form} | {ms(call)} | {ms(graph) if form == 'device' else 'two graphs'} | "
                + " | ".join(ms(c["parts_s"][k]) for k in parts)
                + f" | {ms(host) if form == 'device' else 'n/a'} |"
            )
    return [*lines, ""]


def t6(levels: dict) -> tuple[list[str], str]:
    shapes = levels["shapes"]
    cells = [f"{lv['cells'][1]}x{lv['cells'][0]}" for lv in levels["levels"]]
    lines = [
        "## T6. One V-cycle on 320x120 by level, us, in each shape of its one-block kernel",
        "",
        "The levels: "
        + ", ".join(cells)
        + ". `block_cells` is the shape: the levels of at "
        "most so many cells, and the coarsest's solve, run in one kernel of one block; the finer "
        "levels a kernel a pass, `down` (the first sweep and the restriction) and `up` (the "
        "prolongation with its sweep) timed apart by CUDA events, medians of 50 cycles on a "
        "device held busy.",
        "",
        "| block_cells | First level in the block | Down by level | Up by level | The block's "
        "kernel | Total |",
        "|---|---|---|---|---|---|",
    ]
    best = min(shapes, key=lambda k: shapes[k]["total_s"])
    for block, t in shapes.items():
        lines.append(
            f"| {block} | {t['first_block_level']} ({cells[t['first_block_level']]}) | "
            f"{', '.join(us(x) for x in t['down']) or 'none'} | "
            f"{', '.join(us(x) for x in t['up']) or 'none'} | {us(t['block'])} | "
            f"{us(t['total_s'])} |"
        )
    lines += ["", f"The least total: block_cells = {best}.", ""]
    return lines, best


def t7(levels: dict) -> list[str]:
    lines = [
        "## T7. The coarsest pseudo-inverse's rotations (dense.cpp's order, by transcription)",
        "",
        "Each grid's captured system's coarsest matrix, factored and rotated in dense.cpp's "
        "order by a NumPy transcription (the probe's `rotations`), whose dot products are "
        "NumPy's: a count, not the device's or the CPU core's own record, which may differ from "
        "it by the pairs at the orthogonality test's edge.",
        "",
        "| Grid | Coarsest cells | Factor's rank | Sweeps | Pairs tested | Rotations |",
        "|---|---|---|---|---|---|",
    ]
    for grid, r in levels["rotations"].items():
        lines.append(
            f"| {grid} | {r['cells']} | {r['rank']} | {r['sweeps']} | {r['pairs']} | "
            f"{r['rotations']} |"
        )
    return [*lines, ""]


def t8(parts: dict) -> list[str]:
    lines = [
        "## T8. The device's kernels on 320x120 by nsys",
        "",
        "Every correction of the traced process (the second's hold and the 50 timed ones), "
        "counted by `face_d_kernel`, which runs once a correction. Each kernel's device time, "
        "its median and its share of the kernels' time. `row_kernel` is the fixed-order dot "
        "products (a block a row, the rows' sums added in order by the last block); "
        "`mean_kernel` the closed domain's means, NumPy's pairwise sum over the cells with an "
        "equation.",
        "",
    ]
    for form in FORMS:
        p = parts[form]
        n = p["kernels"]["face_d_kernel"]["count"]
        dots = sum(
            k["share"]
            for name, k in p["kernels"].items()
            if name in ("row_kernel", "mean_kernel")
        )
        lines += [
            f"### {FORM_NAMES[form]}",
            "",
            f"{n} corrections; the kernels' time {ms(p['kernel_seconds'] / n)} ms a correction; "
            f"copies {p['copies']['count'] / n:.1f} a correction, "
            f"{ms(p['copies']['seconds'] / n)} ms. The fixed-order sums' share (`row_kernel` "
            f"and `mean_kernel`): {dots:.3f}.",
            "",
            "| Kernel | Count | Median, us | Share |",
            "|---|---|---|---|",
        ]
        for name, k in p["kernels"].items():
            lines.append(
                f"| `{name}` | {k['count']} | {k['median_us']:.1f} | {k['share']:.3f} |"
            )
        lines.append("")
    return lines


def t9(plants: dict) -> tuple[list[str], int, int]:
    lines = [
        "## T9. The planted defects",
        "",
        f"The control (the tree unplanted) built and passed: exit {plants['control']['exit']}. "
        "Each plant applied to a scratch copy of `core/`, built under `-Werror`, and the "
        "pressure correction's `cuda` tests run.",
        "",
        "| Plant | What | File | Caught | Tests that failed |",
        "|---|---|---|---|---|",
    ]
    caught = 0
    for row in plants["plants"]:
        state = (
            "not applied"
            if not row.get("applied")
            else "not built"
            if not row.get("built")
            else ("yes" if row.get("caught") else "NO")
        )
        caught += row.get("caught", False)
        lines.append(
            f"| {row['name']} | {row['what']} | `core/{row['file']}` | {state} | "
            f"{', '.join(row.get('failed', [])) or 'none'} |"
        )
    return [*lines, ""], caught, len(plants["plants"])


def t10(records: list[dict]) -> list[str]:
    lines = [
        "## T10. The machine during the timing",
        "",
        "| Process | Started | Calibration before and after, us | Windows before | "
        "Windows after |",
        "|---|---|---|---|---|",
    ]
    for r in records:
        cal = r["calibration_before"], r["calibration_after"]
        cal_text = ", ".join(
            f"{1e6 * c.get('median_s', c.get('seconds', 0.0)):.2f}"
            if isinstance(c, dict)
            else str(c)
            for c in cal
        )
        lines.append(
            f"| {r['process']} | {r['started']} | {cal_text} | "
            f"{', '.join(r['windows_before'])} | {', '.join(r['windows_after'])} |"
        )
    return [*lines, ""]


def t11(records: list[dict]) -> list[str]:
    lines = [
        "## T11. The correction's graph",
        "",
        "| Grid | Form | Nodes outside the iterations' while node (it counted) | Nodes an "
        "iteration |",
        "|---|---|---|---|",
    ]
    for grid in GRIDS:
        for form in FORMS:
            n = records[0]["grids"][grid]["nodes"][form]
            lines.append(f"| {grid} | {form} | {n['outside']} | {n['per_iteration']} |")
    return [*lines, ""]


# ---------------------------------------------------------------------------
# Round 1 (prompt 103b): the idle device, whole solves, the tests and the plants at the head

ROUND1 = ROOT / "results" / "builder103b"
# The commits round 1's records were made at: the idle measurement's, the settling's (its
# command added to the probe alone) and the suites' and plants' (the last test added).
IDLE_COMMIT = "a079902"
SETTLE_COMMIT = "60abf7a"
ROUND1_COMMIT = "9e1c0a8"
ROUND1_IDLE_PROCESSES = (1, 2, 3)
ROUND1_SOLVE_PASSES = (0, 1)
CONDITIONS = ("busy", "idle", "cold")
CONDITION_NAMES = {
    "busy": "busy: held busy a second, then back to back",
    "idle": "after 15 ms: the host spins 15 ms before each correction",
    "cold": "cold: the device left idle 2 s before each correction",
}


def read_round1(name: str) -> dict:
    return json.loads((ROUND1 / name).read_text(encoding="utf-8"))


def check_round1_commits() -> list[str]:
    """Round 1's records made at another commit than their group's."""
    wrong = []
    groups = {"idle_capture.json": IDLE_COMMIT}
    for p in ROUND1_IDLE_PROCESSES:
        groups[f"idle_{p}.json"] = IDLE_COMMIT
        groups[f"idle_settle_{p}.json"] = SETTLE_COMMIT
    for p in ROUND1_SOLVE_PASSES:
        groups[f"idle_solve_{p}.json"] = IDLE_COMMIT
    for name in (
        "plants_builder.json",
        "plants_own.json",
        "plants_mine.json",
        "pairs/compare.json",
    ):
        groups[name] = ROUND1_COMMIT
    for name, commit in groups.items():
        record = read_round1(name)
        made = record.get("commit") or record_commit(record)
        if not str(made).startswith(commit):
            wrong.append(f"{name}: {made}")
    return wrong


def t12() -> list[str]:
    """Round 1's suites at the head."""
    lines = [
        "## T12. Round 1: the tests at the head",
        "",
        "| Suite | Where | Tests | Failed | Errors | Skipped |",
        "|---|---|---|---|---|---|",
    ]
    for name, where in [
        ("ctest.xml", "CTest, the CUDA build, `CFD_REQUIRE_CUDA=1`"),
        ("ctest_cuda.xml", "CTest, label `cuda` alone, `CFD_REQUIRE_CUDA=1`"),
        (
            "parity_cuda.xml",
            "the device's three parity modules, WSL2, the device required",
        ),
        ("linux.xml", "the whole suite, WSL2, the core and the device required"),
        ("windows.xml", "the whole suite, Windows"),
    ]:
        root = ET.parse(ROUND1 / name).getroot()
        suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
        c = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        for suite in suites:
            for key in c:
                c[key] += int(suite.get(key, 0) or 0)
        lines.append(
            f"| `{name}` | {where} | {c['tests']} | {c['failures']} | {c['errors']} | "
            f"{c['skipped']} |"
        )
    return [*lines, ""]


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def idle_cell(
    records: list[dict], grid: str, way: str, condition: str, key: str
) -> float:
    """The median over every round of every process of one reading."""
    return _median(
        [
            row[way][condition][key]
            for record in records
            for row in record["grids"][grid]["rounds"]
        ]
    )


def idle_fit(
    records: list[dict], grid: str, way: str, condition: str
) -> tuple[float, float]:
    """The least-squares line time = a + b * iterations over every replayed correction."""
    its: list[float] = []
    times: list[float] = []
    for record in records:
        for row in record["grids"][grid]["rounds"]:
            cell = row[way][condition]
            its += cell["iterations"]
            times += cell["times_s"]
    slope, intercept = np.polyfit(np.array(its), np.array(times), 1)
    return float(intercept), float(slope)


def t13(records: list[dict]) -> tuple[list[str], dict]:
    lines = [
        "## T13. Round 1: a solve's corrections replayed busy, after the host's 15 ms, and cold",
        "",
        "The first 60 corrections of a solve from rest on each grid (the reference solver's own "
        "arguments, in order), each timed alone by the CPU core's corrector and by the device's "
        "in its two forms. Medians over every round of every process (3 rounds, 3 processes); "
        "`its` is the conjugate gradients' mean iterations a correction in the sequence replayed. "
        "The cold column replays the first 5 corrections only.",
        "",
        "| Grid | Way | Its (busy, idle) | Busy ms | Busy ms/it | After 15 ms ms | After 15 ms ms/it "
        "| After 15 ms / busy | Cold ms | Cold its |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for grid in GRIDS:
        for way in WAYS:
            its = idle_cell(records, grid, way, "busy", "mean_iterations")
            busy = idle_cell(records, grid, way, "busy", "mean_s")
            gap = idle_cell(records, grid, way, "idle", "mean_s")
            cold = idle_cell(records, grid, way, "cold", "mean_s")
            lines.append(
                f"| {grid} | {way} | {its:.1f} | {ms(busy)} | "
                f"{ms(idle_cell(records, grid, way, 'busy', 'per_iteration_s'))} | {ms(gap)} | "
                f"{ms(idle_cell(records, grid, way, 'idle', 'per_iteration_s'))} | "
                f"{gap / busy:.2f} | {ms(cold)} | "
                f"{idle_cell(records, grid, way, 'cold', 'mean_iterations'):.1f} |"
            )
    lines += [
        "",
        "Each condition's correction time as a line, time = a + b * (the correction's "
        "conjugate gradients' iterations), over every replayed correction (a in ms, b in ms "
        "an iteration):",
        "",
        "| Grid | Way | Busy a | Busy b | After 15 ms a | After 15 ms b |",
        "|---|---|---|---|---|---|",
    ]
    fits = {}
    for grid in GRIDS:
        for way in WAYS:
            busy_a, busy_b = idle_fit(records, grid, way, "busy")
            gap_a, gap_b = idle_fit(records, grid, way, "idle")
            fits[(grid, way)] = (gap_a, gap_b)
            lines.append(
                f"| {grid} | {way} | {ms(busy_a)} | {ms(busy_b)} | {ms(gap_a)} | {ms(gap_b)} |"
            )
    return [*lines, ""], fits


def t14(solves: list[dict], fits: dict, settles: list[dict]) -> tuple[list[str], dict]:
    lines = [
        "## T14. Round 1: whole solves from rest, the pressure stage's ms a correction",
        "",
        "Each form's steady solve from rest alone on the machine (`core_backend.steady_solver`, "
        "the stage's own seconds over its corrections), two passes with the forms' order "
        "rotated. `Predicted` is T13's line after 15 ms (a replay of a second or two) at the "
        "solve's mean iterations a correction. `Settled` is T13b's last stretch, 10 to 20 "
        "seconds of such gaps, at the replay's own mean iterations, which are higher than the "
        "solve's. Every form's fields are the same (`fields_sha256`).",
        "",
        "| Grid | Form | Corrections | Mean its | Host ms between corrections | Pass 1 ms | "
        "Pass 2 ms | Median ms | Predicted, after 15 ms | Measured / predicted | "
        "Settled, 10 to 20 s | Measured / settled | Ratio to the CPU core |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    summary = {}
    for grid in GRIDS:
        core_ms = _median(
            [
                s["grids"][grid]["forms"]["core"]["pressure_ms_per_correction"]
                for s in solves
            ]
        )
        hashes = {
            s["grids"][grid]["forms"][w]["fields_sha256"] for s in solves for w in WAYS
        }
        for way in WAYS:
            rows = [s["grids"][grid]["forms"][way] for s in solves]
            measured = _median([r["pressure_ms_per_correction"] for r in rows])
            its = rows[0]["cg_iterations"] / rows[0]["corrections"]
            a, b = fits[(grid, way)]
            predicted = 1e3 * (a + b * its)
            settled = 1e3 * _median(
                [
                    s["grids"][grid]["ways"][way]["windows"][-1]["mean_s"]
                    for s in settles
                ]
            )
            summary[(grid, way)] = (measured, predicted, settled, core_ms)
            cells = " | ".join(f"{r['pressure_ms_per_correction']:.3f}" for r in rows)
            host = _median(
                [1e3 * (r["wall_s"] - r["pressure_s"]) / r["outer"] for r in rows]
            )
            lines.append(
                f"| {grid} | {way} | {rows[0]['corrections']} | {its:.1f} | {host:.1f} | {cells} | "
                f"{measured:.3f} | {predicted:.3f} | {measured / predicted:.2f} | "
                f"{settled:.3f} | {measured / settled:.2f} | {core_ms / measured:.2f} |"
            )
        lines.append(
            f"| {grid} | (fields) | | | | {len(hashes)} distinct SHA-256 over all forms and passes "
            "| | | | | | | |"
        )
    return [*lines, ""], summary


def t15() -> tuple[list[str], int, int]:
    lines = [
        "## T15. Round 1: the planted defects at the head",
        "",
        "Prompt 103's seventeen, the tester's 44 and this round's own, each an exact-text edit "
        "rebuilt under `-Werror`, then every stage run (the pressure CTests, the parity module, "
        "and for a plant in the binding, `flow.cpp` or `src/` the backend's cuda tests and the "
        "backend key's tests). A plant is caught when the build or a stage fails.",
        "",
        "| Set | Plants | Caught | Not caught |",
        "|---|---|---|---|",
    ]
    total = caught = 0
    notes = []
    for label, name in (
        ("prompt 103's (the builder's)", "plants_builder.json"),
        ("the tester's", "plants_own.json"),
        ("round 1's", "plants_mine.json"),
    ):
        rows = read_round1(name)["plants"]
        missed = [r["name"] for r in rows if not r["caught"]]
        total += len(rows)
        caught += len(rows) - len(missed)
        lines.append(
            f"| {label} | {len(rows)} | {len(rows) - len(missed)} | "
            f"{', '.join(f'`{m}`' for m in missed) or 'none'} |"
        )
        notes += [(label, r) for r in rows if not r["caught"]]
    lines += ["", f"Caught {caught} of {total}.", ""]
    mine = read_round1("plants_mine.json")["plants"]
    lines += [
        "Round 1's own, by the stages that fail:",
        "",
        "| Plant | What | Caught by |",
        "|---|---|---|",
    ]
    for r in mine:
        lines.append(
            f"| `{r['name']}` | {r['what']} | {', '.join(r['by']) or 'not caught'} |"
        )
    return [*lines, ""], caught, total


def t13b(settles: list[dict]) -> list[str]:
    lines = [
        "## T13b. Round 1: the corrections by the second, from a cold device with the host's 15 ms before each",
        "",
        "Each form's captured sequence replayed round and round for twenty seconds, 15 ms of "
        "host work before each correction, after the device had been left idle for 2 s; the "
        "corrections read by the stretch of the twenty seconds they were made in. Mean ms a "
        "correction, the median of three processes (the first form of each process rotates).",
        "",
        "| Grid | Way | 0 to 1 s | 1 to 3 s | 3 to 10 s | 10 to 20 s | Corrections in 10 to 20 s | "
        "Mean its |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for grid in GRIDS:
        for way in WAYS:
            cells = []
            for k in range(len(settles[0]["grids"][grid]["ways"][way]["windows"])):
                cells.append(
                    _median(
                        [
                            s["grids"][grid]["ways"][way]["windows"][k]["mean_s"]
                            for s in settles
                        ]
                    )
                )
            counts = _median(
                [
                    s["grids"][grid]["ways"][way]["windows"][-1]["corrections"]
                    for s in settles
                ]
            )
            its = settles[0]["grids"][grid]["iterations"]
            lines.append(
                f"| {grid} | {way} | "
                + " | ".join(ms(c) for c in cells)
                + f" | {counts:.0f} | {sum(its) / len(its):.1f} |"
            )
    return [*lines, ""]


def generate() -> str:
    replay = read_json("replay.json")
    compare = read_json("compare.json")
    levels = read_json("levels.json")
    parts = read_json("parts.json")
    plants = read_json("plants.json")
    records = timing_records()
    tests = t1()
    replays, b_holds = t2(replay)
    runs, c_holds = t3(compare)
    walls = runs_wall()
    timing, d_holds, ratios = t4(records)
    rounds = t4b(records)
    clock = t5(records)
    cycle, best = t6(levels)
    rotations = t7(levels)
    kernels = t8(parts)
    planted, caught, total = t9(plants)
    machine = t10(records)
    nodes = t11(records)
    idle_records = [read_round1(f"idle_{p}.json") for p in ROUND1_IDLE_PROCESSES]
    settle_records = [
        read_round1(f"idle_settle_{p}.json") for p in ROUND1_IDLE_PROCESSES
    ]
    solve_records = [read_round1(f"idle_solve_{p}.json") for p in ROUND1_SOLVE_PASSES]
    round1_tests = t12()
    idle_table, fits = t13(idle_records)
    settle_table = t13b(settle_records)
    solve_table, _summary = t14(solve_records, fits, settle_records)
    plant_table, _caught1, _total1 = t15()
    pair_table, _pairs_hold = t3(
        read_round1("pairs/compare.json"),
        "## T16. Round 1: the ten pairs and the restart again at the head (prediction c, as T3)",
    )
    a_fails = sum(
        junit(n)["failures"] + junit(n)["errors"]
        for n in ("ctest.xml", "parity_cuda.xml")
    )
    option = [r["grids"]["320x120"]["ratio"]["device_host"] for r in records]
    head = [
        "# Prompt 103's tables",
        "",
        "Generated by `docs/reports/probe103/tables103.py` from `results/builder103/` and, for "
        "round 1 (T12 to T16), `results/builder103b/`; `--check` regenerates and compares. "
        "Do not edit by hand.",
        "",
        "## T0. The predictions, scored by the rules committed with them",
        "",
        "| Prediction | Reading | Verdict |",
        "|---|---|---|",
        "| (a) every block equals the CPU core's bit for bit on every planted input, the "
        "pseudo-inverse of every planted coarsest system included | the `cuda` CTests and the "
        f"parity modules: {a_fails} failed (T1) | {'HOLDS' if a_fails == 0 else 'FAILS'} |",
        "| (b) all 50 captured corrections equal the CPU core's bit for bit | "
        f"{sum(c['device']['equal'] for case in replay['cases'] for c in case['calls'])} of "
        f"{replay['calls']} (T2) | {'HOLDS' if b_holds else 'FAILS'} |",
        "| (c) every scenario run under `cuda` equals its `core` run but for the backend's name, "
        f"the stage list and the hashes | {sum(p['holds'] for p in compare['c'])} of "
        f"{len(compare['c'])} pairs and the restart (T3) | {'HOLDS' if c_holds else 'FAILS'} |",
        f"| (d) a correction on 320x120 at least {D_RATIO:g} times as fast on the device, the "
        "crossings included | ratios "
        + ", ".join(f"{x:.2f}" for x in ratios)
        + f" in processes 1 to 3 (T4) | {'HOLDS' if d_holds else 'FAILS'} |",
        "",
        "Beside (d), not scored: the option (the coarsest pseudo-inverse by the CPU core's "
        "eigensolver between two launches) gives ratios "
        + ", ".join(f"{x:.2f}" for x in option)
        + f" on 320x120 (T4). The V-cycle's least total is at block_cells = {best} (T6). "
        f"Planted defects caught: {caught} of {total} (T9).",
        "",
    ]
    return "\n".join(
        head
        + tests
        + replays
        + runs
        + walls
        + timing
        + rounds
        + clock
        + cycle
        + rotations
        + kernels
        + planted
        + machine
        + nodes
        + round1_tests
        + idle_table
        + settle_table
        + solve_table
        + plant_table
        + pair_table
    )


def main() -> int:
    wrong = check_commits() + check_round1_commits()
    if wrong:
        print("records made at another commit:", *wrong, sep="\n  ")
        return 1
    text = generate()
    if "--check" in sys.argv:
        if OUT.read_text(encoding="utf-8") != text:
            print("tables103.md differs from the records")
            return 1
        print("tables103.md matches the records")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

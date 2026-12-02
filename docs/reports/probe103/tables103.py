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


def t3(compare: dict) -> tuple[list[str], bool]:
    lines = [
        "## T3. The scenario runs under `cuda` against their `core` runs (prediction c)",
        "",
        "Every dataset and attribute compared; the measured attributes listed apart and not "
        "read. A flow state's outer count is a dataset of the file, compared with the rest, and "
        "shown here per flow state.",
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
    a_fails = sum(
        junit(n)["failures"] + junit(n)["errors"]
        for n in ("ctest.xml", "parity_cuda.xml")
    )
    option = [r["grids"]["320x120"]["ratio"]["device_host"] for r in records]
    head = [
        "# Prompt 103's tables",
        "",
        "Generated by `docs/reports/probe103/tables103.py` from `results/builder103/`; "
        "`--check` regenerates and compares. Do not edit by hand.",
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
    )


def main() -> int:
    wrong = check_commits()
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

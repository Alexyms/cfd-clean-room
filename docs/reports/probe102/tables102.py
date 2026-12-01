"""Prompt 102's tables, generated from the records in results/builder102/.

    python docs/reports/probe102/tables102.py           # writes tables102.md
    python docs/reports/probe102/tables102.py --check   # regenerates and compares

Every number in ``docs/reports/phase6_device_march.md``'s results is a cell of
these tables. The predictions are scored here by the rules committed before the
runs (the report's "How they are scored"). Records that name the commit they
were made at are refused when it is not their group's commit of record
(``COMMITS``).
"""

import json
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder102"
OUT = HERE / "tables102.md"
GRIDS = ("80x30", "160x60", "320x120")
SIDES = ("core", "cuda")
PROCESSES = (1, 2, 3)
SCENARIOS = (
    "clean80",
    "door80",
    "dust80",
    "breach80",
    "seal80",
    "clean320",
    "door320",
    "dust320",
    "breach320",
    "seal320",
)
# The commit each group of records was made at. The runs, the plants, the suites
# and the first timing at cdd745b (the code and the tests as they stand); the
# timing of record and the trace at 0a3e680, whose one change is the probe's
# hold of the device before each timed call (the code is cdd745b's); the plants
# at 376a260, whose one change is the Python plant's copy of the checkout and its
# control (the first plants record, whose Python plant errored at import with or
# without the plant, is kept in results/builder102/plants_first/). The smoke runs
# before cdd745b are in results/builder102/smoke/ and are not read.
RECORDS_COMMIT = "cdd745b"
TIMING_COMMIT = "0a3e680"
PLANTS_COMMIT = "376a260"
COMMITS = {
    "runs": RECORDS_COMMIT,
    "timing": TIMING_COMMIT,
    "parts": TIMING_COMMIT,
    "plants": PLANTS_COMMIT,
    "suites": RECORDS_COMMIT,
    "timing_first": RECORDS_COMMIT,
}
FIRST = RESULTS / "timing_first"
# Prediction (d)'s threshold: the core's window at least this many times the device's.
D_RATIO = 4.0


def read_json(path: Path) -> dict:
    """A record."""
    return json.loads(path.read_text(encoding="utf-8"))


def check_commits() -> list[str]:
    """The records made at another commit than their group's commit of record."""
    wrong = []
    groups = {
        "runs": [RESULTS / "runs" / s / f"{n}.json" for s in SIDES for n in SCENARIOS]
        + [
            RESULTS / "runs" / "restart" / f"door80_c1000{x}.json"
            for x in ("", "_restart")
        ],
        "timing": [RESULTS / "timing" / f"timing_{p}.json" for p in PROCESSES],
        "timing_first": [FIRST / "timing" / f"timing_{p}.json" for p in PROCESSES],
        "parts": [RESULTS / "parts" / "parts.json"],
        "plants": [RESULTS / "plants.json"],
    }
    for group, paths in groups.items():
        for path in paths:
            record = read_json(path)
            made = record.get("commit") or record.get("environment", {}).get(
                "commit", ""
            )
            if not str(made).startswith(COMMITS[group]):
                wrong.append(
                    f"{path.relative_to(ROOT)}: {made} (wanted {COMMITS[group]})"
                )
    suites = (RESULTS / "suites.commit").read_text(encoding="utf-8").strip()
    if not suites.startswith(COMMITS["suites"]):
        wrong.append(f"suites.commit: {suites}")
    return wrong


def junit_counts(path: Path) -> dict[str, int]:
    """Tests, failures, errors and skips of a JUnit XML record."""
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    out = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for s in suites:
        for key in out:
            out[key] += int(s.get(key, 0) or 0)
    return out


def us(seconds: float) -> str:
    return f"{seconds * 1e6:,.0f}"


def ms(seconds: float) -> str:
    return f"{seconds * 1e3:,.1f}"


# ---------------------------------------------------------------------------


def t1() -> list[str]:
    """T1: the tests and suites at the code's commit."""
    rows = [
        "## T1. The tests",
        "",
        "Each suite as its JUnit record counts it, run at the commit of `suites.commit`: the "
        "core's CTest with CUDA on (the `cuda` label the device's) under `CFD_REQUIRE_CUDA=1`; the "
        "parity modules and the Linux suite under WSL2 with `CFD_CORE_REQUIRED=1`, "
        "`CFD_REQUIRE_CUDA=1` and `NPY_DISABLE_CPU_FEATURES=X86_V4`; the Windows suite.",
        "",
        "| Suite | Tests | Failures | Errors | Skipped |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, name in (
        ("CTest, CUDA on (all labels)", "ctest.xml"),
        ("the device march's parity module", "parity_march.xml"),
        ("the parity modules", "parity_all.xml"),
        ("the Linux suite", "linux.xml"),
        ("the Windows suite", "windows.xml"),
    ):
        path = RESULTS / name
        if not path.exists():
            rows.append(f"| {label} | not run | | | |")
            continue
        c = junit_counts(path)
        rows.append(
            f"| {label} | {c['tests']} | {c['failures']} | {c['errors']} | {c['skipped']} |"
        )
    cuda = [
        case
        for case in ET.parse(RESULTS / "ctest.xml").getroot().iter("testcase")
        if case.get("name", "").startswith("DeviceMarch.")
    ]
    failed = [c for c in cuda if c.find("failure") is not None]
    rows += [
        "",
        f"The device march's own CTests (`DeviceMarch.*`): {len(cuda)}, {len(failed)} failed.",
        "",
    ]
    return rows


def t2(compare: dict) -> tuple[list[str], bool, bool]:
    """T2 and T3: the runs' pairs (prediction a) and their sweep counts (c)."""
    rows = [
        "## T2. Every scenario under `cuda` against its `core` run (prediction a)",
        "",
        "Each pair's files compared dataset by dataset and attribute by attribute. "
        "Allowed to differ: the dataset `config/yaml` (whose one difference is "
        "`solver.backend`), and the attributes `config@device_stages`, "
        "`config@restart_sha256` and `config@sha256`; the attributes a run measures "
        "(provenance, a flow state's timings) are counted apart and not read.",
        "",
        "| Run | Datasets | Only in one | Datasets differing | Attributes differing | "
        "Configuration's difference | Stages (cuda, core) | Measured attributes apart | "
        "Wall s, core | Wall s, cuda | Holds |",
        "|---|---:|---|---|---|---|---|---:|---:|---:|---|",
    ]
    every = True
    for p in compare["a"]:
        walls = [
            read_json(RESULTS / "runs" / side / f"{p['name']}.json")["wall_seconds"]
            for side in SIDES
        ]
        only = len(p["only new"]) + len(p["only old"])
        stages = ", ".join("none" if s is None else str(s) for s in p["stages"])
        rows.append(
            f"| {p['name']} | {p['datasets']} | {only} | {', '.join(p['differing datasets'])} | "
            f"{', '.join(a.split('@')[1] for a in p['differing attributes'])} | "
            f"{'; '.join(p['configuration'])} | {stages} | "
            f"{p['measured attributes differing']} | {walls[0]:.1f} | {walls[1]:.1f} | "
            f"{'yes' if p['holds'] else 'no'} |"
        )
        every = every and p["holds"]
    first = [d for p in compare["a"] for d in p.get("first differences", [])]
    rows += [
        "",
        "First differences beyond the allowed: "
        + ("none." if not first else json.dumps(first)),
        "",
        "## T3. The sweep counts of every pair (prediction c)",
        "",
        "`/transport/sweeps/` of each pair: each step's number and each class's sweeps and "
        "cap flag, compared byte for byte; the counts read from the `cuda` file.",
        "",
        "| Run | Steps | One row a step | Classes | Sweeps in all | Capped | Fewest | Most | "
        "Steps whose classes' sweeps differ | Equal |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    counts_equal = True
    for p in compare["a"]:
        s = p["sweeps"]
        differ = s["steps whose classes' sweeps differ"]
        rows.append(
            f"| {p['name']} | {s['steps']:,} | {'yes' if s['one row a step'] else 'no'} | "
            f"{s['classes']} | {s['sweeps']:,} | {s['capped']} | {s['smallest']} | "
            f"{s['largest']} | {differ:,} | "
            f"{'yes' if s['equal'] else 'no'} |"
        )
        counts_equal = counts_equal and s["equal"] and s["one row a step"]
    rows.append("")
    return rows, every, counts_equal


def t4(compare: dict) -> tuple[list[str], bool]:
    """T4: the restart (prediction b)."""
    b = compare["b"]
    rows = [
        "## T4. The door leak under `cuda` restarted from a checkpoint (prediction b)",
        "",
        "The door leak on 80x30 checkpointing every 1,000 steps, run whole; run again, stopped "
        "by an exception after step 1,500, and restarted through the script from its checkpoint.",
        "",
        "| Checkpoint step | Datasets | Only in one | Datasets differing | "
        "Attributes differing | Sweep counts equal | Holds |",
        "|---:|---:|---:|---|---|---|---|",
        f"| {b['checkpoint step']:,} | {b['datasets']} | "
        f"{len(b['only new']) + len(b['only old'])} | "
        f"{', '.join(b['differing datasets']) or 'none'} | "
        f"{', '.join(b['differing attributes']) or 'none'} | "
        f"{'yes' if b['sweeps']['equal'] else 'no'} | {'yes' if b['holds'] else 'no'} |",
        "",
    ]
    return rows, b["holds"]


def timing_records() -> list[dict]:
    return [read_json(RESULTS / "timing" / f"timing_{p}.json") for p in PROCESSES]


def t5(records: list[dict]) -> tuple[list[str], bool, dict]:
    """T5: the march's window, core against cuda (prediction d)."""
    rows = [
        "## T5. The march's window, `core` against `cuda` (prediction d)",
        "",
        "The dust release's march over a window of steps across the release, from the "
        "stored `core` run's frame at or before 9.8 s, stepped through `CoreRun` (the monitor "
        "on the returned readings, the calls to the next frame as the scenario runner makes "
        "them), the wall clock around the march. Five rounds a process, the sides' order "
        "rotated, the device held busy for at least two seconds first; three processes. The "
        "ratio is the median `core` window over the median `cuda` window, per process.",
        "",
        "| Grid | Steps | Process | core, median s | cuda, median s | core / cuda | "
        "core rounds (s) | cuda rounds (s) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    ratios: dict[str, list[float]] = {g: [] for g in GRIDS}
    for record in records:
        for grid in GRIDS:
            walls = {
                side: [
                    r["wall_s"]
                    for r in record["rounds"]
                    if r["grid"] == grid and r["side"] == side
                ]
                for side in SIDES
            }
            steps = {r["steps"] for r in record["rounds"] if r["grid"] == grid}
            med = {side: statistics.median(walls[side]) for side in SIDES}
            ratio = med["core"] / med["cuda"]
            ratios[grid].append(ratio)
            rows.append(
                f"| {grid} | {', '.join(str(s) for s in sorted(steps))} | "
                f"{record['process']} | {med['core']:.3f} | {med['cuda']:.4f} | {ratio:.2f} | "
                f"{', '.join(f'{w:.3f}' for w in walls['core'])} | "
                f"{', '.join(f'{w:.4f}' for w in walls['cuda'])} |"
            )
    ends = {
        (r["grid"], r["side"], r["end"]) for record in records for r in record["rounds"]
    }
    same_end = all(len({e for g, s, e in ends if g == grid}) == 1 for grid in GRIDS)
    holds = all(r >= D_RATIO for r in ratios["320x120"])
    rows += [
        "",
        "Every window of a grid ends in the same fields, on both sides and in every "
        f"process: {'yes' if same_end else 'no'}.",
        "",
    ]
    return rows, holds and same_end, ratios


DEFAULT_SHAPE = '{"outer_while": true, "sums": "terms_kernel"}'
A_LAUNCH_A_STEP = '{"outer_while": false, "sums": "terms_kernel"}'
IN_LEAVES = '{"outer_while": true, "sums": "in_leaves"}'
SEPARATE = '{"outer_while": true, "sums": "separate"}'
SHAPE_LABELS = {
    "core": "the CPU core's `March2`",
    '{"outer_while": true, "sums": "terms_kernel"}': (
        "a chunk a launch, a terms kernel and the leaves (the default)"
    ),
    '{"outer_while": true, "sums": "in_leaves"}': "a chunk a launch, the leaves forming their terms",
    '{"outer_while": true, "sums": "separate"}': "a chunk a launch, prompt 101's three kernels",
    '{"outer_while": false, "sums": "terms_kernel"}': (
        "a launch a step, a terms kernel and the leaves"
    ),
    '{"outer_while": false, "sums": "in_leaves"}': "a launch a step, the leaves forming their terms",
    '{"outer_while": false, "sums": "separate"}': "a launch a step, prompt 101's three kernels",
    "apart": "the classes apart: prompt 101's per-class graphs, no observation",
}


def t5a() -> list[str]:
    """T5a: the first record of the timing, the device idle before half its windows."""
    records = [read_json(FIRST / "timing" / f"timing_{p}.json") for p in PROCESSES]
    rows = [
        "## T5a. The first record of (d): the device left idle before half its windows",
        "",
        "The first timing (at cdd745b, kept in `results/builder102/timing_first/`) held the "
        "device busy only at each grid's start. Within a round the two sides run one after the "
        "other, their order rotated; a `cuda` window run right after the CPU core's window "
        "follows two seconds through which the device idled (ADR-018 F's idle state). Each "
        "process's 320x120 `cuda` windows by where they ran, and the ratio this record gives:",
        "",
        "| Process | cuda first in its round, s | cuda after the core's window, s | "
        "core / cuda (medians) |",
        "|---:|---|---|---:|",
    ]
    for record in records:
        first, after = [], []
        grid_rows = [r for r in record["rounds"] if r["grid"] == "320x120"]
        for i, row in enumerate(grid_rows):
            if row["side"] != "cuda":
                continue
            previous = grid_rows[i - 1] if i > 0 else None
            if (
                previous is not None
                and previous["side"] == "core"
                and previous["round"] == row["round"]
            ):
                after.append(row["wall_s"])
            else:
                first.append(row["wall_s"])
        core = statistics.median(r["wall_s"] for r in grid_rows if r["side"] == "core")
        cuda = statistics.median(first + after)
        rows.append(
            f"| {record['process']} | {', '.join(f'{w:.3f}' for w in first)} | "
            f"{', '.join(f'{w:.3f}' for w in after)} | {core / cuda:.2f} |"
        )
    rows += [
        "",
        "The machine's state through this record is T9's rows marked first.",
        "",
    ]
    return rows


def t6(records: list[dict]) -> tuple[list[str], dict[str, float]]:
    """T6: the march's calls alone, each way, on 160x60 and 320x120."""
    rows = [
        "## T6. The march's calls alone: each shape of the graph and what it saves",
        "",
        "The window's last interval on each grid, from the window's first frame, marched by "
        "direct calls of `march(n)` for all its steps (no `CoreRun`, no row handed to the "
        "monitor), the host's wall clock around the call: the CPU core's `March2`, the "
        "device's `DeviceMarch2` in each shape of its graph, and the same steps of each class "
        "stepped as prompt 101 steps a class (each class's graph its own chunk with one wait, "
        "`DeviceTransportSolver2.advance`, the classes one after another, no observation). "
        "Five rounds a process, the ways' order rotated, the device busy first. A step's nodes "
        "outside the solves' loop and an iteration's are the graph's as recorded.",
        "",
    ]
    ratios: dict[str, float] = {}
    for grid in ("160x60", "320x120"):
        blocks = [next(d for d in r["direct"] if d["grid"] == grid) for r in records]
        steps = blocks[0]["steps"]
        rows += [
            f"### {grid}: {steps} steps a call",
            "",
            "| Way | Nodes a step | Nodes an iteration | Process 1, median ms | Process 2 | "
            "Process 3 | Median, ms a step |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        per_step: dict[str, float] = {}
        for way, label in SHAPE_LABELS.items():
            meds = [
                statistics.median(x["wall_s"] for x in b["rows"] if x["way"] == way)
                for b in blocks
            ]
            per_step[way] = statistics.median(meds) / steps
            nodes = blocks[0]["nodes"].get(way)
            rows.append(
                f"| {label} | {nodes['per_step'] if nodes else ''} | "
                f"{nodes['per_iteration'] if nodes else ''} | "
                + " | ".join(f"{m * 1e3:.1f}" for m in meds)
                + f" | {per_step[way] * 1e3:.3f} |"
            )
        ends = {x["end"] for b in blocks for x in b["rows"] if x["way"] != "apart"}
        default = per_step[DEFAULT_SHAPE]
        ratios[grid] = per_step["core"] / default
        rows += [
            "",
            f"Every call's end the same fields, the CPU core's and every shape's: "
            f"{'yes' if len(ends) == 1 else 'no'}.",
            "",
            "| Choice (against the default) | ms a step the default saves |",
            "|---|---:|",
            "| a while node over the chunk's steps, against a launch a step | "
            f"{(per_step[A_LAUNCH_A_STEP] - default) * 1e3:.3f} |",
            "| a terms kernel and the leaves, against the leaves forming their terms | "
            f"{(per_step[IN_LEAVES] - default) * 1e3:.3f} |",
            "| the nodes combined by their reader, against prompt 101's three kernels | "
            f"{(per_step[SEPARATE] - default) * 1e3:.3f} |",
            "| the classes together with the observation, against prompt 101's per-class "
            f"graphs without it | {(per_step['apart'] - default) * 1e3:.3f} |",
            "",
            f"The CPU core's call over the device's, the default shape: {ratios[grid]:.2f}.",
            "",
        ]
    return rows, ratios


def t7() -> list[str]:
    """T7: the device's time by part, from nsys."""
    record = read_json(RESULTS / "parts" / "parts.json")
    kernels = record["kernels"]
    steps = kernels["close_step_kernel"]["count"]
    rows = [
        "## T7. The device's time a step by part, on 320x120 (nsys)",
        "",
        "Every kernel and copy of a process that held the device busy and then marched T5's "
        f"window once, traced by `nsys --cuda-graph-trace=node`: {steps:,} steps (the close "
        "kernel's count). The class steps are every kernel of the classes-together step, the "
        "observation the close and the cells' observation (and the entry, once a launch), the "
        "chunk's copy the device-to-host copies (each launch's report and rows).",
        "",
        "| Part | Kernels or copies | Device us a step |",
        "|---|---:|---:|",
        f"| the class steps | {sum(v['count'] for n, v in kernels.items() if n not in ('close_step_kernel', 'observe_cells_kernel', 'entry_kernel')):,} | "
        f"{record['class steps s'] / steps * 1e6:.1f} |",
        f"| the observation | {sum(kernels[n]['count'] for n in ('close_step_kernel', 'observe_cells_kernel', 'entry_kernel') if n in kernels):,} | "
        f"{record['observation s'] / steps * 1e6:.1f} |",
        f"| the chunk's copy | {record['copies device to host']['count']:,} | "
        f"{record['copies device to host']['seconds'] / steps * 1e6:.2f} |",
        "",
        "| Kernel | Launches | Median us | us a step |",
        "|---|---:|---:|---:|",
    ]
    for name, v in sorted(kernels.items(), key=lambda kv: -kv[1]["seconds"]):
        rows.append(
            f"| `{name}` | {v['count']:,} | {v['median_us']:.1f} | {v['seconds'] / steps * 1e6:.1f} |"
        )
    rows.append("")
    return rows


def t8() -> tuple[list[str], int, int]:
    """T8: the planted defects."""
    record = read_json(RESULTS / "plants.json")
    rows = [
        "## T8. The planted defects",
        "",
        "Each an exact-text edit: a device plant in a scratch copy of `core/`, built under "
        "`-Werror` and the march's CTests (`DeviceMarch.*`) run; the stage list's in a scratch "
        "copy of the checkout, its tests run against the installed core once without the plant "
        "(a control, which passes) and once with it. Caught: a test fails.",
        "",
        "| Plant | What it does | File | Caught | Tests that failed |",
        "|---|---|---|---|---|",
    ]
    caught = 0
    equivalent = []
    for p in record["plants"]:
        failed = p.get("failed") or p.get("summary") or []
        state = (
            "not applied"
            if not p.get("applied")
            else (
                "not built"
                if not p.get("built")
                else ("yes" if p.get("caught") else "no")
            )
        )
        caught += p.get("caught", False)
        if "equivalent" in p:
            state += " (equivalent)"
            equivalent.append(f"`{p['name']}`: {p['equivalent']}.")
        rows.append(
            f"| `{p['name']}` | {p['what']} | `{p['file']}` | {state} | "
            f"{', '.join(failed) if isinstance(failed, list) else failed} |"
        )
    rows += ["", *(f"Equivalent by design, {e}" for e in equivalent), ""]
    planted = sum(1 for p in record["plants"] if "equivalent" not in p)
    return rows, caught, planted


def t9(records: list[dict]) -> list[str]:
    """T9: the machine's state through the timing."""
    rows = [
        "## T9. The machine's state through the timing",
        "",
        "Windows' busiest processes, the power state and the processor's performance before "
        "and after each timing process, and the fixed calibration loop (prompt 89's).",
        "",
        "| Process | Started | Before | After | Calibration before, us | after, us |",
        "|---:|---|---|---|---:|---:|",
    ]
    for r in records:
        rows.append(
            f"| {r['process']} | {r['started']} | {'; '.join(r['windows_before'])} | "
            f"{'; '.join(r['windows_after'])} | "
            f"{r['calibration_before']['median_s'] * 1e6:.2f} | "
            f"{r['calibration_after']['median_s'] * 1e6:.2f} |"
        )
    rows.append("")
    return rows


def generate() -> str:
    compare = read_json(RESULTS / "compare.json")
    records = timing_records()
    tests = t1()
    pairs, a_holds, c_holds = t2(compare)
    restart, b_holds = t4(compare)
    window, d_holds, ratios = t5(records)
    first = t5a()
    shapes, direct_ratios = t6(records)
    parts = t7()
    plants, caught, planted = t8()
    machine = t9(
        [
            {**r, "process": f"{r['process']} (first)"}
            for r in (
                read_json(FIRST / "timing" / f"timing_{q}.json") for q in PROCESSES
            )
        ]
        + records
    )
    d_text = ", ".join(f"{r:.2f}" for r in ratios["320x120"])
    head = [
        "# Prompt 102's tables",
        "",
        "Generated by `docs/reports/probe102/tables102.py` from `results/builder102/`; "
        "`--check` regenerates and compares. Do not edit by hand.",
        "",
        "## T0. The predictions, scored by the rules committed with them",
        "",
        "| Prediction | Reading | Verdict |",
        "|---|---|---|",
        f"| (a) every `cuda` run equals its `core` run but for the backend's name, the stage "
        f"list and the hashes | {sum(p['holds'] for p in compare['a'])} of "
        f"{len(compare['a'])} pairs (T2) | {'HOLDS' if a_holds else 'FAILS'} |",
        f"| (b) a restarted `cuda` run equals the uninterrupted one | T4 | "
        f"{'HOLDS' if b_holds else 'FAILS'} |",
        f"| (c) the device's sweeps of every class equal the CPU core's at every step | "
        f"T3 | {'HOLDS' if c_holds else 'FAILS'} |",
        f"| (d) on 320x120 the dust release's window at least {D_RATIO:g} times faster under "
        f"`cuda` | ratios {d_text} in processes 1 to 3 (T5) | "
        f"{'HOLDS' if d_holds else 'FAILS'} |",
        "",
        "Beside (d), not scored: the march's calls alone (no `CoreRun`), the CPU core's "
        "over the device's in the default shape, "
        + ", ".join(f"{g} {r:.2f}" for g, r in direct_ratios.items())
        + " (T6).",
        "",
        f"Planted defects caught: {caught} of {planted}, the equivalent ones apart (T8).",
        "",
    ]
    return "\n".join(
        head
        + tests
        + pairs
        + restart
        + window
        + first
        + shapes
        + parts
        + plants
        + machine
    )


def main() -> int:
    wrong = check_commits()
    if wrong:
        print("records made at another commit:", *wrong, sep="\n  ")
        return 1
    text = generate()
    if "--check" in sys.argv:
        if OUT.read_text(encoding="utf-8") != text:
            print("tables102.md differs from the records")
            return 1
        print("tables102.md matches the records")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

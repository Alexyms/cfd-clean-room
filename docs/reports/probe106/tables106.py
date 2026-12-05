"""Prompt 106's tables, generated from the records in results/builder106/ and results/builder106b/.

    python docs/reports/probe106/tables106.py           # writes tables106.md
    python docs/reports/probe106/tables106.py --check   # regenerates and compares
    python docs/reports/probe106/tables106.py --sort-only   # the sorting's conditions alone

Every number in ``docs/reports/phase6_fp32_ceiling.md``'s results is a cell of these
tables: T0 to T11 are round 0's (prompt 106), T0b and T12 to T17 round 1's (prompt
106b). The predictions are scored here by the rules committed before the runs
(the report's "How they are scored", one for each round). A record that names its
commit and names another than its group's (``FLOAT_COMMITS``, ``ACCOUNT_COMMITS``,
``ROUND1_COMMITS``) is refused.

Each sanitizer report is sorted by its evidence (``sort_report``), read from the
runs' logs by ``sanitize106b.py evidence`` into ``evidence.json`` (the path can be
given in ``TABLES106_EVIDENCE``, to show the check fail on an altered record):
a barrier report by the lanes of its warp, an invalid read by whether it lies
inside its allocation, an unwritten read by its kernel and line. ``--check``
also asserts the conditions that sorting rests on (``sort_failures``): no report
of a head run sorts as an error of ours or as not understood, and every plant's
report sorts as the true error it is.
"""

import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder106"
RESULTS_1 = ROOT / "results" / "builder106b"
OUT = HERE / "tables106.md"
# The build of record (CFD_CORE_CUDA=ON bash scripts/build_core.sh, CTest whole)
# was made at 9b79853, whose core/ is main's (e115ea0). The sanitizer's records
# name no commit: they were made with that build's test program and module, by
# sanitize106.py as committed in section 1's commit.
BUILD_COMMIT = "9b79853"
# The float runs, their check and their comparison were made at the predictions'
# commit, with the patch as committed (its hash is in every record).
FLOAT_COMMITS = ("9b79853",)
ACCOUNT_COMMITS = ("a3fe7e7",)
# Round 1's runs were made at its predictions' commit (core/ is main's).
ROUND1_COMMITS = ("35253b3",)
MARGIN = 0.25
# The two readings of "a quarter faster" (Alex, 2026-12-05: both reported).
MARGINS = {"the time cut by a quarter": 0.25, "a speed of 1.25": 0.20}
TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")
NAMES_320 = ("dust320", "door320", "breach320", "clean320", "seal320")
NAMES_BAND = ("dust80", "dust160")
CLASS_FIELDS = (
    "concentration, every stored frame",
    "concentration, pointwise",
    "leftover / supplied, change at the end",
    "sensor channels, every step",
)
# The class fields of the rule committed before round 0's runs (review S7): the
# sensor channels are shown in T11 and T15 but no verdict reads them.
COMMITTED_FIELDS = CLASS_FIELDS[:3]


def read_json(path: Path) -> dict:
    """A JSON record."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    """A JSON-lines record, one dict a line."""
    if not path.exists():
        return []
    return [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def check_commits() -> list[str]:
    """Records made at another commit than their group's."""
    wrong = []
    for name in ("check.json", "compare.json"):
        path = RESULTS / "float" / name
        if path.exists() and read_json(path)["commit"][:7] not in FLOAT_COMMITS:
            wrong.append(str(path.relative_to(ROOT)))
    for path in sorted((RESULTS / "float" / "runs").rglob("*.json")):
        if read_json(path)["commit"][:7] not in FLOAT_COMMITS:
            wrong.append(str(path.relative_to(ROOT)))
    runs = RESULTS / "account" / "runs.json"
    if ACCOUNT_COMMITS and runs.exists():
        commit = read_json(runs)["environment"]["commit"][:7]
        if commit not in ACCOUNT_COMMITS:
            wrong.append(str(runs.relative_to(ROOT)))
    for path in (
        RESULTS_1 / "sweep" / "check.json",
        RESULTS_1 / "sweep" / "compare.json",
        *sorted((RESULTS_1 / "sweep" / "runs").rglob("*.json")),
    ):
        if path.exists() and read_json(path)["commit"][:7] not in ROUND1_COMMITS:
            wrong.append(str(path.relative_to(ROOT)))
    for path in (
        RESULTS_1 / "wall" / "walls.json",
        RESULTS_1 / "wall" / "windows.json",
    ):
        if (
            path.exists()
            and read_json(path)["environment"]["commit"][:7] not in ROUND1_COMMITS
        ):
            wrong.append(str(path.relative_to(ROOT)))
    return wrong


def verdict(holds: bool | None) -> str:
    """A prediction's verdict."""
    return "UNKNOWN" if holds is None else ("HOLDS" if holds else "FAILS")


def sci(x: float) -> str:
    """A small number in the tables' form."""
    return f"{x:.2g}" if x else "0"


def frac(x: float) -> str:
    """A fraction in the tables' form."""
    return f"{x:.3f}"


# ---------------------------------------------------------------------------
# Section 1: the sanitizer


def sanitizer_runs() -> list[dict]:
    """Section 1's runs, in the order they were made."""
    return read_jsonl(RESULTS / "sanitizer" / "runs.jsonl")


def _state(r: dict) -> str:
    if r["timed_out"]:
        return "timed out"
    if r["context_lost"]:
        return "context lost"
    if r["exit"] == 15:
        return f"ended by hand after {r['seconds']:.0f} s"
    if r["exit"] not in (0, 1):
        return f"process ended (exit {r['exit']})"
    return "ran to its end"


def _reports(r: dict) -> int:
    return sum(r["report_kinds"].values())


def evidence() -> dict[str, dict]:
    """Every run's reports read by their evidence, by the run's log."""
    path = Path(
        os.environ.get("TABLES106_EVIDENCE", RESULTS_1 / "sanitizer" / "evidence.json")
    )
    return read_json(path) if path.exists() else {}


# The unwritten reads initcheck names, each read in the source at the line round
# 1's runs (built with -lineinfo) give: what is read before anything writes it,
# and why no result rests on it. A kernel or a line not here is not understood.
UNWRITTEN: dict[str, str] = {
    "direction_kernel | pressure.cu:982": "the conjugate gradients' next direction, "
    "`restart ? z : p * beta + z`: on a restart the select takes z, and p, read beside it, "
    "has not been written at the first restart; the value read is discarded",
    "row_kernel | pressure.cu:936": "the product pass's alpha, rz over the product: a test "
    "that applies the operator alone (the multigrid's operator test) never sets rz, and reads "
    "the product, not alpha",
    "max_partials_kernel | reductions.cu:114": "the flow solve's worst imbalance, reduced every "
    "outer iteration over the imbalance field, which imbalance_kernel writes only where the "
    "estimate is due (`words[c_estimates]`); end_kernel reads the summary only then",
    "term | reductions.cu:59": "the flow solve's absolute and signed imbalance sums (the sum "
    "plan's leaves, `leaves_kernel`), over the fields imbalance_kernel writes only where the "
    "estimate is due; read only then, as the worst",
    "batch_leaves_kernel | sums.cu:25": "the march's batched sums over every class's terms: "
    "terms_together forms no term for a class that takes no step (or, in the solve's batch, "
    "does not solve), and nothing reads that class's sum",
    "batch_leaves_kernel | pairwise.cuh:25": "the same batched sums, the leaf's loop "
    "(`pairwise_leaf`, inlined)",
}

# Round 0's build had no line tables: its unwritten reads are named by kernel, and
# each kernel below is one round 1 names with its line (the same machine code).
ROUND0_UNWRITTEN = {
    "direction_kernel": "direction_kernel | pressure.cu:982",
    "row_kernel": "row_kernel | pressure.cu:936",
    "max_partials_kernel": "max_partials_kernel | reductions.cu:114",
    "leaves_kernel": "term | reductions.cu:59",
    "batch_leaves_kernel": "batch_leaves_kernel | sums.cu:25",
}

# Kernels whose unwritten reads round 0 met only in its runs with the setters
# uninstrumented: initcheck tracks a write by instrumenting it, so a value an
# uninstrumented kernel wrote reads as unwritten. Round 1's runs with every kernel
# instrumented give none of them in the suites that ran to their end (T16b).
SETTERS_OUT_ONLY = ("finish_kernel", "finish_together", "setup_kernel", "terms_kernel")

# The barriers synccheck names (round 1's runs, built with -lineinfo), each read
# in the source: every thread of the block reaches it, since the conditions
# before it read a word that is the same for the whole block and that no block of
# the launch writes, or there is no condition before it.
BARRIER_LINES: dict[str, str] = {
    "blocks.cuh:34": "block_largest's barrier; every caller calls it with every thread "
    "(max_partials_kernel has no return before it)",
    "pairwise.cuh:75": "pairwise_combine's barrier after each level; called by every thread "
    "of the block (recirculate_together returns before it only on *c.run, which no block of "
    "the launch writes)",
    "pairwise.cuh:84": "pairwise_combine's last barrier; as at line 75",
    "transport.cu:485": "copy_check_body's __syncthreads_or; copy_check_together returns "
    "before it only on *c.run; the cell test above it sets a value, not a return",
    "transport.cu:545": "recirculate_body's barrier inside the airs' loop, whose count "
    "a.q.airs is the block's; reached under a.words[w_go], written by an earlier kernel",
    "transport.cu:553": "recirculate_body's second barrier in the same loop; as at line 545",
    "transport.cu:714": "setup_body's __syncthreads_or; setup_together calls it under "
    "a.words[w_solve], one word per class (blockIdx.y) written by an earlier kernel",
    "transport.cu:993": "last_of's opening barrier; every caller calls it with every thread "
    "of the block",
}

# The sortings that are an error of ours or unread: a head run may give none.
OURS = (
    "a divergence: ours until read",
    "beyond an allocation: ours until read",
    "a race: ours until read",
    "not understood",
)


def _unwritten_known(key: str, setters_out: bool = False) -> bool:
    """Whether an unwritten read (``kernel | file:line``) is one read in the source.

    ``setters_out``: the run left the setters uninstrumented (round 0's form).
    """
    kernel, place = (x.strip() for x in key.split("|", 1))
    if place != "?":
        return f"{kernel} | {place}" in UNWRITTEN
    if kernel in ROUND0_UNWRITTEN:
        return True
    return setters_out and kernel in SETTERS_OUT_ONLY


def barrier_divergent(ev: dict) -> list[str]:
    """The barriers of a run whose reports cannot be read as the tool's.

    Every lane of a warp at the barrier is no divergence. A lane missing from a
    warp counts against it, unless a report of the same barrier lost its "by
    thread" line to the test's interleaved output, or the tool warned that it
    dropped records in the run and the barrier's line, reported with every lane
    of some warp in the run, is one read in the source (``BARRIER_LINES``).
    """
    out = []
    dropped = ev.get("records_dropped", 0) > 0
    for key, r in ev["barrier"].items():
        if r["lanes_missing"] <= r["reports_without_thread"]:
            continue
        place = key.split(" @ ")[-1]
        if dropped and place in BARRIER_LINES and r["warps_all_32"] > 0:
            continue
        out.append(key)
    return out


def sort_report(kind: str, ev: dict | None, setters_out: bool = False) -> str:
    """A report's sorting by its evidence: ours, the tool's, the test's own, not understood.

    ``ev`` is the run's evidence (``evidence()``), read from its log; ``setters_out``
    whether the run left the setters uninstrumented (round 0's form).
    """
    if kind.startswith(("Program hit cudaErrorUnknown", "CUDA API Error: Sticky")):
        return "the context lost (999)"
    if "cudaErrorMemoryAllocation" in kind or "block dimensions" in kind:
        return "planted by the test"
    if "cudaErrorInvalidValue" in kind and "invalid argument" in kind:
        return "planted by the test"
    if kind.startswith("Host API memory access error"):
        return "a copy holding unwritten bytes; no compared result rests on them (T7)"
    if "rror buffer overflow" in kind:
        return "the tool's notice that it dropped records (T16b)"
    if ev is None:
        return "not understood"
    if kind.startswith("Barrier error detected"):
        if barrier_divergent(ev):
            return "a divergence: ours until read"
        return "every lane of the warp at the barrier: the tool's"
    if kind.startswith("Invalid __global__"):
        if all(
            k.endswith("inside its nearest allocation") for k in ev["invalid_access"]
        ):
            return "inside its allocation: the tool's"
        return "beyond an allocation: ours until read"
    if kind.startswith("Warp illegal address"):
        # A device fault at no kernel's address, after which the context is lost:
        # the fault the tools meet on these graphs (T1b's MMU faults).
        if all(k.endswith("| 0x0") for k in ev.get("illegal_address", {})):
            return "the context lost: a device fault at no kernel's address"
        return "not understood"
    if kind.startswith("Uninitialized __global__ memory read"):
        if all(_unwritten_known(k, setters_out) for k in ev["unwritten_read"]):
            return (
                "an unwritten read, read in the source (T16b); no compared result rests on "
                "it (T7)"
            )
        return "not understood"
    if "Race" in kind or "race" in kind:
        return "a race: ours until read"
    return "not understood"


def sort_failures() -> list[str]:
    """The conditions the sorting rests on, each failure named (``--check`` refuses any).

    No report of a head run (round 0's or round 1's) sorts as ours or as not
    understood; every plant run gives its tool's true report in the true form.
    """
    ev = evidence()
    failures = []
    head = [r for r in sanitizer_runs() if r["kind"] == "gtest"] + [
        r for r in round1_runs() if not r["tag"].startswith("plant_")
    ]
    for r in head:
        for kind in r["report_kinds"]:
            sorting = sort_report(
                kind, ev.get(r["log"]), r.get("exclude_setters", False)
            )
            if sorting in OURS:
                failures.append(f"{r['log']}: {kind[:50]} sorts as {sorting}")
    for r in round1_runs():
        if r["tag"].startswith("plant_") and not plant_reported(r, ev.get(r["log"])):
            failures.append(f"{r['log']}: the plant's report is not in the true form")
        if r["tag"].startswith("control_") and plant_reported(
            {**r, "tag": r["tag"].replace("control_", "plant_")}, ev.get(r["log"])
        ):
            failures.append(f"{r['log']}: the unplanted test gives the plant's report")
    return failures


def gtest_table() -> list[str]:
    """T1: every cuda GoogleTest suite under each tool, whole and with the setters left out."""
    runs = [r for r in sanitizer_runs() if r["kind"] == "gtest" and not r["tag"]]
    suites: list[str] = []
    for r in runs:
        if r["target"] not in suites:
            suites.append(r["target"])
    out = [
        "## T1. The `cuda` GoogleTests under each tool, a suite a process",
        "",
        "Each cell: the tests passed and failed, the tool's reports, and how the process ended; "
        "a second line, after a run whose context was lost or whose process ended early, the same "
        "suite with the kernels that set a graph's condition left uninstrumented (`x`). "
        f"The build of record at {BUILD_COMMIT}.",
        "",
        "| Suite | " + " | ".join(TOOLS) + " |",
        "|---|" + "---|" * len(TOOLS),
    ]
    for suite in suites:
        cells = []
        for tool in TOOLS:
            parts = []
            for r in runs:
                if r["target"] != suite or r["tool"] != tool:
                    continue
                c = r["counts"]
                mark = "x " if r["exclude_setters"] else ""
                parts.append(
                    f"{mark}{c['ok']} ok, {c['failed']} failed, {_reports(r)} reports, {_state(r)}"
                )
            cells.append("<br>".join(parts) if parts else "")
        out.append(f"| {suite} | " + " | ".join(cells) + " |")
    return out


def tool_summary_table() -> list[str]:
    """T1b: T1's runs by tool and how they ended; the driver's events over every run."""
    runs = [
        r
        for r in sanitizer_runs()
        if r["kind"] == "gtest" and not r["tag"] and r["target"] != "CudaRunDeathTest"
    ]
    out = [
        "## T1b. T1's runs by tool and by how they ended",
        "",
        "| Tool | Setters | Runs | Ran to the end | Context lost | Process ended early | "
        "Timed out or ended by hand |",
        "|---|---|---|---|---|---|---|",
    ]
    for tool in TOOLS:
        for excluded in (False, True):
            mine = [
                r
                for r in runs
                if r["tool"] == tool and r["exclude_setters"] == excluded
            ]
            if not mine:
                continue
            states = [_state(r) for r in mine]
            out.append(
                f"| {tool} | {'left out' if excluded else 'instrumented'} | {len(mine)} | "
                f"{states.count('ran to its end')} | {states.count('context lost')} | "
                f"{sum(1 for s in states if s.startswith('process ended'))} | "
                f"{sum(1 for s in states if s == 'timed out' or s.startswith('ended by hand'))} |"
            )
    events: dict[str, int] = {}
    for r in sanitizer_runs():
        for kind, n in r["events"].items():
            events[kind] = events.get(kind, 0) + n
    out += [
        "",
        "The `nvlddmkm` events of the Windows System log in the windows of every section 1 "
        "run (T1 to T6), by id and kind:",
        "",
        "| Event | Count |",
        "|---|---|",
    ]
    for kind, n in sorted(events.items(), key=lambda kv: -kv[1]):
        out.append(f"| {kind} | {n} |")
    return out


def whole_program_table() -> list[str]:
    """T1c: each tool's first run over the whole program, where its context went."""
    out = [
        "## T1c. Each tool's first run over the whole `cuda` GoogleTest program",
        "",
        "Round 0's first runs (`results/builder106/sanitizer/gtest_TOOL.log`), before the "
        "suites were run a process each (T1): the tests passed, the test running when CUDA's "
        "error 999 first appears in the log, and the last test started.",
        "",
        "| Tool | Tests passed | Test running at the first 999 | Last test started | "
        "Process's end |",
        "|---|---|---|---|---|",
    ]
    for tool in TOOLS:
        log = RESULTS / "sanitizer" / f"gtest_{tool}.log"
        if not log.exists():
            continue
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        passed = sum(1 for x in lines if x.startswith("[       OK ]"))
        running = last = "-"
        for x in lines:
            if x.startswith("[ RUN      ]"):
                last = x[12:].strip()
            if running == "-" and ("error 999" in x or "unknown error" in x):
                running = last
        end = next((x for x in reversed(lines) if x.startswith("exit ")), "-")
        out.append(
            f"| {tool} | {passed} | {running} | {last} | {end.split(' end ')[0]} |"
        )
    return out


def bisection_table() -> list[str]:
    """T3b: the conjugate gradients' first test under memcheck, its direction kernel in and out."""
    path = RESULTS / "sanitizer" / "cg_reps.txt"
    if not path.exists():
        return [
            "## T3b. The conjugate gradients' first test under memcheck",
            "",
            "Not made.",
        ]
    out = [
        "## T3b. The conjugate gradients' first test under memcheck, five times each way",
        "",
        "Round 0's bisection (`results/builder106/sanitizer/cg_reps.txt`): the test whole, "
        "and with `pressure::direction_kernel` alone left uninstrumented.",
        "",
        "| Run | Exit | Passed | Lines naming error 999 | Tool's summary |",
        "|---|---|---|---|---|",
    ]
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"(\S+): exit (\d+), ok (\d+), 999 (\d+), =+ (.*)$", line.strip())
        if m:
            out.append(
                f"| {m.group(1)} | {m.group(2)} | {m.group(3)} | {m.group(4)} | {m.group(5)} |"
            )
    return out


def kinds_table() -> list[str]:
    """T2: every report kind the tools gave on the GoogleTests, sorted by its evidence."""
    ev = evidence()
    totals: dict[tuple[str, str], list] = {}
    for r in sanitizer_runs():
        if r["kind"] != "gtest":
            continue
        for kind, n in r["report_kinds"].items():
            row = totals.setdefault((kind, r["tool"]), [0, 0, 0, set(), set()])
            row[0] += n
            row[1] += 1
            row[2] += 1 if _state(r) != "ran to its end" else 0
            if kind.startswith(("Invalid", "Barrier", "Uninitialized")):
                row[3].update(
                    k.split("::")[-1].split("<")[0] for k in r["report_kernels"]
                )
            row[4].add(sort_report(kind, ev.get(r["log"]), r["exclude_setters"]))
    out = [
        "## T2. Every report the tools gave on the GoogleTests, by kind, sorted",
        "",
        "Runs: the runs (a suite under a tool, whole or with the setters left out) that gave "
        "the kind; of them, the runs whose context was lost or whose process ended early. "
        "Sorted as: by each run's evidence read from its log (round 1, `sort_report`): a "
        "barrier report by the lanes of its warp, an invalid read by whether it lies inside "
        "its allocation, an unwritten read by its kernel (round 0's build had no line "
        "tables; T16b names the lines).",
        "",
        "| Report (numbers as #) | Tool | Reports | Runs | Of them lost or ended | "
        "Kernels named | Sorted as |",
        "|---|---|---|---|---|---|---|",
    ]
    for (kind, tool), (n, runs, lost, kernels, sortings) in sorted(totals.items()):
        out.append(
            f"| {kind.replace('|', '/')} | {tool} | {n} | {runs} | {lost} | "
            f"{', '.join(sorted(kernels)) or '-'} | {'; '.join(sorted(sortings))} |"
        )
    return out


def synccheck_table() -> list[str]:
    """T2b: synccheck's barrier reports against whether the run kept its context."""
    rows = [
        r for r in sanitizer_runs() if r["kind"] == "gtest" and r["tool"] == "synccheck"
    ]
    cells = {(a, b): 0 for a in (True, False) for b in (True, False)}
    for r in rows:
        reported = any(k.startswith("Barrier error") for k in r["report_kinds"])
        cells[(reported, _state(r) == "ran to its end")] += 1
    return [
        "## T2b. synccheck's barrier reports and the context",
        "",
        "synccheck's runs of the GoogleTests (a suite a process, whole and with the setters "
        "left out), by whether they gave a barrier report and whether they ran to their end. "
        "Under the tool's default (`--destroy-on-device-error context`) a true error also "
        "ends the context once it is reported (test 106, B2), so this table cannot tell a "
        "true report from a false one; T16b reads each report by the lanes of its warp.",
        "",
        "| | Ran to its end | Context lost or process ended |",
        "|---|---|---|",
        f"| A barrier report | {cells[(True, True)]} | {cells[(True, False)]} |",
        f"| No barrier report | {cells[(False, True)]} | {cells[(False, False)]} |",
    ]


def many_runs_table() -> list[str]:
    """T3: the 300 runs' test under memcheck, three times each way."""
    rows = [
        r
        for r in sanitizer_runs()
        if r["target"] == "CudaRun.ManyRunsLeaveNoDeviceMemoryBehind" and r["tag"]
    ]
    out = [
        "## T3. `CudaRun.ManyRunsLeaveNoDeviceMemoryBehind` under memcheck",
        "",
        f"{sum(1 for r in rows if not r['exclude_setters'])} times whole and "
        f"{sum(1 for r in rows if r['exclude_setters'])} times with the setters left "
        "uninstrumented (`planted::decide_kernel` among them); the planted solve's "
        "`sweep_kernel` is instrumented in both. The form with the setters left out did not "
        "report a true read beyond an allocation planted in that kernel (test 106, B2): its "
        "quiet runs show the test passing, not the kernel checked (T17 shows round 1's form "
        "report it).",
        "",
        "| Run | Setters left out | Passed | Reports | Kernels named | Ended | Driver events |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        kernels = ", ".join(
            f"{k.split('::')[-1]} {n}" for k, n in r["report_kernels"].items()
        )
        out.append(
            f"| {r['tag']} | {'yes' if r['exclude_setters'] else 'no'} | {r['counts']['ok']} | "
            f"{_reports(r)} | {kernels or '-'} | {_state(r)} | {sum(r['events'].values())} |"
        )
    return out


def parity_table() -> list[str]:
    """T4: the device's parity modules under memcheck and racecheck."""
    rows = [r for r in sanitizer_runs() if r["kind"] == "pytest"]
    out = [
        "## T4. The device's parity modules under memcheck and racecheck",
        "",
        "Selection `first-cases`: the first collected case of every test function (the "
        "momentum module's such run ran out its 600 s, and the rest were cut to one case); "
        "`first-case`: the first case of the first test function. `CFD_REQUIRE_CUDA=1`. Passed "
        "and failed are pytest's; reports are the tool's.",
        "",
        "| Module | Tool | Setters left out | Selection | Passed | Failed | Reports | Ended | "
        "Seconds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        c = r["counts"]
        out.append(
            f"| {r['target'].split('/')[-1]} | {r['tool']} | "
            f"{'yes' if r['exclude_setters'] else 'no'} | {r['select'] or 'whole'} | {c['ok']} | "
            f"{c['failed']} | {_reports(r)} | {_state(r)} | "
            f"{r['seconds']:.0f} |"
        )
    return out


def standalone_table() -> list[str]:
    """T5: the standalone program, a while node set from the device, nothing of ours."""
    rows = [r for r in sanitizer_runs() if r["kind"] == "standalone"]
    modes: list[str] = []
    for r in rows:
        if r["target"] not in modes:
            modes.append(r["target"])
    tools = ("plain", *TOOLS)
    out = [
        "## T5. `conditional106.cu`: a while node whose condition the device sets",
        "",
        "Runs whose array was right, of the runs made (50 iterations each); a run that is not "
        "right lost its context (error 999) unless the cell says otherwise.",
        "",
        "| Mode | " + " | ".join(tools) + " |",
        "|---|" + "---|" * len(tools),
    ]
    for mode in modes:
        cells = []
        for tool in tools:
            mine = [r for r in rows if r["target"] == mode and r["tool"] == tool]
            right = sum(1 for r in mine if r["standalone_right"])
            lost = sum(1 for r in mine if r["context_lost"])
            other = len(mine) - right - lost
            cells.append(
                f"{right}/{len(mine)}" + (f" ({other} other)" if other else "")
            )
        out.append(f"| {mode} | " + " | ".join(cells) + " |")
    return out


def death_table() -> list[str]:
    """T6: the death test under each tool."""
    rows = [r for r in sanitizer_runs() if r["target"] == "CudaRunDeathTest"]
    out = [
        "## T6. `CudaRunDeathTest` under each tool",
        "",
        "The test forks a child that plants a kernel's fault (error 700) and asserts the "
        "status. Under the tool the child does not end within the limit.",
        "",
        "| Tool | Limit (s) | Ended |",
        "|---|---|---|",
    ]
    for r in rows:
        out.append(f"| {r['tool']} | {r['seconds']:.0f} | {_state(r)} |")
    return out


def share_table() -> list[str]:
    """T6b: the turbulence module three at once, the debugger interface on."""
    rows = read_jsonl(RESULTS / "share.jsonl")
    out = [
        "## T6b. The turbulence module, three processes at once, the debugger interface on",
        "",
        "Prompt 105b's measure (`share106.py` over `share105.py`): three processes each "
        "repeating `tests/test_core_cuda_turbulence.py` for 300 s, six times; the "
        "`nvlddmkm` events of the Windows System log in each repetition's window, CUDA's error "
        "719 counted in the processes' output (as T13 of prompt 105b counts them).",
        "",
        "| Repetition | Seconds | Module runs, by process | Event 13 | Event 153 | Other events | "
        "Processes that met error 719 | Matches of 719 in their output | Every run passed | "
        "Users before |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        other = {k: v for k, v in r["events"].items() if k not in ("13", "153")}
        out.append(
            f"| {r['rep']} | {r['seconds']:.0f} | {[p['runs'] for p in r['processes']]} | "
            f"{r['event13']} | {r['event153']} | {other or '-'} | "
            f"{sum(1 for p in r['processes'] if p['device_errors'])} | {r['device_errors']} | "
            f"{'yes' if r['all_passed'] else 'no'} | {len(r['device_users_before'])} |"
        )
    if rows:
        out.append(
            f"| all | {sum(r['seconds'] for r in rows):.0f} | "
            f"{sum(p['runs'] for r in rows for p in r['processes'])} runs | "
            f"{sum(r['event13'] for r in rows)} | {sum(r['event153'] for r in rows)} | | "
            f"{sum(1 for r in rows for p in r['processes'] if p['device_errors'])} | "
            f"{sum(r['device_errors'] for r in rows)} | "
            f"{'yes' if all(r['all_passed'] for r in rows) else 'no'} | |"
        )
    for r in rows:
        text = RESULTS / "share" / f"rep{r['rep']}_events.txt"
        if r["device_errors"] and text.exists():
            out += [
                "",
                f"Repetition {r['rep']}'s `nvlddmkm` events, as the System log holds them "
                "(time, id, text):",
                "",
                *[
                    f"- `{x.strip()}`"
                    for x in text.read_text(encoding="utf-8").splitlines()
                    if x
                ],
            ]
    return out


def poison_table() -> list[str]:
    """T7: the device's allocations filled with a poison byte, the parity re-run."""
    folder = RESULTS / "poison"
    out = [
        "## T7. Every arena and pinned buffer filled with a poison byte",
        "",
        "`poison106.py`'s copy of `core/` (the patch `results/builder106/poison.patch`), built "
        "with CUDA on and -Werror: every device arena and pinned host buffer filled with the "
        "byte `CFD_PROBE106_POISON` names when it is allocated. A carved cell field nothing "
        "has written, downloaded (`poison_check.cpp`):",
        "",
    ]
    check = folder / "check.txt"
    if check.exists():
        out += [
            f"- {x}"
            for x in check.read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
    out += [
        "",
        "| Byte | CTest's `cuda` label | Device parity modules |",
        "|---|---|---|",
    ]
    for byte in ("unset", "0xff", "0x41"):
        ctest = folder / f"ctest_{byte}.log"
        parity = folder / f"parity_{byte}.log"
        c = "not run"
        if ctest.exists():
            lines = [
                x
                for x in ctest.read_text(encoding="utf-8").splitlines()
                if "tests passed" in x
            ]
            c = lines[-1].strip() if lines else "no summary"
        p = "not run"
        if parity.exists():
            lines = [
                x
                for x in parity.read_text(encoding="utf-8").splitlines()
                if " in " in x
            ]
            p = lines[-1].strip() if lines else "no summary"
        out.append(f"| {byte} | {c} | {p} |")
    return out


def asan_table() -> list[str]:
    """T7b: the cuda GoogleTests with AddressSanitizer on the host code."""
    log = RESULTS / "asan" / "gtest.log"
    if not log.exists():
        return [
            "## T7b. The `cuda` GoogleTests under AddressSanitizer",
            "",
            "Not made.",
        ]
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    summary = [x for x in lines if x.startswith("[  PASSED  ]")]
    failed = [x for x in lines if x.startswith("[  FAILED  ]") and "(" in x]
    errors = [x for x in lines if "ERROR: AddressSanitizer" in x]
    leaks = [x for x in lines if "ERROR: LeakSanitizer" in x]
    # Each leak's allocating library: the frame after the allocator's own.
    origins: set[str] = set()
    for i, x in enumerate(lines):
        if "Direct leak" in x or "Indirect leak" in x:
            for follow in lines[i + 1 : i + 4]:
                found = re.search(r"\((/[^+)]+)\+", follow) if "#1 " in follow else None
                if found:
                    origins.add(found.group(1))
    death = RESULTS / "asan" / "death_noleaks.log"
    death_line = "not run"
    if death.exists():
        d = [
            x
            for x in death.read_text(encoding="utf-8").splitlines()
            if x.startswith("[  ")
        ]
        death_line = d[-1].strip() if d else "no summary"
    return [
        "## T7b. The `cuda` GoogleTests under AddressSanitizer",
        "",
        "Every host function of the core and of the `.cu` files' host side built with "
        "`-fsanitize=address` (`docs/reports/probe106/asan_build.sh`), the program run whole "
        "without compute-sanitizer (`ASAN_OPTIONS=protect_shadow_gap=0`).",
        "",
        "| Passed | Failed | AddressSanitizer errors | LeakSanitizer reports | Leaks allocated "
        "in | The death test alone, leak detection off |",
        "|---|---|---|---|---|---|",
        f"| {'; '.join(summary) or '-'} | {'; '.join(failed) or 'none'} | {len(errors)} | "
        f"{len(leaks)} | {', '.join(sorted(origins)) or '-'} | {death_line} |",
    ]


# ---------------------------------------------------------------------------
# Section 2: the time account and the bounds


def account() -> dict | None:
    """The time account's record, if made."""
    path = RESULTS / "account" / "account.json"
    return read_json(path) if path.exists() else None


def runs_record() -> dict | None:
    """The time account's runs, if made."""
    path = RESULTS / "account" / "runs.json"
    return read_json(path) if path.exists() else None


def bounds() -> dict:
    """Bound 1 of each candidate alone and together."""
    a = account()
    return {} if a is None else a["bounds"]


def _clocks(c: dict | None) -> str:
    if not c or not c.get("samples"):
        return "no samples"
    return (
        f"SM {c['sm_median']:.0f} MHz ({c['sm_min']:.0f} to {c['sm_max']:.0f}), "
        f"utilisation {c['util_median']:.0f}%, {c['samples']} samples"
    )


def account_runs_table() -> list[str]:
    """T8a: the four runs of the time account, their wall times and the device's clocks."""
    r = runs_record()
    if r is None:
        return ["## T8a. The time account's runs", "", "Not made."]
    out = [
        "## T8a. The 320x120 dust release under `cuda`, four times in one session",
        "",
        "Through `scripts/run_scenario.py`, alone on the device (the processes on it listed "
        "before each), held busy a second before each, the clocks sampled every 100 ms. "
        "Every run file is prompt 105b's T18 `cuda` file in every dataset but the attributes "
        "listed.",
        "",
        "| Run | Wall (s) | Clocks | Users before | Datasets differing from T18's | "
        "Attributes differing |",
        "|---|---|---|---|---|---|",
    ]
    for way, row in r["runs"].items():
        d = row.get("against T18's cuda run", {})
        out.append(
            f"| {way} | {row['wall_seconds']:.1f} | {_clocks(row.get('clocks'))} | "
            f"{len(row['device_users_before'])} | {len(d.get('differing datasets', []))} | "
            f"{', '.join(d.get('differing attributes', [])) or 'none'} |"
        )
    out += ["", "Windows before: " + "; ".join(r.get("windows_before", []))]
    return out


def account_table() -> list[str]:
    """T8: the run divided by phase and between the device and the host."""
    a = account()
    if a is None:
        return ["## T8. The time account", "", "Not made."]
    g = a["graph"]
    wall = a["wall_seconds"]
    out = [
        "## T8. Where the 320x120 dust release's time goes under `cuda`",
        "",
        f"From the graph-traced run, whose records are whole ({g['dropped_records']} dropped): "
        f"{g['graph_launches']} graph launches, {g['span_seconds']:.1f} s profiled against "
        f"{wall:.1f} s unprofiled (the median of the two plain runs, T8a). A phase's device "
        "time is its graphs' time on the device.",
        "",
        "| Phase | From (s) | To (s) | Seconds | Device | Host |",
        "|---|---|---|---|---|---|",
    ]
    for r in a["phases"]:
        out.append(
            f"| {r['phase']} | {r['from']:.1f} | {r['to']:.1f} | {r['seconds']:.1f} | "
            f"{r['device_seconds']:.1f} | {r['host_seconds']:.1f} |"
        )
    d = g["division"]
    span = g["span_seconds"]
    out += [
        "",
        "| Part of the graph-traced run | Seconds | Of its timeline |",
        "|---|---|---|",
    ]
    for label, key in (
        (
            "the device busy (graphs, kernels outside them, copies)",
            "device_busy_seconds",
        ),
        ("the host waiting in a CUDA call", "host_waiting_seconds"),
        ("the host's own work (outside the waits)", "host_own_seconds"),
        (
            "the device busy while the host waits",
            "device_busy_while_host_waits_seconds",
        ),
        (
            "the device busy while the host works",
            "device_busy_while_host_works_seconds",
        ),
        (
            "the device idle while the host works",
            "device_idle_while_host_works_seconds",
        ),
        ("the host waiting while the device is idle", "host_waits_device_idle_seconds"),
    ):
        out.append(f"| {label} | {d[key]:.1f} | {frac(d[key] / span)} |")
    out += ["", "| CUDA call (graph-traced run) | Count | Seconds |", "|---|---|---|"]
    for name, row in sorted(g["api"].items(), key=lambda kv: -kv[1]["seconds"])[:6]:
        out.append(f"| {name} | {row['count']} | {row['seconds']:.2f} |")
    return out


def stages_table() -> list[str]:
    """T8b: the device's kernel time by stage over the run."""
    a = account()
    if a is None:
        return ["## T8b. The device's time by stage", "", "Not made."]
    wall = a["wall_seconds"]
    n = a["node"]
    flow_graph = sum(g["seconds"] for g in a["flow_graphs"])
    out = [
        "## T8b. The device's kernel time by stage, over the whole run",
        "",
        "The flow solve's stages from the node-traced run, whose flow records are whole "
        f"(the stopping rule's median kernel ran {a['outer']} times, the run's outer count); "
        "the march's from its node-traced windows, each interval's kernel time a step times "
        "its steps (T8c). The flow solve's kernels take "
        f"{n['kernel_seconds']:.2f} s of its graphs' {flow_graph:.2f} s on the device: the rest "
        "is the graphs' own time between their nodes.",
        "",
        "| Stage | Part of | Kernel seconds | Of the unprofiled wall |",
        "|---|---|---|---|",
    ]
    march_stages = {
        "flux",
        "sweeps",
        "implicit set-up and close",
        "class step, other",
        "march's loop",
    }
    for stage, s in sorted(
        a["stages"].items(), key=lambda kv: -kv[1]["kernel_seconds"]
    ):
        part = "march" if stage in march_stages else "flow solve"
        if stage == "reductions":
            part = "both"
        out.append(
            f"| {stage} | {part} | {s['kernel_seconds']:.2f} | "
            f"{frac(s['kernel_seconds'] / wall)} |"
        )
    total = sum(s["kernel_seconds"] for s in a["stages"].values())
    out.append(f"| all | | {total:.2f} | {frac(total / wall)} |")
    return out


def stage_rules_table() -> list[str]:
    """T8d: the assignment of each kernel to a stage, as the account applied it."""
    a = account()
    if a is None:
        return ["## T8d. The kernels' stages", "", "Not made."]
    out = [
        "## T8d. Each kernel's stage (`account106.STAGES`, the first rule that matches)",
        "",
        "A kernel's demangled name is matched against the rules in order: its namespace "
        "fragment, then its name among the rule's names (every name of the namespace where "
        "the rule names none). The three candidates of ADR-018 H are `flux`, `sweeps` and "
        "`vcycle`.",
        "",
        "| Stage | Namespace | Kernels |",
        "|---|---|---|",
    ]
    for stage, space, names in a["stage_rules"]:
        out.append(
            f"| {stage} | {('`' + space + '`') if space else 'any'} | "
            f"{', '.join(f'`{n}`' for n in names) if names else 'every other'} |"
        )
    return out


def march_table() -> list[str]:
    """T8c: the march's intervals, their windows and their estimates."""
    a = account()
    if a is None:
        return ["## T8c. The march's intervals", "", "Not made."]
    out = [
        "## T8c. The march's three intervals and their node-traced windows",
        "",
        "Steps: the interval's steps in the plain run's file (split at the release's start and "
        "end). Window steps: the steps the windows traced in that interval's graph. Kernel "
        "seconds: the windows' kernel time a step times the interval's steps; graph seconds: "
        "the interval's graphs' time on the device in the graph-traced run.",
        "",
        "| Interval | Steps | Window steps | Kernel seconds | Graph seconds | Sweeps' share | "
        "Flux's share |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in a["march"]:
        out.append(
            f"| {m['interval'] + 1} | {m['steps']} | {m['window_steps']} | "
            f"{m['kernel_seconds']:.2f} | {m['graph']['seconds']:.2f} | "
            f"{frac(m['shares'].get('sweeps', 0.0))} | {frac(m['shares'].get('flux', 0.0))} |"
        )
    w = read_json(RESULTS / "account" / "windows.json")
    out += [
        "",
        "| Window | Delay, duration (s) | Exit | Kernels | Dropped records | Clocks |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in w["windows"].items():
        acc = a["windows"][name]
        out.append(
            f"| {name} | {row['delay_duration'][0]:.0f}, {row['delay_duration'][1]:.0f} | "
            f"{row['exit']} | {acc['kernels']} | {acc['dropped_records']} | "
            f"{_clocks(row.get('clocks'))} |"
        )
    out += [
        "",
        "An exit of 143: nsys ends the run when its window closes. The whole node-traced run "
        f"of T8a dropped {a['node']['dropped_records']} records, every one of the march's.",
    ]
    return out


def bounds_table() -> list[str]:
    """T9: bound 1 of each candidate, alone and together, against the quarter; bound 2."""
    b = bounds()
    if not b:
        return ["## T9. Bound 1", "", "Not made."]
    a = account()
    by_graph = a["bounds_by_graph_time"]
    out = [
        "## T9. Bound 1: the run with the candidate's device time at zero",
        "",
        "The candidate's kernel time over the unprofiled wall time (the bound scored); beside "
        "it the same with the march's stages read as shares of the march's graph time, which "
        "counts the graphs' own time between nodes with the kernels. A march chunk is one "
        "launch the host waits for whole, and the host and the device overlap by "
        f"{a['graph']['division']['device_busy_while_host_works_seconds']:.1f} s in the run "
        f"(T8), so a stage's device time lies on the run's path. Alex's margin: {MARGIN}.",
        "",
        "| Candidate | Kernel seconds | Bound 1 | Bound 1, the graphs' time | Reaches the margin |",
        "|---|---|---|---|---|",
    ]
    for key, row in b.items():
        out.append(
            f"| {key} | {row['kernel_seconds']:.2f} | {frac(row['bound1'])} | "
            f"{frac(by_graph[key]['bound1'])} | {'yes' if row['reaches_margin'] else 'no'} |"
        )
    check = RESULTS / "ncu_check.txt"
    if check.exists():
        refusal = [
            x for x in check.read_text(encoding="utf-8").splitlines() if "ERR_" in x
        ]
        out += [
            "",
            "Bound 2 is open: `ncu` (2026.2.1) on a one-kernel program refuses the counters:",
            "",
            *[f"> {x.strip()}" for x in refusal],
        ]
    return out


# ---------------------------------------------------------------------------
# Section 3: the flux in float


def float_check() -> dict | None:
    """The check on prompt 87's captured faces."""
    path = RESULTS / "float" / "check.json"
    return read_json(path) if path.exists() else None


def float_compare() -> dict | None:
    """The band readings of the float runs."""
    path = RESULTS / "float" / "compare.json"
    return read_json(path) if path.exists() else None


def _item(pair: dict, name: str) -> dict | None:
    for it in pair["comparison"]["items"]:
        if it["name"] == name:
            return it
    return None


def beyond_limit(pair: dict) -> list[str]:
    """The committed class fields of a pair that read above their limit (review S7)."""
    out = []
    for name in COMMITTED_FIELDS:
        it = _item(pair, name)
        if it and it["detail"]["difference"] > it["detail"]["limit"]:
            out.append(name)
    return out


def check_table() -> list[str]:
    """T10: the float flux on prompt 87's captured faces."""
    c = float_check()
    if c is None:
        return ["## T10. The float flux on captured faces", "", "Not made."]
    s = c["summary"]
    rows = c["modes"]["all"]["rows"]
    out = [
        "## T10. The float flux on prompt 87's captured faces",
        "",
        f"The patch's module (`~/build/f106`, patch sha256 `{c['patch_sha256'][:12]}`) on every "
        f"captured `advective_flux` call ({s['calls']}), against the captured output, the "
        "reference's (which the CPU core equals bit for bit). Switch unset: every bit "
        f"equal ({s['off_differing_faces']} faces differ). Switch at `all`: by capture below. "
        f"An amount of single precision's size is a call's largest face difference over its "
        f"largest face flux between {s['single_size'][0]:g} and {s['single_size'][1]:g}; "
        f"holds: {'yes' if s['holds'] else 'no'}.",
        "",
        "| Capture | Calls | With flux | Faces with flux | Faces differing | Largest over scale, "
        "least to most | Per face, median of medians |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ("dust80", "dust320", "flow80"):
        mine = [r for r in rows if r["capture"] == name]
        with_flux = [r for r in mine if r["nonzero_faces"]]
        scales = sorted(r["largest_over_scale"] for r in with_flux)
        medians = sorted(r["per_face_median"] for r in with_flux)
        out.append(
            f"| {name} | {len(mine)} | {len(with_flux)} | "
            f"{sum(r['nonzero_faces'] for r in mine)} | "
            f"{sum(r['differing_faces'] for r in mine)} | "
            f"{sci(scales[0]) if scales else '-'} to {sci(scales[-1]) if scales else '-'} | "
            f"{sci(medians[len(medians) // 2]) if medians else '-'} |"
        )
    return out


def band_table() -> list[str]:
    """T11: the float runs against their double runs, ADR-017 H's reading."""
    c = float_compare()
    if c is None:
        return ["## T11. The float flux's band readings", "", "Not made."]
    out = [
        "## T11. The flux in float on the CPU core against the double runs (ADR-017 H)",
        "",
        "Each class field's difference over the reference's largest, its tier and the limit; "
        "the flipped Jacobi stops counted from the run files' sweep counts; the decisions that "
        "moved. Double runs: prompt 105's `core` runs for 320x120 (c524f3d; the CPU core's "
        "arithmetic is main's), made here with the switch unset for 80x30 and 160x60.",
        "",
        "| Scenario | Verdict | Flipped class-steps | Concentration, frames | Pointwise | "
        "Leftover's change | Sensor channels | Decisions moved |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in (*NAMES_320, *NAMES_BAND):
        pair = c["pairs"].get(name)
        if pair is None:
            continue
        comp = pair["comparison"]
        flips = comp["flips"]
        flipped = "unknown" if flips is None else str(sum(flips["differ"]))
        cells = []
        for field in CLASS_FIELDS:
            it = _item(pair, field)
            d = it["detail"]
            tier = {
                "inside the spread": "inside",
                "between the spread and the limit": "middle",
                "beyond the limit": "beyond",
            }.get(d["tier"], d["tier"])
            cells.append(f"{sci(d['difference'])} ({tier}; limit {sci(d['limit'])})")
        moved = []
        for it in comp["items"]:
            if it["criterion"] == "decision" and not it["passed"]:
                d = it["detail"]
                moved.append(
                    f"{it['name']}: {d.get('moved one', 0)} by one, {d.get('moved more', 0)} more"
                )
        out.append(
            f"| {name} | {comp['verdict']} | {flipped} | " + " | ".join(cells) + f" | "
            f"{'; '.join(moved) or 'none'} |"
        )
    inert = c.get("inert")
    if inert is not None:
        out += [
            "",
            "The patched build with the switch unset, the 80x30 dust release, against prompt "
            f"105's `core` run: {len(inert['differing datasets'])} of {inert['datasets']} "
            f"datasets differ, {len(inert['differing attributes'])} attributes beside the "
            "measured ones.",
        ]
    return out


# ---------------------------------------------------------------------------
# Round 1 (prompt 106b)


def walls() -> dict | None:
    """Round 1's five walls of record, if made."""
    path = RESULTS_1 / "wall" / "walls.json"
    return read_json(path) if path.exists() else None


def wall_bounds() -> dict | None:
    """Round 1's bound 1 on the walls of record, if made."""
    path = RESULTS_1 / "wall" / "bounds.json"
    return read_json(path) if path.exists() else None


def walls_table() -> list[str]:
    """T12: the five walls on three clocks, the machine before each, the clock's steps."""
    w = walls()
    if w is None:
        return ["## T12. The wall of record", "", "Not made."]
    out = [
        "## T12. The 320x120 dust release under `cuda`, five times, on three clocks",
        "",
        "Round 1 (`wall106b.py walls`): the scenario of round 0's account (105b's T18) "
        "through `scripts/run_scenario.py`, unprofiled, one after another, the device "
        "held busy a second before each. Windows: `[DateTime]::UtcNow.Ticks` read through "
        "`powershell.exe` before the launch and after the exit (the two calls' spans beside, "
        "s). WSL2's steps: the steps of `time.time` against `time.perf_counter`, sampled "
        "every 100 ms through the run, of more than 50 ms. Before: the uptime, the Windows "
        "processes over a tenth of a core in a sampled second (per cent of one core), the "
        "device's other users.",
        "",
        "| Run | Windows (s) | Calls' spans (s) | `perf_counter` (s) | `time.time` (s) | "
        "WSL2's steps (s) | Uptime (h) | Processes before | Users before | Clocks | "
        "Datasets differing from T18's |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for way, r in w["runs"].items():
        st = r["state_before"]
        against = r["against T18's cuda run"]
        steps = (
            ", ".join(f"{x['step_seconds']:+.2f}" for x in r["clock_steps"]) or "none"
        )
        out.append(
            f"| {way} | {r['windows_wall_seconds']:.2f} | {r['windows_bracket_seconds']:.2f} | "
            f"{r['perf_counter_wall_seconds']:.2f} | {r['time_wall_seconds']:.2f} | {steps} | "
            f"{float(st['uptime_hours']):.1f} | {'; '.join(st['processes']) or 'none'} | "
            f"{len(st['device_users'])} | {_clocks(r.get('clocks'))} | "
            f"{len(against['differing datasets'])} |"
        )
    b = wall_bounds()
    if b is not None:
        walls_by = b["walls"]
        out += [
            "",
            "| Clock | Median (s) | Least to most (s) |",
            "|---|---|---|",
        ]
        for clock in ("windows", "perf_counter", "time"):
            v = sorted(walls_by[clock])
            out.append(
                f"| {clock} | {v[len(v) // 2]:.2f} | {v[0]:.2f} to {v[-1]:.2f} |"
            )
    r0 = runs_record() or {}
    t18 = ROOT / "results" / "builder105b" / "end_to_end.json"
    t18_wall = read_json(t18)["runs"]["cuda"]["wall_seconds"] if t18.exists() else None
    out += [
        "",
        "Beside it, round 0's two plain runs (T8a, `perf_counter`): "
        + ", ".join(
            f"{x:.2f} s" for x in (account() or {}).get("unprofiled_wall_seconds", [])
        )
        + f", Windows before them: {'; '.join(r0.get('windows_before', [])[:3])}; and "
        + (
            f"105b's T18 (`perf_counter`): {t18_wall:.2f} s."
            if t18_wall
            else "105b's T18: not found."
        )
        + f" Windows before round 1's runs: {'; '.join(w['windows_before'][:4])}.",
    ]
    return out


def wall_bounds_table() -> list[str]:
    """T13: bound 1 on the wall of record, both readings of the margin."""
    b = wall_bounds()
    if b is None:
        return ["## T13. Bound 1 on the wall of record", "", "Not made."]
    session = b.get("bounds_this_session") or {}
    march = b.get("march_from_windows") or {}
    out = [
        "## T13. Bound 1 on the wall of record",
        "",
        "Each candidate's kernel seconds of round 0's account (T8b, the numerators of "
        f"record) over the median wall on Windows' clock ({b['median_windows_wall']:.2f} s, "
        "T12), and over each of the five (least to most). Beside it, not scored: the march's "
        "stages from four node-traced windows made in the same session as T12 (round 0's "
        "windows, their delays scaled by the median wall over round 0's; "
        f"{', '.join(f'{k} at {v[0]:g} s for {v[1]:g} s' for k, v in march.get('delays', {}).items())}; "
        f"window steps {march.get('window_steps', [])} of {march.get('steps', [])}), the "
        "V-cycle's from round 0's node trace. The two readings of the margin: the run's time "
        "cut by a quarter (bound 1 at least 0.25) and a speed of 1.25 (the time cut by a "
        "fifth, bound 1 at least 0.20). Share to remove: the part of the stage's device "
        "time that would have to go for the run to reach the margin, on each reading.",
        "",
        "| Candidate | Kernel seconds (T8b) | Bound 1 | Over the five | Kernel seconds, this "
        "session | Bound 1, this session | Reaches 0.25 | Reaches 0.20 | Share to remove at "
        "0.25 | Share to remove at 0.20 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    stages = march.get("stages", {})
    vcycle = b["numerators_round0"]["vcycle"]
    here_of = {
        "flux": stages.get("flux", 0.0),
        "sweeps": stages.get("sweeps", 0.0),
        "vcycle": vcycle,
        "flux+sweeps+vcycle": stages.get("flux", 0.0)
        + stages.get("sweeps", 0.0)
        + vcycle,
    }
    quarter, fifth = "a quarter of the run's time", "a speed of 1.25"
    for key, row in b["bounds"].items():
        lo, hi = row["bound1_range"]
        need = row["removed_needed"]
        cut = [
            frac(need[n]) if need[n] <= 1 else "more than all" for n in (quarter, fifth)
        ]
        out.append(
            f"| {key} | {row['kernel_seconds']:.2f} | {frac(row['bound1_median'])} | "
            f"{frac(lo)} to {frac(hi)} | {here_of[key]:.2f} | {frac(session.get(key, 0.0))} | "
            f"{'yes' if row['reaches'][quarter] else 'no'} | "
            f"{'yes' if row['reaches'][fifth] else 'no'} | {cut[0]} | {cut[1]} |"
        )
    return out


def sweep_check() -> dict | None:
    """Round 1's check that the float sweep ran, if made."""
    path = RESULTS_1 / "sweep" / "check.json"
    return read_json(path) if path.exists() else None


def sweep_compare() -> dict | None:
    """Round 1's band readings of the float sweeps, if made."""
    path = RESULTS_1 / "sweep" / "compare.json"
    return read_json(path) if path.exists() else None


def sweep_check_table() -> list[str]:
    """T14: the float sweep on fixed inputs, by the switch's setting."""
    c = sweep_check()
    if c is None:
        return ["## T14. The float sweep on fixed inputs", "", "Not made."]
    s_ = c["summary"]
    out = [
        "## T14. The float sweep on fixed inputs (the check that it ran)",
        "",
        f"The copy's `implicit_step` (patch sha256 `{c['patch_sha256'][:12]}`, "
        "`float_sweep.patch`, its form in `make_sweep_patch.py`) on the parity test's "
        "planted transport-like systems (`_jacobi_arguments`, tolerance 1e-10, cap 200), each "
        "setting in its own process; `record` is the build of record's module. Float values: "
        "the unknowns' stored values that are float values exactly. Holds: "
        f"{'yes' if s_['holds'] else 'no'} (at `all` every value of a solve that swept is a "
        "float value and the field differs from the record's; at `transport` and unset every "
        "bit is the record's).",
        "",
        "| System | " + " | ".join(c["modes"]) + " |",
        "|---|" + "---|" * len(c["modes"]),
    ]
    cases = [r["case"] for r in next(iter(c["modes"].values()))["rows"]]
    record = {r["case"]: r for r in c["modes"]["record"]["rows"]}
    for case in cases:
        cells = []
        for mode in c["modes"].values():
            r = next(x for x in mode["rows"] if x["case"] == case)
            same = (
                "same bits"
                if r["out_sha256"] == record[case]["out_sha256"]
                else "differs"
            )
            cells.append(
                f"{r['sweeps']} sweeps, {'converged' if r['converged'] else 'at the cap'}, "
                f"{r['float_exact']} of {r['unknowns']} float values, {same}"
            )
        out.append(f"| {case} | " + " | ".join(cells) + " |")
    return out


def sweep_band_table() -> list[str]:
    """T15: the float sweeps against the double runs (ADR-017 H), the stops, the shares."""
    c = sweep_compare()
    if c is None:
        return ["## T15. The float sweeps' band readings", "", "Not made."]
    out = [
        "## T15. The class step's sweeps in float on the CPU core against the double runs",
        "",
        "As T11 reads the flux: each class field's difference over the reference's largest, "
        "its tier and the limit; the class steps whose Jacobi sweep count differs (flipped "
        "stops, from the run files' sweep counts), and of all class-steps those whose float "
        "solve ran to the cap and those whose double solve did; the decisions that moved; the "
        "budget items that fail; and the stored "
        "concentration values (every frame of every class, nonzero) that are float values "
        "exactly, in the float run and in its double run. Double runs: prompt 105's `core` "
        "runs, round 0's double 160x60 run.",
        "",
        "| Scenario | Verdict | Class-steps flipped | At the cap, float | At the cap, double | "
        "Concentration, frames | Pointwise | Leftover's change | Sensor channels | Decisions "
        "moved | Budgets failing | Float values, float run | Float values, double run |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in (*NAMES_320, *NAMES_BAND):
        pair = c["pairs"].get(name)
        if pair is None:
            continue
        comp = pair["comparison"]
        flips = comp["flips"]
        flipped = (
            "unknown"
            if flips is None
            else f"{sum(flips['differ'])} of {flips['steps'] * len(flips['differ'])}"
        )
        capped = (
            ["unknown", "unknown"]
            if flips is None
            else [str(sum(flips["capped_other"])), str(sum(flips["capped_ref"]))]
        )
        budgets = [
            it["name"]
            for it in comp["items"]
            if it["criterion"] != "decision"
            and not it["passed"]
            and "budget" in it["name"].lower()
        ]
        cells = []
        for field in CLASS_FIELDS:
            it = _item(pair, field)
            d = it["detail"]
            tier = {
                "inside the spread": "inside",
                "between the spread and the limit": "middle",
                "beyond the limit": "beyond",
            }.get(d["tier"], d["tier"])
            cells.append(f"{sci(d['difference'])} ({tier}; limit {sci(d['limit'])})")
        moved = []
        for it in comp["items"]:
            if it["criterion"] == "decision" and not it["passed"]:
                d = it["detail"]
                moved.append(
                    f"{it['name']}: {d.get('moved one', 0)} by one, {d.get('moved more', 0)} more"
                )
        fs, ds = pair["float_share"], pair["double_share"]
        out.append(
            f"| {name} | {comp['verdict']} | {flipped} | {capped[0]} | {capped[1]} | "
            + " | ".join(cells)
            + f" | {'; '.join(moved) or 'none'} | {'; '.join(budgets) or 'none'} | "
            f"{fs['float_exact']} of {fs['nonzero']} | {ds['float_exact']} of {ds['nonzero']} |"
        )
    inert = c.get("inert")
    if inert is not None:
        out += [
            "",
            "The patched build with the switch unset, the 80x30 dust release, against prompt "
            f"105's `core` run: {len(inert['differing datasets'])} of {inert['datasets']} "
            f"datasets differ, {len(inert['differing attributes'])} attributes beside the "
            "measured ones.",
        ]
    return out


def round1_runs() -> list[dict]:
    """Round 1's sanitizer runs, in the order they were made."""
    return read_jsonl(RESULTS_1 / "sanitizer" / "runs.jsonl")


def _end1(r: dict) -> str:
    if r["ran_to_end"]:
        return "ran to its end"
    if r["timed_out"]:
        return f"timed out at {r['limit']} s"
    if r["context_lost"]:
        return "context lost"
    return f"process ended (exit {r['exit']})"


def round1_table() -> list[str]:
    """T16: every suite under each tool with --destroy-on-device-error kernel."""
    runs = [r for r in round1_runs() if not r["tag"]]
    if not runs:
        return ["## T16. The tools with the context kept", "", "Not made."]
    ev = evidence()
    tools = [
        t
        for t in ("memcheck", "synccheck", "racecheck", "initcheck")
        if any(r["tool"] == t for r in runs)
    ]
    suites: list[str] = []
    for r in runs:
        if r["target"] not in suites:
            suites.append(r["target"])
    out = [
        "## T16. The `cuda` GoogleTests with the context kept (round 1)",
        "",
        "`compute-sanitizer --tool T --destroy-on-device-error kernel --print-limit 0`, every "
        "kernel instrumented, a suite a process, a limit of 600 s, on a build of the head "
        "with `-lineinfo` (`sanitize106b.py head`). Each cell: tests passed and failed, the "
        "tool's reports and their sorting by evidence (T16b), how the process ended. A suite "
        "marked * has a while node.",
        "",
        "| Suite | " + " | ".join(tools) + " |",
        "|---|" + "---|" * len(tools),
    ]
    for suite in suites:
        cells = []
        for tool in tools:
            mine = [r for r in runs if r["target"] == suite and r["tool"] == tool]
            parts = []
            for r in mine:
                c = r["counts"]
                sortings = sorted(
                    {sort_report(k, ev.get(r["log"])) for k in r["report_kinds"]}
                )
                parts.append(
                    f"{c['ok']} ok, {c['failed']} failed, {_reports(r)} reports"
                    + (
                        f" ({'; '.join(x.split(':')[0] if ':' in x else x for x in sortings)})"
                        if sortings
                        else ""
                    )
                    + f", {_end1(r)}"
                )
            cells.append("<br>".join(parts))
        star = " *" if suite in WITH_WHILE else ""
        out.append(f"| {suite}{star} | " + " | ".join(cells) + " |")
    return out


WITH_WHILE = (
    "DeviceFlowSolve",
    "DeviceMarch",
    "CudaPlanted",
    "DevicePressureCorrection",
    "DevicePressureConjugateGradient",
    "CudaRun",
    "DeviceTransport",
    "DeviceTurbulenceSolves",
    "PreconditionerRuleForm/DeviceFlow",
    "VariantsSchemesVents/DeviceTurbulence",
)


def evidence_table() -> list[str]:
    """T16b: every report of round 1's head runs by its evidence, and round 0's barrier reports."""
    ev = evidence()
    rows: dict[tuple[str, str, str], list] = {}
    for r in round1_runs():
        if r["tag"]:
            continue
        e = ev.get(r["log"])
        if e is None:
            continue
        divergent = barrier_divergent(e)
        for key, b in e["barrier"].items():
            row = rows.setdefault(
                ("synccheck barrier", key, r["tool"]), [0, 0, 0, 0, set(), 0, False]
            )
            row[0] += b["warps_all_32"]
            row[1] += b["warps_part"]
            row[2] += b["lanes_missing"]
            row[3] += b["reports_without_thread"]
            row[4].add(r["target"])
            row[5] += 1 if e.get("records_dropped", 0) else 0
            row[6] = row[6] or key in divergent
        for key, n in e["invalid_access"].items():
            row = rows.setdefault(
                ("invalid access", key, r["tool"]), [0, 0, 0, 0, set(), 0, False]
            )
            row[0] += n
            row[4].add(r["target"])
        for key, n in e["unwritten_read"].items():
            row = rows.setdefault(
                ("unwritten read", key, r["tool"]), [0, 0, 0, 0, set(), 0, False]
            )
            row[0] += n
            row[4].add(r["target"])
        for key, n in e["race"].items():
            row = rows.setdefault(
                ("race", key, r["tool"]), [0, 0, 0, 0, set(), 0, False]
            )
            row[0] += n
            row[4].add(r["target"])
    out = [
        "## T16b. Round 1's reports by their evidence",
        "",
        "A barrier report: the warps whose 32 lanes were all reported at the barrier, the "
        "warps with part of their lanes, the lanes missing from those, and the reports "
        "whose `by thread` line the test's interleaved output cut; and the runs in which the "
        "tool warned that its error buffer overflowed and records were dropped (no option sets "
        "the buffer's size). A missing lane is accounted for by a cut report, or, in a run "
        "with records dropped, by the barrier's line read in the source (`BARRIER_LINES`) "
        "where some warp of the run shows all 32 lanes at it. An invalid access: its kernel, its file and "
        "line, and where its address lies. An unwritten read: its kernel and line, and what "
        "the line reads (`UNWRITTEN`, read in the source).",
        "",
        "| Evidence | Kernel, place | Tool | Count (warps all 32, or reports) | Warps part | "
        "Lanes missing | Reports cut | Runs with records dropped | Suites | Read as |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (what, key, tool), (
        a,
        part,
        missing,
        cut,
        suites,
        dropped,
        divergent,
    ) in sorted(rows.items()):
        if what == "synccheck barrier":
            place = key.split(" @ ")[-1]
            if divergent:
                read = "a divergence: ours until read"
            elif missing > cut:
                read = (
                    "no divergence: the tool's (lanes missing only in runs whose records the "
                    f"tool dropped; the line read: {BARRIER_LINES[place]})"
                )
            else:
                read = f"no divergence: the tool's ({BARRIER_LINES.get(place, 'every lane at it')})"
        elif what == "invalid access":
            read = (
                "inside its allocation: the tool's"
                if key.endswith("inside its nearest allocation")
                else "beyond an allocation: ours until read"
            )
        elif what == "unwritten read":
            known = next((v for k, v in UNWRITTEN.items() if k == key), None)
            read = known or (
                "read by kernel" if _unwritten_known(key) else "not understood"
            )
        else:
            read = "a race: ours until read"
        out.append(
            f"| {what} | {key.replace('|', '/')} | {tool} | {a} | {part} | {missing} | {cut} | "
            f"{dropped} | {', '.join(sorted(suites))} | {read} |"
        )
    # Round 0's barrier reports read the same way (T2's synccheck row).
    zero: dict[str, list[int]] = {}
    for r in sanitizer_runs():
        e = ev.get(r["log"])
        if e is None:
            continue
        for key, b in e["barrier"].items():
            row = zero.setdefault(key, [0, 0, 0, 0])
            row[0] += b["warps_all_32"]
            row[1] += b["warps_part"]
            row[2] += b["lanes_missing"]
            row[3] += b["reports_without_thread"]
    if zero:
        out += [
            "",
            "Round 0's barrier reports (T2), read the same way:",
            "",
            "| Kernel+offset | Warps all 32 | Warps part | Lanes missing | Reports cut |",
            "|---|---|---|---|---|",
        ]
        for key, (a, part, missing, cut) in sorted(zero.items()):
            out.append(f"| {key} | {a} | {part} | {missing} | {cut} |")
    unwritten0: dict[tuple[str, str], list] = {}
    for r in sanitizer_runs():
        e = ev.get(r["log"])
        if e is None:
            continue
        form = "setters left out" if r["exclude_setters"] else "whole"
        for key, n in e["unwritten_read"].items():
            row = unwritten0.setdefault((key.split(" |")[0], form), [0, set()])
            row[0] += n
            row[1].add(r["target"])
    if unwritten0:
        out += [
            "",
            "Round 0's unwritten reads (T2), by kernel (its build had no line tables) and by "
            "the run's form:",
            "",
            "| Kernel | Form | Reports | Suites | Read as |",
            "|---|---|---|---|---|",
        ]
        for (kernel, form), (n, suites) in sorted(unwritten0.items()):
            if kernel in ROUND0_UNWRITTEN:
                line = ROUND0_UNWRITTEN[kernel]
                read = f"`{line.replace(' | ', ' at ')}`: {UNWRITTEN[line]}"
            elif kernel in SETTERS_OUT_ONLY and form == "setters left out":
                read = (
                    "only with the setters uninstrumented, whose writes initcheck cannot "
                    "see; none in round 1's whole runs that ran to their end"
                )
            else:
                read = "not understood"
            out.append(
                f"| {kernel} | {form} | {n} | {', '.join(sorted(suites))} | {read} |"
            )
    return out


def uncovered_kernels(
    zero: list[dict], one: list[dict], suites: list[str]
) -> list[str]:
    """Under each tool, the kernels no run that ran to its end instrumented.

    A suite's kernels are those its nsys run launched (``kernels.json``). A
    kernel is covered under a tool when a suite that launched it ran to its end
    under the tool with every kernel instrumented, or with the setters left out
    and the kernel not a setter.
    """
    path = RESULTS_1 / "sanitizer" / "kernels.json"
    if not path.exists():
        return ["", "Each suite's kernels: not recorded."]
    sys.path.insert(0, str(HERE))
    import sanitize106

    launched = read_json(path)
    setters = {
        f"{space}::{n}" for space, names in sanitize106.SETTERS.items() for n in names
    }
    every = sorted({k for s_ in suites for k in launched.get(s_, [])})
    out = [
        "",
        f"The kernels the suites launch ({len(every)}, `kernels.json`, one nsys run a suite "
        "with every graph node traced), and under each tool those no run that ran to its end "
        "instrumented:",
        "",
        "| Tool | Kernels not covered |",
        "|---|---|",
    ]
    for tool in ("memcheck", "synccheck", "racecheck", "initcheck"):
        covered: set[str] = set()
        for suite in suites:
            kernels_of = set(launched.get(suite, []))
            whole = any(
                r["target"] == suite and r["tool"] == tool and r["ran_to_end"]
                for r in one
            ) or any(
                r["target"] == suite
                and r["tool"] == tool
                and not r["exclude_setters"]
                and _state(r) == "ran to its end"
                for r in zero
            )
            if whole:
                covered |= kernels_of
            elif any(
                r["target"] == suite
                and r["tool"] == tool
                and r["exclude_setters"]
                and _state(r) == "ran to its end"
                for r in zero
            ):
                covered |= kernels_of - setters
        missing = [k for k in every if k not in covered]
        out.append(
            f"| {tool} | {len(missing)}: {', '.join(f'`{k}`' for k in missing) or 'none'} |"
        )
    return out


def coverage_table() -> list[str]:
    """T16c: what no finished run instrumented, by tool and suite, over both rounds."""
    out = [
        "## T16c. Coverage: each suite under each tool over both rounds",
        "",
        "`whole`: a run with every kernel instrumented ran to its end (round 1's form, T16, "
        "or round 0's whole form, T1). `setters out`: only round 0's form with the twenty "
        "setters of `sanitize106.SETTERS` left uninstrumented ran to its end, so those of the "
        "suite's kernels were not checked (and that form did not report a true error planted "
        "in a kernel of a loop's body, test 106 B2). `none`: no run ran to its end.",
        "",
        "| Suite | memcheck | synccheck | racecheck | initcheck |",
        "|---|---|---|---|---|",
    ]
    zero = [r for r in sanitizer_runs() if r["kind"] == "gtest" and not r["tag"]]
    one = [r for r in round1_runs() if not r["tag"]]
    suites = [
        s_
        for s_ in dict.fromkeys(r["target"] for r in zero)
        if s_ != "CudaRunDeathTest"
    ]
    for suite in suites:
        cells = []
        for tool in ("memcheck", "synccheck", "racecheck", "initcheck"):
            whole = any(
                r["target"] == suite and r["tool"] == tool and r["ran_to_end"]
                for r in one
            ) or any(
                r["target"] == suite
                and r["tool"] == tool
                and not r["exclude_setters"]
                and _state(r) == "ran to its end"
                for r in zero
            )
            out_ = any(
                r["target"] == suite
                and r["tool"] == tool
                and r["exclude_setters"]
                and _state(r) == "ran to its end"
                for r in zero
            )
            cells.append("whole" if whole else ("setters out" if out_ else "none"))
        out.append(f"| {suite} | " + " | ".join(cells) + " |")
    sys.path.insert(0, str(HERE))
    import sanitize106

    out += [
        "",
        "The setters a `setters out` cell leaves unchecked, by namespace "
        "(`sanitize106.SETTERS`): "
        + "; ".join(
            f"`{space}`: {', '.join(f'`{n}`' for n in names)}"
            for space, names in sanitize106.SETTERS.items()
        )
        + ".",
    ]
    out += uncovered_kernels(zero, one, suites)
    out += [
        "",
        "memcheck checks an access against the allocation it falls in: every field of "
        "a run is carved from one arena (`cudaMalloc` in `core/cuda/src/run.cu`), so a read "
        "beyond one field into the next is inside an allocation and not reported (test 106, "
        "S1); a `whole` cell does not cover that.",
    ]
    return out


def altered_table() -> list[str]:
    """T16d: --check on altered copies of the evidence record (test 106, S3)."""
    path = RESULTS_1 / "altered" / "check.json"
    if not path.exists():
        return ["## T16d. The check on altered records", "", "Not made."]
    out = [
        "## T16d. `tables106.py --check` on altered copies of the evidence record",
        "",
        "`altered106b.py`: each copy of `evidence.json` changes one fact the sorting rests "
        "on (its docstring names them) and is read through `TABLES106_EVIDENCE`; the unaltered "
        "copy runs with `--sort-only`. An exit of 1 is the check refusing the tables.",
        "",
        "| Record | Flag | Exit | First lines |",
        "|---|---|---|---|",
    ]
    for name, row in read_json(path).items():
        lines = " / ".join(x.replace("|", "/")[:160] for x in row["first_lines"])
        out.append(
            f"| {name} | `{row.get('flag', '--check')}` | {row['exit']} | {lines} |"
        )
    return out


# Each plant's true form: the kernel and evidence its tool must report.
PLANT_FORMS = {
    "sync_sweep": "a barrier report in sweep_kernel with part of a warp's lanes",
    "mem_sweep": "an invalid read in sweep_kernel beyond its allocation",
    "init_sweep": "an unwritten read at the planted line of sweep_kernel",
    "race_largest": "a race hazard in block_largest",
}


def plant_reported(r: dict, ev: dict | None) -> bool:
    """Whether a plant run gave its tool's report in the true form."""
    if ev is None:
        return False
    name = r["tag"].removeprefix("plant_")
    if name == "sync_sweep":
        return any(
            k.startswith("sweep_kernel+")
            and b["lanes_missing"] > b["reports_without_thread"]
            for k, b in ev["barrier"].items()
        )
    if name == "mem_sweep":
        return any(
            k.startswith("sweep_kernel |") and "inside" not in k
            for k in ev["invalid_access"]
        )
    if name == "init_sweep":
        return any(
            k.startswith("sweep_kernel |") and "planted.cu" in k
            for k in ev["unwritten_read"]
        )
    if name == "race_largest":
        return any("blocks.cuh" in k or "block_largest" in k for k in ev["race"])
    return False


def plants_table() -> list[str]:
    """T17: one true error a tool in the planted solve's while body, under round 1's form."""
    runs = [r for r in round1_runs() if r["tag"].startswith(("plant_", "control_"))]
    if not runs:
        return ["## T17. The plants", "", "Not made."]
    ev = evidence()
    out = [
        "## T17. One true error a tool in the planted solve's while body (round 1's form)",
        "",
        f"`sanitize106b.py plant NAME` on `{'CudaPlanted.TheGraphTheHostDrivenAndTheCpuSolvesAgreeBitForBit'}`, "
        "each alone on the machine, a limit of 60 s, the tree restored after; the plants' "
        "edits are `sanitize106b.PLANTS`. A control (`sanitize106b.py control NAME`) is the "
        "same test under the same tool on the unplanted tree: it must not give the plant's "
        "form.",
        "",
        "| Plant | Run | Tool | True form | In that form | Reports | Evidence | Ended | Seconds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(runs, key=lambda x: (x["tag"].split("_", 1)[1], x["tag"])):
        kind, name = r["tag"].split("_", 1)
        as_plant = {**r, "tag": f"plant_{name}"}
        e = ev.get(r["log"]) or {}
        shown = []
        for k, b in e.get("barrier", {}).items():
            shown.append(
                f"{k}: {b['warps_part']} warps with part of their lanes "
                f"({b['warps_even_lanes']} of them exactly the even lanes), "
                f"{b['warps_all_32']} with all 32; records dropped: {e['records_dropped']}"
            )
        for k, n in e.get("invalid_access", {}).items():
            shown.append(f"{k.replace('|', '/')}: {n}")
        for k, n in e.get("unwritten_read", {}).items():
            shown.append(f"{k.replace('|', '/')}: {n}")
        for k, n in e.get("race", {}).items():
            shown.append(f"{k.replace('|', '/')}: {n}")
        out.append(
            f"| {name} | {kind} | {r['tool']} | {PLANT_FORMS.get(name, '?')} | "
            f"{'yes' if plant_reported(as_plant, ev.get(r['log'])) else 'no'} | {_reports(r)} | "
            f"{'<br>'.join(shown) or '-'} | {_end1(r)} | {r['seconds']:.0f} |"
        )
    return out


def predictions_round1() -> list[str]:
    """T0b: round 1's predictions scored by the rules committed before its runs."""
    out = [
        "## T0b. Round 1's predictions scored",
        "",
        "| Prediction | Verdict | Reading |",
        "|---|---|---|",
    ]
    b = wall_bounds()
    if b is None:
        out.append(
            "| (a) the sweeps' bound 1 at least a quarter of the median wall | UNKNOWN | not made |"
        )
    else:
        sw = b["bounds"]["sweeps"]
        out.append(
            "| (a) on the restarted, quiet machine the sweeps' bound 1 is at least a quarter of "
            f"the median wall | {verdict(sw['bound1_median'] >= MARGIN)} | "
            f"{frac(sw['bound1_median'])} ({frac(sw['bound1_range'][0])} to "
            f"{frac(sw['bound1_range'][1])} over the five walls; T13) |"
        )
    comp = sweep_compare()
    if comp is None:
        out.append(
            "| (b) the sweeps in float move a class field beyond its limit | UNKNOWN | not made |"
        )
    else:
        holds = any(
            beyond_limit(comp["pairs"][n]) for n in NAMES_320 if n in comp["pairs"]
        )
        moved = [
            f"{n}: {', '.join(beyond_limit(comp['pairs'][n])) or 'none beyond its limit'}"
            for n in NAMES_320
            if n in comp["pairs"]
        ]
        out.append(
            "| (b) the sweeps in single precision move some class field beyond its limit on "
            f"a 320x120 scenario | {verdict(holds) if len(moved) == len(NAMES_320) or holds else 'UNKNOWN'} | "
            f"{'; '.join(moved)} (T15) |"
        )
    runs = [r for r in round1_runs() if not r["tag"]]
    ev = evidence()
    if not runs:
        out.append(
            "| (c) synccheck and memcheck each run a suite with a while node to its end | UNKNOWN | not made |"
        )
    else:
        parts = []
        holds_c = True
        for tool in ("synccheck", "memcheck"):
            mine = [
                r
                for r in runs
                if r["tool"] == tool and r["target"] in WITH_WHILE and r["ran_to_end"]
            ]
            ours = sum(
                n
                for r in runs
                if r["tool"] == tool
                for k, n in r["report_kinds"].items()
                if sort_report(k, ev.get(r["log"])) in OURS
            )
            holds_c = holds_c and bool(mine) and ours == 0
            parts.append(
                f"{tool}: {len(mine)} of {sum(1 for r in runs if r['tool'] == tool and r['target'] in WITH_WHILE)} "
                f"suites with a while node ran to their end; reports sorted as ours or not understood: {ours}"
            )
        out.append(
            "| (c) with `--destroy-on-device-error kernel`, synccheck and memcheck each run at "
            "least one suite with a while node to its end with every kernel instrumented, and "
            f"report no error of ours | {verdict(holds_c)} | {'; '.join(parts)} (T16, T16b) |"
        )
    return out


# ---------------------------------------------------------------------------
# The predictions


def predictions() -> list[str]:
    """T0: the predictions scored by the rules committed before the runs."""
    runs = [r for r in sanitizer_runs() if r["kind"] == "gtest" and not r["tag"]]
    whole = [
        r
        for r in runs
        if not r["exclude_setters"] and r["target"] != "CudaRunDeathTest"
    ]
    ended = all(_state(r) == "ran to its end" for r in whole) if whole else None
    ev = evidence()
    ours = sum(
        n
        for r in runs
        for kind, n in r["report_kinds"].items()
        if sort_report(kind, ev.get(r["log"]), r["exclude_setters"]) in OURS
    )
    a_holds = None if not whole else bool(ended and ours == 0)
    b = bounds()
    b_holds = None if "flux" not in b else b["flux"]["bound1"] < MARGIN
    together = "flux+sweeps+vcycle"
    c_holds = None if together not in b else b[together]["bound1"] >= MARGIN
    comp = float_compare()
    d_holds = None
    if comp is not None:
        d_holds = any(
            beyond_limit(comp["pairs"][n]) for n in NAMES_320 if n in comp["pairs"]
        )
    lost = sum(1 for r in whole if _state(r) != "ran to its end")
    out = [
        "## T0. The predictions scored",
        "",
        "| Prediction | Verdict | Reading |",
        "|---|---|---|",
        f"| (a) the four tools attach and report no error of ours on the `cuda` GoogleTests | "
        f"{verdict(a_holds)} | all four attach; {lost} of {len(whole)} whole runs (a suite under "
        f"a tool) did not run to their end; reports sorted as ours or not understood, by their "
        f"evidence: {ours} (T1, T2, T16b); open, and not reports: why racecheck's process "
        "ends in some suites (T1) and why `pressure::direction_kernel` instrumented loses "
        "the context every time (T3b) |",
    ]
    if b:
        out.append(
            f"| (b) the flux's bound 1 under a quarter | {verdict(b_holds)} | "
            f"{frac(b['flux']['bound1'])} (T9) |"
        )
        out.append(
            f"| (c) the three candidates together at least a quarter | {verdict(c_holds)} | "
            f"{frac(b[together]['bound1'])} (T9) |"
        )
    else:
        out.append("| (b) the flux's bound 1 under a quarter | UNKNOWN | not made |")
        out.append(
            "| (c) the three candidates together at least a quarter | UNKNOWN | not made |"
        )
    if comp is not None:
        moved = [
            f"{n}: {', '.join(beyond_limit(comp['pairs'][n])) or 'none beyond its limit'}"
            for n in NAMES_320
        ]
        out.append(
            f"| (d) the flux in float moves some class field beyond its limit on a 320x120 "
            f"scenario | {verdict(d_holds)} | {'; '.join(moved)} (T11) |"
        )
    return out


def generate() -> str:
    """The tables, as tables106.md holds them."""
    parts = [
        [
            "# Prompt 106's tables",
            "",
            "Generated by `tables106.py` from `results/builder106/`.",
        ],
        predictions(),
        predictions_round1(),
        gtest_table(),
        tool_summary_table(),
        whole_program_table(),
        kinds_table(),
        synccheck_table(),
        many_runs_table(),
        bisection_table(),
        parity_table(),
        standalone_table(),
        death_table(),
        share_table(),
        poison_table(),
        asan_table(),
        account_runs_table(),
        account_table(),
        stages_table(),
        stage_rules_table(),
        march_table(),
        bounds_table(),
        check_table(),
        band_table(),
        walls_table(),
        wall_bounds_table(),
        sweep_check_table(),
        sweep_band_table(),
        round1_table(),
        evidence_table(),
        coverage_table(),
        altered_table(),
        plants_table(),
    ]
    return "\n\n".join("\n".join(p) for p in parts) + "\n"


def main() -> int:
    """Write the tables, or with --check compare them with the file."""
    wrong = check_commits()
    if wrong:
        print("records made at another commit:", *wrong, sep="\n  ")
        return 1
    failures = sort_failures()
    if failures:
        print("the sorting's conditions fail:", *failures[:20], sep="\n  ")
        return 1
    if "--sort-only" in sys.argv:
        print("the sorting's conditions hold")
        return 0
    text = generate()
    if "--check" in sys.argv:
        if OUT.read_text(encoding="utf-8") != text:
            print("tables106.md differs from the records")
            return 1
        print("tables106.md matches the records, and the sorting's conditions hold")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

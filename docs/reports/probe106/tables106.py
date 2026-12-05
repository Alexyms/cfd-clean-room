"""Prompt 106's tables, generated from the records in results/builder106/.

    python docs/reports/probe106/tables106.py           # writes tables106.md
    python docs/reports/probe106/tables106.py --check   # regenerates and compares

Every number in ``docs/reports/phase6_fp32_ceiling.md``'s results is a cell of these
tables. The predictions are scored here by the rules committed before the runs
(the report's "How they are scored"). A record that names its commit and names
another than its group's (``FLOAT_COMMITS``, ``ACCOUNT_COMMITS``) is refused.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder106"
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
MARGIN = 0.25
TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")
NAMES_320 = ("dust320", "door320", "breach320", "clean320", "seal320")
NAMES_BAND = ("dust80", "dust160")
CLASS_FIELDS = (
    "concentration, every stored frame",
    "concentration, pointwise",
    "leftover / supplied, change at the end",
    "sensor channels, every step",
)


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


def sort_kind(kind: str) -> str:
    """The sorting of a report kind: ours, the tool's, the test's own, not understood."""
    if kind.startswith(("Program hit cudaErrorUnknown", "CUDA API Error: Sticky")):
        return "the context lost (999)"
    if "cudaErrorMemoryAllocation" in kind or "block dimensions" in kind:
        return "planted by the test"
    if "cudaErrorInvalidValue" in kind and "invalid argument" in kind:
        return "planted by the test"
    if kind.startswith("Invalid __global__ read"):
        return "with the context lost (T3)"
    if kind.startswith("Barrier error detected"):
        return "with the context lost (T2b)"
    if kind.startswith("Uninitialized __global__ memory read"):
        return "an unwritten value read; no compared result rests on it (T7)"
    if kind.startswith("Host API memory access error"):
        return "a copy holding unwritten bytes; no compared result rests on them (T7)"
    return "not understood"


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


def kinds_table() -> list[str]:
    """T2: every report kind the tools gave on the GoogleTests, sorted."""
    totals: dict[tuple[str, str], list] = {}
    for r in sanitizer_runs():
        if r["kind"] != "gtest":
            continue
        for kind, n in r["report_kinds"].items():
            row = totals.setdefault((kind, r["tool"]), [0, 0, 0, set()])
            row[0] += n
            row[1] += 1
            row[2] += 1 if _state(r) != "ran to its end" else 0
            if kind.startswith(("Invalid", "Barrier", "Uninitialized")):
                row[3].update(
                    k.split("::")[-1].split("<")[0] for k in r["report_kernels"]
                )
    out = [
        "## T2. Every report the tools gave on the GoogleTests, by kind, sorted",
        "",
        "Runs: the runs (a suite under a tool, whole or with the setters left out) that gave "
        "the kind; of them, the runs whose context was lost or whose process ended early.",
        "",
        "| Report (numbers as #) | Tool | Reports | Runs | Of them lost or ended | "
        "Kernels named | Sorted as |",
        "|---|---|---|---|---|---|---|",
    ]
    for (kind, tool), (n, runs, lost, kernels) in sorted(totals.items()):
        out.append(
            f"| {kind.replace('|', '/')} | {tool} | {n} | {runs} | {lost} | "
            f"{', '.join(sorted(kernels)) or '-'} | {sort_kind(kind)} |"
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
        "left out), by whether they gave a barrier report and whether they ran to their end.",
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
        "`sweep_kernel` is instrumented in both.",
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
        "`-fsanitize=address` (`results/builder106/asan_build.sh`), the program run whole "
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
    """The class fields of a pair that read above their limit."""
    out = []
    for name in CLASS_FIELDS:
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
    ours = sum(
        n
        for r in runs
        for kind, n in r["report_kinds"].items()
        if sort_kind(kind) == "not understood"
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
        f"a tool) did not run to their end; reports not understood: {ours} (T1, T2) |",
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
        gtest_table(),
        tool_summary_table(),
        kinds_table(),
        synccheck_table(),
        many_runs_table(),
        parity_table(),
        standalone_table(),
        death_table(),
        share_table(),
        poison_table(),
        asan_table(),
        account_runs_table(),
        account_table(),
        stages_table(),
        march_table(),
        bounds_table(),
        check_table(),
        band_table(),
    ]
    return "\n\n".join("\n".join(p) for p in parts) + "\n"


def main() -> int:
    """Write the tables, or with --check compare them with the file."""
    wrong = check_commits()
    if wrong:
        print("records made at another commit:", *wrong, sep="\n  ")
        return 1
    text = generate()
    if "--check" in sys.argv:
        if OUT.read_text(encoding="utf-8") != text:
            print("tables106.md differs from the records")
            return 1
        print("tables106.md matches the records")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

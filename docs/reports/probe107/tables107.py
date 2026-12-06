"""Prompt 107's tables, generated from the records in ``results/builder107/``.

    python docs/reports/probe107/tables107.py           # write tables107.md
    python docs/reports/probe107/tables107.py --check   # regenerate and compare

A table whose records are not there yet is left out, so that the profile before
the change could be committed alone; ``--check`` fails where the file on disk is
not what the records give.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder107"
OUT = HERE / "tables107.md"
sys.path.insert(0, str(HERE))

import probe107  # noqa: E402 -- the probe beside this one, on the path just above

# The parts of the profile in the order the tables list them.
PART_ORDER = (
    "start-up: imports and loading",
    "start-up: the device and the march built",
    "start-up: the plans",
    "flow solve: set-up and its record",
    "flow solve: in the core",
    "flow solve: the host's Python around it",
    "march: in the core's march call",
    "march: interval set-up",
    "march: budgets of the rows",
    "march: monitor",
    "march: per row, other",
    "march: class fields read",
    "march: trackers set from the core",
    "march: frames written",
    "march: rows written (readings, alerts, sweep counts)",
    "march: checkpoints written",
    "march: waiting for the writer",
    "run: other (the first frame, the end records)",
    "end: the summary",
)


def _load(path: Path) -> dict | None:
    """A JSON record, or None where it is not there."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _seconds(value: float) -> str:
    return f"{value:.2f}"


def _profile_table(label: str, stems: list[str], title: str, note: str) -> list[str]:
    """A table of profiles' seconds by part, one column per profile."""
    folder = RESULTS / "profile" / label
    found = [s for s in stems if (folder / f"{s}.txt").exists()]
    if not found:
        return []
    parts = {s: probe107.profile_parts(folder / f"{s}.txt") for s in found}
    names = sorted(
        {p for s in found for p in parts[s]["parts"]},
        key=lambda p: (PART_ORDER.index(p) if p in PART_ORDER else len(PART_ORDER), p),
    )
    apart = ("writer thread", "runner process")
    main = [p for p in names if not p.startswith(apart)]
    writer = [p for p in names if p.startswith(apart)]
    lines = [title, "", note, ""]
    lines.append("| Part | " + " | ".join(found) + " |")
    lines.append("|---|" + "---|" * len(found))
    for p in main:
        lines.append(
            f"| {p} | "
            + " | ".join(_seconds(parts[s]["parts"].get(p, 0.0)) for s in found)
            + " |"
        )
    lines.append(
        "| **the scenario's main thread, all** | "
        + " | ".join(
            _seconds(sum(v for k, v in parts[s]["parts"].items() if k in main))
            for s in found
        )
        + " |"
    )
    for p in writer:
        lines.append(
            f"| {p} | "
            + " | ".join(_seconds(parts[s]["parts"].get(p, 0.0)) for s in found)
            + " |"
        )
    lines.append(
        "| wall (perf_counter, py-spy's process) | "
        + " | ".join(_seconds(parts[s]["wall_seconds"]) for s in found)
        + " |"
    )
    lines.append("| exit | " + " | ".join(str(parts[s]["exit"]) for s in found) + " |")
    return [*lines, ""]


def t1() -> list[str]:
    """T1: the profile before any change."""
    return _profile_table(
        "first",
        ["before_cuda_dust320", "before_core_dust320"],
        "## T1. Where the 320x120 dust release's seconds go, before any change",
        "`py-spy record` at 200 samples a second, idle samples kept, the process not "
        "paused to sample it, through origin/main's `scripts/run_scenario.py` "
        "(`probe107.py profile before <backend> --label first`), with origin/main's "
        "`_cfdcore` installed. Each sample's part is read from its stack "
        "(`probe107.part_of`); seconds are samples over the rate. A part named "
        "\"in the core\" is the time inside the core's call (the device's work waited "
        "for under `cuda`, the CPU core's arithmetic under `core`, and the binding's "
        "and the C++ host's own work); every other march part is the host's Python. "
        "The sampler does not stop the process, so a stack may be torn; the parts are "
        "within a few per cent.",
    )


def t2() -> list[str]:
    """T2: the profiles before and after, in one session."""
    return _profile_table(
        "session",
        [
            "before_cuda_dust320",
            "after_cuda_dust320",
            "before_core_dust320",
            "after_core_dust320",
        ],
        "## T2. Where the seconds go, before and after, in one session",
        "As T1, each thread's stacks apart (`--threads`), the four profiles one after "
        "another in one session (`probe107.py profile <tree> <backend>`), each tree "
        "with its own `_cfdcore` (`probe107.BUILDS`). After the change a `cuda` run's "
        "runner holds the device's lock and runs the scenario in a child, which py-spy "
        "follows (`--subprocesses`); the runner's own process (its start-up, the lock, "
        "its wait for the child) is listed apart, below the scenario's main thread "
        "(the child's after the change, the one process's before it). The writer's "
        "thread works while the device runs the next chunk; its idle samples are not "
        "the host's work. Seconds are samples over the rate; a thread's rows sum to "
        "that thread's life, not to the wall.",
    )


def _division(account: dict) -> dict:
    return account["division"]


def device_process(run: dict) -> dict:
    """The division of the process that opened the device (the most CUDA calls)."""
    accounts = run["process_account"]
    return max(accounts.values(), key=lambda a: a["calls"])


DIVISION_ROWS = (
    ("the device busy (graphs, kernels outside them, copies)", "device_busy_seconds"),
    ("the host waiting in a CUDA call", "host_waiting_seconds"),
    ("the host's own work (outside the waits)", "host_own_seconds"),
    ("the device busy while the host waits", "device_busy_while_host_waits_seconds"),
    ("the device busy while the host works", "device_busy_while_host_works_seconds"),
    ("the device idle while the host works", "device_idle_while_host_works_seconds"),
    ("the host waiting while the device is idle", "host_waits_device_idle_seconds"),
)


def t3() -> list[str]:
    """T3: the traces, prediction (b)."""
    record = _load(RESULTS / "traces.json")
    if record is None:
        return []
    runs = record["runs"]
    lines = [
        "## T3. The host's own work and the device's idle time, before and after "
        "(prediction (b))",
        "",
        "The 320x120 dust release under `cuda` from each tree under `nsys` with each "
        "graph traced whole (`probe107.py traces`), in one session, alone on the "
        "device, held busy a second before each, read as tables106 T8 reads a trace "
        "(`account106._graph_account`): the report's span less the union of the "
        "host's time inside the CUDA calls that wait, on any thread of any process "
        "the trace follows. After the change the runner's process is in the span "
        "and makes no CUDA call.",
        "",
        "| Part of the graph-traced run | before (s) | after (s) | after / before |",
        "|---|---|---|---|",
    ]
    before, after = (_division(runs[t]["account"]) for t in ("before", "after"))
    for label, key in (("the report's span", None), *DIVISION_ROWS):
        if key is None:
            b = runs["before"]["account"]["span_seconds"]
            a = runs["after"]["account"]["span_seconds"]
        else:
            b, a = before[key], after[key]
        ratio = f"{a / b:.3f}" if b else "-"
        lines.append(f"| {label} | {b:.1f} | {a:.1f} | {ratio} |")
    lines += [
        "",
        "In the process that opens the device, from its first CUDA call to its last "
        "(`probe107.process_account`), a reading chosen after the runs: the committed "
        "text names no such window, and this one puts the runner's process and each "
        "process's imports outside it in both trees. It is recorded beside the "
        "scored reading above, not in its place:",
        "",
        "| The device's process | before (s) | after (s) | after / before |",
        "|---|---|---|---|",
    ]
    pb, pa = (device_process(runs[t]) for t in ("before", "after"))
    for label, key in (
        ("the window (first CUDA call to last)", "window_seconds"),
        ("the device busy", "device_busy_seconds"),
        ("the host waiting in a CUDA call", "host_waiting_seconds"),
        ("the host's own work", "host_own_seconds"),
        (
            "the device idle while the host works",
            "device_idle_while_host_works_seconds",
        ),
    ):
        lines.append(
            f"| {label} | {pb[key]:.1f} | {pa[key]:.1f} | {pa[key] / pb[key]:.3f} |"
        )
    lines += [
        "",
        "| CUDA call | before count | before (s) | after count | after (s) |",
        "|---|---|---|---|---|",
    ]
    apis = {t: runs[t]["account"]["api"] for t in ("before", "after")}
    names = sorted(
        set(apis["before"]) | set(apis["after"]),
        key=lambda n: -apis["before"].get(n, {"seconds": 0.0})["seconds"],
    )
    for name in names[:8]:
        b = apis["before"].get(name, {"count": 0, "seconds": 0.0})
        a = apis["after"].get(name, {"count": 0, "seconds": 0.0})
        lines.append(
            f"| {name} | {b['count']} | {b['seconds']:.2f} | {a['count']} | "
            f"{a['seconds']:.2f} |"
        )
    lines += [
        "",
        "| Run | exit | wall under nsys (s) | graph launches | dropped records | clocks |",
        "|---|---|---|---|---|---|",
    ]
    for tree in ("before", "after"):
        r = runs[tree]
        acc = r["account"]
        lines.append(
            f"| {tree} | {r['exit']} | {r['wall_seconds']:.1f} | "
            f"{acc.get('graph_launches', '-')} | {acc['dropped_records']} | "
            f"{_clocks(r.get('clocks'))} |"
        )
    return [*lines, ""]


def _clocks(c: dict | None) -> str:
    if not c or not c.get("samples"):
        return "none"
    return (
        f"SM {c['sm_median']:.0f} MHz ({c['sm_min']:.0f} to {c['sm_max']:.0f}), "
        f"{c['samples']} samples"
    )


def wall_medians() -> dict[str, dict[str, float]] | None:
    """Each grid's median wall on Windows' clock and on perf_counter, by tree."""
    record = _load(RESULTS / "walls.json")
    if record is None:
        return None
    out: dict[str, dict[str, float]] = {}
    for grid in probe107.WALL_ROUNDS:
        for tree in ("before", "after"):
            rows = [
                r for r in record["runs"] if r["grid"] == grid and r["tree"] == tree
            ]
            out.setdefault(grid, {})[f"{tree}_windows"] = statistics.median(
                r["windows_wall_seconds"] for r in rows
            )
            out[grid][f"{tree}_perf"] = statistics.median(
                r["perf_counter_wall_seconds"] for r in rows
            )
    return out


def t4() -> list[str]:
    """T4: the walls, prediction (c)."""
    record = _load(RESULTS / "walls.json")
    if record is None:
        return []
    lines = [
        "## T4. The dust release under `cuda` end to end, before and after "
        "(prediction (c))",
        "",
        "Through each tree's `scripts/run_scenario.py`, unprofiled, in the order "
        "listed (the trees alternated), alone on the device (its users listed "
        "before each), held busy a second before each, the clocks sampled every "
        "100 ms (`probe107.py walls`). The wall is read on Windows' clock "
        "(`[DateTime]::UtcNow` through `powershell.exe` before the launch and after "
        "the exit; the calls' own spans in the bracket column) beside "
        "`time.perf_counter` and `time.time`.",
        "",
        "| Grid | Tree | Round | exit | Windows (s) | bracket (s) | perf_counter (s) "
        "| time.time (s) | clock steps | clocks | Windows processes over a tenth of a "
        "core before | device users |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in record["runs"]:
        state = r["state_before"]
        lines.append(
            f"| {r['grid']} | {r['tree']} | {r['round']} | {r['exit']} | "
            f"{r['windows_wall_seconds']:.2f} | {r['windows_bracket_seconds']:.2f} | "
            f"{r['perf_counter_wall_seconds']:.2f} | {r['time_wall_seconds']:.2f} | "
            f"{len(r['clock_steps'])} | {_clocks(r.get('clocks'))} | "
            f"{'; '.join(state.get('processes', [])) or 'none'} | "
            f"{len(state.get('device_users', []))} |"
        )
    medians = wall_medians()
    assert medians is not None
    lines += [
        "",
        "| Grid | runs a tree | before, median Windows (s) | after, median Windows "
        "(s) | after / before (Windows) | after / before (perf_counter) |",
        "|---|---|---|---|---|---|",
    ]
    for grid, m in medians.items():
        lines.append(
            f"| {grid} | {probe107.WALL_ROUNDS[grid]} | {m['before_windows']:.2f} | "
            f"{m['after_windows']:.2f} | "
            f"{m['after_windows'] / m['before_windows']:.3f} | "
            f"{m['after_perf'] / m['before_perf']:.3f} |"
        )
    first = record["runs"][0]["state_before"]
    lines += [
        "",
        f"Machine before the first run: uptime {first.get('uptime_hours', '?')} h "
        f"(Windows), WSL2 up {first.get('wsl_uptime_seconds', 0) / 3600:.1f} h, on "
        f"mains {first.get('on_mains', '?')}, the debugger interface "
        f"{first.get('debugger_interface', '?')} (1 is on). Windows before: "
        f"{'; '.join(record.get('windows_before', []))}.",
        "",
    ]
    return lines


def t5() -> list[str]:
    """T5: every after file against its before file, prediction (a)."""
    record = _load(RESULTS / "compare.json")
    if record is None:
        return []
    lines = [
        "## T5. Every run file of the branch against origin/main's (prediction (a))",
        "",
        "Each file made from rest through each tree's runner (`probe107.py queue "
        "before after`; the restarts in the tree's own code, `stopped107.py`), and "
        "compared byte for byte (`compare_runs.file_differences`): every dataset's "
        "dtype, shape and bytes, every attribute's value. The measured attributes "
        "(/config's provenance, a flow state's times) are counted apart and not "
        "read.",
        "",
        "| File | datasets | only after | only before | datasets differing | "
        "attributes differing | allowed | measured differing | holds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in record["files"]:
        lines.append(
            f"| {row['file']} | {row['datasets']} | {len(row['only after'])} | "
            f"{len(row['only before'])} | {len(row['differing datasets'])} | "
            f"{', '.join(row['differing attributes']) or 'none'} | "
            f"{', '.join(row['allowed attributes']) or 'none'} | "
            f"{row['measured attributes differing']} | "
            f"{'yes' if row['holds'] else 'no'} |"
        )
    lines += ["", f"Compared at {record['commit'][:12]}.", ""]
    return lines


def t6() -> list[str]:
    """T6: the injected 719, prediction (d)."""
    record = _load(RESULTS / "injected.json")
    if record is None:
        return []
    lines = [
        "## T6. A run resumed after an injected 719 (prediction (d))",
        "",
        "The cadenced door leak on 80x30 under `cuda` (a checkpoint every 1,000 "
        "steps) through the branch's runner, the device's error 719 injected by the "
        f"test-only switch at step {record['inject_step']}, in the march's call that "
        "takes it (a call of 100 steps, the scenario's output interval, ending at step "
        "1,500; `probe107.py injected`), against the uninterrupted runs of T5.",
        "",
        f"Exit {record['exit']}, {record['wall_seconds']:.1f} s. The runner's and the "
        "child's lines:",
        "",
        *[f"    {line}" for line in record["log_lines"]],
        "",
        "| Resume | error | place | from | from step |",
        "|---|---|---|---|---|",
    ]
    for r in record["resumes"]:
        lines.append(
            f"| {r['resume']} | {r['error']} | {r['place']} | {r['from']} | "
            f"{r['from_step']} |"
        )
    lines += [
        "",
        "| Against | only whole | only resumed | datasets differing | attributes "
        "differing | allowed | holds |",
        "|---|---|---|---|---|---|---|",
    ]
    for tree in ("after", "before"):
        d = record[f"against {tree}'s uninterrupted"]
        lines.append(
            f"| {tree}'s uninterrupted | {len(d['only whole'])} | "
            f"{len(d['only resumed'])} | {len(d['differing datasets'])} | "
            f"{', '.join(d['differing attributes']) or 'none'} | "
            f"{', '.join(d['allowed attributes']) or 'none'} | "
            f"{'yes' if d['holds'] else 'no'} |"
        )
    return [*lines, ""]


def _failing_assertion(failures: list[str]) -> str:
    """A plant's first failure as pytest's one-line report gives it, for a table cell.

    The file and line of the test, then what failed there, without the tree's
    path and cut to a cell's length, so that a plant caught for another reason
    (an error in the planted line) shows as it is.
    """
    candidates = [
        rest
        for _, found, rest in (line.partition("/tree/") for line in failures)
        if found and ".py:" in rest
    ] or [line[2:].strip() for line in failures if line.startswith("E ")]
    if not candidates:
        return ""
    text = candidates[0].replace("|", "\\|")
    return text if len(text) <= 150 else text[:147] + "..."


def t7() -> list[str]:
    """T7: the planted defects."""
    folder = RESULTS / "plants"
    if not folder.exists():
        return []
    import plants107

    lines = [
        "## T7. The planted defects",
        "",
        "Each applied alone to a copy of HEAD's tree on the Linux file system, its "
        "tests run with pytest (`plants107.py run`; the device's under "
        "`CFD_REQUIRE_CUDA=1`, alone on the device). Caught is pytest's exit 1 (a "
        "test failed); the failing assertion is the first failure's line (`--tb=line`: "
        "the test's file and line, then what failed), which shows a plant caught for "
        "another reason than the defect it plants.",
        "",
        "| Plant | What it does | Tests | Caught | pytest's summary | The failing "
        "assertion |",
        "|---|---|---|---|---|---|",
    ]
    for plant in plants107.PLANTS:
        r = _load(folder / f"{plant.name}.json")
        if r is None:
            lines.append(f"| {plant.name} | {plant.what} | not run | - | - | - |")
            continue
        tests = "<br>".join(t.split("::", 1)[-1] for t in r.get("tests", []))
        lines.append(
            f"| {plant.name} | {plant.what} | {tests} | "
            f"{'yes' if r.get('caught') else 'NO'} | {r.get('summary', '')} | "
            f"{_failing_assertion(r.get('failures', []))} |"
        )
    return [*lines, ""]


def t8() -> list[str]:
    """T8: the suites."""
    record = _load(RESULTS / "suites.json")
    if record is None:
        return []
    lines = [
        "## T8. The suites at the branch's head",
        "",
        "From the JUnit records (`probe107.py suites`). The CUDA build's CTest and "
        "the device's parity modules ran under `CFD_REQUIRE_CUDA=1` (CLAUDE.md's rule "
        "for a change under `core/`), alone on the device.",
        "",
        "| Suite | tests | failures | errors | skipped | commit |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in record.items():
        lines.append(
            f"| {name} | {row['tests']} | {row['failures']} | {row['errors']} | "
            f"{row['skipped']} | {row.get('commit', '?')[:12]} |"
        )
    return [*lines, ""]


# The tester's own tools among a plant's nets (test 107): a differential fuzz of the
# monitor's chunk update and a probe of the comparator. They are listed beside the
# branch's tests and do not count as a catch.
TESTER_TOOLS = ("fuzz", "cmp")
# Edits of the tester's whose effect no run file or output shows (test 107, S4): that
# no test fails on them is not a gap.
EQUIVALENT_EDITS = (
    "m_refusal_negative_dropped",
    "m_closed_unsorted",
    "r_record_not_written_before_child",
)


def _tester_net(net: dict) -> tuple[str, bool, bool]:
    """(what a net said, whether it found a defect, whether it is a pytest net)."""
    summary = net.get("summary", "")
    if net["net"] in TESTER_TOOLS:
        return ("differs" if net["exit"] == 1 else "0 differ"), net["exit"] == 1, False
    if net["exit"] == "timeout" or not summary:
        return "no summary (a hang or a crash)", False, True
    return summary.split(" in ")[0], net["exit"] == 1 and "failed" in summary, True


def t9() -> list[str]:
    """T9: the tester's planted defects, run at the round-1 head."""
    folder = RESULTS / "tester_plants"
    if not folder.exists():
        return []
    rows: list[tuple[str, str, str, str]] = []
    counts = {"tests": 0, "tools only": 0, "neither": 0, "equivalent": 0}
    for path in sorted(folder.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["missing"]:
            rows.append(
                (
                    record["plant"],
                    record["what"],
                    "does not apply: " + "; ".join(record["missing"]),
                    "NO EDIT",
                )
            )
            continue
        parts, by_tests, by_tools = [], False, False
        for net in record["nets"]:
            said, found, pytest_net = _tester_net(net)
            name = net["net"].split("::")[-1] if "::" in net["net"] else net["net"]
            parts.append(f"{name.replace('tests/', '')}: {said}")
            if pytest_net:
                by_tests |= found
            else:
                by_tools |= found
        if by_tests:
            verdict = "yes"
            counts["tests"] += 1
        elif record["plant"] in EQUIVALENT_EDITS:
            verdict = "no (an equivalent edit)"
            counts["equivalent"] += 1
        elif by_tools:
            verdict = "tools only"
            counts["tools only"] += 1
        else:
            verdict = "NO"
            counts["neither"] += 1
        rows.append((record["plant"], record["what"], "; ".join(parts), verdict))
    lines = [
        "## T9. The tester's planted defects, at the round-1 head",
        "",
        "The forty-seven planted defects of test 107 (`results/tester107/plants.py`, "
        "`table_own.md`), each applied alone to a copy of the round-1 head's tree on the "
        "Linux file system and every net of it run whole, with this round's tests among "
        "the nets (`results/builder107b/tester_plants.py`). A plant is caught by the "
        "branch's tests where a pytest net failed; a net with no pytest summary is a hang "
        "or a crash and never a catch. `fuzz` and `cmp` are the tester's own tools and do "
        "not count.",
        "",
        "| Plant | What it does | Nets and what each said | Caught by the branch's tests |",
        "|---|---|---|---|",
    ]
    lines += [f"| {a} | {b} | {c.replace('|', '/')} | {d} |" for a, b, c, d in rows]
    lines += [
        "",
        f"{len(rows)} plants: {counts['tests']} caught by the branch's tests, "
        f"{counts['tools only']} by the tester's tools only, {counts['neither']} by "
        f"neither, {counts['equivalent']} equivalent edits that nothing can show.",
        "",
    ]
    return lines


# Set by the builder from the walls' record: whether the session was quiet enough
# for (c)'s threshold verdict (no model server, game or other device user).
WALLS_QUIET = True


def t0() -> list[str]:
    """T0: the predictions scored from the records."""
    rows = []
    compare = _load(RESULTS / "compare.json")
    if compare is not None:
        held = sum(1 for r in compare["files"] if r["holds"])
        rows.append(
            (
                "(a)",
                "every run file of the ten scenario pairs and both restarts equals "
                "origin/main's",
                f"{held} of {len(compare['files'])} files equal (T5)",
                "HOLDS" if held == len(compare["files"]) else "FAILS",
            )
        )
    traces = _load(RESULTS / "traces.json")
    if traces is not None:
        b, a = (
            device_process(traces["runs"][t])["host_own_seconds"]
            for t in ("before", "after")
        )
        wb, wa = (
            traces["runs"][t]["account"]["division"]["host_own_seconds"]
            for t in ("before", "after")
        )
        # Scored on the reading the prompt names, tables106 T8's: the whole
        # report's span. The device's process from its first CUDA call to its last
        # was chosen after the runs and is recorded beside it, not scored.
        rows.append(
            (
                "(b)",
                "the host's own work falls by at least half",
                f"over the whole report (tables106 T8's reading, the one prompt 107 "
                f"names) {wb:.1f} s to {wa:.1f} s, a ratio of {wa / wb:.3f} (T3); "
                f"in the device's process from its first CUDA call to its last, a "
                f"window chosen after the runs, {b:.1f} s to {a:.1f} s, "
                f"{a / b:.3f} (T3)",
                "HOLDS" if wa <= 0.5 * wb else "FAILS",
            )
        )
    medians = wall_medians()
    if medians is not None:
        m = medians["320x120"]
        ratio = m["after_windows"] / m["before_windows"]
        verdict = "HOLDS" if ratio <= 0.85 else "FAILS"
        if not WALLS_QUIET:
            verdict = "UNKNOWN"
        rows.append(
            (
                "(c)",
                "the 320x120 dust release under cuda at least 15 per cent faster",
                f"median {m['before_windows']:.2f} s to {m['after_windows']:.2f} s on "
                f"Windows' clock, a ratio of {ratio:.3f} against 0.85 (the speed "
                f"reading's 0.870: {'met' if ratio <= 1 / 1.15 else 'not met'}) (T4)",
                verdict,
            )
        )
    injected = _load(RESULTS / "injected.json")
    if injected is not None:
        d = injected["against after's uninterrupted"]
        rows.append(
            (
                "(d)",
                "a run resumed after an injected 719 equals the uninterrupted one but "
                "for the resume record",
                f"exit {injected['exit']}, {len(injected['resumes'])} resume, differing "
                f"{len(d['differing datasets'])} datasets and "
                f"{len(d['differing attributes'])} attributes beyond the record (T6)",
                "HOLDS" if d["holds"] and injected["exit"] == 0 else "FAILS",
            )
        )
    if not rows:
        return []
    lines = [
        "## T0. The predictions scored",
        "",
        "| Prediction | Claim | Reading | Verdict |",
        "|---|---|---|---|",
    ]
    lines += [f"| {p} | {c} | {r} | {v} |" for p, c, r, v in rows]
    return [*lines, ""]


TABLES: list[Callable[[], list[str]]] = [t0, t1, t2, t3, t4, t5, t6, t7, t8, t9]


def render() -> str:
    """Every table whose records are there, as one Markdown document."""
    lines = [
        "# Prompt 107's tables",
        "",
        "Generated by `docs/reports/probe107/tables107.py` from `results/builder107/`; "
        "do not edit by hand.",
        "",
    ]
    for table in TABLES:
        lines += table()
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write the tables, or with --check compare them with the file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = render()
    if args.check:
        if OUT.read_text(encoding="utf-8") != text:
            print("tables107.md is not what the records give")
            return 1
        print("tables107.md matches the records")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())

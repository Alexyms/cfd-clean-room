"""Prompt 100's tables, generated from the records in ``results/builder100/``.

    python docs/reports/probe100/tables100.py           # write tables100.md
    python docs/reports/probe100/tables100.py --check   # refuse a stale table or stale records

The records: ``faces.json``, ``reductions.json``, ``solve.json`` and
``memory.json`` (``probe100.py device``; ``solve.json`` holds the processes of
prompt 100b's rerun, and ``solve_first.json`` the first record of prompt 100,
kept beside it for T3a and not subject to the commit rule),
``cpu.json`` and ``objects.json``
(``probe100.py cpu`` and ``objects``), ``parity.json`` with ``parity.xml``
(``probe100.py parity``), ``ctest.xml`` (``scripts/build_core.sh`` with CUDA on,
the queue's first step), ``plants_linux.json`` and ``plants_windows.json``
(``plants100.py``), the Windows suite's ``windows.xml`` with
``suites_windows.commit``, the WSL2 suite's ``linux_suite.xml`` with
``suites_wsl.commit``, the CPU core's CTest without CUDA ``ctest_cpu.xml`` with
``ctest_cpu.commit``, and the tester's plants run again (``TESTER_RECORDS``) with
``tester_plants.commit``. ``--check`` regenerates the text and compares it with
``tables100.md``, and refuses a record of a commit whose files the record was
computed by differ from HEAD's: the probe's records by ``COMPUTED_BY`` and the
plants' by ``PLANTS_COMPUTED_BY``, each group naming one commit, and the
suites' by ``SUITES_COMPUTED_BY``. The rule is checked where git is found.
"""

import argparse
import json
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder100"
OUT = HERE / "tables100.md"
SUITES_COMPUTED_BY = (
    "src",
    "scripts",
    "configs",
    "tests",
    "validation",
    "pyproject.toml",
)
# The probe's records, and what they were computed by.
COMPUTED_BY = (
    *SUITES_COMPUTED_BY,
    "core",
    "docs/reports/probe98/kernels98.cu",
    "docs/reports/probe98/kernels98.hpp",
    "docs/reports/probe100/probe100.cu",
    "docs/reports/probe100/cpu100.cpp",
    "docs/reports/probe100/CMakeLists.txt",
    "docs/reports/probe100/probe100.py",
    "docs/reports/probe100/objects100.py",
)
RECORDS = (
    "faces.json",
    "reductions.json",
    "solve.json",
    "memory.json",
    "cpu.json",
    "objects.json",
    "parity.json",
)
# The plants' records, and what they were computed by: the tree they plant in
# and the plants themselves.
PLANTS_COMPUTED_BY = (*SUITES_COMPUTED_BY, "core", "docs/reports/probe100/plants100.py")
PLANT_RECORDS = ("plants_linux.json", "plants_windows.json")
# The tester's plants of test 100, run again on this tree (prompt 100b): the device
# module's two streams and the comparator's two passes, with the commit they ran
# at, which the same commit rule checks.
TESTER_RECORDS = (
    "tester_core_0.json",
    "tester_core_1.json",
    "tester_s0.json",
    "tester_s0b.json",
)
TESTER_COMMIT = "tester_plants.commit"
# Records that name their commit in a file of their own, and what each was computed by.
COMMIT_FILES = {
    "suites_windows.commit": SUITES_COMPUTED_BY,
    "suites_wsl.commit": SUITES_COMPUTED_BY,
    "ctest_cpu.commit": ("core",),
    TESTER_COMMIT: PLANTS_COMPUTED_BY,
}
# Why a tester's plant may survive: each is a plant that changes nothing a test could
# read, and each is named, so that another survivor is not taken for one of these.
SURVIVORS_BY_DESIGN = {
    "carve_line_8": "arrays on an 8-byte line, not 256: a layout rule with no result",
    "mark_dropped_outside": "the device does not call `outside`, so it needs no mark",
    "pinned_not_freed": "the pinned buffer is host memory, which `cudaMemGetInfo` does not count",
}
CAPTURED_FACES = 763_600


def load(name: str) -> dict:
    """A JSON record of results/builder100/."""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def us(seconds: float) -> str:
    """Seconds as microseconds, three figures."""
    return f"{seconds * 1e6:.3g}"


def median(values: list[float]) -> float:
    """The middle value, the upper of two: the probe's convention for a spread."""
    return sorted(values)[len(values) // 2]


def pooled(solves: dict, way: int) -> list[float]:
    """Every solve of one way, seconds per iteration, over all the processes."""
    return [t for p in solves["processes"] for t in p["ways"][way]["solves"]]


def process_median(process: dict, way: int) -> float:
    """One process's median seconds per iteration for a way."""
    return median(process["ways"][way]["solves"])


def junit(name: str) -> dict[str, list[str]]:
    """A JUnit file's test cases by outcome: passed, failed, skipped."""
    tree = ElementTree.parse(RESULTS / name)
    out: dict[str, list[str]] = {"passed": [], "failed": [], "skipped": []}
    for case in tree.iter("testcase"):
        label = f"{case.get('classname', '')}.{case.get('name', '')}".strip(".")
        if case.find("failure") is not None or case.find("error") is not None:
            out["failed"].append(label)
        elif case.find("skipped") is not None or case.get("status") in (
            "notrun",
            "disabled",
        ):
            out["skipped"].append(label)
        else:
            out["passed"].append(label)
    return out


def ctest_cases() -> dict[str, list[str]]:
    """CTest's cases: the `cuda` label's are those named Cuda."""
    return junit("ctest.xml")


def cuda_passed(prefix: str) -> bool:
    """Whether every CTest case under PREFIX ran and passed, and there is one."""
    cases = ctest_cases()
    named = [c for k in cases for c in cases[k] if prefix in c]
    return bool(named) and all(c in cases["passed"] for c in named)


# ---------------------------------------------------------------------------
# The predictions


def verdicts() -> list[tuple[str, str, str]]:
    """Each prediction's verdict and the reading it rests on."""
    out = []
    red = load("reductions.json")
    planted = red["planted"]
    compared = sum(p["compared"] for p in planted)
    differ = sum(p["differ"] for p in planted)
    timed = all(t["plan_bitwise"] for t in red["times"])
    a = differ == 0 and timed and cuda_passed("CudaReductions")
    out.append(
        (
            "(a)",
            "HOLDS" if a else "FAILS",
            f"{differ} of {compared} planted reductions differ from the host's; every timed "
            f"plan bitwise: {timed}; CTest's CudaReductions passed: "
            f"{cuda_passed('CudaReductions')} (T1, T2)",
        )
    )
    solve = load("solve.json")
    processes = solve["processes"]
    cpu_sweeps = processes[0]["cpu_sweeps"]
    every = [w for p in processes for w in p["ways"]]
    b = all(
        w["sweeps"] == p["cpu_sweeps"]
        and w["field_differ"] == 0
        and w["residual_differ"] == 0
        for p in processes
        for w in p["ways"]
    ) and cuda_passed("CudaPlanted")
    out.append(
        (
            "(b)",
            "HOLDS" if b else "FAILS",
            f"the CPU core's {cpu_sweeps} sweeps; the device's "
            f"{', '.join(str(w['sweeps']) for w in processes[0]['ways'])} in the first "
            f"process and in each of the {len(processes)}; fields and residuals differing "
            f"{sum(w['field_differ'] + w['residual_differ'] for w in every)}; CTest's "
            f"CudaPlanted passed: {cuda_passed('CudaPlanted')} (T3)",
        )
    )
    graph = median(pooled(solve, 0))
    host = median(pooled(solve, 1))
    c = graph <= host / 3.0
    third = sum(process_median(p, 0) <= process_median(p, 1) / 3.0 for p in processes)
    first = load("solve_first.json")["ways"]
    first_graph = first[0]["seconds_per_iteration"]["median"]
    first_host = first[1]["seconds_per_iteration"]["median"]
    out.append(
        (
            "(c)",
            "HOLDS" if c else "FAILS",
            f"the graph's {us(graph)} us per iteration against the host-driven solve's "
            f"{us(host)} with a wait each iteration, on a device held busy, the solves of "
            f"{len(processes)} processes pooled: {graph / host:.3f} of it, and at most a "
            f"third in {third} of the {len(processes)} processes (T3, T3b); the first "
            f"record, timed in the device's first window after it idled, read "
            f"{us(first_graph)} against {us(first_host)}: {first_graph / first_host:.3f} "
            f"(T3a)",
        )
    )
    faces = load("faces.json")["sets"]
    captured = faces[0]
    parity = load("parity.json")
    cases = ctest_cases()
    cpu_ctest = [c for k in cases for c in cases[k] if "Cuda" not in c]
    cpu_ok = bool(cpu_ctest) and all(c in cases["passed"] for c in cpu_ctest)
    d = (
        captured["faces"] == CAPTURED_FACES
        and captured["shared_vs_transcription"] == 0
        and parity["exit"] == 0
        and cpu_ok
    )
    out.append(
        (
            "(d)",
            "HOLDS" if d else "FAILS",
            f"{captured['shared_vs_transcription']} of {captured['faces']:,} captured faces "
            f"differ from the transcription; the parity modules: {parity['summary']}; the "
            f"CPU CTest's {len(cpu_ctest)} cases all passed: {cpu_ok} (T4, T7)",
        )
    )
    memory = load("memory.json")["runs"]
    e = all(r["after"] == r["before"] for r in memory) and cuda_passed(
        "TheRunsMemoryIsReturnedWhenItEnds"
    )
    out.append(
        (
            "(e)",
            "HOLDS" if e else "FAILS",
            f"free memory after equal to before in {sum(r['after'] == r['before'] for r in memory)}"
            f" of {len(memory)} runs; CTest's memory test passed: "
            f"{cuda_passed('TheRunsMemoryIsReturnedWhenItEnds')} (T5)",
        )
    )
    return out


def t0() -> list[str]:
    """The predictions' verdicts."""
    lines = [
        "## T0. The predictions scored",
        "",
        "| Prediction | Verdict | Reading |",
        "|---|---|---|",
    ]
    for name, verdict, reading in verdicts():
        lines.append(f"| {name} | {verdict} | {reading} |")
    return lines


def t1() -> list[str]:
    """The reduction plans against the host's, bit for bit."""
    red = load("reductions.json")
    lines = [
        "## T1. The reduction plans on the planted arrays (prediction (a))",
        "",
        f"{red['lengths']} lengths (1 to 300, each power of two and multiple about the "
        "pairwise sum's boundaries above it, the four grids' cell counts), seven planted "
        "arrays each (cancelling terms, zeros of both signs, negative zeros, subnormals, a "
        "NaN, an infinity, infinities of both signs), the blocked forms under blocks of the "
        "whole length, 1, 7, 8, 17, 128 and 129. Each plan recorded in a CUDA graph, "
        "replayed, its result read back from the device and compared by bits with the "
        "host's `reduce`.",
        "",
        "| Plan | Host's form | Compared | Differ | First difference |",
        "|---|---|---|---|---|",
    ]
    host = {
        "pairwise_sum": "`reduce::pairwise_sum`",
        "blocked_dot": "`reduce::blocked_dot`",
        "norm": "`std::sqrt(reduce::blocked_dot(a, a, block))`",
        "max_norm": "`reduce::max_norm`",
    }
    for p in red["planted"]:
        lines.append(
            f"| {p['plan']} | {host[p['plan']]} | {p['compared']:,} | {p['differ']} | "
            f"{p['first'] or 'none'} |"
        )
    return lines


def t2() -> list[str]:
    """Each plan's time inside a graph against a tree reduction's."""
    red = load("reductions.json")
    lines = [
        "## T2. Each plan's time inside a CUDA graph against a tree reduction's",
        "",
        "Microseconds per call: a graph of 200 calls replayed, the median of 11 replays "
        "after three, the least and largest beside it. The blocked forms by rows of the "
        "grid. The tree: each thread's terms over a grid stride, warp shuffles, 256 blocks' "
        "partials by one block. Its result against the host's by bits, and its relative "
        "difference.",
        "",
        "| Grid | Plan | Leaves | Nodes | Blocks | Plan, us | (least, largest) | Tree, us |"
        " (least, largest) | Plan over tree | Plan bitwise | Tree bitwise | Tree's "
        "difference |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in red["times"]:
        p, tr = t["plan_seconds"], t["tree_seconds"]
        lines.append(
            f"| {t['grid']} | {t['plan']} | {t['leaves']} | {t['nodes']} | {t['blocks']} | "
            f"{us(p['median'])} | ({us(p['least'])}, {us(p['largest'])}) | "
            f"{us(tr['median'])} | ({us(tr['least'])}, {us(tr['largest'])}) | "
            f"{p['median'] / tr['median']:.2f} | {t['plan_bitwise']} | {t['tree_bitwise']} | "
            f"{t['tree_relative']:.2g} |"
        )
    return lines


def t3() -> list[str]:
    """The planted solve, the three ways pooled over the processes (predictions (b), (c))."""
    s = load("solve.json")
    procs = s["processes"]
    first = procs[0]
    host = median(pooled(s, 1))
    warm = [p["warm"]["seconds"] for p in procs]
    lines = [
        "## T3. The planted solve on 320x120 (predictions (b) and (c))",
        "",
        f"Damped Jacobi, omega {first['omega']:.2g}, stop {first['stop']:.0e} on every |r|, "
        f"the cap 10,000. The CPU core's solve: {first['cpu_sweeps']} sweeps, "
        f"{first['cpu_evaluations']} residuals formed, converged {first['cpu_converged']}. "
        f"The graph was recorded {first['recordings']} time(s) in each process. "
        f"{len(procs)} processes, each started on a device left idle for "
        f"{procs[0]['idle_seconds']} s, each holding it busy for {min(warm):.1f} to "
        f"{max(warm):.1f} s with all three ways in turn before the rounds, then "
        f"{first['rounds']} rounds of {first['batch']} solves of each way, the three ways in "
        "an order rotated from round to round. Seconds per iteration: the whole solve's "
        "seconds on the device's clock (CUDA events, the host's waits inside) over the CPU "
        "core's residuals formed, every solve of every process pooled, the median and, "
        "beside it, the least and largest of the processes' medians; the CPU core's on the "
        "host's clock, the median of the processes' medians.",
        "",
        "| Way | Sweeps | Residuals formed | Converged | Field bits differing | Residual "
        "bits differing | Solves | us per iteration | (least, largest of the processes' "
        "medians) | Over the host-driven solve's with a wait |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for way, w in enumerate(first["ways"]):
        medians = [process_median(p, way) for p in procs]
        solves = pooled(s, way)
        differ_field = sum(p["ways"][way]["field_differ"] for p in procs)
        differ_residual = sum(p["ways"][way]["residual_differ"] for p in procs)
        lines.append(
            f"| {w['way']} | {w['sweeps']} | {w['evaluations']} | {w['converged']} | "
            f"{differ_field} | {differ_residual} | {len(solves)} | {us(median(solves))} | "
            f"({us(min(medians))}, {us(max(medians))}) | {median(solves) / host:.3f} |"
        )
    cpu = [p["cpu_seconds_per_iteration"]["median"] for p in procs]
    lines.append(
        f"| the CPU core | {first['cpu_sweeps']} | {first['cpu_evaluations']} | "
        f"{first['cpu_converged']} | (reference) | (reference) | "
        f"{sum(p['cpu_seconds_per_iteration']['repeats'] for p in procs)} | "
        f"{us(median(cpu))} | ({us(min(cpu))}, {us(max(cpu))}) | "
        f"{median(cpu) / host:.3f} |"
    )
    return lines


def t3a() -> list[str]:
    """The first record of prediction (c), kept beside the rerun."""
    first = load("solve_first.json")
    host = first["ways"][1]["seconds_per_iteration"]["median"]
    lines = [
        "## T3a. The first record of prediction (c)",
        "",
        f"Made by prompt 100's probe at {first['commit']} and kept as it was. It timed the "
        f"graph's solve first, {first['ways'][0]['seconds_per_iteration']['repeats']} solves "
        "after three warm-up solves, about 50 ms of device work in all, in the first "
        "fraction of a second after the device had idled (test 100's B2: the graph's "
        f"solve ran at {us(first['ways'][0]['seconds_per_iteration']['median'])} us per "
        f"iteration there, and at {us(median(pooled(load('solve.json'), 0)))} us in T3, "
        "where the device is held busy first). T3 is the rerun of the method on the same "
        "kernels; the instrument measured the idle state, the rerun is not a result chosen "
        "to pass, and both records are scored by the same rule. Seconds per iteration as "
        "T3's, the median of 11 solves and the least and largest of them.",
        "",
        "| Way | Sweeps | Residuals formed | Converged | Field bits differing | Residual "
        "bits differing | us per iteration | (least, largest) | Over the host-driven "
        "solve's with a wait |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for w in first["ways"]:
        t = w["seconds_per_iteration"]
        lines.append(
            f"| {w['way']} | {w['sweeps']} | {w['evaluations']} | {w['converged']} | "
            f"{w['field_differ']} | {w['residual_differ']} | {us(t['median'])} | "
            f"({us(t['least'])}, {us(t['largest'])}) | {t['median'] / host:.3f} |"
        )
    return lines


def t3b() -> list[str]:
    """Each process of the rerun: its cold blocks, its busy medians and its ratio."""
    s = load("solve.json")
    lines = [
        "## T3b. The rerun's processes",
        "",
        "Each process: the device's state before it, the graph's solve in its first five "
        "blocks of 11 from the first call on (before the device was held busy; "
        "microseconds per iteration, the block's median), then its medians over the "
        "rounds, the graph's over the host-driven solve's that waits each iteration, and "
        "whether that is at most a third (the committed rule). The last column is the "
        "first block's median over the process's own busy median for the graph.",
        "",
        "| Process | Device before | The graph's first five blocks, us | Graph, us | "
        "Host each iteration, us | Host launches, one wait, us | Graph over host-driven | "
        "At most a third | First block over busy |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in s["processes"]:
        graph, host, launched = (process_median(p, w) for w in range(3))
        cold = p["cold"]["block_medians"]
        lines.append(
            f"| {p['process']} | {'; '.join(p['gpu_before'])} | "
            f"{', '.join(us(m) for m in cold)} | {us(graph)} | {us(host)} | "
            f"{us(launched)} | {graph / host:.3f} | {graph <= host / 3.0} | "
            f"{cold[0] / graph:.2f} |"
        )
    return lines


def t4() -> list[str]:
    """The shared face value on the device against the transcription."""
    sets = load("faces.json")["sets"]
    lines = [
        "## T4. The shared face value on the device (prediction (d))",
        "",
        "`scalar::limited_face_value` called by the device's kernel (`core/cuda/`), "
        "against prompt 98's transcription (`docs/reports/probe98/kernels98.cu`, built "
        f"{sets[0]['transcription_build']}) and the CPU core's "
        "`scalar::limited_face_values`, every bit compared.",
        "",
        "| Set | Faces | Shared vs transcription | Shared vs CPU core | Transcription vs "
        "CPU core | CPU core vs the reference's capture | CPU NaN | CPU -0.0 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for f in sets:
        reference = f.get("cpu_vs_reference")
        lines.append(
            f"| {f['name']} | {f['faces']:,} | {f['shared_vs_transcription']} | "
            f"{f['shared_vs_cpu']} | {f['transcription_vs_cpu']} | "
            f"{'' if reference is None else reference} | {f['cpu_nan']:,} | "
            f"{f['cpu_negative_zero']:,} |"
        )
    return lines


def t5() -> list[str]:
    """The device's free memory about a run object."""
    runs = load("memory.json")["runs"]
    mib = float(1 << 20)
    lines = [
        "## T5. The device's free memory about a run object (prediction (e))",
        "",
        "A 320x120 run object holding the planted solve, its plans, a sum's plan and its "
        "graph recorded and replayed, made and ended five times after one made and ended "
        "first. `cudaMemGetInfo`'s free bytes.",
        "",
        "| Run | Before, MiB | While it lives, MiB | After, MiB | After minus before, bytes |",
        "|---|---|---|---|---|",
    ]
    for k, r in enumerate(runs, 1):
        lines.append(
            f"| {k} | {r['before'] / mib:.2f} | {r['alive'] / mib:.2f} | "
            f"{r['after'] / mib:.2f} | {r['after'] - r['before']} |"
        )
    return lines


def loop_text(core: Path, loop: str) -> str:
    """The text of the source line a vectorised loop's ``file:line`` names."""
    name, line = loop.rsplit(":", 1)
    return (core / name).read_text(encoding="utf-8").splitlines()[int(line) - 1].strip()


def t6() -> list[str]:
    """The CPU core before and after the shared mark: two timers, the object code and the loops vectorised."""
    cpu = load("cpu.json")
    obj = load("objects.json")
    lines = [
        "## T6. The CPU core before and after the shared mark",
        "",
        "The same timer (`cpu100.cpp`) built on main's core and on this branch's, under the "
        "core's flags, run alternately in one session: the face value on T7's captured "
        "faces, and a 320x120 implicit solve by Jacobi. Per side, the median over the "
        "rounds of each round's median of 31 repeats, milliseconds; the results' hashes.",
        "",
        "| Kernel | Main's, ms | This branch's, ms | Branch over main | Rounds | Each round's "
        "medians, main | Each round's medians, branch | Results' hashes equal |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kernel, label in (
        ("faces", "limited_face_values"),
        ("jacobi", "implicit_step"),
    ):
        rounds = {
            side: [
                statistics.median(r[f"{kernel}_seconds"])
                for r in cpu["runs"]
                if r["side"] == side
            ]
            for side in ("base", "head")
        }
        hashes = {r[f"{kernel}_hash"] for r in cpu["runs"]}
        base, head = (
            statistics.median(rounds["base"]),
            statistics.median(rounds["head"]),
        )
        lines.append(
            f"| {label} | {base * 1e3:.3f} | {head * 1e3:.3f} | {head / base:.3f} | "
            f"{len(rounds['base'])} | {', '.join(f'{x * 1e3:.3f}' for x in rounds['base'])} | "
            f"{', '.join(f'{x * 1e3:.3f}' for x in rounds['head'])} | {len(hashes) == 1} |"
        )
    lines += [
        "",
        f"Object code (`objects100.py`): {obj['functions_compared']} functions of "
        f"`libcfdcore.a` compared, {obj['functions_differ']} differ: "
        + ", ".join(
            f"`{name}` in {o}"
            for o, rec in obj["objects"].items()
            for name in rec["differ"]
        )
        + ". Only in this branch's: "
        + ", ".join(f"`{n}`" for names in obj["only_head"].values() for n in names)
        + "; only in main's: "
        + (
            ", ".join(f"`{n}`" for names in obj["only_base"].values() for n in names)
            or "none"
        )
        + ".",
    ]
    vec = obj["vectorised"]
    # A loop is named by its source line's text: the two builds' files differ in
    # their line numbers (max_norm sits above the loops it shares with main's).
    text = {
        side: {loop_text(core, loop): loop for loop in vec[side]["loops"]}
        for side, core in (
            ("base", RESULTS / "base_core" / "core"),
            ("head", ROOT / "core"),
        )
    }
    added = sorted(
        f"{t} ({text['head'][t]})" for t in set(text["head"]) - set(text["base"])
    )
    gone = sorted(
        f"{t} ({text['base'][t]})" for t in set(text["base"]) - set(text["head"])
    )
    lines += [
        "",
        "Loops vectorised in `reduce.cpp` (`-fopt-info-vec-optimized` under the core's "
        "host flags, counted by source line, not by report line): main's "
        f"{len(vec['base']['loops'])} ({vec['base']['report_lines']} report lines), this "
        f"branch's {len(vec['head']['loops'])} ({vec['head']['report_lines']} report "
        "lines); only in this branch's: "
        + (", ".join(f"`{x}`" for x in added) or "none")
        + "; only in main's: "
        + (", ".join(f"`{x}`" for x in gone) or "none")
        + ".",
    ]
    return lines


def t7() -> list[str]:
    """The suites: CTest, the parity modules and the Windows suite."""
    cases = ctest_cases()
    cuda = [c for k in cases for c in cases[k] if "Cuda" in c]
    cpu = [c for k in cases for c in cases[k] if "Cuda" not in c]
    parity = load("parity.json")
    parity_cases = junit("parity.xml")
    windows = junit("windows.xml")
    linux = junit("linux_suite.xml")
    cpu_only = junit("ctest_cpu.xml")
    suites_commit = (
        (RESULTS / "suites_windows.commit").read_text(encoding="utf-8").strip()
    )
    wsl_commit = (RESULTS / "suites_wsl.commit").read_text(encoding="utf-8").strip()
    return [
        "## T7. The suites",
        "",
        "| Suite | Where | Passed | Failed | Skipped |",
        "|---|---|---|---|---|",
        f"| CTest, the CPU core's tests | WSL2, `scripts/build_core.sh` with CUDA on | "
        f"{sum(c in cases['passed'] for c in cpu)} | {sum(c in cases['failed'] for c in cpu)} "
        f"| {sum(c in cases['skipped'] for c in cpu)} |",
        f"| CTest, label `cuda`, `CFD_REQUIRE_CUDA=1` | the same | "
        f"{sum(c in cases['passed'] for c in cuda)} | {sum(c in cases['failed'] for c in cuda)} "
        f"| {sum(c in cases['skipped'] for c in cuda)} |",
        f"| The core's parity modules, `NPY_DISABLE_CPU_FEATURES=X86_V4`, "
        f"`CFD_CORE_REQUIRED=1` | WSL2, the installed module | "
        f"{len(parity_cases['passed'])} | {len(parity_cases['failed'])} | "
        f"{len(parity_cases['skipped'])} |",
        f"| CTest, the CPU core built without CUDA | WSL2, `CFD_CORE_CUDA=OFF` | "
        f"{len(cpu_only['passed'])} | {len(cpu_only['failed'])} | {len(cpu_only['skipped'])} |",
        f"| pytest, the whole suite | Windows, at {suites_commit[:7]} | "
        f"{len(windows['passed'])} | {len(windows['failed'])} | {len(windows['skipped'])} |",
        f"| pytest, the whole suite, `CFD_CORE_REQUIRED=1`, `CFD_REQUIRE_CUDA=1` | WSL2, "
        f"the installed module, at {wsl_commit[:7]} | {len(linux['passed'])} | "
        f"{len(linux['failed'])} | {len(linux['skipped'])} |",
        "",
        f"The parity run's module: {'; '.join(parity['module'])}.",
    ]


def t8() -> list[str]:
    """The planted defects and what caught each."""
    lines = [
        "## T8. The planted defects",
        "",
        "Each an exact-text edit in a copy of the tree (`plants100.py`), the tree rebuilt "
        "and its tests run: the device's under WSL2 (the `cuda` tests, "
        "`CFD_REQUIRE_CUDA=1`), the comparator's on Windows (`tests/test_compare_runs.py`).",
        "",
        "| Plant | What it does | Platform | Caught | By | Failed tests or the build's error |",
        "|---|---|---|---|---|---|",
    ]
    for platform in ("linux", "windows"):
        for p in load(f"plants_{platform}.json")["plants"]:
            evidence = p.get("build_error") or ", ".join(p["failed"]) or "none"
            evidence = evidence.replace("|", "/")
            lines.append(
                f"| `{p['name']}` | {p['what']} | {platform} | "
                f"{'yes' if p['caught'] else 'NO'} | {p['by']} | {evidence} |"
            )
    return lines


def tester_rows(name: str) -> list[dict]:
    """The rows of one tester's-plants record, whichever shape its script wrote."""
    data = load(name)
    return data["plants"] if isinstance(data, dict) else data


def t8b() -> list[str]:
    """The tester's plants of test 100 run again, by set, with each survivor named."""
    core = [r for k in (0, 1) for r in tester_rows(f"tester_core_{k}.json")]
    groups = (
        ("the device module, the tester's own set", "linux", core),
        (
            "the comparator, the builder's plants and the tester's, the constant as it is",
            "windows",
            tester_rows("tester_s0.json"),
        ),
        (
            "the comparator, the constant moved to the planted fingerprint",
            "windows",
            tester_rows("tester_s0b.json"),
        ),
    )
    lines = [
        "## T8b. The tester's plants (test 100), run again on this tree",
        "",
        "The plants of test 100 (`plants.py`, `plants_s0.py` and `plants_s0b.py` of the "
        "tester's scratch), adapted to this tree and run at "
        f"{(RESULTS / TESTER_COMMIT).read_text(encoding='utf-8').strip()[:7]}: the device "
        "module's under WSL2 (the `cuda` tests, `CFD_REQUIRE_CUDA=1`, built under `-Werror`), "
        "the comparator's on Windows (`tests/test_compare_runs.py`). In the third row the "
        "planted tree's `PRODUCT_ROOM` is moved to the planted fingerprint first, so that "
        "only the per-key assertions can catch a plant. A survivor is listed with its reason.",
        "",
        "| Set | Platform | Plants | Caught | Survived |",
        "|---|---|---|---|---|",
    ]
    for label, platform, rows in groups:
        survived = [r["name"] for r in rows if not r["caught"]]
        text = (
            "; ".join(
                f"`{n}` ({SURVIVORS_BY_DESIGN.get(n, 'UNEXPLAINED')})" for n in survived
            )
            or "none"
        )
        lines.append(
            f"| {label} | {platform} | {len(rows)} | {len(rows) - len(survived)} | {text} |"
        )
    return lines


def t9() -> list[str]:
    """The machine's state before each record."""
    lines = [
        "## T9. The machine's state",
        "",
        "| Record | When | Windows, before | The device, before | The device, after |",
        "|---|---|---|---|---|",
    ]
    for name in (
        "faces.json",
        "reductions.json",
        "solve.json",
        "memory.json",
        "cpu.json",
    ):
        r = load(name)
        windows = "; ".join(r["before"]["windows"]).replace("|", "/")
        lines.append(
            f"| {name} | {r['before']['time']} | {windows} | {'; '.join(r['before']['gpu'])} "
            f"| {'; '.join(r['after']['gpu'])} |"
        )
    return lines


def generate() -> str:
    """The tables' text."""
    parts = [
        "# Prompt 100's tables",
        "",
        "Generated by `docs/reports/probe100/tables100.py` from the records in "
        "`results/builder100/`; do not edit by hand.",
        "",
    ]
    for block in (
        t0(),
        t1(),
        t2(),
        t3(),
        t3a(),
        t3b(),
        t4(),
        t5(),
        t6(),
        t7(),
        t8(),
        t8b(),
        t9(),
    ):
        parts += [*block, ""]
    return "\n".join(parts)


def commits(names: tuple[str, ...]) -> set[str]:
    """Every commit the named records name."""
    return {load(name)["commit"] for name in names}


def check() -> int:
    """0 when the table is current and every record is of a current commit."""
    problems = []
    if OUT.read_text(encoding="utf-8").replace("\r\n", "\n") != generate():
        problems.append("tables100.md is not what the records generate")
    pairs = []
    for names, computed_by, what in (
        (RECORDS, COMPUTED_BY, "probe's"),
        (PLANT_RECORDS, PLANTS_COMPUTED_BY, "plants'"),
    ):
        named = commits(names)
        if len(named) != 1:
            problems.append(
                f"the {what} records name {len(named)} commits: {sorted(named)}"
            )
        pairs += [(c, computed_by) for c in named]
    for name, computed_by in COMMIT_FILES.items():
        pairs.append(
            ((RESULTS / name).read_text(encoding="utf-8").strip(), computed_by)
        )
    try:
        for commit, computed_by in pairs:
            done = subprocess.run(
                ["git", "diff", "--quiet", commit, "HEAD", "--", *computed_by],
                cwd=ROOT,
                check=False,
            )
            if done.returncode != 0:
                problems.append(
                    f"a file the records of {commit[:12]} were computed by differs from HEAD's"
                )
        rule = "checked"
    except FileNotFoundError:
        rule = "not checked here (no git)"
    print(
        "\n".join(problems)
        if problems
        else f"tables100.md is current; commit rule {rule}"
    )
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        return check()
    OUT.write_text(generate(), encoding="utf-8", newline="\n")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())

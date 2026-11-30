"""Prompt 100's tables, generated from the records in ``results/builder100/``.

    python docs/reports/probe100/tables100.py           # write tables100.md
    python docs/reports/probe100/tables100.py --check   # refuse a stale table or stale records

The records: ``faces.json``, ``reductions.json``, ``solve.json`` and
``memory.json`` (``probe100.py device``), ``cpu.json`` and ``objects.json``
(``probe100.py cpu`` and ``objects``), ``parity.json`` with ``parity.xml``
(``probe100.py parity``), ``ctest.xml`` (``scripts/build_core.sh`` with CUDA on,
the queue's first step), ``plants_linux.json`` and ``plants_windows.json``
(``plants100.py``), and the Windows suite's ``windows.xml`` with
``suites_windows.commit``. ``--check`` regenerates the text and compares it with
``tables100.md``, and refuses a record of a commit whose files the record was
computed by differ from HEAD's: the probe's records by ``COMPUTED_BY`` and the
plants' by ``PLANTS_COMPUTED_BY``, each group naming one commit, and the
Windows suite's by ``SUITES_COMPUTED_BY``. The rule is checked where git is found.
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
CAPTURED_FACES = 763_600


def load(name: str) -> dict:
    """A JSON record of results/builder100/."""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def us(seconds: float) -> str:
    """Seconds as microseconds, three figures."""
    return f"{seconds * 1e6:.3g}"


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
    ways = solve["ways"]
    b = all(
        w["sweeps"] == solve["cpu_sweeps"]
        and w["field_differ"] == 0
        and w["residual_differ"] == 0
        for w in ways
    ) and cuda_passed("CudaPlanted")
    out.append(
        (
            "(b)",
            "HOLDS" if b else "FAILS",
            f"the CPU core's {solve['cpu_sweeps']} sweeps; the device's "
            f"{', '.join(str(w['sweeps']) for w in ways)}; fields and residuals differing "
            f"{sum(w['field_differ'] + w['residual_differ'] for w in ways)}; CTest's "
            f"CudaPlanted passed: {cuda_passed('CudaPlanted')} (T3)",
        )
    )
    graph = ways[0]["seconds_per_iteration"]["median"]
    host = ways[1]["seconds_per_iteration"]["median"]
    c = graph <= host / 3.0
    out.append(
        (
            "(c)",
            "HOLDS" if c else "FAILS",
            f"the graph's {us(graph)} us per iteration against the host-driven solve's "
            f"{us(host)} with a wait each iteration: {graph / host:.3f} of it (T3)",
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
    s = load("solve.json")
    cpu = s["cpu_seconds_per_iteration"]
    host = s["ways"][1]["seconds_per_iteration"]["median"]
    lines = [
        "## T3. The planted solve on 320x120 (predictions (b) and (c))",
        "",
        f"Damped Jacobi, omega {s['omega']:.2g}, stop {s['stop']:.0e} on every |r|, "
        f"the cap 10,000. The CPU core's solve: {s['cpu_sweeps']} sweeps, "
        f"{s['cpu_evaluations']} residuals formed, converged {s['cpu_converged']}. The "
        f"graph was recorded {s['recordings']} time(s). Seconds per iteration: the whole "
        "solve's seconds on the device's clock (CUDA events, the host's waits inside) over "
        "the CPU core's residuals formed, the median of 11 solves after three; the CPU "
        "core's on the host's clock.",
        "",
        "| Way | Sweeps | Residuals formed | Converged | Field bits differing | Residual "
        "bits differing | us per iteration | (least, largest) | Over the host-driven "
        "solve's with a wait |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for w in s["ways"]:
        t = w["seconds_per_iteration"]
        lines.append(
            f"| {w['way']} | {w['sweeps']} | {w['evaluations']} | {w['converged']} | "
            f"{w['field_differ']} | {w['residual_differ']} | {us(t['median'])} | "
            f"({us(t['least'])}, {us(t['largest'])}) | {t['median'] / host:.3f} |"
        )
    lines.append(
        f"| the CPU core | {s['cpu_sweeps']} | {s['cpu_evaluations']} | "
        f"{s['cpu_converged']} | (reference) | (reference) | {us(cpu['median'])} | "
        f"({us(cpu['least'])}, {us(cpu['largest'])}) | {cpu['median'] / host:.3f} |"
    )
    return lines


def t4() -> list[str]:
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


def t6() -> list[str]:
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
    return lines


def t7() -> list[str]:
    cases = ctest_cases()
    cuda = [c for k in cases for c in cases[k] if "Cuda" in c]
    cpu = [c for k in cases for c in cases[k] if "Cuda" not in c]
    parity = load("parity.json")
    parity_cases = junit("parity.xml")
    windows = junit("windows.xml")
    suites_commit = (
        (RESULTS / "suites_windows.commit").read_text(encoding="utf-8").strip()
    )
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
        f"| pytest, the whole suite | Windows, at {suites_commit[:7]} | "
        f"{len(windows['passed'])} | {len(windows['failed'])} | {len(windows['skipped'])} |",
        "",
        f"The parity run's module: {'; '.join(parity['module'])}.",
    ]


def t8() -> list[str]:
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


def t9() -> list[str]:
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
    for block in (t0(), t1(), t2(), t3(), t4(), t5(), t6(), t7(), t8(), t9()):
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
    suites = (RESULTS / "suites_windows.commit").read_text(encoding="utf-8").strip()
    pairs.append((suites, SUITES_COMPUTED_BY))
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

"""Prompt 106b: compute-sanitizer with ``--destroy-on-device-error kernel``, and its plants.

    python docs/reports/probe106/sanitize106b.py head [--tools T ...] [--suites S ...]
    python docs/reports/probe106/sanitize106b.py plant NAME
    python docs/reports/probe106/sanitize106b.py control NAME
    python docs/reports/probe106/sanitize106b.py evidence
    python docs/reports/probe106/sanitize106b.py kernels

Run under WSL2 from the checkout, one process on the device at a time, on the
test program of ``~/build/s106b``: HEAD's ``core/`` (main's) built by
``sanitize_tree.sh`` (beside this file) with CUDA on, -Werror and ``-lineinfo``,
which adds line tables and changes no instruction, so that a report names its
file and line. Every run is one line of ``results/builder106b/sanitizer/runs.jsonl``,
as round 0's ``sanitize106.one`` records it, with each report's evidence beside
its kind:

- a barrier report (synccheck) by its kernel, offset, block and warp: the lanes
  of the warp reported, all 32 or part;
- an invalid access (memcheck) by where its address lies: inside its nearest
  allocation, or a stated distance before or after it;
- an unwritten read (initcheck) and a race (racecheck) by the kernel and the
  file and line the report names.

The tool runs with ``--destroy-on-device-error kernel`` (a kernel that meets an
error is ended and the context kept, which round 0's tester found keeps the
march's first test going) and every kernel instrumented.

- ``head``: every ``cuda`` GoogleTest suite a process under each tool, a limit of
  600 s a suite.
- ``evidence``: both rounds' reports (round 0's ``results/builder106/sanitizer/``
  and this one's) read by the same evidence from their logs, into
  ``evidence.json``, which the tables read.
- ``control NAME``: the plant's test under its tool on the unplanted tree (the
  head's ``core/``), a limit of 60 s: the same test gives no report of the
  plant's form without it.
- ``kernels``: each suite's kernels by name, from one ``nsys`` run of it without a
  tool, every graph node traced, into ``kernels.json`` (T16c).
- ``plant NAME``: one true error (``PLANTS``) put into the tree's copy of a
  kernel of the planted solve's while body, the test program rebuilt, the tool
  run on the planted solve's graph test with a limit of 60 s, the tree restored
  and rebuilt. Run alone on the machine.
"""

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "results" / "builder106b" / "sanitizer"
LOGS = OUT / "logs"
TREE = Path.home() / "s106b" / "tree" / "core"
PRISTINE = Path.home() / "s106b" / "pristine" / "core"
BUILD = Path.home() / "build" / "s106b"
SANITIZER = "/usr/local/cuda-13.3/bin/compute-sanitizer"
TOOLS = ("memcheck", "synccheck", "racecheck", "initcheck")
HEAD_LIMIT = 600
# A report's host backtrace: memcheck's queue printed it ("yes"); synccheck's first
# queue wrote 300 MB of it in ten minutes of the march's first test and was stopped
# (its records are runs_first_synccheck.jsonl), so every later run omits it ("no").
# A report keeps its kernel, offset, file, line, thread and block.
BACKTRACE = "no"
PLANT_LIMIT = 60
PLANT_TEST = "CudaPlanted.TheGraphTheHostDrivenAndTheCpuSolvesAgreeBitForBit"

sys.path.insert(0, str(HERE))
import sanitize106  # noqa: E402 -- round 0's probe beside this one, on the path just above

SUITES = tuple(s for s in sanitize106.SUITES)
# The suites whose graphs hold a conditional (while) node.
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

BARRIER = "    if (threadIdx.x % 2 == 0) {\n        __syncthreads();\n    }\n"
SWEEP_START = (
    "    const bool flip = odd(state);\n"
    "    const double* x = flip ? x1 : x0;\n"
    "    double* next = flip ? x0 : x1;\n"
)
SWEEP_END = (
    "    r[cell] = ri;\n"
    "    next[cell] = update(x[cell], ri, in.a[cell], in.parameters[omega_at], fluid);\n"
)
# Each plant: its tool, and its edits (file under core/, old text, new text).
PLANTS: dict[str, tuple[str, list[tuple[str, str, str]]]] = {
    # A barrier only the even threads of a warp reach, in the while body's sweep.
    "sync_sweep": (
        "synccheck",
        [("cuda/src/planted.cu", SWEEP_START, SWEEP_START + BARRIER)],
    ),
    # A read 1 GiB beyond the iterate: outside every allocation.
    "mem_sweep": (
        "memcheck",
        [
            (
                "cuda/src/planted.cu",
                SWEEP_END,
                "    r[cell] = ri + 0.0 * x[cell + (std::size_t{1} << 27)];\n"
                "    next[cell] = update(x[cell], ri, in.a[cell], in.parameters[omega_at], fluid);\n",
            )
        ],
    ),
    # The next iterate read before it is written: on the first sweep it is x1,
    # which nothing has written (begin_kernel writes x0).
    "init_sweep": (
        "initcheck",
        [
            (
                "cuda/src/planted.cu",
                SWEEP_END,
                "    r[cell] = ri + 0.0 * next[cell];\n"
                "    next[cell] = update(x[cell], ri, in.a[cell], in.parameters[omega_at], fluid);\n",
            )
        ],
    ),
    # block_largest without its barrier: warp 0 reads the warps' values in
    # shared memory while the other warps write them. The while body's maximum
    # (max_partials_kernel) calls it.
    "race_largest": (
        "racecheck",
        [
            (
                "cuda/src/blocks.cuh",
                "        warp_values[warp] = v;\n    }\n    __syncthreads();\n",
                "        warp_values[warp] = v;\n    }\n",
            )
        ],
    ),
}


def _short(kernel: str) -> str:
    return kernel.split("(")[0].split("::")[-1].split("<")[0]


def evidence(text: str) -> dict:
    """Each report's evidence, by kind: lanes, the allocation, the kernel and line."""
    lines = text.splitlines()
    barrier_threads: dict[tuple, set[int]] = collections.defaultdict(set)
    # A report whose "by thread" line is not among the lines after it: the test's
    # own output, interleaved once a test fails, can cut a report's lines.
    no_thread: collections.Counter = collections.Counter()
    access: collections.Counter = collections.Counter()
    unwritten: collections.Counter = collections.Counter()
    races: collections.Counter = collections.Counter()
    illegal: collections.Counter = collections.Counter()
    for i, line in enumerate(lines):
        if not line.startswith("========= ") or line.startswith("=========  "):
            continue
        body = line[10:].strip()
        follow = lines[i + 1 : i + 6]
        at_line = next((x for x in follow if re.match(r"=========\s+at ", x)), "")
        at = re.match(r"=========\s+at (.+?)\+(0x[0-9a-f]+)(?: in (\S+))?", at_line)
        kernel = _short(at.group(1)) if at else "?"
        offset = at.group(2) if at else "?"
        place = at.group(3) if at and at.group(3) else "?"
        if body.startswith("Barrier error"):
            th = next(
                (
                    re.search(
                        r"thread \((\d+),\d+,\d+\) in block \((\d+),(\d+),(\d+)\)", x
                    )
                    for x in follow
                    if "by thread" in x
                ),
                None,
            )
            if th:
                t = int(th.group(1))
                key = (
                    f"{kernel}+{offset} @ {place}",
                    th.group(2),
                    th.group(3),
                    th.group(4),
                    t // 32,
                )
                barrier_threads[key].add(t % 32)
            else:
                no_thread[f"{kernel}+{offset} @ {place}"] += 1
        elif body.startswith("Invalid __global__"):
            where = "?"
            for x in follow:
                if "inside the nearest allocation" in x:
                    where = "inside its nearest allocation"
                elif re.search(r"bytes (after|before) the nearest allocation", x):
                    where = re.sub(r".*?(\d+ bytes (after|before)).*", r"\1", x).strip()
                    where = (
                        "after its nearest allocation"
                        if "after" in where
                        else "before its nearest allocation"
                    )
                elif "is out of bounds" in x and where == "?":
                    where = "out of bounds, no allocation named"
            access[f"{kernel} | {place} | {where}"] += 1
        elif body.startswith("Warp illegal address"):
            # A device fault the tool reports; "at 0x0" names no kernel's address.
            where = at_line.split(" at ", 1)[-1].strip() if at_line else "?"
            illegal[f"{kernel} | {where}"] += 1
        elif body.startswith("Uninitialized __global__"):
            unwritten[f"{kernel} | {place}"] += 1
        elif "Race reported" in body or body.startswith(
            ("Error: Race", "Warning: Race")
        ):
            # "Race reported between Write access at K+0x.. in F:L" and, on the
            # following lines, "and Read access at K+0x.. in F:L": the two places.
            near = [body]
            for x in follow[:3]:
                if not re.match(r"=========\s+and ", x):
                    break
                near.append(x)
            places = re.findall(r" in (\S+:\d+)", " ".join(near))
            accesses = re.findall(r"(Write|Read) access", " ".join(near))
            level = body.split(":")[0]
            races[
                f"{level} | {' / '.join(accesses)} | {' / '.join(places) or '?'}"
            ] += 1
    barrier: dict[str, dict] = {}

    def fresh() -> dict:
        return {
            "warps_all_32": 0,
            "warps_part": 0,
            "warps_even_lanes": 0,
            "lanes_missing": 0,
            "part_lanes": [],
        }

    for (key, *_rest), lanes in barrier_threads.items():
        row = barrier.setdefault(key, fresh())
        if len(lanes) == 32:
            row["warps_all_32"] += 1
        else:
            row["warps_part"] += 1
            row["lanes_missing"] += 32 - len(lanes)
            row["part_lanes"] = sorted({*row["part_lanes"], len(lanes)})
            # A branch on the lane's parity leaves exactly the even lanes at a barrier.
            row["warps_even_lanes"] += lanes == set(range(0, 32, 2))
    for key in no_thread:
        barrier.setdefault(key, fresh())
    for key, row in barrier.items():
        row["reports_without_thread"] = no_thread.get(key, 0)
    return {
        # The tool's own warning that its error buffer overflowed and records were
        # dropped: a warp's missing lanes may then be dropped records.
        "records_dropped": text.count("Error buffer overflow"),
        "barrier": barrier,
        "invalid_access": dict(access),
        "unwritten_read": dict(unwritten),
        "race": dict(races),
        "illegal_address": dict(illegal),
    }


def ran_to_end(text: str, exit_code: int) -> bool:
    """GoogleTest's summary printed, an exit of 0 or 1, and no CUDA error 999."""
    summary = bool(re.search(r"^\[==========\] \d+ tests? from .* ran\.", text, re.M))
    return summary and exit_code in (0, 1) and not sanitize106.LOST.search(text)


def run(target: str, tool: str, limit: int, tag: str = "") -> dict:
    """One run of the test program under the tool, recorded."""
    LOGS.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9_]+", "_", f"{target}_{tool}")
    log = LOGS / f"{name}{('_' + tag) if tag else ''}.log"
    env = dict(os.environ)
    env.update(CFD_REQUIRE_CUDA="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    gtest_filter = target if "." in target else f"{target}.*"
    command = [
        "timeout",
        str(limit),
        SANITIZER,
        "--tool",
        tool,
        "--destroy-on-device-error",
        "kernel",
        "--print-limit",
        "0",
        *(["--show-backtrace", "no"] if BACKTRACE == "no" else []),
        str(BUILD / "cfdcore_cuda_tests"),
        f"--gtest_filter={gtest_filter}",
    ]
    users = sanitize106.device_users()
    while users:
        print("waiting: the device has users", users, flush=True)
        time.sleep(30.0)
        users = sanitize106.device_users()
    start = sanitize106.windows_now()
    t0 = time.monotonic()
    with log.open("w", encoding="utf-8") as sink:
        done = subprocess.run(
            command,
            cwd=BUILD,
            env=env,
            stdout=sink,
            stderr=subprocess.STDOUT,
            check=False,
        )
    seconds = time.monotonic() - t0
    end = sanitize106.windows_now()
    text = log.read_text(errors="replace")
    kinds, kernels = sanitize106._reports(text)
    summary = [x for x in text.splitlines() if "SUMMARY" in x]
    record = {
        "target": target,
        "tool": tool,
        "tag": tag,
        "form": "destroy-on-device-error kernel, every kernel instrumented, -lineinfo",
        "backtrace": BACKTRACE,
        "exit": done.returncode,
        "timed_out": done.returncode == 124,
        "seconds": round(seconds, 1),
        "limit": limit,
        "counts": sanitize106._gtest_counts(text),
        "ran_to_end": ran_to_end(text, done.returncode),
        "context_lost": bool(sanitize106.LOST.search(text)),
        "summary": summary[-1].strip("= ") if summary else "",
        "report_kinds": kinds,
        "report_kernels": kernels,
        "evidence": evidence(text),
        "events": sanitize106.events(start, end),
        "start": start,
        "end": end,
        "log": str(log.relative_to(ROOT)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(
        f"{target} {tool} {tag}: exit {record['exit']}, {record['counts']}, "
        f"end {record['ran_to_end']}, lost {record['context_lost']}, {record['summary']}, "
        f"{round(seconds)} s",
        flush=True,
    )
    return record


def head(tools: list[str], suites: list[str]) -> None:
    """Every suite under each tool, a process each."""
    for tool in tools:
        for suite in suites:
            run(suite, tool, HEAD_LIMIT)


def _build() -> None:
    done = subprocess.run(
        ["cmake", "--build", str(BUILD), "--target", "cfdcore_cuda_tests"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise SystemExit("build failed:\n" + done.stdout[-3000:] + done.stderr[-3000:])


def _restore() -> None:
    for _tool, edits in PLANTS.values():
        for rel, _old, _new in edits:
            if (TREE / rel).read_bytes() != (PRISTINE / rel).read_bytes():
                shutil.copyfile(PRISTINE / rel, TREE / rel)


def plant(name: str) -> None:
    """One plant: applied, built, run under its tool for at most 60 s, restored."""
    tool, edits = PLANTS[name]
    _restore()
    for rel, old, new in edits:
        path = TREE / rel
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == 1, (name, rel, text.count(old))
        path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    try:
        _build()
        run(PLANT_TEST, tool, PLANT_LIMIT, tag=f"plant_{name}")
    finally:
        _restore()
        _build()


def control(name: str) -> None:
    """A plant's control: its test under its tool on the unplanted tree, at most 60 s."""
    tool, _edits = PLANTS[name]
    _restore()
    _build()
    run(PLANT_TEST, tool, PLANT_LIMIT, tag=f"control_{name}")


NSYS = "/usr/local/cuda-13.3/bin/nsys"
LINUX = Path.home() / "scratch106b" / "kernels"


def kernels() -> None:
    """Each suite's kernels, by name, from one nsys run of it with every graph node traced.

    The suites run without a tool, one at a time, on the sanitizer tree's test
    program; the names are the demangled kernels' short names. Into
    ``kernels.json``, which T16c reads to name what no finished run instrumented.
    """
    import sqlite3

    LINUX.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[str]] = {}
    env = dict(os.environ)
    env.update(CFD_REQUIRE_CUDA="1")
    for suite in SUITES:
        name = re.sub(r"[^A-Za-z0-9_]+", "_", suite)
        rep_path = LINUX / f"{name}.nsys-rep"
        subprocess.run(
            [
                NSYS,
                "profile",
                "--trace=cuda",
                "--cuda-graph-trace=node",
                "--sample=none",
                "--cpuctxsw=none",
                "--force-overwrite=true",
                "-o",
                str(rep_path.with_suffix("")),
                str(BUILD / "cfdcore_cuda_tests"),
                f"--gtest_filter={suite}.*",
            ],
            cwd=BUILD,
            env=env,
            capture_output=True,
            check=False,
        )
        subprocess.run(
            [
                NSYS,
                "export",
                "--type=sqlite",
                "--force-overwrite=true",
                "-o",
                str(rep_path.with_suffix(".sqlite")),
                str(rep_path),
            ],
            capture_output=True,
            check=True,
        )
        db = sqlite3.connect(rep_path.with_suffix(".sqlite"))
        names = dict(db.execute("SELECT id, value FROM StringIds").fetchall())
        tables = {
            r[0]
            for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        found: set[str] = set()
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            for (i,) in db.execute(
                "SELECT DISTINCT demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL"
            ):
                full = names[i].split("(")[0]
                # The module's namespace, the first under cfdcore::cuda (as
                # sanitize106.SETTERS names it); "cuda" for the module's own. A
                # template's name starts with its return type.
                full = full.removeprefix("void ")
                inner = full.split("cfdcore::cuda::", 1)[-1].split("::")[0]
                space = "cuda" if inner in ("<unnamed>", _short(full)) else inner
                found.add(f"{space}::{_short(full)}")
        out[suite] = sorted(found)
        print(suite, len(found), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kernels.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    print("wrote", OUT / "kernels.json")


def evidence_all() -> None:
    """Both rounds' reports read by their evidence, from their logs, into one record."""
    out: dict[str, dict] = {}
    for runs in (
        ROOT / "results" / "builder106" / "sanitizer" / "runs.jsonl",
        OUT / "runs.jsonl",
    ):
        for line in runs.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("kind", "gtest") != "gtest" or not r["report_kinds"]:
                continue
            text = (ROOT / r["log"]).read_text(errors="replace")
            out[r["log"]] = evidence(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evidence.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    print("wrote", OUT / "evidence.json", len(out), "logs")


def main() -> int:
    """Parse the command line and run the subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    h = sub.add_parser("head")
    h.add_argument("--tools", nargs="+", default=list(TOOLS))
    h.add_argument("--suites", nargs="+", default=list(SUITES))
    p = sub.add_parser("plant")
    p.add_argument("name", choices=sorted(PLANTS))
    c = sub.add_parser("control")
    c.add_argument("name", choices=sorted(PLANTS))
    o = sub.add_parser("one")
    o.add_argument("target")
    o.add_argument("--tool", required=True)
    o.add_argument("--limit", type=int, default=HEAD_LIMIT)
    o.add_argument("--tag", default="")
    sub.add_parser("evidence")
    sub.add_parser("kernels")
    args = parser.parse_args()
    if args.what == "head":
        head(args.tools, args.suites)
    elif args.what == "plant":
        plant(args.name)
    elif args.what == "control":
        control(args.name)
    elif args.what == "kernels":
        kernels()
    elif args.what == "evidence":
        evidence_all()
    else:
        run(args.target, args.tool, args.limit, args.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())

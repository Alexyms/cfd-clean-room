"""Prompt 106's section 1: compute-sanitizer on the device's code, every run recorded.

    python docs/reports/probe106/sanitize106.py queue
    python docs/reports/probe106/sanitize106.py rest
    python docs/reports/probe106/sanitize106.py tail
    python docs/reports/probe106/sanitize106.py one KIND TARGET --tool T [--exclude] [--limit S]
    python docs/reports/probe106/sanitize106.py standalone [--reps 5] [--iterations 50]

Run under WSL2 from the checkout, with the build of record's tree
(``~/build/cfd-core``, its ``cfdcore_cuda_tests`` and its ``_cfdcore``), one process
on the device at a time. Every run is one line of
``results/builder106/sanitizer/runs.jsonl``: the tool, the target, whether the
kernels that set a graph's condition were left uninstrumented (``--exclude``,
``SETTERS``), the exit, the tests passed and failed, the tool's summary, its
reports by kind and by kernel, the CUDA errors that ended a context (999,
"unknown error") and the ``nvlddmkm`` events of the Windows System log in the
run's window, by id and kind (read only, through ``powershell.exe``).

- ``one gtest SUITE``: the ``cuda`` GoogleTest program on one suite (one process a
  suite, so that a context lost in one suite does not take the next).
- ``one pytest MODULE``: a device parity module under the tool (``-k`` by
  ``--select``), with ``CFD_REQUIRE_CUDA=1``.
- ``one standalone MODE``: ``conditional106`` (this directory), a while node whose
  condition the device sets, nothing of the project.
- ``queue``: every suite under each of the four tools whole; a suite whose
  context is lost again with ``--exclude``; the death test under each tool with a
  limit; ``CudaRun.ManyRunsLeaveNoDeviceMemoryBehind`` three times each way under
  memcheck; the parity modules under memcheck and racecheck (whole, then with
  ``--exclude`` if a context is lost); the standalone program's modes.
- ``rest``: what ``queue`` had not reached when it was stopped, in initcheck's run
  of ``DeviceMarch`` (initcheck's ``DeviceFlowSolve`` had run 20 minutes with its
  log still and was ended by hand, its record kept): initcheck from ``DeviceMarch``
  on with a limit of 300 s a suite, the 300 runs' test twice each way (600 s), the
  parity modules (600 s a run) and the standalone program, in that order. A parity
  module under a tool runs the first collected case of every test function
  (``--select first-cases``): whole, the six take about 260 s uninstrumented and
  hours under a tool. A first ``rest`` with limits of 900 and 1,800 s was stopped
  in initcheck's ``DeviceMarch`` after 11 minutes; it left no record.
- ``tail``: ``rest`` was stopped in its parity modules (memcheck finished two of the
  momentum module's nine first cases in 600 s); the parity modules under memcheck
  and racecheck one case each (``--select first-case``, the first case of the
  first test function), then the standalone program.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "results" / "builder106" / "sanitizer"
LOGS = OUT / "logs"
BUILD = Path.home() / "build" / "cfd-core"
STANDALONE = Path.home() / "s106" / "cond" / "conditional106"
SANITIZER = "/usr/local/cuda-13.3/bin/compute-sanitizer"
PYTHON = str(Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python")
TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")
SUITES = (
    "CudaDevice",
    "Elementary",
    "ElementaryRefusal",
    "CudaFaces",
    "DeviceFlowSolve",
    "DeviceMarch",
    "DeviceMomentum",
    "CudaPlanted",
    "DevicePressureEquation",
    "DevicePressureCorrection",
    "DevicePressureCorrector",
    "DeviceMultigrid",
    "DevicePseudoInverse",
    "DevicePressureConjugateGradient",
    "CudaReductions",
    "CudaRun",
    "DeviceTransport",
    "DeviceTurbulenceSolves",
    "DeviceWalls",
    "PreconditionerRuleForm/DeviceFlow",
    "VariantsSchemesVents/DeviceTurbulence",
)
MODULES = (
    "tests/test_core_cuda_momentum.py",
    "tests/test_core_cuda_transport.py",
    "tests/test_core_cuda_march.py",
    "tests/test_core_cuda_pressure.py",
    "tests/test_core_cuda_turbulence.py",
    "tests/test_core_cuda_flow.py",
)
STANDALONE_MODES = (
    "one_thread",
    "block_zero",
    "last_block",
    "block_zero_first",
    "big_last",
    "big_first",
    "big_one_thread",
    "upstream_one_thread",
    "upstream_block_zero",
    "same_both",
    "same_serial_both",
)
# The kernels that set a graph's condition (cudaGraphSetConditional), by namespace
# and name as their mangled names hold them (a name's length before it).
SETTERS = {
    "flow": ("end_kernel", "entry_kernel", "decide_predict_kernel", "go_kernel"),
    "march": ("entry_kernel", "close_step_kernel"),
    "planted": ("decide_kernel",),
    "pressure": ("direction_kernel",),
    "transport": (
        "book_kernel",
        "test_kernel",
        "setup_kernel",
        "decide_kernel",
        "fused_together",
        "setup_together",
        "copy_check_kernel",
        "fused_kernel",
    ),
    "turbulence": (
        "decision_kernel",
        "fallback_kernel",
        "first_decision_kernel",
        "jacobi_decision_kernel",
    ),
}
LOST = re.compile(r"error 999|unknown error|\(999\)")


def setters_regex() -> str:
    """One regular expression for every setter's mangled name."""
    parts = []
    for space, names in SETTERS.items():
        alternatives = "|".join(f"{len(n)}{n}" for n in names)
        parts.append(f"{len(space)}{space}.*({alternatives})")
    return "|".join(f"({p})" for p in parts)


def powershell(script: str) -> str:
    """Run a PowerShell script on the Windows side and return its output."""
    done = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.replace("\r", "")


def windows_now() -> str:
    """Windows' clock, ISO 8601 with its offset."""
    return powershell("(Get-Date).ToString('o')").strip()


def events(start: str, end: str) -> dict[str, int]:
    """The nvlddmkm events between two Windows times, by id and kind."""
    script = (
        f"$s=[datetime]::Parse('{start}'); $e=[datetime]::Parse('{end}'); "
        "Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'; "
        "StartTime=$s; EndTime=$e} -ErrorAction SilentlyContinue | ForEach-Object { "
        "'{0}|{1}' -f $_.Id, $_.Properties[1].Value }"
    )
    counts: dict[str, int] = {}
    for line in powershell(script).splitlines():
        if "|" not in line:
            continue
        event_id, text = line.split("|", 1)
        kind = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", text.split(":")[0]).strip()
        if "MMU Fault" in text:
            kind += ": MMU Fault"
        key = f"{event_id} {kind}"[:120]
        counts[key] = counts.get(key, 0) + 1
    return counts


def device_users() -> list[str]:
    """The compute processes on the device, as nvidia-smi.exe lists them."""
    done = subprocess.run(
        [
            "nvidia-smi.exe",
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return [x.strip() for x in done.stdout.replace("\r", "").splitlines() if x.strip()]


def _reports(text: str) -> tuple[dict[str, int], dict[str, int]]:
    """The tool's reports by kind and by the kernel they name."""
    kinds: dict[str, int] = {}
    kernels: dict[str, int] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not line.startswith("========= ") or line.startswith("=========  "):
            continue
        body = line[10:].strip()
        if not body or body.startswith(
            ("COMPUTE-SANITIZER", "ERROR SUMMARY", "RACECHECK")
        ):
            continue
        if body.startswith(("Target application", "Error: process", "Error: Target")):
            continue
        kind = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", body)[:100]
        kinds[kind] = kinds.get(kind, 0) + 1
        for follow in lines[i + 1 : i + 4]:
            m = re.match(r"=========\s+at (.+?)\(", follow)
            if m:
                kernels[m.group(1)] = kernels.get(m.group(1), 0) + 1
                break
    return kinds, kernels


def _gtest_counts(text: str) -> dict[str, int]:
    return {
        "ok": len(re.findall(r"^\[       OK \] .+ \(\d+ ms\)$", text, re.M)),
        "failed": len(re.findall(r"^\[  FAILED  \] .+ \(\d+ ms\)$", text, re.M)),
        "skipped": len(re.findall(r"^\[  SKIPPED \] .+ \(\d+ ms\)$", text, re.M)),
    }


def _pytest_counts(text: str) -> dict[str, int]:
    out = {"ok": 0, "failed": 0, "skipped": 0, "errors": 0}
    for n, word in re.findall(r"(\d+) (passed|failed|skipped|errors?)", text):
        key = {"passed": "ok", "error": "errors", "errors": "errors"}.get(word, word)
        out[key] = int(n)
    return out


def first_cases(module: str, env: dict[str, str]) -> list[str]:
    """The first collected case of every test function of a module, by node id."""
    done = subprocess.run(
        [PYTHON, "-m", "pytest", "--co", "-q", "-p", "no:cacheprovider", module],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    ids: dict[str, str] = {}
    for line in done.stdout.splitlines():
        if "::" in line and not line.startswith(" "):
            ids.setdefault(line.split("[")[0], line.strip())
    return list(ids.values())


def one(
    kind: str,
    target: str,
    tool: str,
    exclude: bool,
    limit: int,
    tag: str = "",
    select: str = "",
    iterations: int = 50,
) -> dict:
    """One run under the tool (or ``plain``), recorded."""
    LOGS.mkdir(parents=True, exist_ok=True)
    name = re.sub(
        r"[^A-Za-z0-9_]+", "_", f"{kind}_{target}_{tool}_{'x' if exclude else 'w'}"
    )
    log = LOGS / f"{name}{('_' + tag) if tag else ''}.log"
    env = dict(os.environ)
    env.update(
        CFD_REQUIRE_CUDA="1",
        CFD_CORE_REQUIRED="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NPY_DISABLE_CPU_FEATURES="X86_V4",
        PYTHONPATH=f"{BUILD}:{ROOT}",
    )
    if kind == "gtest":
        command = [str(BUILD / "cfdcore_cuda_tests"), f"--gtest_filter={target}.*"]
        if "." in target:
            command = [str(BUILD / "cfdcore_cuda_tests"), f"--gtest_filter={target}"]
        cwd = BUILD
    elif kind == "pytest":
        command = [
            PYTHON,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--tb=line",
        ]
        if select == "first-cases":
            command += first_cases(target, env)
        elif select == "first-case":
            command += first_cases(target, env)[:1]
        else:
            command.append(target)
            if select:
                command += ["-k", select]
        cwd = ROOT
    else:
        command = [str(STANDALONE), target, str(iterations)]
        cwd = STANDALONE.parent
    tool_args = []
    if tool != "plain":
        tool_args = [SANITIZER, "--tool", tool, "--print-limit", "100000"]
        if exclude:
            tool_args += ["--kernel-name-exclude", f"regex={setters_regex()}"]
    users = device_users()
    start = windows_now()
    t0 = time.monotonic()
    with log.open("w", encoding="utf-8") as sink:
        done = subprocess.run(
            ["timeout", str(limit), *tool_args, *command],
            cwd=cwd,
            env=env,
            stdout=sink,
            stderr=subprocess.STDOUT,
            check=False,
        )
    seconds = time.monotonic() - t0
    end = windows_now()
    text = log.read_text(errors="replace")
    kinds, kernels = _reports(text)
    summary = [x for x in text.splitlines() if "SUMMARY" in x]
    record = {
        "kind": kind,
        "target": target,
        "select": select,
        "tool": tool,
        "exclude_setters": exclude,
        "tag": tag,
        "exit": done.returncode,
        "timed_out": done.returncode == 124,
        "seconds": round(seconds, 1),
        "counts": _gtest_counts(text) if kind == "gtest" else _pytest_counts(text),
        "standalone_right": "array right" in text if kind == "standalone" else None,
        "summary": summary[-1].strip("= ") if summary else "",
        "report_kinds": kinds,
        "report_kernels": kernels,
        "context_lost": bool(LOST.search(text)),
        "events": events(start, end),
        "device_users_before": users,
        "start": start,
        "end": end,
        "log": str(log.relative_to(ROOT)),
    }
    with (OUT / "runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(
        f"{kind} {target} {tool}{' x' if exclude else ''}: exit {record['exit']}, "
        f"{record['counts']}, lost {record['context_lost']}, {record['summary']}, "
        f"events {sum(record['events'].values())}",
        flush=True,
    )
    return record


def _lost(r: dict) -> bool:
    return r["context_lost"] or r["exit"] in (11, 124, 134, 139)


def queue() -> None:
    """Section 1's runs in order; see the module's docstring."""
    for tool in TOOLS:
        for suite in SUITES:
            r = one("gtest", suite, tool, False, 3600)
            if _lost(r):
                one("gtest", suite, tool, True, 3600)
        one("gtest", "CudaRunDeathTest", tool, False, 120)
    for rep in range(3):
        for exclude in (False, True):
            one(
                "gtest",
                "CudaRun.ManyRunsLeaveNoDeviceMemoryBehind",
                "memcheck",
                exclude,
                3600,
                tag=f"rep{rep}",
            )
    for tool in ("memcheck", "racecheck"):
        for module in MODULES:
            r = one("pytest", module, tool, False, 3600)
            if _lost(r):
                one("pytest", module, tool, True, 3600)
    standalone(5, 50)


def rest() -> None:
    """The queue's remainder after it was stopped; see the module's docstring."""
    start = SUITES.index("DeviceMarch")
    for suite in SUITES[start:]:
        r = one("gtest", suite, "initcheck", False, 300)
        if _lost(r):
            one("gtest", suite, "initcheck", True, 300)
    one("gtest", "CudaRunDeathTest", "initcheck", False, 120)
    for rep in range(2):
        for exclude in (False, True):
            one(
                "gtest",
                "CudaRun.ManyRunsLeaveNoDeviceMemoryBehind",
                "memcheck",
                exclude,
                600,
                tag=f"rep{rep}",
            )
    for tool in ("memcheck", "racecheck"):
        for module in MODULES:
            r = one("pytest", module, tool, False, 600, select="first-cases")
            if _lost(r):
                one("pytest", module, tool, True, 600, select="first-cases")
    standalone(5, 50)


def tail() -> None:
    """The parity modules a case each under memcheck and racecheck, then the standalone."""
    for tool in ("memcheck", "racecheck"):
        for module in MODULES:
            r = one("pytest", module, tool, False, 600, select="first-case")
            if _lost(r):
                one("pytest", module, tool, True, 600, select="first-case")
    standalone(5, 50)


def standalone(reps: int, iterations: int) -> None:
    """The standalone program's modes, plain and under each tool, REPS times."""
    for mode in STANDALONE_MODES:
        for tool in ("plain", *TOOLS):
            for rep in range(reps):
                one(
                    "standalone",
                    mode,
                    tool,
                    False,
                    300,
                    tag=f"rep{rep}",
                    iterations=iterations,
                )


def main() -> int:
    """Parse the command line and run the subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    sub.add_parser("queue")
    sub.add_parser("rest")
    sub.add_parser("tail")
    o = sub.add_parser("one")
    o.add_argument("kind", choices=("gtest", "pytest", "standalone"))
    o.add_argument("target")
    o.add_argument("--tool", required=True)
    o.add_argument("--exclude", action="store_true")
    o.add_argument("--limit", type=int, default=3600)
    o.add_argument("--tag", default="")
    o.add_argument("--select", default="")
    s = sub.add_parser("standalone")
    s.add_argument("--reps", type=int, default=5)
    s.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    if args.what == "queue":
        queue()
    elif args.what == "rest":
        rest()
    elif args.what == "tail":
        tail()
    elif args.what == "one":
        one(
            args.kind,
            args.target,
            args.tool,
            args.exclude,
            args.limit,
            args.tag,
            args.select,
        )
    else:
        standalone(args.reps, args.iterations)
    return 0


if __name__ == "__main__":
    sys.exit(main())

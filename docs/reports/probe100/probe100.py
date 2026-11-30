"""Prompt 100's probe driver, under WSL2 (docs/reports/phase6_device_run.md).

    python3 docs/reports/probe100/probe100.py device NAME     # faces, reductions, solve, memory
    python3 docs/reports/probe100/probe100.py cpu ROUNDS       # the CPU core before and after
    python3 docs/reports/probe100/probe100.py objects          # the CPU core's object code
    python3 docs/reports/probe100/probe100.py parity           # the core's parity modules

Each command writes one record under ``results/builder100/`` with the
checkout's commit and the machine's state before and after (Windows' busiest
processes, the power state, any model server; the device's clocks). The
programs are built by ``docs/reports/probe100/CMakeLists.txt``: the device probe
in ``~/build/probe100``, the CPU timer on the checkout's core in
``~/build/cpu100-head`` and on main's (``results/builder100/base_core``) in
``~/build/cpu100-base``. ``parity`` runs on the module ``scripts/build_core.sh``
installed in the Linux environment, with ``NPY_DISABLE_CPU_FEATURES=X86_V4`` and
``CFD_CORE_REQUIRED=1``.

``device solve`` runs the probe ``SOLVE_PROCESSES`` times, each process a
record of its own inside ``solve.json``: the first fraction of a second after
the device has idled runs the graph slower than the steady state, so the probe
holds the device busy before it times anything, and the processes show whether
the reading depends on the process (prompt 100b, test 100's B2).
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "builder100"
FACES = ROOT / "results" / "builder98" / "inputs"
HOME = Path.home()
PROBE = HOME / "build" / "probe100" / "probe100"
CPU = {
    "base": HOME / "build" / "cpu100-base" / "cpu100",
    "head": HOME / "build" / "cpu100-head" / "cpu100",
}
LIBS = {
    "base": HOME / "build" / "cpu100-base" / "core" / "libcfdcore.a",
    "head": HOME / "build" / "cpu100-head" / "core" / "libcfdcore.a",
}
# The two trees of the core the libraries were built from, and the host flags
# the core's CMakeLists gives its C++ (cfdcore_host_flags).
CORES = {"base": RESULTS / "base_core" / "core", "head": ROOT / "core"}
HOST_FLAGS = (
    "-std=c++20",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-O2",
    "-ffp-contract=off",
    "-march=x86-64-v3",
)
# Processes of ``device solve``: each starts on a device that has idled for the
# few seconds between them, holds it busy, and times the three ways in rounds.
SOLVE_PROCESSES = 7
# The device is left idle this long before each process, so that each one meets
# the state the first record met (its first blocks are read separately).
SOLVE_IDLE_SECONDS = 20
PARITY = (
    "tests/test_core_parity.py",
    "tests/test_core_momentum.py",
    "tests/test_core_pressure.py",
    "tests/test_core_turbulence.py",
    "tests/test_core_flow.py",
    "tests/test_core_march.py",
    "tests/test_core_backend.py",
)


def commit() -> str:
    """The checkout's HEAD, read from .git."""
    head = (ROOT / ".git" / "HEAD").read_text(encoding="utf-8").strip()
    if head.startswith("ref: "):
        path = ROOT / ".git" / head[5:]
        if path.exists():
            return path.read_text(encoding="utf-8").strip()[:7]
        for line in (
            (ROOT / ".git" / "packed-refs").read_text(encoding="utf-8").splitlines()
        ):
            if line.endswith(head[5:]):
                return line.split()[0][:7]
    return head[:7]


def windows_load() -> list[str]:
    """Windows' busiest processes, the power state, the processor's performance and
    any model server (prompt 98's ``probe98.windows_load``)."""
    command = (
        "$s = Get-Counter '\\Process(*)\\% Processor Time' -SampleInterval 2 -MaxSamples 1"
        " -ErrorAction SilentlyContinue;"
        " $s.CounterSamples | Where-Object { $_.InstanceName -notin '_total','idle' }"
        " | Sort-Object CookedValue -Descending | Select-Object -First 8"
        " | ForEach-Object { '{0} {1:N0}' -f $_.InstanceName, $_.CookedValue };"
        " 'on mains ' + ((Get-CimInstance Win32_Battery).BatteryStatus -eq 2);"
        " 'processor performance ' + [int](Get-Counter"
        " '\\Processor Information(_Total)\\% Processor Performance')"
        ".CounterSamples[0].CookedValue;"
        " 'model servers ' + @(Get-Process -ErrorAction SilentlyContinue"
        " | Where-Object { $_.Name -match 'ollama|llama' }).Count"
    )
    try:
        done = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=90,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def gpu_state() -> list[str]:
    """The device's clocks, temperature and power state from nvidia-smi."""
    try:
        done = subprocess.run(
            [
                "/usr/lib/wsl/lib/nvidia-smi",
                "--query-gpu=pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,"
                "utilization.gpu,memory.used",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def state() -> dict:
    """The machine's state, for a record's before and after."""
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "windows": windows_load(),
        "gpu": gpu_state(),
    }


def write(name: str, record: dict) -> None:
    """A record under results/builder100/."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("wrote", name, flush=True)


def device(name: str) -> None:
    """One command of the device probe, its JSON wrapped with the commit and state.

    ``solve`` runs the probe ``SOLVE_PROCESSES`` times and records each
    process's JSON, the device's clocks before it, under ``processes``.
    """
    before = state()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        if name == "solve":
            processes = []
            for k in range(SOLVE_PROCESSES):
                time.sleep(SOLVE_IDLE_SECONDS)
                gpu = gpu_state()
                subprocess.run([str(PROBE), name, str(out)], check=True)
                processes.append(
                    {
                        "process": k,
                        "idle_seconds": SOLVE_IDLE_SECONDS,
                        "gpu_before": gpu,
                        **json.loads(out.read_text(encoding="utf-8")),
                    }
                )
            result = {"kind": "solve", "processes": processes}
        else:
            args = [str(PROBE), name]
            if name == "faces":
                args.append(str(FACES))
            args.append(str(out))
            subprocess.run(args, check=True)
            result = json.loads(out.read_text(encoding="utf-8"))
    write(
        f"{name}.json",
        {"commit": commit(), "before": before, "after": state(), **result},
    )


def cpu(rounds: int) -> None:
    """The CPU timer on main's core and on the checkout's, alternated, in one session."""
    before = state()
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(rounds):
            for side in ("base", "head") if k % 2 == 0 else ("head", "base"):
                out = Path(tmp) / f"{side}{k}.json"
                subprocess.run([str(CPU[side]), str(FACES), str(out)], check=True)
                runs.append({"side": side, "round": k, **json.loads(out.read_text())})
    write(
        "cpu.json",
        {"commit": commit(), "before": before, "after": state(), "runs": runs},
    )


def vectorised(core: Path) -> dict:
    """The loops GCC vectorises in a core's reduce.cpp under the core's host flags.

    The report is counted by loop, a source line, not by report line: one loop
    reports once for its body and once for its remainder (CLAUDE.md, Kernels).
    """
    done = subprocess.run(
        [
            "g++",
            *HOST_FLAGS,
            "-fopt-info-vec-optimized",
            "-I",
            str(core / "include"),
            "-c",
            str(core / "src" / "reduce.cpp"),
            "-o",
            os.devnull,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    reported = [line for line in done.stderr.splitlines() if "loop vectorized" in line]
    loops = sorted(
        {
            f"{Path(line.split(':')[0]).relative_to(core).as_posix()}:{line.split(':')[1]}"
            for line in reported
        }
    )
    return {"report_lines": len(reported), "loops": loops}


def objects() -> None:
    """The two builds' object code compared function by function, and the
    loops each build's reduce.cpp vectorises."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "objects.json"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "objects100.py"),
                str(LIBS["base"]),
                str(LIBS["head"]),
                str(out),
            ],
            check=True,
        )
        result = json.loads(out.read_text(encoding="utf-8"))
    write(
        "objects.json",
        {
            "commit": commit(),
            **result,
            "vectorised": {side: vectorised(core) for side, core in CORES.items()},
        },
    )


def parity() -> None:
    """The core's parity modules on the installed module, as CI's core job runs them."""
    env = {
        **os.environ,
        "NPY_DISABLE_CPU_FEATURES": "X86_V4",
        "CFD_CORE_REQUIRED": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": str(ROOT),
    }
    junit = RESULTS / "parity.xml"
    python = HOME / ".venvs" / "cfd_clean_room" / "bin" / "python"
    done = subprocess.run(
        [
            str(python),
            "-m",
            "pytest",
            *PARITY,
            "-q",
            "-p",
            "no:cacheprovider",
            f"--junitxml={junit}",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    module = (
        subprocess.run(
            [
                str(python),
                "-c",
                "import _cfdcore; print(_cfdcore.__file__); print(_cfdcore.cuda_device())",
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        .stdout.strip()
        .splitlines()
    )
    write(
        "parity.json",
        {
            "commit": commit(),
            "exit": done.returncode,
            "summary": done.stdout.strip().splitlines()[-1],
            "module": module,
        },
    )


def main() -> int:
    """The command line."""
    command = sys.argv[1]
    if command == "device":
        device(sys.argv[2])
    elif command == "cpu":
        cpu(int(sys.argv[2]))
    elif command == "objects":
        objects()
    elif command == "parity":
        parity()
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())

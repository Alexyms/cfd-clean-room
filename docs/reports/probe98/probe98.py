"""Prompt 98's probe: the device measured, parity on the device, and the CPU core by grid.

    python docs/reports/probe98/probe98.py build
    python docs/reports/probe98/probe98.py machine
    python docs/reports/probe98/probe98.py device SESSION
    python docs/reports/probe98/probe98.py capture-faces
    python docs/reports/probe98/probe98.py capture-functions
    python docs/reports/probe98/probe98.py capture-reductions
    python docs/reports/probe98/probe98.py parity
    python docs/reports/probe98/probe98.py profile SESSION
    python docs/reports/probe98/probe98.py profile-one GRID BUILD OUT.json

Run under WSL2 with the Linux environment (``~/.venvs/cfd_clean_room``) from the
checkout's root, one BLAS thread and NumPy's AVX-512 loops off, through
``run98.sh``. Nothing in ``src/`` or ``core/`` changes: the device programs are
this folder's (``CMakeLists.txt``), and the CPU profile runs two copies of the
checkout's ``core/`` built out of source, one as it is and one with timers added
around the class step's stages (``timed_patches``).

- ``build``: the device programs (``device98``, ``parity98``, ``parity98_fused``)
  in ``~/build/probe98``, and the two copies of the core's Python module in
  ``~/build/probe98-core-plain`` and ``~/build/probe98-core-timed``; the record
  keeps the toolchain's versions and the two device objects' compile commands.
- ``machine``: the processor's caches as Linux reads them, and the device.
- ``device``: one session of ``device98`` with the machine's state before and after.
- ``capture-faces``: the arguments and result of the reference's
  ``limited_face_values`` on the 320x120 dust release after the source's onset,
  the run's flow state taken from its run of record (``--flows-from``).
- ``capture-functions``: the arguments the reference hands the logarithm and the
  powers when prompt 94's captured turbulence calls are replayed through it, and
  the stopping rule's logarithms and exponential in an 80x30 flow solve.
- ``capture-reductions``: two class fields of a 320x120 frame of the dust release.
- ``parity``: both parity programs on the captured sets (and their planted ones).
- ``profile``: one session of the CPU profile, each run in its own process: the
  dust release from rest to ``t_end`` 20 s on 80x30, 160x60, 320x120 and 640x240
  under the timed core, then 80x30 and 160x60 under the plain core and the timed
  core again, for the timers' cost.

The records are in ``results/builder98/`` (not committed).
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

RESULTS = ROOT / "results" / "builder98"
INPUTS = RESULTS / "inputs"
PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
NVCC = "/usr/local/cuda-13.3/bin/nvcc"
PROBE_BUILD = Path.home() / "build" / "probe98"
CORE_BUILDS = {
    "plain": Path.home() / "build" / "probe98-core-plain",
    "timed": Path.home() / "build" / "probe98-core-timed",
}
SCRATCH = Path.home() / "scratch98"
CONFIGS = RESULTS / "configs"
# The dust release's run of record on 320x120 (prompt 97), whose flow state the
# face capture takes and whose frame the reductions read.
DUST_320 = ROOT / "results" / "builder97" / "runs" / "reference" / "dust_320x120.h5"
DUST_SCENARIO = ROOT / "configs" / "scenario_equipment_dust.yaml"
# The face capture: the run to FACE_T_END, the last FACE_CALLS calls kept that
# carry a nonzero upstream value.
FACE_T_END = 15.0
FACE_CALLS = 20
# The profile (prediction (e)): each grid's dust release from rest to 20 s,
# the stages timed from the first march step that starts at or after the onset.
PROFILE_T_END = 20.0
ONSET = 10.0
GRIDS = {
    "80x30": (80, 30),
    "160x60": (160, 60),
    "320x120": (320, 120),
    "640x240": (640, 240),
}
# The base file's rule for mass_imbalance_tol (probe85.mass_imbalance_tol):
# conservation_limit x rho x V_min / 60 s.
RULE_LIMIT, RULE_RHO, RULE_SECONDS = 1.0e-4, 1.2, 60.0
ROOM = (8.0, 3.0)
# The order of a profile session; the plain and second timed runs measure the
# timers' cost on the two smaller grids.
PROFILE_RUNS = (
    ("80x30", "timed"),
    ("160x60", "timed"),
    ("320x120", "timed"),
    ("640x240", "timed"),
    ("80x30", "plain"),
    ("80x30", "timed"),
    ("160x60", "plain"),
    ("160x60", "timed"),
)
MARCH_STAGES = (
    "copy_and_checks",
    "fluxes",
    "update_and_boundaries",
    "implicit",
    "booking",
)
OBSERVE = "observe"
MARCH_CALL = "march_calls"
# The captured turbulence calls of prompt 94 (results/builder94/captures/).
TURBULENCE_CASES = ("product80", "vents80", "annex216", "backstep", "product80_umist")


# ---------------------------------------------------------------------------
# The records' environment


def commit() -> str:
    """The checkout's HEAD, read from .git (git runs on Windows only)."""
    head = (ROOT / ".git" / "HEAD").read_text(encoding="utf-8").strip()
    if head.startswith("ref: "):
        ref = head[5:]
        path = ROOT / ".git" / ref
        if path.exists():
            return path.read_text(encoding="utf-8").strip()[:7]
        for line in (
            (ROOT / ".git" / "packed-refs").read_text(encoding="utf-8").splitlines()
        ):
            if line.endswith(ref):
                return line.split()[0][:7]
    return head[:7]


def windows_load() -> list[str]:
    """Windows' busiest processes, the power state, the processor's performance and
    any model server (prompt 97's ``probe97.windows_load``); empty when Windows
    cannot be reached."""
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
        " | Where-Object { $_.Name -match 'ollama|llama' }).Count;"
        " 'java ' + @(Get-Process -ErrorAction SilentlyContinue"
        " | Where-Object { $_.Name -match 'java' }).Count"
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
                "utilization.gpu",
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


def environment() -> dict:
    """What a record says of its environment."""
    return {
        "commit": commit(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
    }


def write(path: Path, record: dict) -> None:
    """A record, as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def run(command: list[str], **keys: object) -> str:
    """A command's output; raises on a failure."""
    done = subprocess.run(command, capture_output=True, text=True, check=True, **keys)
    return done.stdout


# ---------------------------------------------------------------------------
# Build


def timed_patches() -> dict[str, list[tuple[str, str]]]:
    """The timers added to the copy of the core the profile times.

    Each pair replaces one text, found exactly once. The timers read
    ``std::chrono::steady_clock`` around each stage of ``transport::solver::step``
    and around the march's ``observe`` and whole ``march`` call, into
    ``probe98.hpp``'s counters, which every march step that starts before the
    onset zeroes when it ends, so that the counters hold the steps that start at
    or after it, whether or not a ``march`` call straddles the onset. The
    arithmetic is untouched.
    """
    return {
        "src/transport.cpp": [
            (
                '#include "cfdcore/reduce.hpp"\n',
                '#include "cfdcore/reduce.hpp"\n#include "cfdcore/probe98.hpp"\n',
            ),
            (
                "    budget& b = budgets_[k];\n    const int ki = static_cast<int>(k);\n",
                "    budget& b = budgets_[k];\n    const int ki = static_cast<int>(k);\n"
                "    auto probe_t = probe98::clock::now();\n",
            ),
            (
                "    // The advective fluxes, with the recirculated inflow values first.\n",
                "    probe98::lap(0, probe_t);\n"
                "    // The advective fluxes, with the recirculated inflow values first.\n",
            ),
            (
                "    // The explicit update, the source and its booking.\n",
                "    probe98::lap(1, probe_t);\n"
                "    // The explicit update, the source and its booking.\n",
            ),
            (
                "    // The step's share of REQ-T05 (ADR-016), left to right, as the reference\n",
                "    probe98::lap(2, probe_t);\n"
                "    // The step's share of REQ-T05 (ADR-016), left to right, as the reference\n",
            ),
            (
                "    b.leftover = b.leftover + result.leftover;\n    book_deposition(k, out, b);\n",
                "    probe98::lap(3, probe_t);\n"
                "    probe98::counts[1] += result.iterations;\n"
                "    b.leftover = b.leftover + result.leftover;\n    book_deposition(k, out, b);\n",
            ),
            (
                "    record.supplied = supplied;\n",
                "    record.supplied = supplied;\n"
                "    probe98::lap(4, probe_t);\n"
                "    probe98::counts[0] += 1;\n",
            ),
        ],
        "src/march.cpp": [
            (
                '#include "cfdcore/reduce.hpp"\n',
                '#include "cfdcore/reduce.hpp"\n#include "cfdcore/probe98.hpp"\n',
            ),
            (
                "    result r;\n    if (held()) {\n",
                "    const probe98::scope probe_call;\n"
                "    result r;\n    if (held()) {\n",
            ),
            (
                "        // Every class in class order, each field advanced in place.\n",
                "        const bool probe_before_onset = t_ < probe98::onset;\n"
                "        // Every class in class order, each field advanced in place.\n",
            ),
            (
                "        observe(row, out);\n",
                "        {\n"
                "            auto probe_t = probe98::clock::now();\n"
                "            observe(row, out);\n"
                "            probe98::lap(5, probe_t);\n"
                "            probe98::counts[2] += 1;\n"
                "        }\n"
                "        if (probe_before_onset) {\n"
                "            probe98::reset();\n"
                "        }\n",
            ),
        ],
        "python/bindings.cpp": [
            (
                '#include "cfdcore/stopping.hpp"\n',
                '#include "cfdcore/stopping.hpp"\n#include "cfdcore/probe98.hpp"\n',
            ),
            (
                "NB_MODULE(_cfdcore, m) {\n",
                "NB_MODULE(_cfdcore, m) {\n"
                '    m.def("probe98_onset", [](double t) { cfdcore::probe98::onset = t; });\n'
                '    m.def("probe98_read", [] {\n'
                "        namespace p = cfdcore::probe98;\n"
                "        std::vector<double> out(p::seconds, p::seconds + 7);\n"
                "        for (long long c : p::counts) out.push_back(static_cast<double>(c));\n"
                "        return out;\n"
                "    });\n",
            ),
        ],
    }


PROBE_HEADER = """// Prompt 98's stage timers, in the timed copy of the core only.
#pragma once

#include <algorithm>
#include <chrono>

namespace cfdcore::probe98 {

using clock = std::chrono::steady_clock;
// seconds: the class step's five stages (copy and checks, fluxes, update and
// boundaries, implicit solve, booking), the march's observe, its whole calls.
inline double seconds[7] = {};
// counts: class steps, Jacobi sweeps, march steps.
inline long long counts[3] = {};
inline double onset = 1e300;

inline void lap(int stage, clock::time_point& t) {
    const auto now = clock::now();
    seconds[stage] += std::chrono::duration<double>(now - t).count();
    t = now;
}

// The counters hold the march steps that start at or after the onset: a step that
// starts before it zeroes them when it ends (march.cpp), and the time of a call
// is counted from its start or from the last zeroing inside it.
inline clock::time_point last_reset = clock::now();

inline void reset() {
    for (double& s : seconds) s = 0.0;
    for (long long& c : counts) c = 0;
    last_reset = clock::now();
}

// A call adds its seconds only when a step has been timed since the last zeroing,
// so that a call whose steps all start before the onset adds none.
struct scope {
    clock::time_point t = clock::now();
    ~scope() {
        if (counts[2] > 0) {
            seconds[6] += std::chrono::duration<double>(clock::now() - std::max(t, last_reset)).count();
        }
    }
};

}  // namespace cfdcore::probe98
"""


def core_copy(kind: str) -> Path:
    """A copy of the checkout's core/ for KIND, patched when timed."""
    tree = SCRATCH / f"core_{kind}"
    if tree.exists():
        shutil.rmtree(tree)
    shutil.copytree(ROOT / "core", tree)
    if kind == "timed":
        (tree / "include" / "cfdcore" / "probe98.hpp").write_text(
            PROBE_HEADER, encoding="utf-8"
        )
        for name, pairs in timed_patches().items():
            path = tree / name
            text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
            for old, new in pairs:
                if text.count(old) != 1:
                    raise SystemExit(
                        f"timed patch: {name}: {old!r} found {text.count(old)} times"
                    )
                text = text.replace(old, new)
            path.write_text(text, encoding="utf-8")
    return tree


def build() -> None:
    """The device programs and the two copies of the core's module."""
    record: dict = {"environment": environment(), "started": datetime.now().isoformat()}
    record["nvcc"] = run([NVCC, "--version"]).strip().splitlines()[-2:]
    record["gcc"] = run(["gcc", "--version"]).splitlines()[0]
    record["cmake"] = run(["cmake", "--version"]).splitlines()[0]
    run(
        [
            "cmake",
            "-S",
            str(HERE),
            "-B",
            str(PROBE_BUILD),
            "-G",
            "Ninja",
            f"-DCMAKE_CUDA_COMPILER={NVCC}",
            "-DCFD_CORE_WERROR=ON",
        ]
    )
    run(["cmake", "--build", str(PROBE_BUILD)])
    commands = run(
        ["ninja", "-t", "commands", "kernels98", "kernels98_fused"], cwd=PROBE_BUILD
    )
    record["device_objects"] = [
        line.split(" -MD ")[0]
        for line in commands.splitlines()
        if line.startswith(NVCC)
    ]
    for kind, build_dir in CORE_BUILDS.items():
        tree = core_copy(kind)
        if build_dir.exists():
            shutil.rmtree(build_dir)
        run(
            [
                "cmake",
                "-S",
                str(tree),
                "-B",
                str(build_dir),
                "-G",
                "Ninja",
                f"-DPython_EXECUTABLE={PYTHON}",
                "-DCFD_CORE_TESTS=OFF",
                "-DCFD_CORE_PYTHON=ON",
                "-DCFD_CORE_WERROR=ON",
            ]
        )
        run(["cmake", "--build", str(build_dir)])
        record[f"core_{kind}"] = sorted(p.name for p in build_dir.glob("_cfdcore*.so"))
    record["finished"] = datetime.now().isoformat()
    write(RESULTS / "build.json", record)
    print(json.dumps(record, indent=1))


def machine() -> None:
    """The processor's caches and the device, as the machine reports them."""
    caches = []
    for index in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
        caches.append(
            {
                name: (index / name).read_text(encoding="utf-8").strip()
                for name in ("level", "type", "size", "shared_cpu_list")
            }
        )
    model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
        if line.startswith("model name")
    )
    record = {
        "environment": environment(),
        "processor": model,
        "logical_processors": os.cpu_count(),
        "caches_cpu0": caches,
        "lscpu_caches": [
            line.strip()
            for line in run(["lscpu"]).splitlines()
            if "cache" in line.lower()
        ],
        "gpu": run(
            [
                "/usr/lib/wsl/lib/nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem",
                "--format=csv,noheader",
            ]
        ).strip(),
    }
    write(RESULTS / "machine.json", record)
    print(json.dumps(record, indent=1))


def device(session: int) -> None:
    """One session of device98, the machine's state before and after."""
    folder = RESULTS / "device"
    before = state()
    out = folder / f"session_{session}.json"
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    subprocess.run([str(PROBE_BUILD / "device98"), str(out)], check=True)
    seconds = time.perf_counter() - started
    measured = json.loads(out.read_text(encoding="utf-8"))
    measured["session"] = {
        "number": session,
        "seconds": seconds,
        "before": before,
        "after": state(),
        "environment": environment(),
    }
    write(out, measured)


# ---------------------------------------------------------------------------
# Captures


def scenario_mapping(grid: str, t_end: float) -> dict:
    """Main's dust release on GRID to T_END, its base file's path made absolute.

    The configuration refuses an event that ends after ``t_end``, so the release
    (10 s to 40 s) is cut to end at T_END. Up to T_END the run is main's
    scenario's: the source is on over the same times at the same rate.
    """
    raw = yaml.safe_load(DUST_SCENARIO.read_text(encoding="utf-8"))
    raw["scenario"]["base"] = str(
        (DUST_SCENARIO.parent / raw["scenario"]["base"]).resolve()
    )
    for event in raw["scenario"]["events"]:
        if event["start"] + event["duration"] > t_end:
            event["duration"] = t_end - event["start"]
    nx, ny = GRIDS[grid]
    if grid != "320x120":
        raw["domain"] = {"nx": nx, "ny": ny}
        cell = (ROOM[0] / nx) * (ROOM[1] / ny)
        raw.setdefault("solver", {})["mass_imbalance_tol"] = (
            RULE_LIMIT * RULE_RHO * cell / RULE_SECONDS
        )
    raw.setdefault("solver", {})["t_end"] = t_end
    return raw


def scenario_file(name: str, mapping: dict) -> Path:
    """A scenario file under results/builder98/configs/."""
    path = CONFIGS / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(mapping, sort_keys=False), encoding="utf-8")
    return path


def save(name: str, values: np.ndarray) -> str:
    """One array as raw float64 under results/builder98/inputs/; its path."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    path = INPUTS / f"{name}.bin"
    np.ascontiguousarray(values, dtype=np.float64).tofile(path)
    return str(path)


def capture_faces() -> None:
    """The reference's limited_face_values calls on 320x120 after the onset."""
    import run_scenario

    import src.scalar_scheme as scalar_scheme

    kept: list[tuple[np.ndarray, ...]] = []
    original = scalar_scheme.limited_face_values
    calls = {"all": 0}

    def recorded(
        c_up: np.ndarray, c_c: np.ndarray, c_d: np.ndarray, quick: np.ndarray
    ) -> np.ndarray:
        out = original(c_up, c_c, c_d, quick)
        calls["all"] += 1
        if np.any(c_c != 0.0):
            kept.append(
                tuple(np.array(a, copy=True) for a in (c_up, c_c, c_d, quick, out))
            )
            del kept[:-FACE_CALLS]
        return out

    scalar_scheme.limited_face_values = recorded
    path = SCRATCH / "faces_320x120.h5"
    for p in (path, path.with_suffix(".checkpoint.h5")):
        p.unlink(missing_ok=True)
    config = scenario_file("faces_320x120", scenario_mapping("320x120", FACE_T_END))
    started = time.perf_counter()
    code = run_scenario.main(
        [str(config), "--out", str(path), "--flows-from", str(DUST_320), "--quiet"]
    )
    seconds = time.perf_counter() - started
    scalar_scheme.limited_face_values = original
    names = ("c_up", "c_c", "c_d", "quick", "reference")
    joined = [np.concatenate([k[i].ravel() for k in kept]) for i in range(5)]
    paths = {n: save(f"faces_{n}", a) for n, a in zip(names, joined, strict=True)}
    d_down = joined[2] - joined[1]
    record = {
        "environment": environment(),
        "exit": code,
        "seconds": seconds,
        "t_end": FACE_T_END,
        "flows_from": str(DUST_320.relative_to(ROOT)),
        "calls_seen": calls["all"],
        "calls_kept": len(kept),
        "faces": int(joined[0].size),
        "faces_nonzero_difference": int(np.count_nonzero(d_down)),
        "faces_nonzero_upstream": int(np.count_nonzero(joined[1])),
        "paths": paths,
    }
    write(RESULTS / "capture_faces.json", record)
    print(json.dumps(record, indent=1))


class _Recorded:
    """A module stand-in that keeps the arguments of the functions it names."""

    def __init__(self, module: object, names: dict[str, list]) -> None:
        self._module = module
        self._names = names

    def __getattr__(self, name: str) -> object:
        target = getattr(self._module, name)
        if name not in self._names:
            return target
        kept = self._names[name]

        def wrapper(x: object, *args: object, **kwargs: object) -> object:
            kept.append(np.array(x, dtype=np.float64, copy=True).ravel())
            return target(x, *args, **kwargs)

        return wrapper


def capture_functions() -> None:
    """The logarithm's, the powers' and the exponential's arguments in the reference.

    The turbulence model and the wall functions on prompt 94's captured calls:
    every ``np.log`` and ``math.log`` call of ``src/turbulence.py`` by its argument,
    the cubes' bases (``u_k`` in the wall cells, recomputed in the wrapped method
    by the reference's own expression; ``eta`` under RNG, which no capture uses),
    ``c_mu**0.25`` and the inlet's two powers (``inflow_values``); and the stopping
    rule's ``np.log`` and ``math.exp`` arguments in the 80x30 dust release's flow
    solve from rest, the only caller of ``exp``.
    """
    import math

    sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe94"))
    import probe94

    import src.stopping as stopping
    import src.turbulence as turbulence

    logs: list[np.ndarray] = []
    math_logs: list[np.ndarray] = []
    cubes: list[np.ndarray] = []
    inflow: list[tuple[float, float]] = []
    c_mu_roots: list[float] = []
    turbulence.np = _Recorded(np, {"log": logs})
    turbulence.math = _Recorded(math, {"log": math_logs})
    wall_cell_values = turbulence.TurbulenceBoundary._wall_cell_values
    inflow_values = turbulence.inflow_values

    def recorded_wall_cells(
        self: object, k: np.ndarray, y_p: np.ndarray, slip: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        cubes.append((self._c_mu**0.25 * np.sqrt(k)).ravel().copy())
        c_mu_roots.append(float(self._c_mu))
        return wall_cell_values(self, k, y_p, slip)

    def recorded_inflow(
        intensity: float, normal_speed: float, dissipation_length: float
    ) -> tuple[float, float]:
        k, eps = inflow_values(intensity, normal_speed, dissipation_length)
        inflow.append((float(intensity * abs(normal_speed)), float(k)))
        return k, eps

    turbulence.TurbulenceBoundary._wall_cell_values = recorded_wall_cells
    turbulence.inflow_values = recorded_inflow
    per_case = {}
    for name in TURBULENCE_CASES:
        before = (len(logs), len(math_logs), len(cubes))
        pair = probe94.pair_of(name)
        for call in probe94.loaded(name):
            args = probe94.arguments_of(call)
            pair.walls.wall_viscosity(
                call["wall/k"], {c: call[f"wall/elsewhere_{c}"] for c in "uv"}
            )
            pair.walls.conditions(args.state, args.faces)
            pair.model.step(*args.all())
        per_case[name] = {
            "log_calls": len(logs) - before[0],
            "math_log_calls": len(math_logs) - before[1],
            "cube_calls": len(cubes) - before[2],
        }
    turbulence.np = np
    turbulence.math = math
    turbulence.TurbulenceBoundary._wall_cell_values = wall_cell_values
    turbulence.inflow_values = inflow_values

    rule_logs: list[np.ndarray] = []
    rule_exps: list[np.ndarray] = []
    stopping.np = _Recorded(np, {"log": rule_logs})
    stopping.math = _Recorded(math, {"exp": rule_exps})
    sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe92"))
    import probe92

    _mesh, _boundary, solver = probe92.solver_of(probe92.case_config("product80"))
    started = time.perf_counter()
    solver.solve_steady()
    solve_seconds = time.perf_counter() - started
    stopping.np = np
    stopping.math = math

    sets = []

    def add(
        name: str, function: str, x: np.ndarray, y: np.ndarray | None = None
    ) -> None:
        entry = {
            "name": name,
            "function": function,
            "n": int(x.size),
            "x": save(name, x),
        }
        if y is not None:
            entry["y"] = save(f"{name}_exponent", y)
        sets.append(entry)

    log_args = np.concatenate(logs) if logs else np.empty(0)
    add("turbulence_log", "log", log_args)
    if math_logs:
        add("turbulence_log_floor", "log", np.concatenate(math_logs))
    cube_bases = np.concatenate(cubes)
    add("turbulence_cube", "pow", cube_bases, np.full(cube_bases.size, 3.0))
    scalars = np.array(sorted(set(c_mu_roots)))
    add("turbulence_c_mu_root", "pow", scalars, np.full(scalars.size, 0.25))
    if inflow:
        speeds = np.array([s for s, _ in inflow])
        ks = np.array([k for _, k in inflow])
        add("inflow_square", "pow", speeds, np.full(speeds.size, 2.0))
        add("inflow_k_power", "pow", ks, np.full(ks.size, 1.5))
    add("stopping_log", "log", np.concatenate(rule_logs))
    add("stopping_exp", "exp", np.concatenate(rule_exps))
    record = {
        "environment": environment(),
        "cases": per_case,
        "stopping_solve_seconds": solve_seconds,
        "stopping_outer": len(solver.residual_history),
        "sets": sets,
    }
    write(RESULTS / "capture_functions.json", record)
    print(json.dumps(record, indent=1))


def capture_reductions() -> None:
    """Two class fields of the 320x120 dust release's frame at the release's end."""
    from src.io_manager import RunFile

    frames = RunFile(DUST_320).read_frames()
    index = int(np.argmin(np.abs(frames.times - 40.0)))
    a = np.ascontiguousarray(frames.fields[0][index])
    b = np.ascontiguousarray(frames.fields[4][index])
    ny, nx = a.shape
    record = {
        "environment": environment(),
        "frame": index,
        "t": float(frames.times[index]),
        "shape": [ny, nx],
        "sets": [
            {
                "name": "dust_320x120_classes_0_4",
                "n": int(a.size),
                "row": nx,
                "a": save("reduce_class0", a),
                "b": save("reduce_class4", b),
            },
            {
                "name": "dust_320x120_class_0_squared",
                "n": int(a.size),
                "row": nx,
                "a": save("reduce_class0_again", a),
                "b": save("reduce_class0_b", a),
            },
        ],
    }
    write(RESULTS / "capture_reductions.json", record)
    print(json.dumps(record, indent=1))


def parity() -> None:
    """Both parity programs on the captured sets and their own planted ones."""
    lines = []
    faces = json.loads((RESULTS / "capture_faces.json").read_text(encoding="utf-8"))
    p = faces["paths"]
    lines.append(
        f"faces dust_320x120_after_onset {faces['faces']} {p['c_up']} {p['c_c']} "
        f"{p['c_d']} {p['quick']} {p['reference']}"
    )
    functions = json.loads(
        (RESULTS / "capture_functions.json").read_text(encoding="utf-8")
    )
    for s in functions["sets"]:
        lines.append(
            f"function {s['name']} {s['function']} {s['n']} {s['x']} {s.get('y', '')}".rstrip()
        )
    reductions = json.loads(
        (RESULTS / "capture_reductions.json").read_text(encoding="utf-8")
    )
    for s in reductions["sets"]:
        lines.append(f"reduce {s['name']} {s['n']} {s['row']} {s['a']} {s['b']}")
    manifest = RESULTS / "parity" / "manifest.txt"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for program in ("parity98", "parity98_fused"):
        before = state()
        out = RESULTS / "parity" / f"{program}.json"
        subprocess.run(
            [str(PROBE_BUILD / program), str(manifest), str(out)], check=True
        )
        measured = json.loads(out.read_text(encoding="utf-8"))
        measured["session"] = {
            "before": before,
            "after": state(),
            "environment": environment(),
        }
        write(out, measured)


# ---------------------------------------------------------------------------
# The CPU profile


def profile_one(grid: str, build_kind: str, out: Path) -> None:
    """One dust release from rest on GRID under BUILD_KIND's core, timed by stage."""
    import _cfdcore
    import run_scenario

    import src.core_backend as core_backend
    import src.time_integration as time_integration

    if Path(_cfdcore.__file__).parent != CORE_BUILDS[build_kind]:
        raise SystemExit(
            f"_cfdcore from {_cfdcore.__file__}, not the {build_kind} build"
        )
    timed = hasattr(_cfdcore, "probe98_read")
    if timed != (build_kind == "timed"):
        raise SystemExit(f"the {build_kind} build has timers: {timed}")
    if timed:
        _cfdcore.probe98_onset(ONSET)
    flow = {name: 0.0 for name in core_backend._CORE_STAGES}
    counts = {"outer": 0, "pressure_iterations": 0}
    add_seconds = core_backend.CoreSolver._add_seconds
    record_row = core_backend.CoreSolver._record

    def kept_seconds(self: object, seconds: dict) -> None:
        for name, value in seconds.items():
            flow[name] += value
        add_seconds(self, seconds)

    def kept_record(self: object, chunk: dict, r: int, at: int) -> None:
        counts["outer"] += 1
        counts["pressure_iterations"] += int(chunk["pressure_iterations"][r])
        record_row(self, chunk, r, at)

    core_backend.CoreSolver._add_seconds = kept_seconds
    core_backend.CoreSolver._record = kept_record
    walls = {"flow": 0.0, "march": 0.0}

    def wall(kind: str, method: object) -> object:
        def wrapper(*args: object, **kwargs: object) -> object:
            started = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                walls[kind] += time.perf_counter() - started

        return wrapper

    time_integration._Run._solve = wall("flow", time_integration._Run._solve)
    time_integration.CoreRun.march = wall("march", time_integration.CoreRun.march)
    mapping = scenario_mapping(grid, PROFILE_T_END)
    mapping["solver"]["backend"] = "core"
    config = scenario_file(f"profile_{grid}", mapping)
    path = SCRATCH / "profile" / f"{grid}_{build_kind}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    for p in (path, path.with_suffix(".checkpoint.h5")):
        p.unlink(missing_ok=True)
    started = time.perf_counter()
    code = run_scenario.main([str(config), "--out", str(path), "--quiet"])
    total = time.perf_counter() - started
    nx, ny = GRIDS[grid]
    record = {
        "grid": grid,
        "build": build_kind,
        "exit": code,
        "cells": nx * ny,
        "total_seconds": total,
        "flow_seconds": walls["flow"],
        "march_seconds": walls["march"],
        "flow_stages": flow,
        "outer": counts["outer"],
        "pressure_iterations": counts["pressure_iterations"],
        "finished": datetime.now().isoformat(timespec="seconds"),
        "environment": environment(),
    }
    if timed:
        values = _cfdcore.probe98_read()
        record["march_window"] = {
            "onset": ONSET,
            **{name: values[i] for i, name in enumerate(MARCH_STAGES)},
            OBSERVE: values[5],
            MARCH_CALL: values[6],
            "class_steps": int(values[7]),
            "sweeps": int(values[8]),
            "steps": int(values[9]),
        }
    write(out, record)
    path.unlink(missing_ok=True)


def profile(session: int) -> None:
    """One session of the CPU profile, each run alone in its own process."""
    folder = RESULTS / "profile" / f"session_{session}"
    folder.mkdir(parents=True, exist_ok=True)
    log = {"started": datetime.now().isoformat(timespec="seconds"), "before": state()}
    for i, (grid, kind) in enumerate(PROFILE_RUNS):
        out = folder / f"{i}_{grid}_{kind}.json"
        if out.exists():
            continue
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{CORE_BUILDS[kind]}:{ROOT}"
        with (folder / f"{i}_{grid}_{kind}.log").open("w") as handle:
            subprocess.run(
                [
                    str(PYTHON),
                    "-u",
                    str(Path(__file__)),
                    "profile-one",
                    grid,
                    kind,
                    str(out),
                ],
                cwd=ROOT,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )
    log["after"] = state()
    log["finished"] = datetime.now().isoformat(timespec="seconds")
    write(folder / "state.json", log)


def main() -> None:
    """The commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "build",
            "machine",
            "device",
            "capture-faces",
            "capture-functions",
            "capture-reductions",
            "parity",
            "profile",
            "profile-one",
        ),
    )
    parser.add_argument("args", nargs="*")
    a = parser.parse_args()
    if a.command == "build":
        build()
    elif a.command == "machine":
        machine()
    elif a.command == "device":
        device(int(a.args[0]))
    elif a.command == "capture-faces":
        capture_faces()
    elif a.command == "capture-functions":
        capture_functions()
    elif a.command == "capture-reductions":
        capture_reductions()
    elif a.command == "parity":
        parity()
    elif a.command == "profile":
        profile(int(a.args[0]))
    elif a.command == "profile-one":
        profile_one(a.args[0], a.args[1], Path(a.args[2]))


if __name__ == "__main__":
    main()

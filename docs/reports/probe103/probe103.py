"""Prompt 103's probe: the pressure correction on the device, replayed, run and timed.

    python docs/reports/probe103/probe103.py replay
    python docs/reports/probe103/probe103.py configs
    python docs/reports/probe103/probe103.py run <side> <name>
    python docs/reports/probe103/probe103.py restart
    python docs/reports/probe103/probe103.py queue [--processes N]
    python docs/reports/probe103/probe103.py compare
    python docs/reports/probe103/probe103.py capture
    python docs/reports/probe103/probe103.py timing <process>
    python docs/reports/probe103/probe103.py levels
    python docs/reports/probe103/probe103.py parts
    python docs/reports/probe103/probe103.py idle-capture
    python docs/reports/probe103/probe103.py idle <process>
    python docs/reports/probe103/probe103.py idle-solve <order>
    python docs/reports/probe103/probe103.py idle-settle <process>

Run under WSL2 with the Linux environment from the checkout's root, one BLAS
thread and NumPy's AVX-512 loops off (``results/builder102/py.sh``), with
``_cfdcore`` built by ``CFD_CORE_CUDA=ON bash scripts/build_core.sh`` and
installed in that environment. Records go to ``results/builder103/``; run files
are written on the Linux file system (``~/scratch103/runs/``) and copied there
when they end (ADR-017 A).

- ``replay``: prompt 93's 50 captured corrections (``results/builder93/captures/``)
  handed to the CPU core's corrector and to the device's, in its default shape
  and with the coarsest pseudo-inverse on the host, built from the same
  arguments: each call's counts, the residual's norm and every field's bits
  (prediction b), into ``replay.json``.
- ``configs``, ``run``, ``restart``, ``queue``: prompt 102's probe's runs
  (``docs/reports/probe102/probe102.py``, its records and run files pointed here
  by PROBE102_RESULTS and PROBE102_RUNS): the five product scenarios on 80x30 and
  320x120 under ``core`` and under ``cuda``, now the march and the correction on
  the device, and the door leak restarted mid-march.
- ``compare``: prediction (c) from the run files, into ``compare.json``.
- ``capture``: the timing's arguments, the first correction of a reference solve
  warm-started from each grid's stored dust release run (80x30, 160x60, 320x120),
  as prompt 93 timed its correction, into ``timing_calls/``.
- ``timing``: prediction (d): one correction on each grid by the CPU core's
  corrector and by the device's in its two forms, in one process, the device held
  busy for at least a second before each timed call, the ways in rounds with
  their order rotated; with the device's own clock of the graph and of its parts,
  so that the crossings are read apart. ``results/builder103/timing.sh`` runs three
  processes, each after twenty seconds of idle.
- ``levels``: the V-cycle's time by level on the 320x120 system, the coarse
  levels' kernel from each level the shape allows; the coarsest pseudo-inverse's
  rotations and pairs on each grid.
- ``parts``: a process of 320x120 corrections in each form under ``nsys``, each
  kernel's device time, the fixed-order dots' share among them.
- ``idle-capture``, ``idle``, ``idle-solve`` (prompt 103b, test B3; records in
  ``results/builder103b/``): the first corrections of a solve from rest on each
  grid, replayed in each form busy (back to back after a hold, as ``timing``
  takes its calls), after the host's 15 ms of work between corrections, and
  cold (the device left idle for two seconds); and whole solves from rest in
  each form, the pressure stage's seconds a correction.
- ``idle-settle``: from a cold device, the captured sequence replayed round and
  round with the host's 15 ms of work before each correction for twenty seconds,
  each form, the corrections' time by the second it was made in: where the
  device's clocks settle between short bursts of work.
"""

import argparse
import contextlib
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder103"
LINUX = Path.home() / "scratch103"
# Prompt 102's runs, pointed at this probe's records before its module is read.
os.environ.setdefault("PROBE102_RESULTS", str(RESULTS))
os.environ.setdefault("PROBE102_RUNS", str(LINUX / "runs"))

import numpy as np  # noqa: E402 -- the thread variables are set first

sys.path.insert(0, str(ROOT))
for _probe in ("probe90", "probe92", "probe93", "probe102"):
    sys.path.insert(0, str(ROOT / "docs" / "reports" / _probe))

import probe90  # noqa: E402 -- follows sys.path.insert
import probe102  # noqa: E402 -- follows sys.path.insert

from src import core_backend  # noqa: E402 -- follows sys.path.insert
from src.boundary_staggered import StaggeredBoundary  # noqa: E402
from src.config import SimConfig  # noqa: E402
from src.io_manager import RunFile  # noqa: E402
from src.mesh import Mesh  # noqa: E402
from src.pressure import PressureCorrector  # noqa: E402

PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
FIELDS = ("u", "v", "p", "p_prime")
COUNTS = ("iterations", "reached_cap", "products", "residual_norm")
ARGUMENTS = ("u_star", "v_star", "a_p_u", "a_p_v", "p")
# The device's two forms: its default (the coarsest pseudo-inverse by the
# one-block kernel) and the option (by the CPU core between two launches).
FORMS = {"device": False, "device_host": True}
# The runs' stage list under cuda, which (c) reads in every cuda file.
STAGES = ["march", "pressure"]
# The timing's grids: a stored dust release run each and its scenario file.
B97 = ROOT / "results" / "builder97"
B99 = ROOT / "results" / "builder99"
GRIDS = {
    "80x30": (
        ROOT / "results" / "builder102" / "runs" / "core" / "dust80.h5",
        B99 / "configs" / "core" / "dust80.yaml",
    ),
    "160x60": (
        B97 / "runs" / "core" / "dust_160x60.h5",
        B97 / "configs" / "core" / "dust_160x60.yaml",
    ),
    "320x120": (
        ROOT / "results" / "builder102" / "runs" / "core" / "dust320.h5",
        B97 / "configs" / "core" / "dust_320x120.yaml",
    ),
}
CALLS = RESULTS / "timing_calls"
ROUNDS = 5
# Each timed way's calls, by grid, after probe90's warm-up calls.
REPEATS = {"80x30": 200, "160x60": 100, "320x120": 40}
# The device held busy at least this long before each timed device call
# (ADR-018 F, round 1 of prompt 100).
HOLD_SECONDS = 1.0
# The V-cycle's one-block kernel from levels of at most so many cells.
BLOCK_CELLS = (0, 40, 160, 600, 2400, 9600, 100000)


def environment() -> dict:
    """What a record says of its environment (prompt 102's, the device included)."""
    return probe102.environment()


def write(name: str, record: dict, directory: Path | None = None) -> None:
    """A record into results/builder103/ (or ``directory``), with its environment."""
    directory = RESULTS if directory is None else directory
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(
        json.dumps({**record, "environment": environment()}, indent=1) + "\n",
        encoding="utf-8",
    )
    print("wrote", directory / name)


def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def first_difference(a: np.ndarray, b: np.ndarray) -> dict:
    """How many values of two arrays differ in a bit, and where the first is."""
    if a.shape != b.shape:
        return {"shapes": [list(a.shape), list(b.shape)]}
    differ = _bits(a) != _bits(b)
    n = int(np.count_nonzero(differ))
    if n == 0:
        return {"differ": 0}
    at = np.unravel_index(int(np.flatnonzero(differ)[0]), a.shape)
    return {
        "differ": n,
        "first": [int(i) for i in at],
        "values": [repr(float(a[at])), repr(float(b[at]))],
    }


def correctors(config: SimConfig) -> tuple[object, dict[str, object]]:
    """The CPU core's corrector and the device's in each form, from the same arguments."""
    mesh = Mesh(config)
    boundary = StaggeredBoundary(mesh, config)
    reference = PressureCorrector(mesh, config, boundary)
    grid = core_backend.core_grid(mesh)
    cpu = core_backend.pressure_corrector(mesh, config, boundary, reference, grid)
    devices = {}
    for way, on_host in FORMS.items():
        device = core_backend.device_pressure_corrector(
            mesh, config, boundary, reference, grid
        )
        device.coarsest_on_host = on_host
        devices[way] = device
    return cpu, devices


def compared(cpu_out: dict, device_out: dict) -> dict:
    """The counts of both and each field's differences."""
    row = {
        "counts": {k: [cpu_out[k], device_out[k]] for k in COUNTS[:3]},
        "residual_norm": [
            repr(cpu_out["residual_norm"]),
            repr(device_out["residual_norm"]),
        ],
        "fields": {k: first_difference(device_out[k], cpu_out[k]) for k in FIELDS},
    }
    row["equal"] = bool(
        all(a == b for a, b in row["counts"].values())
        and _bits(np.float64(cpu_out["residual_norm"]))
        == _bits(np.float64(device_out["residual_norm"]))
        and all(f.get("differ", -1) == 0 for f in row["fields"].values())
    )
    return row


# ---------------------------------------------------------------------------
# The captured corrections (prediction b)


def replay() -> None:
    """Prompt 93's 50 captured corrections, the CPU core's against the device's."""
    import probe93

    cases = []
    for name in probe93.CASES:
        config = probe93.case_config(name)
        cpu, devices = correctors(config)
        rows = []
        for index, call in enumerate(probe93.loaded(name)):
            arguments = [call[k] for k in ARGUMENTS]
            expected = cpu.correct(*arguments)
            row = {"call": index}
            for way, device in devices.items():
                row[way] = compared(expected, device.correct(*arguments))
            rows.append(row)
            print(
                name,
                index,
                expected["iterations"],
                {way: row[way]["equal"] for way in devices},
                flush=True,
            )
        cases.append(
            {
                "case": name,
                "shape": list(calls_shape(probe93.loaded(name)[0])),
                "preconditioner": config.pressure_preconditioner,
                "closed": bool(devices["device"].needs_pin),
                "calls": rows,
            }
        )
    record = {
        "cases": cases,
        "calls": sum(len(c["calls"]) for c in cases),
        "equal": {
            way: sum(row[way]["equal"] for c in cases for row in c["calls"])
            for way in FORMS
        },
    }
    write("replay.json", record)


def calls_shape(call: dict) -> tuple[int, int]:
    """A call's cells, ny by nx."""
    return tuple(int(n) for n in call["p"].shape)


# ---------------------------------------------------------------------------
# The runs (prediction c): prompt 102's machinery, pointed here


def compare() -> None:
    """Prediction (c) from the run files, into compare.json."""
    out: dict = {
        "commit": probe102.commit(),
        "made": datetime.now().isoformat(timespec="seconds"),
    }
    pairs = []
    for name in probe102.SCENARIOS:
        cuda = probe102.RUNS / "cuda" / f"{name}.h5"
        core = probe102.RUNS / "core" / f"{name}.h5"
        d = probe102.difference(cuda, core)
        d["name"] = name
        d["configuration"] = probe102.yaml_difference(cuda, core)
        d["stages"] = [
            None if s is None else list(s)
            for s in (
                RunFile(cuda).read_config().device_stages,
                RunFile(core).read_config().device_stages,
            )
        ]
        d["sweeps"] = probe102.sweeps_equal(cuda, core)
        d["flow states"] = flow_outer(cuda, core)
        d["holds"] = bool(
            not d["only new"]
            and not d["only old"]
            and d["differing datasets"] == probe102.ALLOWED_DATASETS
            and d["differing attributes"] == probe102.ALLOWED_ATTRIBUTES
            and d["configuration"] == ["solver.backend: 'cuda' / 'core'"]
            and d["stages"] == [STAGES, None]
        )
        d["first differences"] = [
            probe102.first_difference(cuda, core, dataset)
            for dataset in d["differing datasets"]
            if dataset not in probe102.ALLOWED_DATASETS
        ]
        pairs.append(d)
    out["c"] = pairs
    whole = probe102.RUNS / "restart" / f"{probe102.RESTART}.h5"
    cut = probe102.RUNS / "restart" / f"{probe102.RESTART}_restart.h5"
    r = probe102.difference(cut, whole)
    r["sweeps"] = probe102.sweeps_equal(cut, whole)
    r["checkpoint step"] = json.loads(
        (probe102.RUNS / "restart" / f"{probe102.RESTART}_restart.json").read_text()
    )["checkpoint_step"]
    r["stages"] = list(RunFile(whole).read_config().device_stages or [])
    r["holds"] = bool(
        not r["only new"]
        and not r["only old"]
        and not r["differing datasets"]
        and not r["differing attributes"]
        and r["sweeps"]["equal"]
        and r["stages"] == STAGES
    )
    out["restart"] = r
    (RESULTS / "compare.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    for p in pairs:
        print(p["name"], "holds" if p["holds"] else "FAILS", p["flow states"])
    print("restart", "holds" if r["holds"] else "FAILS")


def flow_outer(a: Path, b: Path) -> list[list[int]]:
    """Each flow state's outer iterations in two run files, in the files' order."""
    out = []
    for path in (a, b):
        stored = RunFile(path)
        out.append(
            [
                int(stored.read_flow_state(f).state.outer)
                for f in stored.flow_fingerprints()
            ]
        )
    return out


# ---------------------------------------------------------------------------
# The timing (prediction d)


def capture() -> None:
    """The first correction of a reference solve warm-started from each grid's stored run."""
    import probe92
    import probe93

    CALLS.mkdir(parents=True, exist_ok=True)
    record = {}
    for grid, (run_file, scenario) in GRIDS.items():
        stored = RunFile(run_file)
        fingerprint = stored.flow_fingerprints()[0]
        start = stored.read_flow_state(fingerprint).state
        config = SimConfig(scenario)
        _mesh, _boundary, solver = probe92.solver_of(config)
        recorder = probe93.Recorder(1)
        recorder.install()
        try:
            with contextlib.suppress(probe92.CapturedError):
                solver.solve_steady(initial=start)
        finally:
            recorder.uninstall()
        call = recorder.kept[0]
        np.savez(CALLS / f"{grid}.npz", **{k: call[k] for k in ARGUMENTS})
        record[grid] = {
            "from": str(run_file.relative_to(ROOT)),
            "scenario": str(scenario.relative_to(ROOT)),
            "fingerprint": fingerprint,
            "reference iterations": int(call["out_iterations"]),
        }
        print(grid, record[grid], flush=True)
    write("capture.json", record)


def timing_setup(grid: str) -> tuple[list[np.ndarray], object, dict[str, object]]:
    """A grid's captured arguments and its correctors."""
    with np.load(CALLS / f"{grid}.npz") as z:
        arguments = [z[k] for k in ARGUMENTS]
    cpu, devices = correctors(SimConfig(GRIDS[grid][1]))
    return arguments, cpu, devices


def hold_busy(device: object, arguments: list[np.ndarray]) -> float:
    """The device held busy by corrections for HOLD_SECONDS."""
    started = time.perf_counter()
    while time.perf_counter() - started < HOLD_SECONDS:
        device.correct(*arguments, with_p_prime=False)
    return time.perf_counter() - started


def device_clock(device: object, arguments: list[np.ndarray], repeats: int) -> dict:
    """The device's own seconds of the graph and of its parts (medians), after a hold."""
    hold_busy(device, arguments)
    graphs = [device.time_graph() for _ in range(repeats)]
    parts: dict[str, list[float]] = {}
    for _ in range(repeats):
        device.correct(*arguments, with_p_prime=False)
        for k, v in device.time_parts().items():
            parts.setdefault(k, []).append(v)
    return {
        "graph_s": statistics.median(graphs),
        "parts_s": {k: statistics.median(v) for k, v in parts.items()},
    }


def timing(process: int) -> None:
    """Prediction (d): each grid's correction, the ways in rounds with their order rotated."""
    before = probe90.windows_load()
    calibration_before = probe90.calibration()
    started = datetime.now().isoformat(timespec="seconds")
    grids = {}
    for grid in GRIDS:
        arguments, cpu, devices = timing_setup(grid)
        expected = cpu.correct(*arguments)
        equal = {
            way: compared(expected, d.correct(*arguments))["equal"]
            for way, d in devices.items()
        }
        ways = ["core", *FORMS]
        rounds = []
        for r in range(ROUNDS):
            order = ways[r % len(ways) :] + ways[: r % len(ways)]
            row = {"order": order}
            for way in order:
                if way == "core":
                    row[way] = probe90.timed(
                        lambda c=cpu, a=arguments: c.correct(*a), REPEATS[grid]
                    )
                else:
                    device = devices[way]
                    row[f"{way}_hold_s"] = hold_busy(device, arguments)
                    row[way] = probe90.timed(
                        lambda d=device, a=arguments: d.correct(*a, with_p_prime=False),
                        REPEATS[grid],
                    )
            rounds.append(row)
            print(
                grid,
                r,
                {w: round(row[w]["median_s"] * 1e3, 3) for w in ways},
                flush=True,
            )
        medians = {
            w: statistics.median(row[w]["median_s"] for row in rounds) for w in ways
        }
        clocks = {way: device_clock(d, arguments, 20) for way, d in devices.items()}
        grids[grid] = {
            "equal": equal,
            "iterations": expected["iterations"],
            "rounds": rounds,
            "median_s": medians,
            "ratio": {w: medians["core"] / medians[w] for w in FORMS},
            "device_clock": clocks,
            "nodes": {way: d.nodes() for way, d in devices.items()},
        }
    record = {
        "process": process,
        "started": started,
        "windows_before": before,
        "windows_after": probe90.windows_load(),
        "calibration_before": calibration_before,
        "calibration_after": probe90.calibration(),
        "grids": grids,
        "holds": grids["320x120"]["ratio"]["device"] >= 2.0,
    }
    write(f"timing_{process}.json", record)


def five_point(grid: str) -> tuple[list[np.ndarray], np.ndarray]:
    """A grid's captured system (the CPU core's coefficients) and a residual of it."""
    arguments, cpu, _devices = timing_setup(grid)
    five = cpu.coefficients(arguments[2], arguments[3])
    arrays = [five[k] for k in ("a_p", "a_e", "a_w", "a_n", "a_s")]
    return arrays, cpu.right_hand_side(*arguments[:4])


def rotations(matrix: np.ndarray) -> dict:
    """The one-sided Jacobi rotations the coarsest pseudo-inverse makes (dense.cpp's order)."""
    n = matrix.shape[0]
    work = np.tril(matrix) + np.tril(matrix, -1).T
    order = list(range(n))
    rows = []
    smallest = 0.0
    for k in range(n):
        at = k
        for m in range(k + 1, n):
            if work[order[m], order[m]] > work[order[at], order[at]]:
                at = m
        order[k], order[at] = order[at], order[k]
        p = order[k]
        pivot = work[p, p]
        if k == 0:
            smallest = np.finfo(float).eps * pivot
        if pivot <= smallest:
            break
        row = work[p] / np.sqrt(pivot)
        rows.append(row.copy())
        for m in range(k + 1, n):
            i = order[m]
            if row[i] != 0.0:
                work[i] -= row[i] * row
        work[:, p] = 0.0
    g = np.array(rows)
    rank = g.shape[0]
    pairs = turned = sweeps = 0
    while sweeps < 60:
        sweeps += 1
        rotated = False
        values = np.einsum("ij,ij->i", g, g)
        for p in range(rank - 1):
            for q in range(p + 1, rank):
                pairs += 1
                e = g[p] @ g[q]
                if e * e <= 2.0**-100 * values[p] * values[q]:
                    continue
                turned += 1
                rotated = True
                d = values[q] - values[p]
                tw = 2 * e
                t = (-tw if d < 0 else tw) / (abs(d) + np.sqrt(d * d + tw * tw))
                c = 1 / np.sqrt(1 + t * t)
                s = t * c
                tau = s / (1 + c)
                values[p] -= t * e
                values[q] += t * e
                x, y = g[p].copy(), g[q].copy()
                g[p] = x - s * (y + tau * x)
                g[q] = y + s * (x - tau * y)
        if not rotated:
            break
    return {
        "cells": n,
        "rank": rank,
        "sweeps": sweeps,
        "pairs": pairs,
        "rotations": turned,
    }


def levels() -> None:
    """The V-cycle's time by level on 320x120 in every shape; the rotations on each grid."""
    import _cfdcore

    record: dict = {"started": datetime.now().isoformat(timespec="seconds")}
    arrays, r = five_point("320x120")
    shapes = {}
    for block in BLOCK_CELLS:
        mg = _cfdcore.DeviceMultigrid2(
            *arrays, core_backend.MULTIGRID_LEVELS, block_cells=block
        )
        started = time.perf_counter()
        while time.perf_counter() - started < HOLD_SECONDS:
            mg.cycle(r)
        times = mg.time_cycle(r, 50)
        times["total_s"] = sum(times["down"]) + sum(times["up"]) + times["block"]
        shapes[str(block)] = times
        print(block, {k: v for k, v in times.items()}, flush=True)
    mg = _cfdcore.Multigrid2(*arrays, core_backend.MULTIGRID_LEVELS)
    record["levels"] = [
        {"cells": [int(x) for x in level["a_p"].shape]} for level in mg.levels()
    ]
    record["shapes"] = shapes
    record["rotations"] = {}
    for grid in GRIDS:
        five, _r = five_point(grid)
        matrix = _cfdcore.Multigrid2(
            *five, core_backend.MULTIGRID_LEVELS
        ).coarsest_matrix()
        record["rotations"][grid] = rotations(matrix)
        print(grid, record["rotations"][grid], flush=True)
    write("levels.json", record)


def parts_run(form: str) -> None:
    """Corrections on 320x120 in one form, for nsys to trace."""
    arguments, _cpu, devices = timing_setup("320x120")
    device = devices[form]
    hold_busy(device, arguments)
    for _ in range(50):
        device.correct(*arguments, with_p_prime=False)


def parts() -> None:
    """Each form's kernels on 320x120 under nsys: each kernel's device time, the dots' share."""
    import sqlite3

    out: dict = {}
    for form in FORMS:
        report = LINUX / "parts" / form
        report.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "nsys",
                "profile",
                "--trace=cuda",
                "--cuda-graph-trace=node",
                "--force-overwrite=true",
                "-o",
                str(report),
                str(PYTHON),
                "-u",
                str(Path(__file__)),
                "parts-run",
                form,
            ],
            cwd=ROOT,
            check=True,
            env=os.environ.copy(),
        )
        subprocess.run(
            [
                "nsys",
                "export",
                "--type=sqlite",
                "--force-overwrite=true",
                "-o",
                str(report.with_suffix(".sqlite")),
                str(report.with_suffix(".nsys-rep")),
            ],
            check=True,
        )
        db = sqlite3.connect(report.with_suffix(".sqlite"))
        rows = db.execute(
            "SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON k.shortName = s.id ORDER BY k.start"
        ).fetchall()
        copies = db.execute(
            "SELECT copyKind, bytes, start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        ).fetchall()
        by: dict[str, list[float]] = {}
        for name, start, end in rows:
            by.setdefault(name, []).append((end - start) * 1e-9)
        total = sum(sum(v) for v in by.values())
        out[form] = {
            "kernels": {
                name: {
                    "count": len(v),
                    "seconds": sum(v),
                    "median_us": 1e6 * statistics.median(v),
                    "share": sum(v) / total,
                }
                for name, v in sorted(by.items(), key=lambda kv: -sum(kv[1]))
            },
            "kernel_seconds": total,
            "copies": {
                "count": len(copies),
                "bytes": sum(c[1] for c in copies),
                "seconds": sum((c[3] - c[2]) * 1e-9 for c in copies),
            },
        }
        print(form, {k: round(v["share"], 3) for k, v in out[form]["kernels"].items()})
    write("parts.json", out)


# ---------------------------------------------------------------------------
# The idle device (prompt 103b, test B3): a correction after the host's own work

ROUND1 = ROOT / "results" / "builder103b"
IDLE_CALLS = ROUND1 / "idle_calls"
# The corrections of a solve from rest that each grid's measurement replays, in order.
IDLE_COUNT = {"80x30": 60, "160x60": 60, "320x120": 60}
# The host's work between two corrections of a solve (the momentum prediction and
# the turbulence step of an outer iteration, about 15 ms on 320x120), spun, s.
IDLE_GAP = 0.015
# A cold correction: the device left idle this long before it, s, and how many.
COLD_IDLE = 2.0
COLD_COUNT = 5
IDLE_ROUNDS = 3
IDLE_CONDITIONS = ("busy", "idle", "cold")


def spin(seconds: float) -> None:
    """The host busy for ``seconds``, as the outer iteration's own work keeps it."""
    until = time.perf_counter() + seconds
    while time.perf_counter() < until:
        pass


def idle_capture() -> None:
    """The first corrections of a reference solve from rest on each grid, in order."""
    import probe92
    import probe93

    IDLE_CALLS.mkdir(parents=True, exist_ok=True)
    record = {}
    for grid, (_run_file, scenario) in GRIDS.items():
        config = SimConfig(scenario)
        _mesh, _boundary, solver = probe92.solver_of(config)
        recorder = probe93.Recorder(IDLE_COUNT[grid])
        recorder.install()
        started = time.perf_counter()
        try:
            with contextlib.suppress(probe92.CapturedError):
                solver.solve_steady()
        finally:
            recorder.uninstall()
        calls = recorder.kept
        np.savez(
            IDLE_CALLS / f"{grid}.npz",
            **{f"call{i}/{k}": c[k] for i, c in enumerate(calls) for k in ARGUMENTS},
        )
        record[grid] = {
            "scenario": str(scenario.relative_to(ROOT)),
            "corrections": len(calls),
            "reference_iterations": [int(c["out_iterations"]) for c in calls],
            "seconds": time.perf_counter() - started,
        }
        print(grid, len(calls), "corrections", flush=True)
    write("idle_capture.json", record, ROUND1)


def idle_calls(grid: str) -> list[list[np.ndarray]]:
    """A grid's captured sequence of corrections: each call's arguments."""
    with np.load(IDLE_CALLS / f"{grid}.npz") as z:
        count = IDLE_COUNT[grid]
        return [
            [np.ascontiguousarray(z[f"call{i}/{k}"]) for k in ARGUMENTS]
            for i in range(count)
        ]


def idle_replay(
    run: object,
    calls: list[list[np.ndarray]],
    iterations: list[int],
    condition: str,
    hold: object,
) -> dict:
    """Each correction of a captured sequence timed in turn, in one condition.

    Parameters
    ----------
    run : callable
        ``run(arguments)`` makes one correction.
    calls : list[list[np.ndarray]]
        The sequence's arguments.
    iterations : list[int]
        The conjugate gradients' iterations each correction takes (the CPU core's).
    condition : str
        ``busy``: held busy first, the corrections back to back, the way the
        one-call timing (T4) takes them. ``idle``: held busy first, then the host
        spins for IDLE_GAP before each, as the outer iteration's own work keeps
        it. ``cold``: the first COLD_COUNT corrections each after the device has
        been left idle for COLD_IDLE.
    hold : callable or None
        Holds the device busy for HOLD_SECONDS; None for the CPU core.
    """
    if hold is not None and condition != "cold":
        hold()
    chosen = range(COLD_COUNT) if condition == "cold" else range(len(calls))
    times = []
    for i in chosen:
        if condition == "idle":
            spin(IDLE_GAP)
        elif condition == "cold":
            time.sleep(COLD_IDLE)
        started = time.perf_counter()
        run(calls[i])
        times.append(time.perf_counter() - started)
    its = [iterations[i] for i in chosen]
    return {
        "corrections": len(times),
        "times_s": times,
        "iterations": its,
        "mean_s": statistics.fmean(times),
        "median_s": statistics.median(times),
        "per_iteration_s": sum(times) / sum(its),
        "mean_iterations": statistics.fmean(its),
    }


def idle(process: int) -> None:
    """The captured sequence of a solve from rest, in each form, busy, after an idle and cold."""
    before = probe90.windows_load()
    calibration_before = probe90.calibration()
    started = datetime.now().isoformat(timespec="seconds")
    grids = {}
    for grid in GRIDS:
        calls = idle_calls(grid)
        cpu, devices = correctors(SimConfig(GRIDS[grid][1]))
        expected = [cpu.correct(*c) for c in calls]
        iterations = [int(e["iterations"]) for e in expected]
        equal = {
            way: all(
                compared(e, d.correct(*c))["equal"]
                for c, e in zip(calls[:3], expected[:3], strict=True)
            )
            for way, d in devices.items()
        }
        runs = {"core": lambda a, c=cpu: c.correct(*a)}
        holds: dict[str, object] = {"core": None}
        for way, device in devices.items():
            runs[way] = lambda a, d=device: d.correct(*a, with_p_prime=False)
            holds[way] = lambda d=device, a=calls[0]: hold_busy(d, a)
        ways = list(runs)
        rounds = []
        for r in range(IDLE_ROUNDS):
            order = ways[r % len(ways) :] + ways[: r % len(ways)]
            row: dict[str, object] = {"order": order}
            for way in order:
                # The CPU core's own warm-up, as T4's timed loop has it.
                if way == "core":
                    for c in calls[:5]:
                        runs[way](c)
                row[way] = {
                    condition: idle_replay(
                        runs[way], calls, iterations, condition, holds[way]
                    )
                    for condition in IDLE_CONDITIONS
                }
            rounds.append(row)
            print(
                grid,
                r,
                {
                    w: {
                        c: round(row[w][c]["per_iteration_s"] * 1e3, 3)
                        for c in IDLE_CONDITIONS
                    }
                    for w in ways
                },
                flush=True,
            )
        grids[grid] = {
            "equal": equal,
            "iterations": iterations,
            "rounds": rounds,
        }
    record = {
        "process": process,
        "started": started,
        "gap_s": IDLE_GAP,
        "cold_idle_s": COLD_IDLE,
        "windows_before": before,
        "windows_after": probe90.windows_load(),
        "calibration_before": calibration_before,
        "calibration_after": probe90.calibration(),
        "grids": grids,
    }
    write(f"idle_{process}.json", record, ROUND1)


def idle_solve(order: int) -> None:
    """Whole steady solves from rest in each form: the pressure stage's seconds a correction.

    The basis of test B3: the same solve under the CPU core, under cuda and under
    cuda with the coarsest pseudo-inverse on the host, one after another alone on
    the machine, the forms' order rotated by ``order``.

    A record of prompt 103b's pass, run at its commits: it reads the interface of
    then, when ``FlowModules.device`` was the device's pressure corrector inside the
    CPU core's outer iteration. Since prompt 105 the device runs the whole outer
    iteration (``FlowModules.device`` is a ``DeviceFlowModules``, a chunk's stage
    seconds are zero and the form is fixed once the solve is built), so this
    command is refused at a later commit rather than measuring something else.
    """
    if "pressure" not in core_backend.DEVICE_STAGES:
        raise SystemExit(
            "idle-solve is prompt 103b's record: the backend's device stages are no "
            "longer the pressure correction alone (prompt 105)"
        )
    before = probe90.windows_load()
    grids = {}
    for grid in GRIDS:
        scenario = GRIDS[grid][1]
        forms = ["core", "device", "device_host"]
        forms = forms[order % 3 :] + forms[: order % 3]
        rows = {}
        for form in forms:
            config = SimConfig(scenario)
            config.backend = "core" if form == "core" else "cuda"
            mesh = Mesh(config)
            boundary = StaggeredBoundary(mesh, config)
            solver = core_backend.steady_solver(mesh, config, boundary)
            device = solver._modules.device
            if form == "device_host":
                device.coarsest_on_host = True
            started = time.perf_counter()
            solver.solve_steady()
            wall = time.perf_counter() - started
            reads = solver.rule_readings["pressure_iterations"]
            seconds = float(solver.stage_seconds["pressure"])
            state = solver.flow_state
            digest = hashlib.sha256()
            for a in (state.u, state.v, state.p):
                digest.update(np.ascontiguousarray(a).tobytes())
            rows[form] = {
                "wall_s": wall,
                "pressure_s": seconds,
                "outer": int(state.outer),
                "corrections": len(reads),
                "cg_iterations": int(sum(reads)),
                "cg_median": float(statistics.median(reads)),
                "pressure_ms_per_correction": 1e3 * seconds / len(reads),
                "fields_sha256": digest.hexdigest(),
                "recordings": None if device is None else int(device.recordings()),
            }
            print(
                grid,
                form,
                round(rows[form]["pressure_ms_per_correction"], 3),
                flush=True,
            )
        grids[grid] = {"order": forms, "forms": rows}
    write(
        f"idle_solve_{order}.json",
        {
            "order": order,
            "windows_before": before,
            "windows_after": probe90.windows_load(),
            "grids": grids,
        },
        ROUND1,
    )


# How long a form is replayed with the host's gap before each correction, and the
# stretches of that time the corrections are read in, s.
SETTLE_SECONDS = 20.0
SETTLE_WINDOWS = ((0.0, 1.0), (1.0, 3.0), (3.0, 10.0), (10.0, 20.0))


def idle_settle(process: int) -> None:
    """Each form's corrections for twenty seconds of the host's gaps, from a cold device.

    The replay of ``idle`` lasts a second or two after a hold, so it reads the
    device while its clocks are still where the hold left them. A solve keeps
    the device in short bursts for minutes: here each form's sequence is
    replayed round and round, IDLE_GAP of host work before each correction,
    after the device has been left idle for COLD_IDLE, and the corrections'
    time read by the stretch of the twenty seconds it was made in.
    """
    before = probe90.windows_load()
    started = datetime.now().isoformat(timespec="seconds")
    grids = {}
    for grid in GRIDS:
        calls = idle_calls(grid)
        cpu, devices = correctors(SimConfig(GRIDS[grid][1]))
        iterations = [int(cpu.correct(*c)["iterations"]) for c in calls]
        runs = {"core": lambda a, c=cpu: c.correct(*a)}
        for way, device in devices.items():
            runs[way] = lambda a, d=device: d.correct(*a, with_p_prime=False)
        ways = list(runs)
        ways = ways[process % len(ways) :] + ways[: process % len(ways)]
        rows = {}
        for way in ways:
            time.sleep(COLD_IDLE)
            begun = time.perf_counter()
            elapsed: list[float] = []
            times: list[float] = []
            its: list[int] = []
            i = 0
            while time.perf_counter() - begun < SETTLE_SECONDS:
                spin(IDLE_GAP)
                at = time.perf_counter()
                runs[way](calls[i % len(calls)])
                done = time.perf_counter()
                elapsed.append(at - begun)
                times.append(done - at)
                its.append(iterations[i % len(calls)])
                i += 1
            windows = []
            for low, high in SETTLE_WINDOWS:
                chosen = [k for k, t in enumerate(elapsed) if low <= t < high]
                spent = sum(times[k] for k in chosen)
                windows.append(
                    {
                        "from_s": low,
                        "to_s": high,
                        "corrections": len(chosen),
                        "mean_s": spent / len(chosen),
                        "per_iteration_s": spent / sum(its[k] for k in chosen),
                    }
                )
            rows[way] = {"windows": windows, "elapsed_s": elapsed, "times_s": times}
            print(
                grid,
                way,
                [round(w["mean_s"] * 1e3, 2) for w in windows],
                flush=True,
            )
        grids[grid] = {"order": ways, "iterations": iterations, "ways": rows}
    write(
        f"idle_settle_{process}.json",
        {
            "process": process,
            "started": started,
            "gap_s": IDLE_GAP,
            "cold_idle_s": COLD_IDLE,
            "seconds": SETTLE_SECONDS,
            "windows_before": before,
            "windows_after": probe90.windows_load(),
            "grids": grids,
        },
        ROUND1,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "replay",
            "configs",
            "run",
            "restart",
            "queue",
            "compare",
            "capture",
            "timing",
            "levels",
            "parts",
            "parts-run",
            "idle-capture",
            "idle",
            "idle-solve",
            "idle-settle",
        ),
    )
    parser.add_argument("args", nargs="*")
    parser.add_argument("--processes", type=int, default=probe102.MAX_PROCESSES)
    a = parser.parse_args(argv)
    if a.command == "replay":
        replay()
    elif a.command == "configs":
        probe102.write_configs()
    elif a.command == "run":
        probe102.run_side(*a.args)
    elif a.command == "restart":
        probe102.restart()
    elif a.command == "queue":
        return probe102.queue(a.processes)
    elif a.command == "compare":
        compare()
    elif a.command == "capture":
        capture()
    elif a.command == "timing":
        timing(int(a.args[0]))
    elif a.command == "levels":
        levels()
    elif a.command == "parts":
        parts()
    elif a.command == "parts-run":
        parts_run(a.args[0])
    elif a.command == "idle-capture":
        idle_capture()
    elif a.command == "idle":
        idle(int(a.args[0]))
    elif a.command == "idle-solve":
        idle_solve(int(a.args[0]))
    elif a.command == "idle-settle":
        idle_settle(int(a.args[0]))
    print(platform.node(), "done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

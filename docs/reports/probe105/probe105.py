"""Prompt 105's probe: the flow solve resident on the device, replayed, run and timed.

    python docs/reports/probe105/probe105.py replay94
    python docs/reports/probe105/probe105.py replay95 <case>
    python docs/reports/probe105/probe105.py configs
    python docs/reports/probe105/probe105.py run <side> <name>
    python docs/reports/probe105/probe105.py restart
    python docs/reports/probe105/probe105.py restart-steady
    python docs/reports/probe105/probe105.py queue [--processes N]
    python docs/reports/probe105/probe105.py cavity
    python docs/reports/probe105/probe105.py compare
    python docs/reports/probe105/probe105.py timing <process>
    python docs/reports/probe105/probe105.py end-to-end

Run under WSL2 with the Linux environment from the checkout's root, one BLAS
thread and NumPy's AVX-512 loops off (``results/builder105/py.sh``), with
``_cfdcore`` built by ``CFD_CORE_CUDA=ON bash scripts/build_core.sh`` and
installed in that environment. Records go to ``results/builder105/``; run files
are written on the Linux file system (``~/scratch105/runs/``) and copied there
when they end (ADR-017 A).

- ``replay94``: prompt 94's 50 captured turbulence and wall calls
  (``results/builder94/captures/``) handed to the CPU core's ``KEpsilon2`` and
  ``TurbulenceBoundary2`` and to the device's, made from them: each step's k, eps
  and nu_t and its solves' iterations and fallbacks, each wall viscosity and each
  call's conditions, into ``replay94.json``.
- ``replay95``: prompt 95's captured solves (``results/builder95/captures/``,
  the cases of ``probe95.CASES``): each flow state solved under ``core`` and under
  ``cuda`` side by side, one outer iteration a chunk, every resident field (by its
  hash) and every record compared after each outer iteration; and each captured
  window's steps handed to the CPU core's rule and to the device's, each estimate
  compared, into ``replay95_<case>.json``.
- ``configs``, ``run``, ``restart``, ``queue``: prompt 102's probe's runs
  (``docs/reports/probe102/probe102.py``, its records and run files pointed here
  by PROBE102_RESULTS and PROBE102_RUNS): the five product scenarios on 80x30 and
  320x120 under ``core`` and under ``cuda``, now the whole run on the device, and
  the door leak restarted from a march checkpoint.
- ``restart-steady``: the door leak under ``cuda`` checkpointing every 1,000
  steps and outer iterations, stopped at its first steady checkpoint (inside its
  first flow solve) and restarted from it through the script.
- ``cavity``: the 40x40 cavity's steady solve from rest under ``core`` and under
  ``cuda``, every field and record, into ``cavity.json``.
- ``compare``: predictions (b) and (c) from the run files, into ``compare.json``.
- ``timing``: prediction (d): the steady flow solve from rest of the dust
  release's first flow state on 80x30, 160x60 and 320x120, through the product's
  solver, under ``core``, ``cuda`` with the coarsest pseudo-inverse on the device
  and ``cuda`` with it on the host, in one process, in rounds with their order
  rotated, the device held busy for a second before each device solve, its clocks
  sampled by ``nvidia-smi`` through every timed solve, the machine's state
  recorded; then the warm replays (check 103b): each grid's first 50 outer
  iterations from rest run five times over in each way, the device held busy
  first and fed continuously; into ``timing_<process>.json``.
- ``end-to-end``: the 320x120 dust release through the script under ``core``
  and then ``cuda``, alone, the clocks sampled, the two files compared with each
  other and with the queue's; into ``end_to_end.json``.
"""

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder105"
LINUX = Path.home() / "scratch105"
# Prompt 102's runs, pointed at this probe's records before its module is read.
os.environ.setdefault("PROBE102_RESULTS", str(RESULTS))
os.environ.setdefault("PROBE102_RUNS", str(LINUX / "runs"))

import numpy as np  # noqa: E402 -- the thread variables are set first
import yaml  # noqa: E402 -- the thread variables are set first

sys.path.insert(0, str(ROOT))
for _probe in ("probe90", "probe92", "probe93", "probe94", "probe95", "probe102"):
    sys.path.insert(0, str(ROOT / "docs" / "reports" / _probe))

import probe90  # noqa: E402 -- follows sys.path.insert
import probe102  # noqa: E402 -- follows sys.path.insert

from src import core_backend  # noqa: E402 -- follows sys.path.insert
from src.boundary_staggered import StaggeredBoundary  # noqa: E402
from src.config import SimConfig  # noqa: E402
from src.io_manager import RunFile  # noqa: E402
from src.mesh import Mesh  # noqa: E402

# The runs' stage list under cuda, which (b) reads in every cuda file.
STAGES = ["march", "flow"]
# The timing's grids: the dust release's scenario file on each.
B97 = ROOT / "results" / "builder97"
B99 = ROOT / "results" / "builder99"
GRIDS = {
    "80x30": B99 / "configs" / "core" / "dust80.yaml",
    "160x60": B97 / "configs" / "core" / "dust_160x60.yaml",
    "320x120": B97 / "configs" / "core" / "dust_320x120.yaml",
}
WAYS = ("core", "cuda", "cuda_host")
ROUNDS = {"80x30": 3, "160x60": 3, "320x120": 2}
# The device held busy at least this long before each timed device solve
# (ADR-018 F, round 1 of prompt 100; check 103b).
HOLD_SECONDS = 1.0
SAMPLE_MS = 100
# The warm replays (check 103b): a solve's first outer iterations from rest, repeated.
REPLAY_OUTER = 50
REPLAY_REPEATS = 5
REPLAY_ROUNDS = 2


def environment() -> dict:
    """What a record says of its environment (prompt 102's, the device included)."""
    return probe102.environment()


def write(name: str, record: dict) -> None:
    """A record into RESULTS, with its environment."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    record = {**record, "environment": environment()}
    (RESULTS / name).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("wrote", RESULTS / name)


def _bits(a: object) -> np.ndarray:
    x = np.array(a, dtype=np.float64, copy=True).reshape(-1)
    x[np.isnan(x)] = np.nan
    return x.view(np.uint64)


def differing(a: object, b: object) -> int:
    """Entries that differ in their bits, a pair of NaNs equal; -1 for another shape."""
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        return -1
    if x.dtype != np.float64:
        return int(np.count_nonzero(x != y))
    return int(np.count_nonzero(_bits(x) != _bits(y)))


# ---------------------------------------------------------------------------
# Prompt 94's captured calls


def replay94() -> None:
    """Each captured call on the CPU core's model and walls and on the device's."""
    import _cfdcore
    import probe94

    cases = []
    for name in probe94.CASES:
        pair = probe94.pair_of(name)
        model = _cfdcore.DeviceKEpsilon2(pair.core)
        walls = _cfdcore.DeviceTurbulenceBoundary2(pair.core_walls)
        calls = []
        for index, call in enumerate(probe94.loaded(name)):
            args = probe94.arguments_of(call)
            want = pair.core.step(*args.all())
            want_numbers = (pair.core.last_iterations, pair.core.last_fallbacks)
            got = model.step(*args.all())
            got_numbers = (model.last_iterations, model.last_fallbacks)
            elsewhere = {c: call[f"wall/elsewhere_{c}"] for c in "uv"}
            wall_want = pair.core_walls.wall_viscosity(call["wall/k"], elsewhere)
            wall_got = walls.wall_viscosity(call["wall/k"], elsewhere)
            c_want = pair.core_walls.conditions(args.state, args.faces)
            c_got = walls.conditions(args.state, args.faces)
            row = {
                "call": index,
                "iterations": [list(want_numbers[0]), list(got_numbers[0])],
                "fallbacks": [list(want_numbers[1]), list(got_numbers[1])],
                "fields": {k: differing(want[k], got[k]) for k in ("k", "eps", "nu_t")},
                "wall": {c: differing(wall_want[c], wall_got[c]) for c in "uv"},
                "conditions": {k: differing(c_want[k], c_got[k]) for k in c_want},
                "nan_pairs": int(
                    sum(
                        int(np.count_nonzero(np.isnan(want[k]) & np.isnan(got[k])))
                        for k in ("k", "eps", "nu_t")
                    )
                ),
            }
            row["equal"] = bool(
                row["iterations"][0] == row["iterations"][1]
                and row["fallbacks"][0] == row["fallbacks"][1]
                and not any(row["fields"].values())
                and not any(row["wall"].values())
                and not any(row["conditions"].values())
            )
            calls.append(row)
        cases.append(
            {
                "case": name,
                "calls": len(calls),
                "equal": sum(r["equal"] for r in calls),
                "cells": int(pair.mesh.cell_type.size),
                "variant": pair.config.turbulence.variant,
                "scheme": pair.config.turbulence.advection_scheme,
                "rows": calls,
            }
        )
        print(name, f"{cases[-1]['equal']} of {len(calls)} equal")
    write("replay94.json", {"cases": cases})


# ---------------------------------------------------------------------------
# Prompt 95's captured solves


def _hash(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


class _Watched(core_backend.CoreSolver):
    """A CoreSolver that keeps every resident field's hash after each outer iteration."""

    kept: list[dict[str, str]]

    def _notify(self, on_iteration, core, iteration, residual, its, products):  # type: ignore[no-untyped-def]
        fields = core.flow_fields()
        self.kept.append({k: _hash(v) for k, v in fields.items()})
        super()._notify(on_iteration, core, iteration, residual, its, products)


def _side(config: SimConfig, backend: str, initial: object) -> _Watched:
    side = config.with_backend(backend)
    mesh = Mesh(side)
    solver = _Watched(mesh, side, StaggeredBoundary(mesh, side))
    solver.kept = []
    with np.errstate(all="ignore"):
        solver.solve_steady(lambda _s: None, initial=initial)
    return solver


def replay95(name: str) -> None:
    """A case's solves under core and cuda, every outer iteration compared."""
    import _cfdcore
    import probe95

    captured = json.loads(
        (probe95.CAPTURES / f"{name}.json").read_text(encoding="utf-8")
    )
    states = []
    previous_core = previous_cuda = None
    for index, config in enumerate(probe95.flow_configs(name)):
        started = time.perf_counter()
        core = _side(config, "core", previous_core)
        cuda = _side(config, "cuda", previous_cuda)
        seconds = time.perf_counter() - started
        n = min(len(core.kept), len(cuda.kept))
        first = None
        for i in range(n):
            if core.kept[i] != cuda.kept[i]:
                first = {
                    "iteration": i,
                    "fields": sorted(
                        k
                        for k in core.kept[i]
                        if core.kept[i][k] != cuda.kept[i].get(k)
                    ),
                }
                break
        readings = {
            k: differing(core.rule_readings[k], cuda.rule_readings[k])
            for k in core.rule_readings
        }
        record = {
            "state": index,
            "outer": [len(core.residual_history), len(cuda.residual_history)],
            "stop": [core.stop_reason, cuda.stop_reason],
            "iterations_compared": n,
            "first_difference": first,
            "residuals": differing(core.residual_history, cuda.residual_history),
            "readings": readings,
            "seconds": seconds,
        }
        # The captured window's steps through both rules.
        rows = (
            captured["states"][index]["rows"] if index < len(captured["states"]) else []
        )
        on = config.turbulence is not None
        keys = (
            core_backend.RATE_WINDOW,
            core_backend.RULE_VERSION_WITHOUT_E,
            core_backend.RULE_VERSION_WITH_E,
            StaggeredBoundary(Mesh(config), config).get_max_boundary_velocity(),
            float(core._corrector.flux_scale),
            config.iteration_error_tol,
            config.mass_imbalance_tol,
        )
        rule = _cfdcore.StoppingRule2(*keys, viscosity_condition=on)
        refused = (math.inf, 0.0, 0.0)  # (b) never holds: the window runs on
        never = dataclasses.make_dataclass(
            "Found", ["worst", "absolute_sum", "signed_sum"]
        )(*refused)
        calls = []
        expected = []
        for row in rows:
            # A laminar case's captured rows hold no viscosity step or scale.
            step = row["step"]
            vstep, scale = row.get("viscosity_step", 0.0), row.get("nu_scale", 0.0)
            calls.append((step, vstep if on else 0.0, scale if on else 0.0, *refused))
            rule.update(
                step,
                lambda never=never: never,
                vstep if on else None,
                scale if on else None,
            )
            expected.append(
                (
                    rule.estimate_history[-1],
                    rule.viscosity_estimate_history[-1] if on else math.nan,
                )
            )
        flow = core_backend.flow_solver(
            cuda._modules,
            cuda._config,
            cuda._boundary,
            cuda.reference_velocity,
            cuda.flux_scale,
        )
        got = flow.rule_calls(calls) if calls else []
        record["window"] = {
            "rows": len(rows),
            "estimates_differing": int(
                sum(
                    differing(e[0], g[0]) + differing(e[1], g[1])
                    for e, g in zip(expected, got, strict=True)
                )
            ),
            "full_windows": int(sum(1 for e in expected if math.isfinite(e[0]))),
        }
        record["equal"] = bool(
            first is None
            and record["outer"][0] == record["outer"][1]
            and record["residuals"] == 0
            and not any(readings.values())
            and record["window"]["estimates_differing"] == 0
        )
        states.append(record)
        print(
            name,
            index,
            record["outer"],
            "equal" if record["equal"] else "DIFFERS",
            first,
        )
        previous_core, previous_cuda = core.flow_state, cuda.flow_state
    write(f"replay95_{name}.json", {"case": name, "states": states})


# ---------------------------------------------------------------------------
# The runs (prompt 102's) and the two restarts


def restart_steady() -> None:
    """The cadenced door leak under cuda stopped at its first steady checkpoint, restarted."""
    from src.time_integration import Provenance, run

    folder = "restart_steady"
    name = probe102.RESTART
    config = probe102.config_path("cuda", name)
    cut, copy_to = probe102.paths(folder, f"{name}_steady")
    probe102.fresh(cut)
    original = RunFile.write_steady_checkpoint
    written: list[int] = []

    def stop_after(self: RunFile, checkpoint: object, fingerprint: str) -> None:
        original(self, checkpoint, fingerprint)
        written.append(int(checkpoint.state.outer))
        raise probe102.StopError(f"stopped at the steady checkpoint {written[-1]}")

    RunFile.write_steady_checkpoint = stop_after  # type: ignore[method-assign]
    try:
        run(SimConfig(config), cut, provenance=Provenance.here(probe102.commit()))
    except probe102.StopError as stopped:
        print(stopped)
    else:
        raise SystemExit("the run was not stopped")
    finally:
        RunFile.write_steady_checkpoint = original  # type: ignore[method-assign]
    log = copy_to / f"{name}_steady.log"
    code, wall = probe102.script([str(config), "--restart", str(cut)], log)
    probe102.finish(
        cut,
        copy_to,
        f"{name}_steady",
        {"exit": code, "wall_seconds": wall, "steady_checkpoint_outer": written[0]},
    )
    print("restart exit", code, "from the steady checkpoint at", written[0])


def cavity() -> None:
    """The 40x40 cavity's steady solve from rest, core against cuda."""
    raw = yaml.safe_load(
        (ROOT / "configs" / "validation_cavity.yaml").read_text(encoding="utf-8")
    )
    out = {}
    solved = {}
    for backend in ("core", "cuda"):
        side = copy.deepcopy(raw)
        side.setdefault("solver", {})["backend"] = backend
        config = SimConfig.from_dict(side, ROOT / "configs")
        mesh = Mesh(config)
        solver = core_backend.CoreSolver(mesh, config, StaggeredBoundary(mesh, config))
        started = time.perf_counter()
        solver.solve_steady()
        out[backend] = {
            "outer": len(solver.residual_history),
            "stop": solver.stop_reason,
            "seconds": time.perf_counter() - started,
            "cells": int(mesh.cell_type.size),
        }
        solved[backend] = solver
    a, b = solved["core"], solved["cuda"]
    out["differing"] = {
        "residuals": differing(a.residual_history, b.residual_history),
        **{
            k: differing(getattr(a.flow_state, k), getattr(b.flow_state, k))
            for k in ("u", "v", "p")
        },
        **{
            k: differing(a.rule_readings[k], b.rule_readings[k])
            for k in a.rule_readings
        },
    }
    out["equal"] = bool(
        out["core"]["outer"] == out["cuda"]["outer"]
        and not any(out["differing"].values())
    )
    print("cavity", out["core"]["outer"], out["cuda"]["outer"], out["equal"])
    write("cavity.json", out)


def compare() -> None:
    """Predictions (b) and (c) from the run files, into compare.json."""
    out: dict = {"commit": probe102.commit()}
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
            and d["flow states"][0] == d["flow states"][1]
        )
        d["first differences"] = [
            probe102.first_difference(cuda, core, dataset)
            for dataset in d["differing datasets"]
            if dataset not in probe102.ALLOWED_DATASETS
        ]
        pairs.append(d)
    out["b"] = pairs
    whole = probe102.RUNS / "restart" / f"{probe102.RESTART}.h5"
    restarts = {}
    for label, cut, record in (
        (
            "march",
            probe102.RUNS / "restart" / f"{probe102.RESTART}_restart.h5",
            probe102.RUNS / "restart" / f"{probe102.RESTART}_restart.json",
        ),
        (
            "steady",
            probe102.RUNS / "restart_steady" / f"{probe102.RESTART}_steady.h5",
            probe102.RUNS / "restart_steady" / f"{probe102.RESTART}_steady.json",
        ),
    ):
        r = probe102.difference(cut, whole)
        r["sweeps"] = probe102.sweeps_equal(cut, whole)
        r["record"] = {
            k: v
            for k, v in json.loads(record.read_text(encoding="utf-8")).items()
            if k
            in ("exit", "checkpoint_step", "stopped_after", "steady_checkpoint_outer")
        }
        r["stages"] = list(RunFile(whole).read_config().device_stages or [])
        r["flow states"] = flow_outer(cut, whole)
        r["holds"] = bool(
            not r["only new"]
            and not r["only old"]
            and not r["differing datasets"]
            and not r["differing attributes"]
            and r["sweeps"]["equal"]
            and r["stages"] == STAGES
        )
        restarts[label] = r
    out["c"] = restarts
    (RESULTS / "compare.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )
    for p in pairs:
        print(p["name"], "holds" if p["holds"] else "FAILS", p["flow states"])
    for label, r in restarts.items():
        print("restart", label, "holds" if r["holds"] else "FAILS")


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


@contextlib.contextmanager
def sampled_clocks(into: list[dict]) -> object:
    """nvidia-smi's samples of the device's clocks while the block runs.

    The samples go to a file, read when the block ends: a pipe read only then
    fills after about 1,200 samples (64 KB), and nvidia-smi then blocks and samples
    no more, which the first timing record showed.
    """
    LINUX.mkdir(parents=True, exist_ok=True)
    path = LINUX / f"clocks_{os.getpid()}.csv"
    with path.open("w", encoding="utf-8") as sink:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
                f"-lms={SAMPLE_MS}",
            ],
            stdout=sink,
            stderr=subprocess.DEVNULL,
        )
        try:
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    text = path.read_text(encoding="utf-8")
    path.unlink()
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 6:
            continue
        try:
            stamp = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            into.append(
                {
                    "t": stamp,
                    "sm": float(parts[1]),
                    "mem": float(parts[2]),
                    "util": float(parts[3]),
                    "power": float(parts[4]),
                    "temp": float(parts[5]),
                }
            )
        except ValueError:
            continue


def _summary(samples: list[dict], start: float, end: float) -> dict:
    inside = [s for s in samples if start <= s["t"] <= end]
    if not inside:
        return {"samples": 0}
    sm = [s["sm"] for s in inside]
    util = [s["util"] for s in inside]
    return {
        "samples": len(inside),
        "sm_median": float(np.median(sm)),
        "sm_min": min(sm),
        "sm_max": max(sm),
        "util_median": float(np.median(util)),
        "power_median": float(np.median([s["power"] for s in inside])),
        "temp_max": max(s["temp"] for s in inside),
    }


def attach_clocks(node: object, samples: list[dict]) -> None:
    """Each timed row's clocks, from its window, once the sampler has stopped.

    ``sampled_clocks`` reads nvidia-smi's output when its block ends, so a row
    keeps its window (``time.time()`` at its start and end) and is summarised here.
    """
    if isinstance(node, dict):
        if "window" in node:
            node["clocks"] = _summary(samples, *node["window"])
        for value in list(node.values()):
            attach_clocks(value, samples)
    elif isinstance(node, list):
        for value in node:
            attach_clocks(value, samples)


_HOLD: list[object] = []


def hold_busy() -> float:
    """The device held busy by a small resident solve's chunks for HOLD_SECONDS."""
    if not _HOLD:
        raw = yaml.safe_load(
            (ROOT / "configs" / "validation_cavity.yaml").read_text(encoding="utf-8")
        )
        raw.setdefault("solver", {})["backend"] = "cuda"
        config = SimConfig.from_dict(raw, ROOT / "configs")
        mesh = Mesh(config)
        solver = core_backend.CoreSolver(mesh, config, StaggeredBoundary(mesh, config))
        flow = core_backend.flow_solver(
            solver._modules,
            config,
            solver._boundary,
            solver.reference_velocity,
            solver.flux_scale,
        )
        ny, nx = mesh.cell_type.shape
        _HOLD.extend(
            [flow, (np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx)), np.zeros((ny, nx)))]
        )
    flow, fields = _HOLD
    started = time.perf_counter()
    while time.perf_counter() - started < HOLD_SECONDS:
        flow.flow_state(*fields)
        flow.solve_steady(20, 0)
    return time.perf_counter() - started


def _grid_config(grid: str, backend: str) -> SimConfig:
    raw = yaml.safe_load(GRIDS[grid].read_text(encoding="utf-8"))
    raw["scenario"]["base"] = probe90.local_path(raw["scenario"]["base"])
    config = SimConfig.from_dict(raw, GRIDS[grid].parent)
    from src.scenarios import ScenarioManager

    manager = ScenarioManager(config, Mesh(config))
    return manager.intervals()[0].config.with_backend(backend)


# The product's form, put back after a timing sets another (round 1: the host form,
# ADR-018 F closed).
PRODUCT_FORM = core_backend.COARSEST_ON_HOST


def timed_solve(grid: str, way: str, samples: list[dict]) -> dict:
    """One steady solve from rest of the grid's first flow state, timed."""
    config = _grid_config(grid, "core" if way == "core" else "cuda")
    core_backend.COARSEST_ON_HOST = way == "cuda_host"
    mesh = Mesh(config)
    # The product's factory, as prediction (d) names it.
    solver = core_backend.steady_solver(mesh, config, StaggeredBoundary(mesh, config))
    held = hold_busy() if way != "core" else 0.0
    start = time.time()
    started = time.perf_counter()
    solver.solve_steady()
    seconds = time.perf_counter() - started
    end = time.time()
    core_backend.COARSEST_ON_HOST = PRODUCT_FORM
    state = solver.flow_state
    return {
        "way": way,
        "seconds": seconds,
        "held": held,
        "outer": len(solver.residual_history),
        "stop": solver.stop_reason,
        "fields_sha256": hashlib.sha256(
            b"".join(
                np.ascontiguousarray(getattr(state, k)).tobytes()
                for k in ("u", "v", "p")
            )
        ).hexdigest()[:16],
        "core_seconds": dict(solver.core_seconds),
        "window": [start, end],
    }


def timing(process: int) -> None:
    """Prediction (d): each grid's solve from rest in each way, rounds rotated."""
    out: dict = {
        "process": process,
        "windows_before": probe90.windows_load(),
        "grids": {},
    }
    samples: list[dict] = []
    with sampled_clocks(samples):
        hold_busy()
        for grid in GRIDS:
            rounds = []
            for r in range(ROUNDS[grid]):
                shift = (r + process) % len(WAYS)
                order = WAYS[shift:] + WAYS[:shift]
                rows = [timed_solve(grid, way, samples) for way in order]
                rounds.append({"order": list(order), "rows": rows})
                print(
                    grid,
                    r,
                    [(row["way"], round(row["seconds"], 2)) for row in rows],
                    flush=True,
                )
            out["grids"][grid] = rounds
        out["replays"] = {}
        for grid in GRIDS:
            reps = []
            for r in range(REPLAY_ROUNDS):
                shift = (r + process) % len(WAYS)
                order = WAYS[shift:] + WAYS[:shift]
                reps.append([warm_replay(grid, way, samples) for way in order])
                print(
                    grid,
                    "replay",
                    r,
                    [
                        (row["way"], round(row["per_outer"] * 1e3, 2))
                        for row in reps[-1]
                    ],
                    flush=True,
                )
            out["replays"][grid] = reps
    out["windows_after"] = probe90.windows_load()
    out["clock_samples"] = len(samples)
    attach_clocks(out, samples)
    write(f"timing_{process}.json", out)


class _CapturedError(Exception):
    """Raised by the capturing proxy at the solve's first chunk."""


def _first_core(grid: str, way: str) -> tuple[object, list[np.ndarray]]:
    """The product's flow solve for a solve from rest, and the fields it starts from.

    ``CoreSolver.solve_steady`` builds the solve through ``core_backend.flow_solver``
    and hands it the fields from rest; a proxy keeps both and ends the solve at its
    first chunk, so a replay starts where the product's solve starts.
    """
    config = _grid_config(grid, "core" if way == "core" else "cuda")
    core_backend.COARSEST_ON_HOST = way == "cuda_host"
    mesh = Mesh(config)
    solver = core_backend.steady_solver(mesh, config, StaggeredBoundary(mesh, config))
    kept: dict = {}
    real = core_backend.flow_solver

    class _Proxy:
        def __init__(self, core: object) -> None:
            self._core = core

        def __getattr__(self, name: str) -> object:
            return getattr(self._core, name)

        def flow_state(self, *fields: np.ndarray) -> None:
            kept["fields"] = [np.array(f, copy=True) for f in fields]
            self._core.flow_state(*fields)

        def solve_steady(self, n: int, first: int) -> dict:
            raise _CapturedError

    def capturing(*args: object, **kwargs: object) -> object:
        kept["core"] = real(*args, **kwargs)
        return _Proxy(kept["core"])

    core_backend.flow_solver = capturing
    try:
        solver.solve_steady()
    except _CapturedError:
        pass
    finally:
        core_backend.flow_solver = real
        core_backend.COARSEST_ON_HOST = PRODUCT_FORM
    return kept["core"], kept["fields"]


def warm_replay(grid: str, way: str, samples: list[dict]) -> dict:
    """A solve's first REPLAY_OUTER outer iterations from rest, REPLAY_REPEATS times.

    Check 103b's warm replay: the device held busy first, then the same chunk run
    again and again, the device fed continuously; each repeat timed.
    """
    core, fields = _first_core(grid, way)
    held = hold_busy() if way != "core" else 0.0
    start = time.time()
    times = []
    for _ in range(REPLAY_REPEATS):
        core.flow_state(*fields)
        started = time.perf_counter()
        chunk = core.solve_steady(REPLAY_OUTER, 0)
        times.append(time.perf_counter() - started)
        if int(chunk["outer"]) != REPLAY_OUTER:
            raise SystemExit(
                f"{grid} {way}: the replay ran {chunk['outer']} iterations"
            )
    end = time.time()
    median = float(np.median(times))
    return {
        "way": way,
        "outer": REPLAY_OUTER,
        "times": times,
        "per_outer": median / REPLAY_OUTER,
        "held": held,
        "window": [start, end],
    }


def end_to_end() -> None:
    """The 320x120 dust release through the script under core then cuda, alone, clocked.

    The run files are written on the Linux file system and copied into the
    checkout's results when each ends (ADR-017 A), where prompt 102's comparator
    reads them, then compared with each other and with the queue's runs of the same
    scenario. The record is written before the comparison.
    """
    name = "dust320"
    out: dict = {"windows_before": probe90.windows_load(), "runs": {}}
    samples: list[dict] = []
    paths = {}
    with sampled_clocks(samples):
        hold_busy()
        for side in ("core", "cuda"):
            path = LINUX / "end_to_end" / side / f"{name}.h5"
            probe102.fresh(path)
            log = RESULTS / "end_to_end" / f"{side}_{name}.log"
            start = time.time()
            code, wall = probe102.script(
                [str(probe102.config_path(side, name)), "--out", str(path)], log
            )
            out["runs"][side] = {
                "exit": code,
                "wall_seconds": wall,
                "window": [start, time.time()],
            }
            print(side, code, round(wall, 1), flush=True)
            copy_to = RESULTS / "end_to_end" / side
            copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy_to / path.name)
            paths[side] = copy_to / path.name
    out["windows_after"] = probe90.windows_load()
    out["clock_samples"] = len(samples)
    attach_clocks(out, samples)
    write("end_to_end.json", out)
    d = probe102.difference(paths["cuda"], paths["core"])
    out["cuda against core"] = {
        k: d[k]
        for k in (
            "datasets",
            "only new",
            "only old",
            "differing datasets",
            "differing attributes",
        )
    }
    for side in ("core", "cuda"):
        q = probe102.difference(paths[side], probe102.RUNS / side / f"{name}.h5")
        out[f"against the queue's {side} run"] = {
            k: q[k]
            for k in (
                "only new",
                "only old",
                "differing datasets",
                "differing attributes",
            )
        }
    write("end_to_end.json", out)


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "replay94",
            "replay95",
            "configs",
            "run",
            "restart",
            "restart-steady",
            "queue",
            "cavity",
            "compare",
            "timing",
            "end-to-end",
        ),
    )
    parser.add_argument("rest", nargs="*")
    parser.add_argument("--processes", type=int, default=probe102.MAX_PROCESSES)
    args = parser.parse_args(argv)
    if args.command == "replay94":
        replay94()
    elif args.command == "replay95":
        replay95(args.rest[0])
    elif args.command == "configs":
        probe102.write_configs()
    elif args.command == "run":
        probe102.run_side(args.rest[0], args.rest[1])
    elif args.command == "restart":
        probe102.restart()
    elif args.command == "restart-steady":
        restart_steady()
    elif args.command == "queue":
        return probe102.queue(args.processes)
    elif args.command == "cavity":
        cavity()
    elif args.command == "compare":
        compare()
    elif args.command == "timing":
        timing(int(args.rest[0]))
    elif args.command == "end-to-end":
        end_to_end()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

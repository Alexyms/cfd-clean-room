"""Prompt 101's probe: the class step on the device against the CPU core's.

    python docs/reports/probe101/probe101.py replay
    python docs/reports/probe101/probe101.py capture dust320
    python docs/reports/probe101/probe101.py capture vents80
    python docs/reports/probe101/probe101.py capture late160
    python docs/reports/probe101/probe101.py chains
    python docs/reports/probe101/probe101.py timing --run N
    python docs/reports/probe101/probe101.py cpu --which head|base --run N

Run under WSL2 with the Linux environment (``~/.venvs/cfd_clean_room``) from the
checkout's root, one BLAS thread, through ``results/builder101/probe.sh``.
Nothing in ``src/`` changes: the captures wrap ``TransportSolver.solve_timestep``
on the class, as prompt 90's probe does (``docs/reports/probe90/probe90.py``,
whose loaders this probe imports).

- ``replay``: prompt 90's 200 captured class steps (``results/builder90/
  captures/``), each through the CPU core and the device from its captured
  inputs and the budget before it: the field, the sweeps, the cap flag, the
  leftover, the bound, the leftovers formed, the ten budget terms and the breach
  verdict, the device's against the CPU core's, and both against the capture.
- ``capture``: the reference's own march of a run, its first 1,000 steps kept
  as the chains' inputs: each interval's conditions per class, physics and keys
  once, each interval input once by its digest, and per step and class the step
  size, the inputs' digests and the digest of the field the reference returned;
  each class's first field in full. ``dust320`` starts from prompt 81's stored
  flow states of the 320x120 dust release (the release at 10 s is inside the
  first 1,000 steps); ``vents80`` is the vents file's room at 80x30 with a dust
  release at 1 s, its flow solved from rest (``scenario_vents80_chain.yaml``).
  ``late160`` keeps the last steps of the 160x60 dust release in full, as
  prompt 90's captures keep theirs, for the timings' frame at that grid.
- ``chains``: each captured chain stepped by the CPU core and the device, each
  class's field resident on the device from its first step to its last, every
  interval set on both as the march sets it; after every step the field (read
  back), the record and the class's budget compared, and the CPU core's field
  against the reference's digest.
- ``timing``: one process's timings of the class step on 80x30, 160x60 and
  320x120 from the stored dust releases' last frames under their last
  intervals: the device held busy first; the device's seconds per Jacobi
  iteration of each form (two caps, the stop out of reach); the device's step as
  the host sees it against the CPU core's, rounds with the order rotated; the
  chunk of steps beside; the graphs' nodes; the machine's state.
- ``cpu``: the CPU core's class step on the 320x120 frame, timed by whichever
  ``_cfdcore`` is first on the path (the checkout's, or main's built by
  ``results/builder101/build_base.sh``), for the shared expressions' cost.

The records go to ``results/builder101/`` (not committed).
"""

import argparse
import contextlib
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe90"))

import probe90  # noqa: E402 -- after sys.path
from probe90 import (  # noqa: E402 -- after sys.path
    budget_from,
    captured_conditions,
    digest,
    hexed,
    interval_inputs,
    load,
    local_path,
    same_bits,
    unhexed,
    windows_load,
)

from src import core_backend as core_mapping  # noqa: E402 -- after sys.path
from src.config import SimConfig  # noqa: E402 -- after sys.path
from src.solver_transport import (  # noqa: E402 -- after sys.path
    ConservationBreachError,
    MassBudget,
    TransportSolver,
)

RESULTS = ROOT / "results" / "builder101"
CHAINS = RESULTS / "chains"
LINUX_RUNS = Path.home() / "scratch101" / "runs"
CHAIN_STEPS = 1000
# The chains' runs: the scenario file, the run whose flow states it starts
# from (None: solved from rest).
CHAIN_RUNS: dict[str, dict[str, object]] = {
    "dust320": {
        "config": ROOT
        / "results/builder81/product/configs/scenario_equipment_dust.yaml",
        "flows_from": ROOT / "results/builder81/product/equipment_dust.h5",
    },
    "vents80": {"config": HERE / "scenario_vents80_chain.yaml", "flows_from": None},
    # The 320x120 run's first 1,000 steps end at about 3.6 s, before its release
    # at 10 s: this chain of 1,000 steps starts two steps before the release.
    "dust320r": {
        "config": ROOT
        / "results/builder81/product/configs/scenario_equipment_dust.yaml",
        "flows_from": ROOT / "results/builder81/product/equipment_dust.h5",
        "onset": 10.0,
    },
}
# The timings' frames: the run whose last frame is stepped, and the capture
# whose last call gives the last interval's conditions, faces and eddy
# viscosity (prompt 90's at 80x30 and 320x120, this probe's late window at
# 160x60).
FRAMES: dict[str, dict[str, object]] = {
    "80x30": {
        "run": ROOT / "results/builder81/placement/dust.h5",
        "capture": ("probe90", "dust80"),
    },
    "160x60": {
        "run": ROOT / "results/builder97/runs/reference/dust_160x60.h5",
        "capture": ("probe101", "late160"),
    },
    "320x120": {
        "run": ROOT / "results/builder81/product/equipment_dust.h5",
        "capture": ("probe90", "dust320"),
    },
}
LATE160 = {
    "config": ROOT / "results/builder97/configs/core/dust_160x60.yaml",
    "flows_from": ROOT / "results/builder97/runs/reference/dust_160x60.h5",
}
FORMS = ("unfused", "fused")


def raw_config(path: Path) -> dict:
    """A scenario file's mapping, its base the local path, frames only at the end, the reference."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["scenario"]["base"] = local_path(raw["scenario"]["base"])
    raw.setdefault("solver", {})["output_interval"] = probe90.OUTPUT_INTERVAL
    raw["solver"].pop("checkpoint_interval", None)
    # The reference, the default: the stored runs whose flow states a capture
    # reads name no backend, and flows_from compares the key.
    raw["solver"].pop("backend", None)
    return raw


def bits(x: float | None) -> str | None:
    """A float's exact form, None as None."""
    return hexed(x)


# ---------------------------------------------------------------------------
# The solvers


def solver_arguments(mesh: object, spec: dict[str, object]) -> tuple[object, ...]:
    """TransportSolver2's arguments on a mesh with a captured solver's keys and physics."""
    import _cfdcore

    from src.boundary_concentration import SURFACE_CEILING, SURFACE_FLOOR, SURFACE_WALL
    from src.mesh import SOLID

    grid = _cfdcore.Grid2(mesh.x, mesh.xc, mesh.y, mesh.yc, mesh.cell_type, SOLID)
    return (
        _cfdcore.ScalarScheme2(grid),
        mesh.dx_cell,
        mesh.dy_cell,
        mesh.dx_face,
        mesh.dy_face,
        unhexed(spec["cfl"]),
        bool(spec["upwind"]),
        int(spec["max_sweeps"]),
        unhexed(spec["tol"]),
        unhexed(spec["limit"]),
        unhexed(spec["share"]),
        unhexed(spec["horizon"]),
        unhexed(spec["schmidt"]),
        [unhexed(x) for x in spec["settling"]],
        [unhexed(x) for x in spec["diffusion"]],
        (SURFACE_FLOOR, SURFACE_CEILING, SURFACE_WALL),
    )


def both_solvers(
    mesh: object,
    spec: dict[str, object],
    form: str = "fused",
    chunk: int = 1,
    **keys: object,
) -> tuple[object, object]:
    """The CPU core's solver and the device's on a mesh with a captured solver's keys.

    ``keys`` replaces the captured keys by name (``max_sweeps``, ``tol``).
    """
    import _cfdcore

    spec = dict(spec)
    for name, value in keys.items():
        spec[name] = value if name == "max_sweeps" else hexed(float(value))
    args = solver_arguments(mesh, spec)
    core = _cfdcore.TransportSolver2(*args)
    device = _cfdcore.DeviceTransportSolver2(*args, chunk=chunk)
    device.form = form
    return core, device


def record_of(record: object) -> dict[str, object]:
    """A step's record, every float exact."""
    return {
        "sweeps": int(record.sweeps),
        "converged": bool(record.converged),
        "leftover": bits(record.leftover),
        "bound": bits(record.bound),
        "accumulated": bits(record.accumulated),
        "supplied": bits(record.supplied),
        "leftover_sums": int(record.leftover_sums),
    }


def budget_record(terms: dict[str, float | None]) -> dict[str, str | None]:
    """A budget's ten terms by name, each exact."""
    return {name: bits(value) for name, value in terms.items()}


def stepped(solver: object, k: int, c: np.ndarray) -> dict[str, object]:
    """One step of a solver from c: the field, the record or the breach's arguments, the budgets."""
    out = np.full(c.shape, np.nan)
    result: dict[str, object] = {"breach": None, "record": None, "error": None}
    try:
        record = core_mapping.step(solver, k, c, out)
        result["record"] = record_of(record)
    except ConservationBreachError as breach:
        result["breach"] = [
            breach.size_class,
            bits(breach.leftover),
            bits(breach.supplied),
            bits(breach.limit),
        ]
    except ValueError as error:
        result["error"] = str(error)
    result["field"] = out
    result["budgets"] = [budget_record(b) for b in solver.budgets()]
    return result


def first_difference(a: np.ndarray, b: np.ndarray) -> int | None:
    """The first cell where two fields differ in a bit, or None."""
    differ = np.flatnonzero(
        a.view(np.uint64).reshape(-1) != b.view(np.uint64).reshape(-1)
    )
    return int(differ[0]) if differ.size else None


# ---------------------------------------------------------------------------
# The replay of prompt 90's 200 captured steps


def replay() -> None:
    """Every call of prompt 90's captures through the CPU core and the device."""
    from src.mesh import Mesh

    rows = []
    for name in probe90.SCENARIOS:
        meta, arrays = load(name)
        mesh = Mesh(probe90.scenario_config(name))
        solvers = {}
        for s, spec in enumerate(meta["solvers"]):
            n = len(spec["settling"])
            conditions = captured_conditions(arrays, s, spec)
            u, v, nu_t, sources = interval_inputs(arrays, s, n)
            core, device = both_solvers(mesh, spec)
            core.set_interval(conditions, u, v, None, nu_t, sources)
            device.set_interval(conditions, u, v, None, nu_t, sources)
            solvers[s] = (core, device)
        for i, call in enumerate(meta["calls"]):
            s, k = call["solver"], call["k"]
            core, device = solvers[s]
            dt = unhexed(call["dt"])
            core.set_step(dt)
            device.set_step(dt)
            budgets = [MassBudget() for _ in range(core.classes)]
            budgets[k] = budget_from(call["before"])
            core_mapping.restore_budgets(core, budgets)
            core_mapping.restore_budgets(device, budgets)
            c_in = arrays[f"call{i}/c_in"]
            expected = arrays.get(f"call{i}/c_out")
            a = stepped(core, k, c_in)
            b = stepped(device, k, c_in)
            wrote = a["record"] is not None or a["breach"] is not None
            field_first = first_difference(a["field"], b["field"]) if wrote else None
            capture_field = (
                expected is not None and same_bits(a["field"], expected)
            ) or (expected is None and a["breach"] is not None)
            capture_record = a["record"] is None or all(
                a["record"][r] == call["records"][r]
                for r in ("sweeps", "converged", "leftover", "bound")
            )
            terms_differ = [
                term
                for term in a["budgets"][k]
                if a["budgets"][k][term] != b["budgets"][k][term]
            ]
            records_differ = (
                []
                if a["record"] == b["record"]
                else [
                    r
                    for r in (a["record"] or {})
                    if b["record"] is None or a["record"][r] != b["record"][r]
                ]
                or ["record"]
            )
            rows.append(
                {
                    "scenario": name,
                    "window": call["window"],
                    "step": call["step"],
                    "class": k,
                    "solver": s,
                    "cells": int(c_in.size),
                    "vents": bool(meta["solvers"][s]["vents"]),
                    "sweeps": None if a["record"] is None else a["record"]["sweeps"],
                    "converged": None
                    if a["record"] is None
                    else a["record"]["converged"],
                    "leftover_sums": None
                    if a["record"] is None
                    else a["record"]["leftover_sums"],
                    "breach": a["breach"] is not None,
                    "breach_equal": a["breach"] == b["breach"]
                    and a["error"] == b["error"],
                    "breach_capture": a["breach"] == call["breach"],
                    "field_first_difference": field_first,
                    "terms_differ": terms_differ,
                    "records_differ": records_differ,
                    "core_equals_capture": bool(capture_field and capture_record),
                    "device_record": b["record"],
                    "device_budget": b["budgets"][k],
                }
            )
        bad = [
            r
            for r in rows
            if r["scenario"] == name
            and (
                r["field_first_difference"] is not None
                or r["terms_differ"]
                or r["records_differ"]
                or not r["breach_equal"]
            )
        ]
        print(
            name,
            len([r for r in rows if r["scenario"] == name]),
            "calls,",
            len(bad),
            "differ",
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "replay.json").write_text(
        json.dumps(rows, indent=1) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# The chains' capture


class EnoughStepsError(Exception):
    """Raised from on_step when a capture has its steps."""


class ChainRecorder:
    """Wraps solve_timestep: each interval once, each input once by digest, each call's digests."""

    def __init__(self, keep_calls_in_full: bool = False) -> None:
        self.base = probe90.Recorder()
        self.full = keep_calls_in_full
        self.arrays: dict[str, np.ndarray] = {}
        self.calls: list[dict[str, object]] = []
        self.first_field: set[int] = set()
        self.step = 0
        self.active = True

    def keep(self, array: np.ndarray | None) -> str | None:
        """An input kept once under its digest, which is returned."""
        if array is None:
            return None
        key = digest(array)
        if f"input/{key}" not in self.arrays:
            self.arrays[f"input/{key}"] = np.array(array)
        return key


def install_chain(recorder: ChainRecorder) -> None:
    """Wrap the reference's step on the class, for every solver."""
    original = TransportSolver.solve_timestep

    def step(
        self: TransportSolver,
        C_k: np.ndarray,  # noqa: N803 -- the reference's name
        faces: object,
        size_class: int,
        dt: float,
        v_ext: object = None,
        sources: np.ndarray | None = None,
        *,
        eddy_viscosity: np.ndarray | None = None,
    ) -> np.ndarray:
        if not recorder.active:
            return original(
                self,
                C_k,
                faces,
                size_class,
                dt,
                v_ext,
                sources,
                eddy_viscosity=eddy_viscosity,
            )
        s = recorder.base.solver(self)
        k = int(size_class)
        i = len(recorder.calls)
        if k not in recorder.first_field or recorder.full:
            recorder.first_field.add(k)
            recorder.arrays[f"call{i}/c_in"] = np.array(C_k)
        call: dict[str, object] = {
            "solver": s,
            "k": k,
            "dt": hexed(dt),
            "step": recorder.step + 1,
            "v_ext": v_ext is not None,
            "inputs": {
                "u": recorder.keep(faces.u),
                "v": recorder.keep(faces.v),
                "nu_t": recorder.keep(eddy_viscosity),
                "sources": recorder.keep(sources),
            },
        }
        try:
            out = original(
                self,
                C_k,
                faces,
                size_class,
                dt,
                v_ext,
                sources,
                eddy_viscosity=eddy_viscosity,
            )
            call["out"] = digest(out)
            call["breach"] = None
            if recorder.full:
                recorder.arrays[f"call{i}/c_out"] = np.array(out)
        except ConservationBreachError as breach:
            call["out"] = None
            call["breach"] = [breach.size_class, hexed(breach.leftover)]
            raise
        finally:
            call["sweeps"] = int(self.last_diffusion_sweeps)
            recorder.calls.append(call)
        return out

    TransportSolver.solve_timestep = step


def capture(name: str) -> None:
    """A run's first 1,000 steps (or the 160x60 run's last), kept as the chains' inputs."""
    from src.time_integration import run

    late = name == "late160"
    spec = LATE160 if late else CHAIN_RUNS[name]
    path = Path(str(spec["config"]))
    config = SimConfig.from_dict(raw_config(path), path.parent)
    recorder = ChainRecorder(keep_calls_in_full=late)
    install_chain(recorder)
    t_end = float(config.t_end)
    onset = spec.get("onset")
    first: list[int] = []

    def on_step(step: object) -> None:
        recorder.step = step.step
        if late:
            # The last step: the one that starts within half a step of t_end's last.
            recorder.active = step.t >= t_end - 1.5 * step.dt
        elif onset is not None:
            # From the step that starts two steps before the onset, 1,000 steps.
            if not recorder.active and step.t >= float(onset) - 2.5 * step.dt:
                recorder.active = True
                first.append(step.step)
            if recorder.active and step.step - first[0] >= CHAIN_STEPS:
                raise EnoughStepsError
        elif step.step >= CHAIN_STEPS:
            raise EnoughStepsError

    recorder.active = not late and onset is None
    LINUX_RUNS.mkdir(parents=True, exist_ok=True)
    run_file = LINUX_RUNS / f"{name}.h5"
    for p in (run_file, run_file.with_suffix(".checkpoint.h5")):
        p.unlink(missing_ok=True)
    flows_from = spec["flows_from"]
    started = time.perf_counter()
    with contextlib.suppress(EnoughStepsError):
        run(
            config,
            run_file,
            flows_from=None if flows_from is None else Path(str(flows_from)),
            on_step=on_step,
        )
    wall = time.perf_counter() - started
    CHAINS.mkdir(parents=True, exist_ok=True)
    np.savez(CHAINS / f"{name}.npz", **recorder.base.arrays, **recorder.arrays)
    record = {
        "config": str(path.relative_to(ROOT)),
        "flows_from": None
        if flows_from is None
        else str(Path(str(flows_from)).relative_to(ROOT)),
        "shape": [config.ny, config.nx],
        "t_end": t_end,
        "steps": recorder.step,
        "wall_seconds": wall,
        "solvers": recorder.base.solvers,
        "calls": recorder.calls,
    }
    (CHAINS / f"{name}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(
        name,
        len(recorder.calls),
        "calls,",
        len(recorder.base.solvers),
        "solvers,",
        f"{wall:.0f} s",
    )


def load_chain(name: str) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """A chain capture's description and arrays."""
    meta = json.loads((CHAINS / f"{name}.json").read_text(encoding="utf-8"))
    with np.load(CHAINS / f"{name}.npz") as data:
        arrays = {key: data[key] for key in data.files}
    return meta, arrays


def chain_config(name: str) -> SimConfig:
    """A chain run's configuration."""
    path = Path(str(CHAIN_RUNS[name]["config"]))
    return SimConfig.from_dict(raw_config(path), path.parent)


# ---------------------------------------------------------------------------
# The chains


def chains() -> None:
    """Each chain stepped by the CPU core and the device, every step compared."""
    from src.mesh import Mesh

    report = {}
    for name in CHAIN_RUNS:
        meta, arrays = load_chain(name)
        mesh = Mesh(chain_config(name))
        n = len(meta["solvers"][0]["settling"])
        # One solver each for the whole chain, as the core's march holds one: an
        # interval set on both when the solver or an input changes.
        core, device = both_solvers(mesh, meta["solvers"][0])
        fields: dict[int, np.ndarray] = {}
        for i, call in enumerate(meta["calls"]):
            if f"call{i}/c_in" in arrays and call["k"] not in fields:
                fields[call["k"]] = arrays[f"call{i}/c_in"]
        for k, c in fields.items():
            device.load(k, c)
        import _cfdcore

        interval_key: tuple[object, ...] | None = None
        interval_sources: list[str | None] = []
        intervals = 0
        dt_now = None
        rows = []
        first_difference_at = None
        started = time.perf_counter()
        for index, call in enumerate(meta["calls"]):
            s, k = call["solver"], call["k"]
            spec = meta["solvers"][s]
            inputs = call["inputs"]
            key = (s, inputs["u"], inputs["v"], inputs["nu_t"])
            # A new interval where the reference's solver or its flow changes, or
            # where this class's source is not the one the interval holds.
            if key != interval_key or interval_sources[k] != inputs["sources"]:
                interval_sources = class_sources(meta, index, n)
                per_class = [
                    None if source is None else arrays[f"input/{source}"]
                    for source in interval_sources
                ]
                conditions = captured_conditions(arrays, s, spec)
                u = arrays[f"input/{inputs['u']}"]
                v = arrays[f"input/{inputs['v']}"]
                nu_t = (
                    None
                    if inputs["nu_t"] is None
                    else arrays[f"input/{inputs['nu_t']}"]
                )
                core.set_interval(conditions, u, v, None, nu_t, per_class)
                device.set_interval(conditions, u, v, None, nu_t, per_class)
                interval_key = key
                intervals += 1
                dt_now = None
            if call["dt"] != dt_now:
                dt = unhexed(call["dt"])
                core.set_step(dt)
                device.set_step(dt)
                dt_now = call["dt"]
            c = fields[k]
            a = stepped(core, k, c)
            b_record: dict[str, object] | None = None
            b_breach = None
            try:
                (record,) = device.advance(k, 1)
                b_record = record_of(record)
            except _cfdcore.ConservationBreach as breach:
                b_breach = [breach.size_class, bits(breach.leftover)]
            except ValueError as error:
                b_breach = ["refused", str(error)]
            b_field = device.field(k)
            b_budget = budget_record(device.budgets()[k])
            wrote = a["record"] is not None or a["breach"] is not None
            cell = first_difference(a["field"], b_field) if wrote else None
            row = {
                "step": call["step"],
                "class": k,
                "solver": s,
                "sweeps": None if a["record"] is None else a["record"]["sweeps"],
                "converged": None if a["record"] is None else a["record"]["converged"],
                "field_first_difference": cell,
                "record_equal": a["record"] == b_record,
                "budget_equal": a["budgets"][k] == b_budget,
                "breach_equal": (a["breach"] is None) == (b_breach is None),
                "core_equals_reference": digest(a["field"]) == call["out"],
            }
            rows.append(row)
            if first_difference_at is None and (
                cell is not None
                or not row["record_equal"]
                or not row["budget_equal"]
                or not row["breach_equal"]
            ):
                first_difference_at = {
                    "step": call["step"],
                    "class": k,
                    "cell": cell,
                    "record": [a["record"], b_record],
                    "budget": [a["budgets"][k], b_budget],
                }
                print(name, "first difference", first_difference_at)
                break
            if wrote:
                fields[k] = a["field"]
        report[name] = {
            "steps": meta["steps"],
            "calls": len(rows),
            "intervals": intervals,
            "classes": sorted(fields),
            "shape": meta["shape"],
            "seconds": time.perf_counter() - started,
            "first_difference": first_difference_at,
            "rows": rows,
        }
        print(
            name,
            len(rows),
            "steps compared,",
            "no difference" if first_difference_at is None else "STOPPED",
        )
    (RESULTS / "chains.json").write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8"
    )


def class_sources(meta: dict[str, object], index: int, n: int) -> list[str | None]:
    """Each class's source digest on the interval that call `index` starts.

    A class's source is its first call's from this one on with the same solver
    and flow, or else its last call's before it on them: the reference hands a
    class's source to each of its steps, and the interval set on the solvers
    holds every class's at once.
    """
    calls = meta["calls"]
    call = calls[index]
    same = (
        call["solver"],
        call["inputs"]["u"],
        call["inputs"]["v"],
        call["inputs"]["nu_t"],
    )

    def on_interval(other: dict[str, object]) -> bool:
        inputs = other["inputs"]
        return (other["solver"], inputs["u"], inputs["v"], inputs["nu_t"]) == same

    out: list[str | None] = [None] * n
    for k in range(n):
        later = [c for c in calls[index:] if c["k"] == k and on_interval(c)]
        earlier = [c for c in calls[:index] if c["k"] == k and on_interval(c)]
        if later:
            out[k] = later[0]["inputs"]["sources"]
        elif earlier:
            out[k] = earlier[-1]["inputs"]["sources"]
    return out


# ---------------------------------------------------------------------------
# The timings


def frame(grid: str) -> dict[str, object]:
    """A grid's timing frame: the mesh, the last interval's inputs, the step, the last fields."""
    import h5py

    from src.mesh import Mesh

    spec = FRAMES[grid]
    source, name = spec["capture"]
    if source == "probe90":
        meta, arrays = load(name)
        config = probe90.scenario_config(name)
    else:
        meta, arrays = load_chain(name)
        path = Path(str(LATE160["config"]))
        config = SimConfig.from_dict(raw_config(path), path.parent)
    last = meta["calls"][-1]
    s = last["solver"]
    solver_spec = meta["solvers"][s]
    n = len(solver_spec["settling"])
    conditions = captured_conditions(arrays, s, solver_spec)
    if source == "probe90":
        u, v, nu_t, sources = interval_inputs(arrays, s, n)
    else:
        inputs = last["inputs"]
        u = arrays[f"input/{inputs['u']}"]
        v = arrays[f"input/{inputs['v']}"]
        nu_t = None if inputs["nu_t"] is None else arrays[f"input/{inputs['nu_t']}"]
        sources = [None] * n
    with h5py.File(spec["run"], "r") as stored:
        fields = [
            np.ascontiguousarray(stored[f"transport/C_{k}"][-1], dtype=np.float64)
            for k in range(n)
        ]
    return {
        "mesh": Mesh(config),
        "spec": solver_spec,
        "conditions": conditions,
        "u": u,
        "v": v,
        "nu_t": nu_t,
        "sources": sources,
        "dt": unhexed(last["dt"]),
        "fields": fields,
        "classes": n,
        "run": str(Path(str(spec["run"])).relative_to(ROOT)),
    }


def set_up(solver: object, f: dict[str, object]) -> None:
    """A frame's interval and step set on a solver."""
    solver.set_interval(f["conditions"], f["u"], f["v"], None, f["nu_t"], f["sources"])
    solver.set_step(f["dt"])


def busy(device: object, seconds: float) -> int:
    """The device held busy for `seconds`: class 0's step replayed; the replays made."""
    end = time.perf_counter() + seconds
    count = 0
    while time.perf_counter() < end:
        device.timed_steps(0, 20)
        count += 20
    return count


# The per-iteration timing's two caps (the stop out of reach), its replays per
# measurement and rounds; the step timings' rounds and steps per round.
CAPS = (10, 40)
REPLAYS = 20
ROUNDS = 9
STEPS = 11
CHUNK = 32
# The flux kernel's calls per direction in the CPU timing.
FLUX_CALLS = 500


def per_iteration(f: dict[str, object]) -> dict[str, object]:
    """The device's seconds per Jacobi iteration of each form, by two caps."""
    solvers = {}
    for form in FORMS:
        for cap in CAPS:
            _, device = both_solvers(
                f["mesh"], f["spec"], form=form, max_sweeps=cap, tol=0.0
            )
            set_up(device, f)
            device.load(0, f["fields"][0])
            solvers[(form, cap)] = device
    for device in solvers.values():
        busy(device, 0.3)
    order = list(solvers)
    times: dict[str, list[float]] = {f"{form}/{cap}": [] for form, cap in order}
    sweeps = {}
    for r in range(ROUNDS):
        rotated = order[r % len(order) :] + order[: r % len(order)]
        for form, cap in rotated:
            device = solvers[(form, cap)]
            seconds = device.timed_steps(0, REPLAYS)
            times[f"{form}/{cap}"].append(seconds / REPLAYS)
    for form, cap in order:
        out = np.empty_like(f["fields"][0])
        record = solvers[(form, cap)].step(0, f["fields"][0], out)
        sweeps[f"{form}/{cap}"] = int(record.sweeps)
    result = {"caps": list(CAPS), "replays": REPLAYS, "times": times, "sweeps": sweeps}
    for form in FORMS:
        low = statistics.median(times[f"{form}/{CAPS[0]}"])
        high = statistics.median(times[f"{form}/{CAPS[1]}"])
        result[f"{form}_per_iteration_s"] = (high - low) / (
            sweeps[f"{form}/{CAPS[1]}"] - sweeps[f"{form}/{CAPS[0]}"]
        )
        result[f"{form}_nodes"] = solvers[(form, CAPS[0])].nodes(0)
    return result


def steps_timed(f: dict[str, object]) -> dict[str, object]:
    """Each class's step as the host sees it: the CPU core's, the device's of each form, rounds rotated."""
    core, _ = both_solvers(f["mesh"], f["spec"])
    set_up(core, f)
    devices = {}
    for form in FORMS:
        _, device = both_solvers(f["mesh"], f["spec"], form=form, chunk=CHUNK)
        set_up(device, f)
        devices[form] = device
    n = f["classes"]
    budgets = core.budgets()
    rows = []
    for k in range(n):
        c = f["fields"][k]
        out = np.empty_like(c)
        # The ways give the same step on this frame: checked before it is timed.
        want = core.step(k, c, out)
        for device in devices.values():
            device.restore_budgets(budgets)
            device.load(k, c)
            got_out = np.empty_like(c)
            got = device.step(k, c, got_out)
            if not same_bits(out, got_out) or got.sweeps != want.sweeps:
                raise SystemExit(f"class {k}: the device's step is not the CPU core's")
            device.load(k, c)
        core.restore_budgets(budgets)
        ways = ["core", *FORMS]
        times: dict[str, list[float]] = {w: [] for w in ways}

        for device in devices.values():
            busy(device, 1.0)
        for r in range(ROUNDS):
            rotated = ways[r % len(ways) :] + ways[: r % len(ways)]
            for way in rotated:
                for _ in range(STEPS):
                    started = time.perf_counter()
                    if way == "core":
                        core.step(k, c, out)
                    else:
                        devices[way].step_resident(k)
                    times[way].append(time.perf_counter() - started)
            core.restore_budgets(budgets)
            for device in devices.values():
                device.restore_budgets(budgets)
        # The chunk: CHUNK steps in place with one wait, beside.
        chunk = {}
        for form, device in devices.items():
            device.load(k, c)
            started = time.perf_counter()
            device.advance(k, CHUNK)
            chunk[form] = (time.perf_counter() - started) / CHUNK
            device.load(k, c)
            device.restore_budgets(budgets)
        row = {
            "class": k,
            "sweeps": int(want.sweeps),
            "times": times,
            "median_s": {w: statistics.median(times[w]) for w in ways},
            "chunk_per_step_s": chunk,
        }
        rows.append(row)
        print(
            f["run"],
            k,
            want.sweeps,
            " ".join(f"{w} {row['median_s'][w] * 1e6:.1f} us" for w in ways),
        )
    return {"rows": rows, "nodes": {form: devices[form].nodes(0) for form in FORMS}}


def timing(run_number: int) -> None:
    """One process's timings on the three grids."""
    import _cfdcore

    record: dict[str, object] = {
        "run": run_number,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "module": str(_cfdcore.__file__),
        "device": _cfdcore.cuda_device(),
        "platform": platform.platform(),
        "windows_before": windows_load(),
        "grids": {},
    }
    for grid in FRAMES:
        f = frame(grid)
        record["grids"][grid] = {
            "frame": f["run"],
            "dt": hexed(f["dt"]),
            "per_iteration": per_iteration(f),
            "steps": steps_timed(f),
        }
    record["windows_after"] = windows_load()
    record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (RESULTS / f"timing_{run_number}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )


def cpu(which: str, run_number: int) -> None:
    """The CPU core's class step on the 320x120 frame, every class, by the module on the path."""
    import _cfdcore

    f = frame("320x120")
    args = solver_arguments(f["mesh"], f["spec"])
    core = _cfdcore.TransportSolver2(*args)
    set_up(core, f)
    budgets = core.budgets()
    rows = []
    fingerprint = hashlib.sha256()
    for k in range(f["classes"]):
        c = f["fields"][k]
        out = np.empty_like(c)
        record = core.step(k, c, out)
        fingerprint.update(out.tobytes())
        for _ in range(5):
            core.step(k, c, out)
        times = []
        for _ in range(ROUNDS * STEPS):
            started = time.perf_counter()
            core.step(k, c, out)
            times.append(time.perf_counter() - started)
        core.restore_budgets(budgets)
        rows.append(
            {
                "class": k,
                "sweeps": int(record.sweeps),
                "median_s": statistics.median(times),
            }
        )
    # The limited QUICK flux alone, the kernel the shared expressions changed
    # most: class 0's field (SOLID cells at zero) and fluxes, each direction.
    from src.mesh import SOLID

    flux_rows = []
    c = np.where(f["mesh"].cell_type == SOLID, 0.0, f["fields"][0])
    for d, name in ((0, "inflow_u"), (1, "inflow_v")):
        volume_flux = core.interval_quantity("volume_flux", 0, d)
        inflow = np.ascontiguousarray(
            getattr(f["conditions"][0], name), dtype=np.float64
        )
        out = np.empty_like(volume_flux)
        _cfdcore.advective_flux(args[0], d, c, volume_flux, inflow, False, out)
        fingerprint.update(out.tobytes())
        times = []
        for _ in range(FLUX_CALLS):
            started = time.perf_counter()
            _cfdcore.advective_flux(args[0], d, c, volume_flux, inflow, False, out)
            times.append(time.perf_counter() - started)
        flux_rows.append({"direction": d, "median_s": statistics.median(times)})
    record = {
        "which": which,
        "run": run_number,
        "module": str(_cfdcore.__file__),
        "fields_sha256": fingerprint.hexdigest(),
        "rows": rows,
        "flux": flux_rows,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_path = RESULTS / "cpu" / f"{which}_{run_number}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(
        which,
        run_number,
        [round(r["median_s"] * 1e3, 3) for r in rows],
        [round(r["median_s"] * 1e6, 1) for r in flux_rows],
    )


def main(argv: list[str] | None = None) -> int:
    """Run one of the probe's commands."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command", choices=["replay", "capture", "chains", "timing", "cpu"]
    )
    parser.add_argument("name", nargs="?")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--which", default="head")
    args = parser.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.command == "replay":
        replay()
    elif args.command == "capture":
        capture(args.name)
    elif args.command == "chains":
        chains()
    elif args.command == "timing":
        timing(args.run)
    else:
        cpu(args.which, args.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())

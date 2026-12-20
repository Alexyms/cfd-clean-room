"""The steady solve on the device against the CPU core's (prompt 105, ADR-018 C and K, 7).

A ``CoreSolver`` under ``solver.backend: cuda`` (whose outer iteration is a
``_cfdcore.DeviceFlow2``, resident on the device) against the same solver under
``core`` (a ``_cfdcore.Flow2``), built from the same configuration but its
backend, every outer iteration's record, every checkpoint, callback, log line,
failure and final field bit for bit: outer iterations warm-started from a planted
state on prompt 87's meshes, the cavity and a small room with outlets on every
edge, laminar, under a fixed eddy viscosity and coupled; whole solves to their
stop (with the multigrid each outer iteration two launches, the CPU core's
eigensolver forming the coarsest pseudo-inverse between them); ``test_core_flow.py``'s planted
failures (condition (e)'s scale, the eddy, effective and wall viscosities, the
faces, k and eps not positive); a resume from a checkpoint; a capped correction
under the velocity step. Then the device's rule fed planted calls against the CPU
core's ``StoppingRule2`` (each of (a) to (e) failing alone, (e) on and off, the
window filling and full, steps that are zero, infinite or NaN, condition (e)'s
scale refused), its median against ``viscosity_scale`` (odd and even counts, ties,
a NaN in a FLUID cell and in a SOLID one) and its imbalance summary against
``imbalance_summary``. The CPU core is the device's reference of first resort; its
own parity with the NumPy reference is ``test_core_flow.py``'s.

"Equal" is the 64 bits equal, or both values NaNs (ADR-018 C).

The module is skipped where ``_cfdcore`` is not built (an error under
``CFD_CORE_REQUIRED=1``) and where it was built without ``CFD_CORE_CUDA`` or
finds no device (a failure under ``CFD_REQUIRE_CUDA=1``).
"""

import copy
import math
import os
from collections.abc import Callable

import numpy as np
import pytest

from src import core_backend
from src.boundary_staggered import StaggeredBoundary
from src.config import SimConfig
from src.core_backend import CoreSolver
from src.mesh import SOLID, Mesh
from src.solver_staggered import SteadyCheckpoint

if os.environ.get("CFD_CORE_REQUIRED") == "1":
    import _cfdcore
else:
    _cfdcore = pytest.importorskip(
        "_cfdcore",
        reason=(
            "the compiled core is not built: "
            "pip install --no-build-isolation ./core under WSL2 (ADR-017 A)"
        ),
    )


def _device_reason() -> str | None:
    """Why the device's solve cannot run here, or None when it can."""
    query = getattr(_cfdcore, "cuda_device", None)
    device = query() if query is not None else {"built": False, "available": False}
    if not device["built"]:
        return "_cfdcore was built without CFD_CORE_CUDA"
    if not device["available"]:
        return f"no CUDA device: {device.get('reason', '')}"
    return None


_REASON = _device_reason()
if _REASON is not None:
    if os.environ.get("CFD_REQUIRE_CUDA") == "1":
        pytest.fail(f"CFD_REQUIRE_CUDA=1 and {_REASON}", pytrace=False)
    pytest.skip(_REASON, allow_module_level=True)

# The CPU core's parity helpers, after the skips above: they need the core.
from tests.test_core_flow import (  # noqa: E402 -- after the module's skips
    CASES,
    OUTER_CASES,
    PLANTED,
    ROOM,
    _eddy_viscosity,
    _planted,
    _planted_outcome,
    _raw,
    _rng,
    _solve_raw,
)

pytestmark = [pytest.mark.parity, pytest.mark.integration, pytest.mark.cuda]


def _bits(a: object) -> np.ndarray:
    """The values' bits, every NaN one NaN's (ADR-018 C)."""
    x = np.array(a, dtype=np.float64, copy=True).reshape(-1)
    x[np.isnan(x)] = np.nan
    return x.view(np.uint64)


def _with(raw: dict, backend: str) -> dict:
    """The configuration with its backend."""
    out = copy.deepcopy(raw)
    out.setdefault("solver", {})["backend"] = backend
    return out


def _configured(raw: dict) -> tuple[Mesh, SimConfig]:
    config = SimConfig.from_dict(raw, "configs")
    return Mesh(config), config


def _core_solver(raw: dict) -> CoreSolver:
    mesh, config = _configured(raw)
    return CoreSolver(mesh, config, StaggeredBoundary(mesh, config))


def _outcome(solver: CoreSolver) -> dict[str, object]:
    """What a solve leaves, every float by its bits."""
    out: dict[str, object] = {
        "history": _bits(solver.residual_history).tolist(),
        "readings": {k: _bits(v).tolist() for k, v in solver.rule_readings.items()},
        "converged": solver.converged,
        "stop_reason": solver.stop_reason,
        "cap_hits": solver.pressure_cap_hits,
        "last_pressure_iterations": solver.last_pressure_iterations,
        "calls": solver.core_calls,
    }
    state = solver.flow_state
    if state is not None:
        out["outer"] = state.outer
        for name in ("u", "v", "p", "k", "eps", "nu_t"):
            value = getattr(state, name)
            out[name] = None if value is None else _bits(value).tolist()
    checkpoint = solver.steady_checkpoint
    if checkpoint is not None:
        out["window"] = (
            _bits(checkpoint.velocity_steps).tolist(),
            _bits(checkpoint.viscosity_steps).tolist(),
        )
    return out


def _both(
    raw: dict, run: Callable[[CoreSolver], None]
) -> tuple[dict[str, object], dict[str, object], CoreSolver]:
    """The same solve under core and under cuda."""
    out = []
    solvers = []
    for backend in ("core", "cuda"):
        solver = _core_solver(_with(raw, backend))
        with np.errstate(all="ignore"):
            run(solver)
        out.append(_outcome(solver))
        solvers.append(solver)
    return out[0], out[1], solvers[1]


@pytest.mark.parametrize(("name", "mode"), OUTER_CASES)
def test_outer_iterations_equal_the_cpu_cores(name: str, mode: str) -> None:
    """Eight outer iterations warm-started from a planted state, every record and field."""
    rng = _rng("device outer", name, mode)
    initial = _planted(name, mode, rng)
    raw = _raw(name, mode, max_simple_iter=8)
    extra: dict[str, object] = {"initial": initial}
    if mode == "fixed":
        mesh, _ = _configured(raw)
        extra["eddy_viscosity"] = _eddy_viscosity(mesh, rng)
    core, cuda, solver = _both(raw, lambda s: s.solve_steady(**extra))
    assert core == cuda
    assert solver.core_seconds["device"] > 0.0


@pytest.mark.parametrize(("name", "mode"), [*CASES, ("80x30", "coupled")])
def test_whole_solves_equal_the_cpu_cores(name: str, mode: str) -> None:
    """From rest to the stop, the coarsest pseudo-inverse the host's."""
    raw = _solve_raw(name, mode)
    core, cuda, solver = _both(raw, lambda s: s.solve_steady())
    assert core == cuda
    assert core["converged"]
    assert solver._modules.device is not None
    # The corrector the solve ran on has a coarsest level exactly where the
    # preconditioner is the multigrid (test 105 S5): the bits do not tell which
    # graphs ran, so this does.
    multigrid = (
        _configured(copy.deepcopy(raw))[1].pressure_preconditioner == "multigrid"
    )
    assert solver._modules.device.corrector.has_coarsest is multigrid
    assert solver.device_flow is not None


@pytest.mark.parametrize(
    "called_back", [False, True], ids=["checkpoints", "on-iteration"]
)
@pytest.mark.parametrize(
    ("mode", "keys", "start", "cfl", "error", "message", "extra"), PLANTED
)
def test_a_failure_the_device_reaches_is_the_cpu_cores(
    caplog: pytest.LogCaptureFixture,
    mode: str,
    keys: dict,
    start: Callable[[Mesh], dict[str, object]],
    cfl: float | None,
    error: type[Exception],
    message: str,
    extra: object,
    called_back: bool,
) -> None:
    """The same exception, records, checkpoints, callbacks and log lines."""
    raw = _raw(
        ROOM,
        mode,
        **{
            "pressure_preconditioner": "jacobi",
            "max_simple_iter": 6,
            "checkpoint_interval": 3,
            **keys,
        },
    )
    if cfl is not None:
        raw["turbulence"]["cfl_number"] = 0.5
    core, cuda = (
        _planted_outcome(
            CoreSolver, _with(raw, backend), start, cfl, caplog, called_back=called_back
        )
        for backend in ("core", "cuda")
    )
    assert core["error"] is not None and core["error"][0] == error.__name__
    assert cuda == core


@pytest.mark.parametrize(("name", "mode"), CASES)
def test_a_device_solve_resumed_from_its_checkpoint_is_the_uninterrupted_one(
    name: str, mode: str
) -> None:
    """Interrupted at a checkpoint and resumed on the device: the uninterrupted solve."""
    raw = _with(_solve_raw(name, mode, checkpoint_interval=150), "cuda")
    kept: list[SteadyCheckpoint] = []
    whole = _core_solver(raw)
    whole.solve_steady(on_checkpoint=kept.append)
    assert whole.converged and len(kept) >= 2
    # Where the checkpoints fall, as the CPU core's resume test asserts.
    assert [c.state.outer for c in kept] == [150 * (i + 1) for i in range(len(kept))]
    for checkpoint in (kept[0], kept[-1]):
        resumed = _core_solver(raw)
        resumed.solve_steady(resume=checkpoint, on_checkpoint=lambda _c: None)
        a, b = _outcome(resumed), _outcome(whole)
        offset = checkpoint.state.outer
        assert a["history"] == b["history"]
        for key in (
            "u",
            "v",
            "p",
            "k",
            "eps",
            "nu_t",
            "outer",
            "window",
            "stop_reason",
        ):
            assert a.get(key) == b.get(key), key
        assert {k: v for k, v in a["readings"].items()} == {
            k: v[offset:] for k, v in b["readings"].items()
        }


def test_a_capped_correction_does_not_stop_the_velocity_step() -> None:
    """The velocity step's bound with every correction at its cap, as the CPU core's."""
    raw = _raw(
        "cavity",
        "laminar",
        max_simple_iter=40,
        max_pressure_iter=2,
        stopping_rule="velocity_step",
        convergence_tol=1e3,
    )
    core, cuda, _ = _both(raw, lambda s: s.solve_steady())
    assert core == cuda
    assert core["cap_hits"] > 0 and not core["converged"]


def _checkpoint_values(checkpoint: SteadyCheckpoint) -> dict[str, object]:
    """A checkpoint's count, fields, window, history and cap hits, floats by their bits."""
    state = checkpoint.state
    out: dict[str, object] = {
        "outer": state.outer,
        "cap_hits": checkpoint.pressure_cap_hits,
        "history": _bits(checkpoint.residual_history).tolist(),
        "window": (
            _bits(checkpoint.velocity_steps).tolist(),
            _bits(checkpoint.viscosity_steps).tolist(),
        ),
    }
    for name in ("u", "v", "p", "k", "eps", "nu_t"):
        value = getattr(state, name)
        out[name] = None if value is None else _bits(value).tolist()
    return out


@pytest.mark.parametrize(("name", "mode"), CASES)
def test_a_device_solves_checkpoints_are_the_cpu_cores_by_value(
    name: str, mode: str
) -> None:
    """Every periodic checkpoint of a solve from rest equals the CPU core's (test 105 S1).

    Each checkpoint's outer iteration, fields, window, residual history and cap
    hits. Defects caught: a checkpoint taken an outer iteration late or early
    under cuda alone, its count and fields consistent with each other; a
    checkpoint's fields read before or after the iteration it names.
    """
    raw = _solve_raw(name, mode, checkpoint_interval=150)
    kept: dict[str, list[SteadyCheckpoint]] = {}
    for backend in ("core", "cuda"):
        kept[backend] = []
        solver = _core_solver(_with(raw, backend))
        solver.solve_steady(on_checkpoint=kept[backend].append)
        assert solver.converged
    assert len(kept["core"]) >= 2
    assert [_checkpoint_values(c) for c in kept["cuda"]] == [
        _checkpoint_values(c) for c in kept["core"]
    ]


def _lowered_capacity(
    monkeypatch: pytest.MonkeyPatch, capacity: int
) -> list["_cfdcore.DeviceFlow2"]:
    """Every DeviceFlow2 the backend builds holds CAPACITY outer iterations a launch."""
    made: list[_cfdcore.DeviceFlow2] = []
    original = core_backend.flow_solver

    def lowered(*args: object, **keys: object) -> object:
        flow = original(*args, **keys)
        if isinstance(flow, _cfdcore.DeviceFlow2):
            flow.chunk_capacity = capacity
            made.append(flow)
        return flow

    monkeypatch.setattr(core_backend, "flow_solver", lowered)
    return made


@pytest.mark.parametrize("capacity", [1, 7])
@pytest.mark.parametrize(("name", "mode"), CASES)
def test_a_chunk_over_several_launches_is_the_cpu_cores(
    name: str, mode: str, capacity: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chunk longer than one launch holds, whole and to each checkpoint (test 105 S2).

    The product's launch holds 2,048 outer iterations, more than any test's solve
    takes, so the capacity is lowered: every chunk is then several launches, the
    last one short, and their records are joined in order. Defects caught: a
    launch's records written over the previous launch's; the iteration count or a
    failure's iteration taken from the last launch alone.
    """
    made = _lowered_capacity(monkeypatch, capacity)
    raw = _solve_raw(name, mode, checkpoint_interval=150)
    kept: dict[str, list[SteadyCheckpoint]] = {"core": [], "cuda": []}
    outcomes = {}
    for backend in ("core", "cuda"):
        solver = _core_solver(_with(raw, backend))
        solver.solve_steady(on_checkpoint=kept[backend].append)
        outcomes[backend] = _outcome(solver)
    assert made and all(flow.chunk_capacity == capacity for flow in made)
    assert outcomes["cuda"] == outcomes["core"]
    assert outcomes["core"]["converged"] and outcomes["core"]["outer"] > 150
    assert [_checkpoint_values(c) for c in kept["cuda"]] == [
        _checkpoint_values(c) for c in kept["core"]
    ]
    # One chunk to the cap, with no callback.
    core, cuda, solver = _both(_solve_raw(name, mode), lambda s: s.solve_steady())
    assert cuda == core
    assert solver.core_calls == 1


def test_a_launchs_capacity_is_refused_outside_its_range() -> None:
    """The capacity is 2048 when built and takes 1 to 2048."""
    flow, _ = _device_flow("cavity", "laminar", ("velocity_step", 1e-6))
    assert flow.chunk_capacity == 2048
    for wrong in (0, 2049):
        with pytest.raises(ValueError, match="from 1 to 2048"):
            flow.chunk_capacity = wrong
    assert flow.chunk_capacity == 2048


def _chunk_values(chunk: dict) -> dict[str, object]:
    """A chunk's records but its seconds, floats by their bits."""
    out: dict[str, object] = {}
    for key, value in chunk.items():
        if key == "stage_seconds":
            continue
        if isinstance(value, np.ndarray) and value.dtype == np.float64:
            out[key] = _bits(value).tolist()
        elif isinstance(value, np.ndarray):
            out[key] = value.tolist()
        else:
            out[key] = value
    return out


@pytest.mark.parametrize(("name", "mode"), CASES)
def test_a_second_start_on_one_device_solver_is_a_fresh_cpu_solve(
    name: str, mode: str
) -> None:
    """Begun again from its converged fields, the device's solver starts afresh (test 105 S3).

    The device's solver that has just converged is given its converged fields
    (``flow_state``) and solved again; a fresh CPU core's solver given the same
    fields is the reference. The rule must start with an empty window: begun from
    a converged state, a window kept from the first solve stops the second at
    once, where a fresh rule refills its window first. Defects caught: the window,
    the rule's counts or the cell centres kept from the first solve.
    """
    raw = _solve_raw(name, mode)
    cuda = _core_solver(_with(raw, "cuda"))
    core = _core_solver(_with(raw, "core"))
    for solver in (cuda, core):
        solver.solve_steady()
        assert solver.converged
    state = core.flow_state
    assert state is not None and cuda.device_flow is not None
    fresh = core_backend.flow_solver(
        core._modules,
        core._config,
        core._boundary,
        core.reference_velocity,
        core.flux_scale,
    )
    assert isinstance(fresh, _cfdcore.Flow2)
    fields = [np.array(a) for a in (state.u, state.v, state.p)]
    if state.k is not None:
        fields += [np.array(a) for a in (state.k, state.eps, state.nu_t)]
    chunks = []
    for flow in (fresh, cuda.device_flow):
        flow.flow_state(*fields)
        chunk = flow.solve_steady(core._max_simple_iter, 0)
        chunks.append((_chunk_values(chunk), _chunk_values(flow.flow_fields())))
    assert chunks[1] == chunks[0]
    # A fresh rule refills its window before it can stop.
    assert chunks[0][0]["outer"] > 1


def test_a_turbulence_solve_that_falls_back_without_failing_is_the_cpu_cores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each outer iteration's fallback counts and convergence flag (review 105 S4).

    The implicit solves are capped at two conjugate gradient iterations, so the
    k and eps solves fall back to Jacobi in outer iterations that do not fail. The
    flow solve forms these columns a second time from the model's words, apart
    from the model step's own result; they reach the run as the two log warnings.
    Defects caught: a fallback counted for the wrong variable; a fallback's
    convergence read from the conjugate gradients' flag.
    """
    seen: dict[str, list[tuple[int, int, bool]]] = {}
    original = CoreSolver._warn_of_the_step

    def watched(
        self: CoreSolver, k_fallbacks: int, eps_fallbacks: int, converged: bool
    ) -> None:
        seen[self._config.backend].append((k_fallbacks, eps_fallbacks, converged))
        original(self, k_fallbacks, eps_fallbacks, converged)

    monkeypatch.setattr(CoreSolver, "_warn_of_the_step", watched)
    raw = _solve_raw(ROOM, "coupled", max_simple_iter=30)
    raw["turbulence"]["max_iter"] = 2
    for backend in ("core", "cuda"):
        seen[backend] = []
    core, cuda, _ = _both(raw, lambda s: s.solve_steady())
    assert core == cuda
    assert seen["cuda"] == seen["core"]
    assert len(seen["core"]) == 30
    assert any(k or e for k, e, _c in seen["core"])


def test_the_corrector_refuses_another_shape_once_a_flow_solve_is_built_on_it() -> None:
    """The flow solve's graph holds the shape it was built with (review 105 S8 (a)).

    Before a DeviceFlow2 is built on it the corrector takes another V-cycle
    block; after, another block is refused and the same one is taken.
    """
    raw = _with(_solve_raw("cavity", "laminar"), "cuda")
    solver = _core_solver(raw)
    corrector = solver._modules.device.corrector
    block = corrector.block_cells
    corrector.block_cells = block + 1
    corrector.block_cells = block
    flow, solver = _device_flow("cavity", "laminar", ("velocity_step", 1e-6))
    corrector = solver._modules.device.corrector
    with pytest.raises(ValueError, match="fixed once a flow solve is built"):
        corrector.block_cells = corrector.block_cells + 1
    corrector.block_cells = block
    assert corrector.block_cells == block
    assert flow.chunk_capacity == 2048


# ---- The rule, the median and the imbalance on planted inputs ------------------


# The shelf room with a shelf one row taller: every other room here has an even count
# of live cells, so this one gives the median its odd form (rule version 6 reads the
# live cells, and SOLID is the only type it leaves out).
ODD_SHELF = "80x30-vents-shelf-odd"


def _case_raw(name: str, mode: str) -> dict:
    """A room's configuration, the odd shelf room among them."""
    if name != ODD_SHELF:
        return _solve_raw(name, mode)
    raw = _solve_raw("80x30-vents-shelf", mode)
    raw["obstacles"][-1] = {**raw["obstacles"][-1], "y_end": 1.9}
    return raw


def _device_flow(
    name: str, mode: str, rule: tuple
) -> tuple["_cfdcore.DeviceFlow2", CoreSolver]:
    """A DeviceFlow2 on a room's device modules with the rule given."""
    solver = _core_solver(_with(_case_raw(name, mode), "cuda"))
    modules = solver._modules
    device = modules.device
    assert device is not None
    config = solver._config
    spec = config.turbulence
    flow = _cfdcore.DeviceFlow2(
        modules.grid,
        device.predictor,
        device.corrector,
        modules.outlets,
        device.model,
        device.walls,
        config.mu,
        config.rho,
        config.mu / config.rho,
        1.0 if spec is None else spec.alpha_turbulence,
        1.0,
        rule,
        None,
    )
    return flow, solver


def _geometric(rate: float, n: int, first: float = 1e-3) -> list[float]:
    return [first * rate**k for k in range(n)]


# The hold the planted calls are judged under: more than one, so that the count is
# carried from call to call on the device as the CPU core carries it (prompt 121).
HOLD = 3
# A call whose solves met their stops, and the two that did not (rule version 6).
FREE, CAPPED, UNCONVERGED = (False, True), (True, True), (False, False)


def _calls(on: bool) -> list[tuple]:
    """Planted rule calls: windows filling, each condition failing alone, odd steps.

    Each call ends with (capped, converged): every condition holding for HOLD
    calls in a row, then a capped call and an unconverged one inside a run of
    passing calls, each of which starts the hold again.
    """
    passing = (1e-10, 1e-7, -5e-10)
    calls: list[tuple] = []
    for step in _geometric(0.5, 9):
        calls.append((step, 0.5 * step, 1.0e-3, *passing, *FREE))
    # (b), (c) and (d) failing alone, (d) by a negative signed sum.
    for found in ((1e-3, 1e-7, 0.0), (1e-10, 1.0, 0.0), (1e-10, 1e-7, -1e-3), passing):
        calls.append((1e-12, 1e-13, 1.0e-3, *found, *FREE))
    # The solves' gates inside the hold: a capped call, then an unconverged one.
    for step, gate in zip(
        _geometric(0.5, 6, 1e-13),
        (FREE, CAPPED, FREE, FREE, UNCONVERGED, FREE),
        strict=True,
    ):
        calls.append((step, 0.5 * step, 1.0e-3, *passing, *gate))
    # A zero, an infinite and a NaN step within the window, then decay again; the
    # zero is an exact fixed point (rule version 6).
    for odd in (0.0, math.inf, math.nan, -1.0):
        calls.append((odd, 1e-9, 1.0e-3, *passing, *FREE))
    for step in _geometric(0.3, 8, 1e-8):
        calls.append((step, 2.0 * step, 1.0e-3, *passing, *FREE))
    # (e) failing alone: its step does not decay.
    for _ in range(6):
        calls.append((1e-14, 1.0, 1.0e-3, *passing, *FREE))
    if on:
        # Condition (e)'s scale refused: zero, then not finite.
        calls.append((1e-14, 1e-14, 0.0, *passing, *FREE))
        calls.append((1e-14, 1e-14, math.nan, *passing, *FREE))
    return calls


@pytest.mark.parametrize(
    ("name", "mode", "on"), [("cavity", "laminar", False), (ROOM, "coupled", True)]
)
def test_the_rule_on_planted_calls_equals_the_cpu_cores(
    name: str, mode: str, on: bool
) -> None:
    """Every reading, verdict and window of each call, condition (e) on and off.

    The window is compared after every call (test 105 S4): after the NaN step it
    holds the NaN where the CPU core's does, so the velocity step's maximum takes
    the CPU core's operand order (Python's ``max(du, dv)``), which a NaN shows.
    """
    window = 5
    keys = (window, 3, 4, 0.7, 2.0, 1e-6, 1e-9)
    flow, _ = _device_flow(name, mode, ("error_estimate", *keys, HOLD))
    got = []
    windows = []
    for call in _calls(on):
        got.extend(flow.rule_calls([call]))
        windows.append(tuple(_bits(w).tolist() for w in flow.window()))
    assert flow.rule_version == (4 if on else 3)
    rule = _cfdcore.StoppingRule2(*keys, viscosity_condition=on, hold=HOLD)
    expected = []
    expected_windows = []
    for step, viscosity, scale, *rest in _calls(on):
        found, (capped, converged) = rest[:3], rest[3:]
        if on and not (math.isfinite(scale) and scale > 0.0):
            expected.append((None, None, None, True, False, False))
            expected_windows.append(tuple(_bits(w).tolist() for w in rule.window()))
            continue
        asked = []

        def summary(found: list = found, asked: list = asked) -> object:
            asked.append(True)
            return type(
                "Found",
                (),
                dict(zip(("worst", "absolute_sum", "signed_sum"), found, strict=True)),
            )()

        accepted = rule.update(
            step,
            summary,
            viscosity if on else None,
            scale if on else None,
            pressure_capped=capped,
            solves_converged=converged,
        )
        estimate = rule.estimate_history[-1]
        ve = rule.viscosity_estimate_history[-1] if on else math.nan
        expected.append(
            (estimate, ve, scale if on else math.nan, False, bool(asked), accepted)
        )
        expected_windows.append(tuple(_bits(w).tolist() for w in rule.window()))
    assert windows == expected_windows
    assert any(
        np.isnan(np.array(w[0], dtype=np.uint64).view(np.float64)).any()
        for w in windows
    )
    assert len(got) == len(expected)
    seen = {"accepted": 0, "estimates": 0, "refused": 0}
    for g, e in zip(got, expected, strict=True):
        assert g[3] == e[3]
        if e[3]:
            seen["refused"] += 1
            continue
        assert _bits(g[:3]).tolist() == _bits(e[:3]).tolist()
        assert g[4:] == e[4:]
        seen["accepted"] += e[5]
        seen["estimates"] += e[4]
    assert seen["accepted"] > 0 and seen["estimates"] > seen["accepted"]
    assert seen["refused"] == (2 if on else 0)


def _fluid_and_solid(solver: CoreSolver) -> tuple[np.ndarray, np.ndarray]:
    """The cells (e)'s median reads, the live ones from rule version 6, and the SOLID ones."""
    types = solver._mesh.cell_type
    return types != SOLID, types == SOLID


MEDIAN_ROOMS = [
    ("cavity", "laminar"),
    (ROOM, "coupled"),
    ("80x30-vents-shelf", "coupled"),
    (ODD_SHELF, "coupled"),
]


@pytest.mark.parametrize(("name", "mode"), MEDIAN_ROOMS)
def test_the_median_equals_the_cpu_cores(name: str, mode: str) -> None:
    """Condition (e)'s scale on planted fields: decades, ties, zeros and NaNs."""
    flow, solver = _device_flow(name, mode, ("velocity_step", 1e-6))
    fluid, solid = _fluid_and_solid(solver)
    nu = solver._config.mu / solver._config.rho
    rng = _rng("median", name)
    shape = fluid.shape
    fields = [
        10.0 ** rng.uniform(-8.0, -2.0, shape),
        np.round(rng.uniform(0.0, 4.0, shape)) * 1e-4,
        np.zeros(shape),
        np.where(rng.random(shape) < 0.5, 0.0, -0.0),
    ]
    with_nan = fields[0].copy()
    with_nan[np.argwhere(fluid)[3][0], np.argwhere(fluid)[3][1]] = np.nan
    fields.append(with_nan)
    if solid.any():
        in_solid = fields[0].copy()
        j, i = np.argwhere(solid)[0]
        in_solid[j, i] = np.nan
        fields.append(in_solid)
    for field in fields:
        expected = _cfdcore.viscosity_scale(nu, field, fluid)
        got = flow.viscosity_scale(field)
        assert _bits(got).tolist() == _bits(expected).tolist()


def test_the_rooms_have_odd_and_even_live_counts() -> None:
    """The median's two forms are both read by the rooms above (its live cells)."""
    counts = set()
    for name, mode in MEDIAN_ROOMS:
        solver = _core_solver(_with(_case_raw(name, mode), "cuda"))
        counts.add(int(np.count_nonzero(solver._mesh.cell_type != SOLID)) % 2)
    assert counts == {0, 1}


@pytest.mark.parametrize(("name", "mode"), [("cavity", "laminar"), (ROOM, "coupled")])
def test_the_imbalance_summary_equals_the_cpu_cores(name: str, mode: str) -> None:
    """The mass imbalance's worst cell and its two sums on planted faces."""
    rule = ("error_estimate", 5, 3, 4, 0.7, 2.0, 1e-6, 1e-9, 1)
    flow, solver = _device_flow(name, mode, rule)
    rng = _rng("imbalance", name)
    ny, nx = solver._mesh.cell_type.shape
    for scale in (1.0, 1e-9, 1e200):
        u = rng.standard_normal((ny, nx + 1)) * scale
        v = rng.standard_normal((ny + 1, nx)) * scale
        imbalance = solver._modules.corrector.mass_imbalance(u, v)
        expected = _cfdcore.imbalance_summary(imbalance)
        got = flow.imbalance_summary(u, v)
        assert _bits(got).tolist() == _bits(expected).tolist()


def test_a_cuda_run_hands_its_flow_states_to_the_march_on_the_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """Every interval of a cuda run is set from the device's solve of its flow state.

    A fresh run solves its states on the device and keeps each solve; the march's
    interval copies the faces and the eddy viscosity from it on the device, and
    the device's march counts those intervals. A run that sets them from the
    host's arrays (the flow state crossed to the host between the solve and the
    march) hands over none.
    """
    from src.time_integration import run
    from tests.test_core_backend import PROVENANCE
    from tests.test_core_backend import _raw as short_run

    raw = short_run("cuda")
    raw["solver"].pop("checkpoint_interval")
    raw["solver"]["t_end"] = 6.0
    flows: list[object] = []
    marches: list[object] = []
    original = core_backend.set_interval

    def watched(core: object, *args: object) -> None:
        # (boundary, faces, eddy_viscosity, sources, plan, first, flow)
        flows.append(args[6] if len(args) > 6 else None)
        marches.append(core)
        original(core, *args)

    monkeypatch.setattr(core_backend, "set_interval", watched)
    run(SimConfig.from_dict(raw), tmp_path / "cuda.h5", provenance=PROVENANCE)
    assert flows and all(isinstance(f, _cfdcore.DeviceFlow2) for f in flows)
    assert marches[-1].handovers == len(flows)


def test_the_hand_over_refuses_a_flow_it_cannot_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """The device march's interval refuses a flow it cannot copy (review 105 S2).

    Each refusal on the interval a cuda run set: a flow that is no DeviceFlow2, a
    DeviceFlow2 on another grid, and a laminar DeviceFlow2 on the run's grid for a
    turbulent march, which has no eddy viscosity to copy (the source's faces of
    another length are refused before the copy, in the GoogleTests, since a flow
    on the grid has the grid's faces). After them the interval is taken from the
    run's own flow.
    """
    from src.time_integration import run
    from tests.test_core_backend import PROVENANCE
    from tests.test_core_backend import _raw as short_run

    raw = short_run("cuda")
    raw["solver"].pop("checkpoint_interval")
    raw["solver"]["t_end"] = 6.0
    calls: list[tuple] = []
    original = core_backend.set_interval

    def watched(core: object, *args: object) -> None:
        calls.append((core, args))
        original(core, *args)

    monkeypatch.setattr(core_backend, "set_interval", watched)
    run(SimConfig.from_dict(raw), tmp_path / "cuda.h5", provenance=PROVENANCE)
    core, args = calls[-1]
    assert isinstance(core, _cfdcore.DeviceMarch2) and args[1] is not None
    given = args[:6]

    with pytest.raises(TypeError, match="flow is a DeviceFlow2 or None"):
        original(core, *given, object())
    elsewhere, _ = _device_flow("cavity", "laminar", ("velocity_step", 1e-6))
    with pytest.raises(ValueError, match="the flow is on another grid"):
        original(core, *given, elsewhere)
    # The product room on the run's 80x30 grid, laminar: the same cells.
    solver = _core_solver(_with(_raw("80x30", "laminar"), "cuda"))
    laminar = core_backend.flow_solver(
        solver._modules,
        solver._config,
        solver._boundary,
        solver.reference_velocity,
        solver.flux_scale,
    )
    assert isinstance(laminar, _cfdcore.DeviceFlow2)
    with pytest.raises(ValueError, match="no eddy viscosity of the grid's cells"):
        original(core, *given, laminar)
    original(core, *given, args[6])


def test_device_flow2_refuses_what_flow2_refuses() -> None:
    """A fixed viscosity that is not finite, a window under the velocity step, shapes."""
    flow, solver = _device_flow("cavity", "laminar", ("velocity_step", 1e-6))
    ny, nx = solver._mesh.cell_type.shape
    with pytest.raises(ValueError, match="velocity_step"):
        flow.restore((1e-3,), (), 0)
    with pytest.raises(ValueError, match="exactly when the solve is coupled"):
        flow.flow_state(
            np.zeros((ny, nx + 1)),
            np.zeros((ny + 1, nx)),
            np.zeros((ny, nx)),
            np.ones((ny, nx)),
            np.ones((ny, nx)),
            np.ones((ny, nx)),
        )
    raw = _with(_solve_raw("cavity", "laminar"), "cuda")
    mesh, config = _configured(raw)
    fixed = CoreSolver(mesh, config, StaggeredBoundary(mesh, config))
    eddy = np.full(mesh.cell_type.shape, np.inf)
    with pytest.raises(ValueError, match=r"^eddy_viscosity must be finite"):
        fixed.solve_steady(eddy_viscosity=eddy)

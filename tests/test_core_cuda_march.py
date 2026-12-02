"""The march on the device against the CPU core's (prompt 102, ADR-018 C and K, 5).

``_cfdcore.DeviceMarch2`` and ``_cfdcore.March2`` are driven by the same
``time_integration.CoreRun`` through ``tests/test_core_march.py``'s planted
marches on the 80x30 product mesh (the dust release's onset, the door leak's
flow switches, the clean-out around its thresholds, held, to its last step and
decaying through its within-spec stretch): a run of each configuration under
``solver.backend: cuda`` builds the device's march, one under ``core`` the CPU
core's, and every output is compared bit for bit after every step, in batches
as the scenario runner asks, in chunks shorter than a call, restored from the
CPU core's state mid-interval, and at the stops (a breach in each class and
step of ``test_core_march.BREACHES``, a field that is not finite, a step above
the stable step), with the error, the steps before it and the run file. The CPU
core is the device's reference of first resort; its own parity with the NumPy
reference is ``test_core_march.py``'s.

The module is skipped where ``_cfdcore`` is not built (an error under
``CFD_CORE_REQUIRED=1``) and where it was built without ``CFD_CORE_CUDA`` or
finds no device (a failure under ``CFD_REQUIRE_CUDA=1``).
"""

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest

from src import core_backend
from src.mesh import SOLID, Mesh
from src.solver_transport import MassBudget
from src.time_integration import CoreRun
from tests.test_core_march import (
    BREACHES,
    MARCH_CASES,
    Case,
    Outcome,
    _bits,
    _capped,
    _case,
    _core_march,
    _core_march_with,
    _hand,
    _outcome,
    _same,
    _snapshot,
    _start,
    _world,
)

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
    """Why the device's march cannot run here, or None when it can."""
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

pytestmark = [pytest.mark.parity, pytest.mark.integration, pytest.mark.cuda]

# The graph's shapes, each the same bits.
SHAPES = [{"outer_while": outer} for outer in (True, False)]
# The nodes a step holds outside the solves' loop: the copy, three batches of a
# terms kernel, the leaves and their reader, and the step's other kernels.
NODES = 18


def _on_device(case: Case) -> Case:
    """The case under ``solver.backend: cuda``, whose CoreRun builds the device's march."""
    return dataclasses.replace(case, config=case.config.with_backend("cuda"))


def _under(tmp: Path, name: str) -> Path:
    """A directory of its own for a side's run files."""
    out = tmp / name
    out.mkdir(exist_ok=True)
    return out


@pytest.mark.parametrize("name", MARCH_CASES)
def test_the_device_march_equals_the_cores_after_every_step(
    name: str, tmp_path: Path
) -> None:
    """The device's march equals the CPU core's bit for bit after every step.

    The fields, every budget term, the arrival maps, the recovery fields, the
    readings, the channels and the means; the step count, the time and whether
    the hold stopped it at the end. The march is asked one step at a time, as
    the driver asks with an on_step.

    Defect caught: any output of the device's march off the CPU core's by a bit.
    """
    case = _case(name, tmp_path)
    core, core_state = _core_march(case, _under(tmp_path, "core"))
    device, state = _core_march(_on_device(case), _under(tmp_path, "cuda"))
    assert type(state.core._core) is _cfdcore.DeviceMarch2
    assert type(core_state.core._core) is _cfdcore.March2
    assert device.steps == core.steps
    for field in (
        "fields",
        "budgets",
        "maps",
        "recovery",
        "readings",
        "channels",
        "means",
    ):
        assert getattr(device, field) == getattr(core, field), field
    assert device.end == core.end
    assert state.core.free_area == core_state.core.free_area


@pytest.mark.parametrize("name", MARCH_CASES)
def test_the_device_march_in_batches_equals_the_cores(
    name: str, tmp_path: Path
) -> None:
    """In batches to the next frame, checkpoint or interval end, the march ends as the core's.

    No on_step and no field read per step, so each call is one launch of many
    steps, the readings returned for the monitor.
    """
    case = _case(name, tmp_path)
    driver = type("Batched", (CoreRun,), {"monitor_reads_fields": False})
    core, _ = _core_march_with(driver, case, _under(tmp_path, "core"))
    device, state = _core_march_with(driver, _on_device(case), _under(tmp_path, "cuda"))
    assert type(state.core) is _cfdcore.DeviceMarch2
    assert device.end == core.end


def _pair(case: Case, tmp: Path, chunk: int) -> tuple[CoreRun, CoreRun]:
    """The CPU core's run and the device's, the device's march made with `chunk`."""
    core = _world(case, _under(tmp, "core"), CoreRun, "pair")
    device = _world(_on_device(case), _under(tmp, "cuda"), CoreRun, "pair")
    assert isinstance(core, CoreRun) and isinstance(device, CoreRun)
    arguments = core_backend.march_arguments(
        device.config,
        device.mesh,
        device.cells,
        [onset for _, onset in device.events],
        None
        if device.tracker is None
        else core_backend.recovery_keys(
            device.config.class_thresholds("the test"),
            [
                float(device.manager.initial_fields()[k][device.live][0])
                for k in range(device.n_classes)
            ],
            device.config.scenario.hold_time,
        ),
    )
    device.core = _cfdcore.DeviceMarch2(**arguments, chunk=chunk)
    for state in (core, device):
        fields, budgets, step, t = _start(state, case)
        core_backend.restore_march(
            state.core, fields, budgets, step, t, state.arrival, state.tracker
        )
    return core, device


def _same_result(a: dict, b: dict) -> None:
    """Two march calls' dicts equal in every array's bits and every value."""
    assert set(a) == set(b)
    for key in a:
        if isinstance(a[key], np.ndarray):
            assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape, key
            assert a[key].tobytes() == b[key].tobytes(), key
        else:
            assert a[key] == b[key], key


@pytest.mark.parametrize("name", ["dust", "decay"])
def test_calls_longer_than_a_chunk_are_launched_a_chunk_at_a_time(
    name: str, tmp_path: Path
) -> None:
    """A call of more steps than the device's chunk equals the core's call.

    The device's march made with a chunk of 3 is asked for 7 steps, then for
    the rest: several launches each, the last one short, the call ending at the
    interval's end or the hold.

    Defect caught: the chunk's rows copied before its last step, or a launch's
    rows written over the one before it.
    """
    case = _case(name, tmp_path)
    core, device = _pair(case, tmp_path, 3)
    plan = case.plans[-1] if name == "dust" else case.plans[0]
    first = case.start[1] if name == "decay" else 0
    for state in (core, device):
        _hand(state, plan, first)
    for n in (7, plan.steps):
        _same_result(core.core.march(n), device.core.march(n))
    assert _same(_snapshot(core.core), _snapshot(device.core))
    assert device.core.remaining == core.core.remaining
    assert device.core.held() == core.core.held()


@pytest.mark.parametrize("name", ["clean", "dust"])
def test_the_device_march_restored_from_the_cores_state_continues_it(
    name: str, tmp_path: Path
) -> None:
    """The device's march restored mid-interval from the CPU core's state continues it.

    The class fields, budgets, maps and the recovery leave the CPU core through
    the binding as plain data and enter the device's through restore, as a
    checkpoint carries them.

    Defect caught: a resident array the device does not restore, or restores
    out of its place.
    """
    case = _case(name, tmp_path)
    core, device = _pair(case, tmp_path, 1024)
    plan = case.plans[-1]
    _hand(core, plan, 0)
    middle = plan.steps // 2
    core.core.march(middle)
    kept = _snapshot(core.core)
    core.core.march(plan.steps)
    device.core.restore(
        kept["fields"],
        kept["budgets"],
        kept["step"],
        kept["t"],
        kept["arrival"]["first_above"],
        kept["arrival"]["arrival_t"],
        kept["recovery"],
    )
    _hand(device, plan, middle)
    device.core.march(plan.steps)
    assert _same(_snapshot(core.core), _snapshot(device.core))


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: str(s["outer_while"]))
def test_every_graph_shape_gives_the_cores_bits(shape: dict, tmp_path: Path) -> None:
    """Every shape of the graph (a launch a chunk or a step) equals the core."""
    case = _case("decay", tmp_path)
    core, device = _pair(case, tmp_path, 4)
    device.core.shape = shape
    assert device.core.shape == shape
    plan = case.plans[0]
    for state in (core, device):
        _hand(state, plan, case.start[1])
    _same_result(core.core.march(plan.steps), device.core.march(plan.steps))
    assert _same(_snapshot(core.core), _snapshot(device.core))
    assert device.core.nodes() == {"per_step": NODES, "per_iteration": 1}


@pytest.mark.parametrize(
    "shape",
    [
        {"outer_while": True, "sums": "terms_kernel"},
        {"outer_while": True, "sums": "in_leaves"},
        {"sums": "separate"},
        {},
        "terms_kernel",
    ],
    ids=["sums-key", "removed-form", "no-outer-while", "empty", "not-a-dict"],
)
def test_a_shape_beyond_the_one_key_is_refused(shape: object, tmp_path: Path) -> None:
    """The shape of an earlier build (with its ``sums``) is refused, and nothing is set.

    The leaves forming their terms and prompt 101's three kernels were removed
    (ADR-018 C), so a dict that still names a form is a caller's mistake that
    must not be read as the default.

    Defect caught: a shape setter that ignores a key it does not know.
    """
    case = _case("decay", tmp_path)
    _, device = _pair(case, tmp_path, 4)
    before = device.core.shape
    with pytest.raises(ValueError, match="one key 'outer_while'"):
        device.core.shape = shape
    assert device.core.shape == before


def _outcomes(case: Case, tmp: Path) -> Outcome:
    """The core's march and the device's, every step and in batches, stop alike.

    The error with its values and message, the steps before it, the run file.
    Returns the core's outcome every step.
    """
    every = _outcome(CoreRun, case, _under(tmp, "core"), "every", True)
    device = _outcome(CoreRun, _on_device(case), _under(tmp, "cuda"), "every", True)
    assert device.error == every.error
    assert device.seen == every.seen
    assert device.file == every.file
    batched = type("Batched", (CoreRun,), {"monitor_reads_fields": False})
    core = _outcome(batched, case, _under(tmp, "core"), "batched", False)
    device = _outcome(batched, _on_device(case), _under(tmp, "cuda"), "batched", False)
    assert device.error == core.error
    assert device.file == core.file
    return every


@pytest.mark.parametrize("label", list(BREACHES))
def test_a_breach_stops_the_device_march_where_it_stops_the_cores(
    label: str, tmp_path: Path
) -> None:
    """A step that breaches ADR-016's limit stops the device's march at the core's step and class.

    Each case of ``test_core_march.BREACHES`` places the breach in class 0, 1 or
    4, before any step, after one or after the interval switch, so that in a
    batch it falls inside a chunk.

    The error, the steps seen before it and the run file are compared; the state
    the march is left in is ``test_a_breach_leaves_the_device_marchs_state_as_the_cores``.

    Defect caught: a breach that lets the chunk go on, so that the error, the
    steps seen or the run file differ from the core's.
    """
    name, limit, size_class, before = BREACHES[label]
    case = dataclasses.replace(_case(name, tmp_path), config=_capped(name, limit))
    core = _outcomes(case, tmp_path)
    assert core.error is not None and core.error[:2] == (
        "ConservationBreachError",
        size_class,
    )
    assert len(core.seen) == before


@pytest.mark.parametrize("label", list(BREACHES))
def test_a_breach_leaves_the_device_marchs_state_as_the_cores(
    label: str, tmp_path: Path
) -> None:
    """After a breach the device's march holds the core's state: every class's field and budget.

    The device steps the classes together, so the classes after the breaching
    one have taken the step when it is found and are put back; the core never
    stepped them. Each interval of the case is marched whole by direct calls
    (a chunk of 4, so that the breach falls inside a chunk), and the returned
    dict and the resident state, which holds every class's field and budget, the
    maps and the recovery, are compared by bits after the call that breaches.

    Defect caught: a class after the breaching one left stepped, its field or
    its budget not put back.
    """
    name, limit, size_class, _ = BREACHES[label]
    case = dataclasses.replace(_case(name, tmp_path), config=_capped(name, limit))
    core, device = _pair(case, tmp_path, 4)
    stopped = None
    for index in range(case.start[0], len(case.plans)):
        plan = case.plans[index]
        first = case.start[1] if index == case.start[0] else 0
        for state in (core, device):
            _hand(state, plan, first)
        asked = plan.steps - first
        expected, got = core.core.march(asked), device.core.march(asked)
        _same_result(expected, got)
        assert _same(_snapshot(core.core), _snapshot(device.core))
        if expected["stopped"] == "breach":
            stopped = expected
            break
    assert stopped is not None, "the case never breached"
    assert stopped["breach"]["size_class"] == size_class


def test_a_field_that_is_not_finite_stops_the_device_march_as_the_cores(
    tmp_path: Path,
) -> None:
    """A NaN in class 2's field is refused by the device's march as the core refuses it."""
    base = _case("clean", tmp_path)
    bad = {k: np.array(f) for k, f in base.fields.items()}
    live = np.argwhere(Mesh(base.config).cell_type != SOLID)
    bad[2][tuple(live[len(live) // 2])] = np.nan
    core = _outcomes(dataclasses.replace(base, fields=bad), tmp_path)
    assert core.error == ("ValueError", "C_k must be finite")


def test_a_step_above_the_stable_step_stops_the_device_march_as_the_cores(
    tmp_path: Path,
) -> None:
    """A plan whose step is above the stable step is refused by the device as by the core."""
    base = _case("clean", tmp_path)
    plans = [dataclasses.replace(p, dt=2.0 * p.stable_dt) for p in base.plans]
    core = _outcomes(dataclasses.replace(base, plans=plans), tmp_path)
    assert core.error is not None and "exceeds stable_dt" in str(core.error[1])


def test_the_device_march_refuses_what_march2_refuses(tmp_path: Path) -> None:
    """The binding's refusals of DeviceMarch2 are March2's: shapes, the recovery, n, the chunk."""
    case = _case("clean", tmp_path)
    core, device = _pair(case, tmp_path, 8)
    cube = core_backend.stacked(case.fields)
    terms = [core_backend.terms_of(MassBudget()) for _ in case.fields]
    maps = device.arrival.state()["first_above"]
    recovery = {k: np.ascontiguousarray(v) for k, v in device.tracker.state().items()}
    for march in (core.core, device.core):
        with pytest.raises(TypeError):
            march.restore(cube[:, :, 1:].copy(), terms, 0, 0.0, maps, np.nan, recovery)
        with pytest.raises(TypeError):
            march.restore(cube, terms, 0, 0.0, maps[:, :, 1:].copy(), np.nan, recovery)
        with pytest.raises(ValueError, match="needs its state"):
            march.restore(cube, terms, 0, 0.0, maps, np.nan, None)
        with pytest.raises(ValueError, match="step is negative"):
            march.restore(cube, terms, -1, 0.0, maps, np.nan, recovery)
    _hand(core, case.plans[0], 0)
    _hand(device, case.plans[0], 0)
    for march in (core.core, device.core):
        with pytest.raises(ValueError, match="n is at least 1"):
            march.march(0)
    arguments = core_backend.march_arguments(
        device.config, device.mesh, device.cells, [0.0], None
    )
    with pytest.raises(ValueError, match="a chunk holds at least one step"):
        _cfdcore.DeviceMarch2(**arguments, chunk=0)
    assert _bits(core.core.class_fields()) == _bits(device.core.class_fields())

"""The class step on the device against the CPU core's (prompt 101, ADR-018 C and K, 4).

``_cfdcore.DeviceTransportSolver2`` and ``_cfdcore.TransportSolver2`` are handed
the same inputs on prompt 90's meshes (``tests/test_core_parity.py``'s class-step
cases): each step's field, records, every class's budget and the exception
where one is raised are compared bit for bit, in both forms of the Jacobi
iteration, and so are the interval's quantities. The CPU core is the device's
reference of first resort; its own parity with the NumPy reference is
``test_core_parity.py``'s.

The module is skipped where ``_cfdcore`` is not built (an error under
``CFD_CORE_REQUIRED=1``) and where it was built without ``CFD_CORE_CUDA`` or
finds no device (a failure under ``CFD_REQUIRE_CUDA=1``).
"""

import dataclasses
import os
import struct
from collections.abc import Callable

import numpy as np
import pytest

from src import core_backend
from src.boundary_concentration import SURFACE_CEILING, SURFACE_FLOOR, SURFACE_WALL
from src.config import UPWIND
from src.mesh import SOLID
from src.solver_transport import ConservationBreachError
from src.staggered import FaceVelocities
from tests.test_core_parity import (
    BREACH_KEYS,
    INTERVAL_PLANS,
    PAIR_CASES,
    REFERENCE_DIVIDES_BY_ZERO,
    STEP_CASES,
    STEP_CLASSES,
    STEP_DIFFUSION,
    STEP_SETTLING,
    STEP_STEPS,
    STEP_VARIANTS,
    PairCase,
    StepCase,
    StepInputs,
    _assemble,
    _interval_world,
    _pair_inputs,
    _step_inputs,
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
    """Why the device's class step cannot run here, or None when it can."""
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

# The unrolled form is run with a prefix of two nodes, so that its while node takes
# over from the third sweep.
FORMS = ("fused", "unfused", "unrolled")
UNROLL = 2


def _bits(x: float | None) -> int | None:
    """A float's 64-bit pattern, None as None."""
    return None if x is None else struct.unpack("<Q", struct.pack("<d", x))[0]


def _same_bits(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    """Whether two float64 arrays have one shape and equal 64-bit patterns (None equals None)."""
    if a is None or b is None:
        return a is None and b is None
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(
        np.array_equal(a.view(np.uint64), b.view(np.uint64))
    )


def _budget_bits(budgets: list[dict[str, float | None]]) -> list[dict[str, int | None]]:
    """Every class's ten terms as 64-bit patterns."""
    return [{name: _bits(value) for name, value in terms.items()} for terms in budgets]


def _device_like(
    inputs: StepInputs, form: str, chunk: int = 4
) -> "_cfdcore.DeviceTransportSolver2":
    """A device solver on the inputs' mesh and keys, its interval, step and budgets the CPU core's.

    ``chunk`` is the most steps ``advance`` takes at once.
    """
    spec = inputs.config.transport
    assert spec is not None
    mesh = inputs.mesh
    n = len(inputs.config.particle_sizes)
    device = _cfdcore.DeviceTransportSolver2(
        _cfdcore.ScalarScheme2(
            _cfdcore.Grid2(mesh.x, mesh.xc, mesh.y, mesh.yc, mesh.cell_type, SOLID)
        ),
        mesh.dx_cell,
        mesh.dy_cell,
        mesh.dx_face,
        mesh.dy_face,
        spec.cfl_number,
        spec.advection_scheme == UPWIND,
        spec.max_diffusion_iter,
        spec.diffusion_tol,
        spec.conservation_limit,
        spec.leftover_share,
        inputs.config.t_end,
        spec.turbulent_schmidt,
        [STEP_SETTLING[k] for k in range(n)],
        [STEP_DIFFUSION[k] for k in range(n)],
        (SURFACE_FLOOR, SURFACE_CEILING, SURFACE_WALL),
        chunk=chunk,
    )
    device.form = form
    device.unroll = UNROLL
    _interval_like(inputs, device)
    device.restore_budgets(inputs.core.budgets())
    return device


def _interval_like(
    inputs: StepInputs, device: "_cfdcore.DeviceTransportSolver2"
) -> None:
    """The CPU core's interval and step set on the device."""
    device.set_interval(
        list(inputs.reference._faces),
        inputs.faces.u,
        inputs.faces.v,
        inputs.v_ext,
        inputs.nu_t,
        inputs.sources,
    )
    device.set_step(inputs.dt)


def _outcome(call: Callable[[], object]) -> tuple[str, object]:
    """What a call returned, or the exception it raised by type and arguments."""
    try:
        return "ok", call()
    except ConservationBreachError as breach:
        return "ConservationBreachError", (
            breach.size_class,
            _bits(breach.leftover),
            _bits(breach.supplied),
            _bits(breach.limit),
            str(breach),
        )
    except (ValueError, TypeError, IndexError) as error:
        return type(error).__name__, str(error)


RECORD = (
    "sweeps",
    "converged",
    "leftover",
    "bound",
    "accumulated",
    "supplied",
    "leftover_sums",
)


def _step_pair(
    core: "_cfdcore.TransportSolver2",
    device: "_cfdcore.DeviceTransportSolver2",
    k: int,
    c: np.ndarray,
) -> tuple[list[str], np.ndarray, str]:
    """One step of class k on both from c: what differs, the CPU core's field and outcome."""
    out_core = np.full(c.shape, np.nan)
    out_device = np.full(c.shape, np.nan)
    a = _outcome(lambda: core_backend.step(core, k, c, out_core))
    b = _outcome(lambda: core_backend.step(device, k, c, out_device))
    differences = []
    if a[0] != b[0] or (a[0] != "ok" and a[1] != b[1]):
        differences.append(f"outcome {a} != {b}")
    if a[0] in ("ok", "ConservationBreachError") and not _same_bits(
        out_core, out_device
    ):
        differences.append("field")
    if a[0] == "ok" and b[0] == "ok":
        got = {name: getattr(b[1], name) for name in RECORD}
        want = {name: getattr(a[1], name) for name in RECORD}
        got = {name: _bits(v) if isinstance(v, float) else v for name, v in got.items()}
        want = {
            name: _bits(v) if isinstance(v, float) else v for name, v in want.items()
        }
        if got != want:
            differences.append(f"records {want} != {got}")
    if _budget_bits(core.budgets()) != _budget_bits(device.budgets()):
        differences.append("budgets")
    return differences, out_core, a[0]


@REFERENCE_DIVIDES_BY_ZERO
@pytest.mark.filterwarnings("ignore:implicit diffusion solve stopped")
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("case", STEP_CASES)
def test_device_class_step_equals_the_cpu_core_bit_for_bit(
    case: StepCase, form: str
) -> None:
    """Every class's steps on the device equal the CPU core's: field, records, budgets, raise."""
    inputs = _step_inputs(case)
    device = _device_like(inputs, form)
    for n in range(STEP_STEPS):
        for k in range(STEP_CLASSES):
            differences, out, outcome = _step_pair(
                inputs.core, device, k, inputs.fields[k]
            )
            assert differences == [], (n, k, differences)
            if outcome == "ok":
                inputs.fields[k] = out


INTERVAL_FACES = ("advecting_velocity", "volume_flux", "conductance", "deposition_step")


@REFERENCE_DIVIDES_BY_ZERO
@pytest.mark.parametrize("case", STEP_CASES)
def test_device_interval_quantities_equal_the_cpu_cores(case: StepCase) -> None:
    """The interval's quantities computed on the device equal the CPU core's bit for bit."""
    inputs = _step_inputs(case)
    device = _device_like(inputs, "fused")
    core = inputs.core
    for k in range(STEP_CLASSES):
        assert _bits(device.stable_dt(k)) == _bits(core.stable_dt(k)), k
        assert _bits(device.source_total(k)) == _bits(core.source_total(k)), k
        assert [_bits(x) for x in device.drawn(k)] == [
            _bits(x) for x in core.drawn(k)
        ], k
        for name in INTERVAL_FACES:
            for d in (0, 1):
                assert _same_bits(
                    device.interval_quantity(name, k, d),
                    core.interval_quantity(name, k, d),
                ), (name, k, d)
        for name in ("deposition_cell", "source_step"):
            assert _same_bits(
                device.interval_quantity(name, k), core.interval_quantity(name, k)
            ), (name, k)
    for d in (0, 1):
        assert _same_bits(
            device.interval_quantity("face_eddy_viscosity", 0, d),
            core.interval_quantity("face_eddy_viscosity", 0, d),
        ), d


@REFERENCE_DIVIDES_BY_ZERO
@pytest.mark.filterwarnings("ignore:implicit diffusion solve stopped")
@pytest.mark.parametrize("scheme", ["umist", "upwind"])
@pytest.mark.parametrize("case", PAIR_CASES, ids=lambda case: case.label)
def test_device_recirculates_on_every_kind_of_face(case: PairCase, scheme: str) -> None:
    """A pair planted on any face of a SOLID cell recirculates on the device as on the CPU core."""
    inputs = _pair_inputs(case, scheme)
    device = _device_like(inputs, "fused")
    for k in range(STEP_CLASSES):
        assert [_bits(x) for x in device.drawn(k)] == [
            _bits(x) for x in inputs.core.drawn(k)
        ], k
    for n in range(STEP_STEPS):
        for k in range(STEP_CLASSES):
            differences, out, outcome = _step_pair(
                inputs.core, device, k, inputs.fields[k]
            )
            assert differences == [], (n, k, differences)
            if outcome == "ok":
                inputs.fields[k] = out


@REFERENCE_DIVIDES_BY_ZERO
@pytest.mark.filterwarnings("ignore:implicit diffusion solve stopped")
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("scheme", ["umist", "upwind"])
@pytest.mark.parametrize("name", ["80x30-vents", "160x60-vents"])
def test_device_one_solver_through_intervals_equals_the_cpu_core(
    name: str, scheme: str, form: str
) -> None:
    """One device solver through a source that starts and stops, a flow switch, an eddy viscosity and other vents.

    The CPU core and the device carry their own budgets from one interval to the
    next, each interval set on both; the fields, budgets and records are
    compared after every step.
    """
    world = _interval_world(name, scheme)
    no_drift: list[FaceVelocities | None] = [None] * STEP_CLASSES
    no_source: list[np.ndarray | None] = [None] * STEP_CLASSES
    inputs: StepInputs | None = None
    device = None
    for plan in INTERVAL_PLANS:
        conditions = world.conditions[plan.conditions]
        faces = world.flows[plan.flow]
        v_ext = world.drift if plan.v_ext else no_drift
        nu_t = world.eddies[plan.eddy] if plan.eddy is not None else None
        sources = world.rates if plan.sources else no_source
        if inputs is None:
            inputs = _assemble(
                world.mesh,
                world.config,
                conditions,
                faces,
                v_ext,
                nu_t,
                sources,
                world.fields,
                plan.shares[0],
            )
            device = _device_like(inputs, form)
        else:
            inputs.core.set_interval(conditions, faces.u, faces.v, v_ext, nu_t, sources)
            device.set_interval(conditions, faces.u, faces.v, v_ext, nu_t, sources)
            inputs = dataclasses.replace(
                inputs, faces=faces, v_ext=v_ext, nu_t=nu_t, sources=sources
            )
        for share in plan.shares:
            stable = min(inputs.core.stable_dt(k) for k in range(STEP_CLASSES))
            assert [_bits(device.stable_dt(k)) for k in range(STEP_CLASSES)] == [
                _bits(inputs.core.stable_dt(k)) for k in range(STEP_CLASSES)
            ]
            inputs.core.set_step(share * stable)
            device.set_step(share * stable)
            for k in range(STEP_CLASSES):
                differences, out, outcome = _step_pair(
                    inputs.core, device, k, inputs.fields[k]
                )
                assert differences == [], (plan.label, share, k, differences)
                if outcome == "ok":
                    inputs.fields[k] = out


@REFERENCE_DIVIDES_BY_ZERO
@pytest.mark.filterwarnings("ignore:implicit diffusion solve stopped")
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("name", ["80x30", "80x30-vents"])
def test_device_breaches_as_the_cpu_core_breaches(name: str, form: str) -> None:
    """A solve its cap stops before its share holds breaches alike: arguments, field and budget."""
    spec = dict(STEP_VARIANTS["plain"])
    spec["keys"] = BREACH_KEYS
    case = StepCase(name, "umist", keys=tuple(spec.pop("keys").items()), **spec)
    inputs = _step_inputs(case)
    device = _device_like(inputs, form)
    differences, _, outcome = _step_pair(inputs.core, device, 0, inputs.fields[0])
    assert outcome == "ConservationBreachError"
    assert differences == []


@REFERENCE_DIVIDES_BY_ZERO
@pytest.mark.parametrize(
    "kind", ["field-not-finite", "field-not-finite-in-solid", "dt-above-stable"]
)
def test_device_refuses_what_the_cpu_core_refuses(kind: str) -> None:
    """A field that is not finite, or a step above the stable step, is refused alike, nothing booked."""
    case = StepCase(
        "80x30-vents",
        "umist",
        keys=(),
        **{k: v for k, v in STEP_VARIANTS["everything"].items() if k != "keys"},
    )
    inputs = _step_inputs(case)
    device = _device_like(inputs, "fused")
    stable = [inputs.core.stable_dt(k) for k in range(STEP_CLASSES)]
    # The class whose stable step is the smallest, so that twice it is above its own.
    k = int(np.argmin(stable))
    c = np.array(inputs.fields[k])
    solid = (inputs.mesh.cell_type == SOLID).reshape(-1)
    if kind == "field-not-finite":
        c.reshape(-1)[np.flatnonzero(~solid)[7]] = np.nan
    elif kind == "field-not-finite-in-solid":
        c.reshape(-1)[np.flatnonzero(solid)[0]] = np.inf
    else:
        inputs.core.set_step(2.0 * min(stable))
        device.set_step(2.0 * min(stable))
    differences, _, outcome = _step_pair(inputs.core, device, k, c)
    assert outcome == "ValueError"
    assert differences == []


def test_device_refuses_an_interval_as_the_cpu_core_does() -> None:
    """A condition that is negative is refused alike, by name and class."""
    case = StepCase(
        "80x30",
        "umist",
        keys=(),
        **{k: v for k, v in STEP_VARIANTS["plain"].items() if k != "keys"},
    )
    inputs = _step_inputs(case)
    device = _device_like(inputs, "fused")
    conditions = list(inputs.reference._faces)
    bad = np.array(conditions[1].deposition_v)
    bad[3, 4] = -1.0
    conditions[1] = dataclasses.replace(conditions[1], deposition_v=bad)
    args = (conditions, inputs.faces.u, inputs.faces.v, None, None, None)
    a = _outcome(lambda: inputs.core.set_interval(*args))
    b = _outcome(lambda: device.set_interval(*args))
    assert a[0] == "ValueError"
    assert a == b


@REFERENCE_DIVIDES_BY_ZERO
@pytest.mark.filterwarnings("ignore:implicit diffusion solve stopped")
@pytest.mark.parametrize("form", FORMS)
def test_device_resident_field_advances_as_the_cpu_core_steps(form: str) -> None:
    """A class's resident field advanced in chunks equals the CPU core's step by step."""
    case = StepCase(
        "160x60-vents",
        "umist",
        keys=(),
        **{k: v for k, v in STEP_VARIANTS["sources-bound"].items() if k != "keys"},
    )
    inputs = _step_inputs(case)
    device = _device_like(inputs, form)
    k = 2
    c = np.array(inputs.fields[k])
    device.load(k, c)
    for count in (1, 3, 4):
        records = device.advance(k, count)
        assert len(records) == count
        for record in records:
            out = np.full(c.shape, np.nan)
            want = core_backend.step(inputs.core, k, c, out)
            assert (record.sweeps, _bits(record.leftover)) == (
                want.sweeps,
                _bits(want.leftover),
            )
            c = out
        assert _same_bits(device.field(k), c)
    assert _budget_bits(device.budgets()) == _budget_bits(inputs.core.budgets())


def test_device_form_is_one_of_three() -> None:
    """The Jacobi iteration's form is fused, unfused or unrolled; another name is a ValueError."""
    case = StepCase(
        "80x30",
        "umist",
        keys=(),
        **{k: v for k, v in STEP_VARIANTS["plain"].items() if k != "keys"},
    )
    device = _device_like(_step_inputs(case), "unfused")
    assert device.form == "unfused"
    device.form = "fused"
    assert device.form == "fused"
    device.form = "unrolled"
    assert device.form == "unrolled"
    with pytest.raises(ValueError, match="fused"):
        device.form = "faster"


def test_device_unroll_is_a_count_of_at_least_one() -> None:
    """The unrolled form's prefix is at least one node; a bool or a float is a TypeError."""
    device = _device_like(_step_inputs(_plain_case()), "unrolled")
    assert device.unroll == UNROLL
    device.unroll = 5
    assert device.unroll == 5
    with pytest.raises(ValueError, match="unroll is at least 1"):
        device.unroll = 0
    for bad in (True, 1.5):
        with pytest.raises(TypeError, match="unroll must be an int"):
            device.unroll = bad
    assert device.unroll == 5


# Round 1 of prompt 101 (review 101's S4): the binding's Python-side paths.


def _plain_case(name: str = "80x30", keys: dict[str, float] | None = None) -> StepCase:
    """A positive field, the configuration's conditions and nothing else, on a mesh."""
    spec = {k: v for k, v in STEP_VARIANTS["plain"].items() if k != "keys"}
    return StepCase(name, "umist", keys=tuple((keys or {}).items()), **spec)


def _resident(
    form: str = "fused", chunk: int = 4
) -> tuple[StepInputs, "_cfdcore.DeviceTransportSolver2", np.ndarray]:
    """The plain case's CPU core, a device solver on it and class 0's start field."""
    inputs = _step_inputs(_plain_case())
    device = _device_like(inputs, form, chunk)
    return inputs, device, np.array(inputs.fields[0])


def _state(
    device: "_cfdcore.DeviceTransportSolver2", k: int = 0
) -> tuple[bytes, list[dict[str, int | None]]]:
    """A class's resident field and every class's budget, as bit patterns."""
    return (
        np.ascontiguousarray(device.field(k)).view(np.uint64).tobytes(),
        _budget_bits(device.budgets()),
    )


@pytest.mark.parametrize("count", [0, -1])
def test_device_refuses_a_count_below_one(count: int) -> None:
    """advance and timed_steps take at least one step, and a refusal takes none."""
    _, device, c = _resident()
    device.load(0, c)
    before = _state(device)
    with pytest.raises(ValueError, match="count is at least 1"):
        device.advance(0, count)
    with pytest.raises(ValueError, match="count is at least 1"):
        device.timed_steps(0, count)
    assert _state(device) == before


def test_device_refuses_a_count_above_the_chunk_or_not_an_int() -> None:
    """A count above the chunk is a ValueError and a bool or a float a TypeError, no step taken."""
    _, device, c = _resident(chunk=4)
    device.load(0, c)
    before = _state(device)
    with pytest.raises(ValueError, match="more steps than a chunk holds"):
        device.advance(0, 5)
    for bad in (True, 1.5, "2"):
        with pytest.raises(TypeError, match="count must be an int"):
            device.advance(0, bad)
        with pytest.raises(TypeError, match="count must be an int"):
            device.timed_steps(0, bad)
    assert _state(device) == before


def test_device_refuses_a_chunk_of_no_steps_or_a_negative_one() -> None:
    """The constructor's chunk is at least one step; a negative one cannot be a size."""
    inputs = _step_inputs(_plain_case())
    with pytest.raises(ValueError, match="a chunk holds at least one step"):
        _device_like(inputs, "fused", 0)
    with pytest.raises(TypeError):
        _device_like(inputs, "fused", -1)


@pytest.mark.parametrize(
    "call",
    [
        lambda d, k: d.advance(k, 1),
        lambda d, k: d.step_resident(k),
        lambda d, k: d.timed_steps(k, 1),
        lambda d, k: d.nodes(k),
        lambda d, k: d.recordings(k),
        lambda d, k: d.field(k),
        lambda d, k: d.load(k, np.zeros((30, 80))),
        lambda d, k: d.stable_dt(k),
    ],
    ids=[
        "advance",
        "step_resident",
        "timed_steps",
        "nodes",
        "recordings",
        "field",
        "load",
        "stable_dt",
    ],
)
@pytest.mark.parametrize("size_class", [3, -1])
def test_device_refuses_a_class_out_of_range(
    call: Callable[["_cfdcore.DeviceTransportSolver2", int], object], size_class: int
) -> None:
    """Every method that names a class raises IndexError for one the solver does not have."""
    _, device, _ = _resident()
    with pytest.raises(IndexError, match="out of range"):
        call(device, size_class)
    with pytest.raises(TypeError, match="size_class must be an int"):
        call(device, True)


@pytest.mark.parametrize("form", FORMS)
def test_device_advance_raises_a_breach_and_keeps_the_steps_through_it(
    form: str,
) -> None:
    """A breach that ends a chunk is raised, its records dropped, the field and budgets kept.

    The breach is the first step's: the field and the budgets are the CPU core's
    after that one step, and the two steps the chunk had left were not taken.
    """
    inputs = _step_inputs(_plain_case(keys=BREACH_KEYS))
    device = _device_like(inputs, form)
    c = np.array(inputs.fields[0])
    device.load(0, c)
    with pytest.raises(_cfdcore.ConservationBreach) as raised:
        device.advance(0, 3)
    out = np.full(c.shape, np.nan)
    with pytest.raises(_cfdcore.ConservationBreach) as want:
        inputs.core.step(0, c, out)
    assert str(raised.value) == str(want.value)
    assert _same_bits(device.field(0), out)
    assert _budget_bits(device.budgets()) == _budget_bits(inputs.core.budgets())


@pytest.mark.parametrize("form", FORMS)
def test_device_advance_raises_a_refusal_and_leaves_the_field(form: str) -> None:
    """A field that is not finite is raised as step raises it; the field and budgets are as loaded."""
    _, device, c = _resident(form)
    c[3, 5] = np.nan
    device.load(0, c)
    before = _state(device)
    with pytest.raises(ValueError, match="C_k must be finite"):
        device.advance(0, 3)
    assert _state(device) == before


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("in_place", [False, True])
def test_device_step_resident_equals_the_cpu_cores_step(
    form: str, in_place: bool
) -> None:
    """step_resident is a step of the resident field: into the spare field, or in place."""
    inputs, device, c = _resident(form)
    device.load(0, c)
    record = device.step_resident(0, in_place)
    out = np.full(c.shape, np.nan)
    want = inputs.core.step(0, c, out)
    assert [_bits(getattr(record, name)) for name in RECORD[2:6]] == [
        _bits(getattr(want, name)) for name in RECORD[2:6]
    ]
    assert (record.sweeps, record.converged, record.leftover_sums) == (
        want.sweeps,
        want.converged,
        want.leftover_sums,
    )
    # Out of place the resident field is as loaded, and the booking is made.
    assert _same_bits(device.field(0), out if in_place else c)
    assert _budget_bits(device.budgets()) == _budget_bits(inputs.core.budgets())


def test_device_step_resident_raises_a_refusal() -> None:
    """A refusal step_resident meets is raised as step raises it."""
    _, device, c = _resident()
    c[3, 5] = np.inf
    device.load(0, c)
    with pytest.raises(ValueError, match="C_k must be finite"):
        device.step_resident(0)


def test_device_timed_steps_is_a_positive_time_and_leaves_the_field() -> None:
    """timed_steps returns the device's seconds; out of place it leaves the resident field."""
    _, device, c = _resident()
    device.load(0, c)
    seconds = device.timed_steps(0, 5)
    assert isinstance(seconds, float)
    assert 0.0 < seconds < 10.0
    assert _same_bits(device.field(0), c)
    assert device.timed_steps(0, 2, in_place=True) > 0.0
    assert not _same_bits(device.field(0), c)


def test_device_nodes_and_recordings_follow_the_graphs_recorded() -> None:
    """The nodes are zeros before a step and the form's after it; a graph is recorded once a key."""
    _, device, c = _resident("fused")
    device.load(0, c)
    assert device.nodes(0) == {
        "outside": 0,
        "per_iteration": 0,
        "per_iteration_tested": 0,
    }
    assert device.recordings(0) == 0
    device.step_resident(0)
    device.step_resident(0)
    assert device.recordings(0) == 1
    fused = device.nodes(0)
    assert (fused["per_iteration"], fused["per_iteration_tested"]) == (1, 1)
    assert fused["outside"] > 0
    # Another pair of fields is another recording.
    device.step_resident(0, in_place=True)
    assert device.recordings(0) == 2
    device.form = "unfused"
    assert device.recordings(0) == 0
    device.step_resident(0)
    unfused = device.nodes(0)
    assert (unfused["per_iteration"], unfused["per_iteration_tested"]) == (6, 9)
    assert unfused["outside"] == fused["outside"]
    # The unrolled form has its prefix's nodes besides the fused ones, and a new
    # count is a new recording.
    device.form = "unrolled"
    device.unroll = 3
    device.step_resident(0)
    unrolled = device.nodes(0)
    assert (unrolled["per_iteration"], unrolled["per_iteration_tested"]) == (1, 1)
    assert unrolled["outside"] == fused["outside"] + 3
    assert device.recordings(0) == 1
    device.unroll = 4
    device.step_resident(0)
    assert device.recordings(0) == 2
    assert device.nodes(0)["outside"] == fused["outside"] + 4


def test_device_error_carries_the_cuda_errors_numbers() -> None:
    """A chunk the device cannot hold is _cfdcore.DeviceError, kind out_of_memory, with its numbers."""
    inputs = _step_inputs(_plain_case())
    with pytest.raises(_cfdcore.DeviceError) as raised:
        _device_like(inputs, "fused", 2**36)
    error = raised.value
    assert isinstance(error, RuntimeError)
    assert error.kind == "out_of_memory"
    assert error.error == 2  # cudaErrorMemoryAllocation
    assert error.call and error.message
    assert str(error).startswith("out_of_memory: ")
    # The failure leaves the device usable.
    device = _device_like(inputs, "fused")
    device.load(0, np.array(inputs.fields[0]))
    assert device.advance(0, 1)[0].sweeps >= 0

"""The k-epsilon model and the walls on the device against the CPU core's (prompt 105).

``_cfdcore.DeviceKEpsilon2`` and ``_cfdcore.DeviceTurbulenceBoundary2``, each made
from the CPU core's ``KEpsilon2`` or ``TurbulenceBoundary2``, against it, handed
the same inputs, every output bit for bit: the pseudo-time step, the strain, the
eddy viscosity, the corner gradients, the terms of both variants, the advected
and the explicit fields by upwind and by UMIST, the conductances, the step whole
(its fields, its solves' iterations, fallbacks and convergence), the positivity
failure, the conditions and the wall viscosity. On ``tests/test_core_turbulence.py``'s
rooms (prompt 87's meshes, the Annex 20 mesh, a cavity of moving walls), its small
rooms with planted SOLID cells and vents, its planted flows (values over decades,
smooth fields, signed zeros, a room mostly at rest), and its rooms whose solves
reach their cap or leave a value at or below zero and fall back. The CPU core is
the device's reference of first resort; its own parity with the NumPy reference is
``test_core_turbulence.py``'s.

"Equal" is the 64 bits equal, or both values NaNs (ADR-018 C, the rule of round 1
of prompt 103).

The module is skipped where ``_cfdcore`` is not built (an error under
``CFD_CORE_REQUIRED=1``) and where it was built without ``CFD_CORE_CUDA`` or
finds no device (a failure under ``CFD_REQUIRE_CUDA=1``).
"""

import dataclasses
import os

import numpy as np
import pytest

from src.config import RNG, STANDARD, UMIST, UPWIND
from src.staggered import FaceVelocities
from src.turbulence import TurbulenceState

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
    """Why the device's model cannot run here, or None when it can."""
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
from tests.test_core_turbulence import (  # noqa: E402 -- after the module's skips
    FLOWS,
    ROOMS,
    SCHEMES,
    SIZES,
    STEP_FLOWS,
    VARIANTS,
    Inputs,
    Room,
    _gentle,
    _planted,
    _rng,
    _room,
    _small_room,
    _with_solver,
)

pytestmark = [pytest.mark.parity, pytest.mark.integration, pytest.mark.cuda]


def _differ(a: object, b: object) -> int:
    """Entries that differ in their bits, a pair of NaNs equal; -1 for another shape or dtype."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return -1
    if a.dtype != np.float64:
        return int(np.count_nonzero(a != b))
    both_nan = np.isnan(a) & np.isnan(b)
    return int(np.count_nonzero((a.view(np.uint64) != b.view(np.uint64)) & ~both_nan))


def _assert_same(expected: dict[str, object], got: dict[str, object]) -> None:
    """Every named array equal to the CPU core's in every bit."""
    assert {name: _differ(value, got[name]) for name, value in expected.items()} == (
        dict.fromkeys(expected, 0)
    )


def _device(
    room: Room,
) -> tuple["_cfdcore.DeviceKEpsilon2", "_cfdcore.DeviceTurbulenceBoundary2"]:
    """The device's model and boundary made from the room's CPU core ones."""
    return _cfdcore.DeviceKEpsilon2(room.core), _cfdcore.DeviceTurbulenceBoundary2(
        room.core_walls
    )


def _parts(core: object, inputs: Inputs) -> dict[str, np.ndarray]:
    """The blocks of a step, as one side forms them."""
    state, faces, c = inputs.state, inputs.faces, inputs.conditions
    g_k = core.conductances("k", state.nu_t)
    g_eps = core.conductances("eps", state.nu_t)
    k_star, eps_star = core.explicit_fields(state, faces, c)
    out = {
        "dt": core.pseudo_time_step(faces),
        "strain": core.strain_squared(faces, c),
        "eddy": core.eddy_viscosity(state.k, state.eps),
        "k_advected": core.advected(faces, state.k, c.inflow_k_u, c.inflow_k_v),
        "eps_advected": core.advected(faces, state.eps, c.inflow_eps_u, c.inflow_eps_v),
        "g_u_k": g_k[0],
        "g_v_k": g_k[1],
        "g_u_eps": g_eps[0],
        "g_v_eps": g_eps[1],
        "k_star": k_star,
        "eps_star": eps_star,
        "gradient_u": core.corner_gradient(
            0, faces.u, c.tangential_bottom, c.tangential_top
        ),
        "gradient_v": core.corner_gradient(
            1, faces.v, c.tangential_left, c.tangential_right
        ),
    }
    out.update({f"term_{k}": v for k, v in core.terms(state, faces, c).items()})
    return out


@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", ROOMS)
def test_the_blocks_equal_the_cpu_cores_bit_for_bit(
    name: str, variant: str, scheme: str, flow: str
) -> None:
    """Every block of a step on planted inputs, each variant and scheme."""
    room = _room(name, variant, scheme)
    model, _ = _device(room)
    inputs = _planted(room, flow, _rng(name, variant, scheme, flow))
    _assert_same(_parts(room.core, inputs), _parts(model, inputs))


def _step_of(core: object, inputs: Inputs) -> dict[str, object]:
    """A step's fields and its solves' numbers, or the failure it raised."""
    try:
        out: dict[str, object] = dict(
            core.step(inputs.state, inputs.faces, inputs.conditions)
        )
    except _cfdcore.PositivityFailure as failure:
        out = {
            name: getattr(failure, name)
            for name in ("quantity", "count", "row", "column", "value", "minimum")
        }
        out["failure"] = str(failure)
    out["iterations"] = core.last_iterations
    out["fallbacks"] = core.last_fallbacks
    out["converged"] = core.solves_converged
    return out


def _assert_step(room: Room, model: object, inputs: Inputs) -> dict[str, object]:
    """A step of both sides, every field and number equal."""
    expected = _step_of(room.core, inputs)
    got = _step_of(model, inputs)
    assert expected.keys() == got.keys()
    for key, value in expected.items():
        if isinstance(value, np.ndarray):
            assert _differ(value, got[key]) == 0, key
        elif isinstance(value, float):
            assert _differ(np.float64(value), np.float64(got[key])) == 0, key
        else:
            assert value == got[key], key
    return got


@pytest.mark.parametrize("flow", STEP_FLOWS)
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", ["80x30", "80x30-vents-shelf", "40x15-uniform-open"])
def test_a_step_equals_the_cpu_cores_bit_for_bit(
    name: str, variant: str, scheme: str, flow: str
) -> None:
    """Planted conditions, the boundary's own, and gentle inputs a run would hand it."""
    room = _room(name, variant, scheme)
    model, _ = _device(room)
    rng = _rng(name, variant, scheme, flow)
    inputs = _planted(room, flow, rng)
    _assert_step(room, model, inputs)
    walls = room.walls.conditions(inputs.state, inputs.faces)
    _assert_step(room, model, dataclasses.replace(inputs, conditions=walls))
    for _ in range(3):
        _assert_step(room, model, _gentle(room, rng))


@pytest.mark.parametrize("name", ["annex20", "cavity", "160x60-stretched"])
def test_a_step_on_the_other_rooms(name: str) -> None:
    """The Annex 20 mesh, a cavity of moving walls and a stretched room."""
    room = _room(name)
    model, _ = _device(room)
    _assert_step(room, model, _gentle(room, _rng(name)))


@pytest.mark.parametrize("vents", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("size", SIZES)
def test_small_rooms_equal_the_cpu_cores_bit_for_bit(
    size: tuple[int, int],
    variant: str,
    scheme: str,
    vents: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows of every length, planted SOLID cells and vents: the blocks, the step, the walls."""
    rng = _rng("small", size, variant, scheme, vents)
    room = _small_room(size, variant, scheme, rng, vents, monkeypatch)
    model, walls = _device(room)
    inputs = _planted(room, "decades", rng)
    _assert_same(_parts(room.core, inputs), _parts(model, inputs))
    _assert_step(room, model, inputs)
    _assert_same(
        room.core_walls.conditions(inputs.state, inputs.faces),
        walls.conditions(inputs.state, inputs.faces),
    )
    ny, nx = room.mesh.cell_type.shape
    elsewhere = {key: rng.random((ny + 1, nx + 1)) for key in ("u", "v")}
    _assert_same(
        room.core_walls.wall_viscosity(inputs.state.k, elsewhere),
        walls.wall_viscosity(inputs.state.k, elsewhere),
    )


@pytest.mark.parametrize("max_iter", [1, 2, 5])
def test_a_solve_at_its_cap_falls_back_as_the_cpu_cores(max_iter: int) -> None:
    """The conjugate gradients reach their cap: Jacobi from the explicit field."""
    room = _with_solver("40x15-uniform-open", 1.0e-13, max_iter)
    model, _ = _device(room)
    got = _assert_step(room, model, _planted(room, "smooth", _rng("cap", max_iter)))
    assert got["fallbacks"] == (1, 1)
    assert not got["converged"]


def test_a_solve_at_its_cap_in_umist_falls_back_as_the_cpu_cores() -> None:
    """The same under UMIST's advection."""
    room = _with_solver("40x15-uniform-open", 1.0e-13, 3, scheme=UMIST)
    model, _ = _device(room)
    got = _assert_step(room, model, _planted(room, "decades", _rng("cap umist")))
    assert got["fallbacks"] == (1, 1)


def test_a_cg_iterate_that_is_not_positive_falls_back_as_the_cpu_cores() -> None:
    """A loose tolerance ends the conjugate gradients on a value at or below zero."""
    room = _with_solver("40x15-uniform-open", 0.1, 500)
    model, _ = _device(room)
    shape = room.mesh.cell_type.shape
    found = [0, 0]
    for trial in range(20):
        rng = _rng("negative", trial)
        inputs = _planted(room, "smooth", rng)
        inputs = Inputs(
            TurbulenceState(
                k=10.0 ** rng.uniform(-6.0, 2.0, shape),
                eps=10.0 ** rng.uniform(-10.0, 0.0, shape),
                nu_t=10.0 ** rng.uniform(-3.0, 1.0, shape),
            ),
            inputs.faces,
            dataclasses.replace(
                inputs.conditions,
                production_given=np.ones(shape, dtype=bool),
                production=np.zeros(shape),
            ),
        )
        got = _assert_step(room, model, inputs)
        for i in range(2):
            found[i] += got["fallbacks"][i] == 1 and got["iterations"][i] < 500
    assert found[0] > 0 and found[1] > 0


@pytest.mark.parametrize("quantity", ["k", "eps"])
def test_a_positivity_failure_is_the_cpu_cores(quantity: str) -> None:
    """A Courant number far above one: the step's field goes negative, the same failure."""
    room = _with_solver("40x15-uniform-open", 1.0e-10, 500, cfl=40.0)
    model, _ = _device(room)
    inputs = _planted(room, "smooth", _rng("positivity", quantity))
    shape = room.mesh.cell_type.shape
    ny, nx = shape
    faces = FaceVelocities.copy_of(np.full((ny, nx + 1), 0.3), np.zeros((ny + 1, nx)))
    flat = 1.0e-3
    c, s = inputs.conditions, inputs.state
    other = "eps" if quantity == "k" else "k"
    state = TurbulenceState(
        **{
            other: np.full(shape, flat),
            quantity: getattr(s, quantity),
            "nu_t": np.zeros(shape),
        }
    )
    conditions = dataclasses.replace(
        c,
        **{
            f"inflow_{other}_u": np.full((ny, nx + 1), flat),
            f"inflow_{other}_v": np.full((ny + 1, nx), flat),
        },
        eps_held=np.zeros(shape, dtype=bool),
        production_given=np.ones(shape, dtype=bool),
        production=np.zeros(shape),
    )
    got = _assert_step(room, model, Inputs(state, faces, conditions))
    assert got["quantity"] == quantity


def test_a_field_at_rest_is_refused_as_the_cpu_core_refuses_it() -> None:
    """No cell moves: the step has no pseudo-time step, in the same words."""
    room = _room("40x15-uniform-open")
    model, _ = _device(room)
    inputs = _planted(room, "smooth", _rng("rest"))
    ny, nx = room.mesh.cell_type.shape
    faces = FaceVelocities.copy_of(np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx)))
    with pytest.raises(ValueError) as expected:
        room.core.step(inputs.state, faces, inputs.conditions)
    with pytest.raises(ValueError) as got:
        model.step(inputs.state, faces, inputs.conditions)
    assert str(got.value) == str(expected.value)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("name", ROOMS)
def test_the_walls_equal_the_cpu_cores_bit_for_bit(
    name: str, flow: str, variant: str
) -> None:
    """The conditions and the wall viscosity, above and below the log law's floor."""
    room = _room(name, variant)
    _, walls = _device(room)
    rng = _rng("walls", name, flow, variant)
    inputs = _planted(room, flow, rng)
    _assert_same(
        room.core_walls.conditions(inputs.state, inputs.faces),
        walls.conditions(inputs.state, inputs.faces),
    )
    ny, nx = room.mesh.cell_type.shape
    elsewhere = {key: rng.random((ny + 1, nx + 1)) for key in ("u", "v")}
    _assert_same(
        room.core_walls.wall_viscosity(inputs.state.k, elsewhere),
        walls.wall_viscosity(inputs.state.k, elsewhere),
    )


def test_a_nan_in_the_state_is_the_stand_in_as_on_the_cpu_core() -> None:
    """A NaN in a non-SOLID cell makes the stand-in a NaN on both sides."""
    room = _room("80x30-vents-shelf")
    _, walls = _device(room)
    inputs = _planted(room, "smooth", _rng("nan"))
    k = inputs.state.k.copy()
    j, i = np.argwhere(~room.solid)[5]
    k[j, i] = np.nan
    state = TurbulenceState(k=k, eps=inputs.state.eps, nu_t=inputs.state.nu_t)
    expected = room.core_walls.conditions(state, inputs.faces)
    got = walls.conditions(state, inputs.faces)
    _assert_same(expected, got)
    assert (
        np.isnan(expected["inflow_k_u"]).any() or np.isnan(expected["inflow_k_v"]).any()
    )


def test_one_model_through_calls_of_every_kind_holds_nothing_of_the_call_before() -> (
    None
):
    """Blocks, steps and a failing step on one device model, each a fresh model's."""
    room = _room("80x30", RNG, UPWIND)
    model, _ = _device(room)
    rng = _rng("again")
    first, second = _planted(room, "decades", rng), _gentle(room, rng)
    _step_of(model, first)
    _parts(model, first)
    fresh, _ = _device(room)
    _assert_same(_parts(fresh, second), _parts(model, second))
    expected = _step_of(fresh, second)
    got = _step_of(model, second)
    for key in ("k", "eps", "nu_t"):
        assert _differ(expected[key], got[key]) == 0
    assert model.recordings == 1


def test_the_device_reads_the_variants_r_as_the_cpu_core() -> None:
    """RNG's R of both signs among a room's cells, and the standard variant's zeros."""
    room = _room("80x30", RNG, UPWIND)
    model, _ = _device(room)
    inputs = _planted(room, "decades", _rng("r signs"))
    terms = model.terms(inputs.state, inputs.faces, inputs.conditions)
    assert (terms["rng_r"] > 0.0).any() and (terms["rng_r"] < 0.0).any()
    _assert_same(room.core.terms(inputs.state, inputs.faces, inputs.conditions), terms)
    standard = _room("80x30", STANDARD, UPWIND)
    device, _ = _device(standard)
    zeros = device.terms(inputs.state, inputs.faces, inputs.conditions)["rng_r"]
    assert not zeros.any()

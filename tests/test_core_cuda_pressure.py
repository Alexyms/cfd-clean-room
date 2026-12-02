"""The pressure correction on the device against the CPU core's (prompt 103, ADR-018 C and K, 6).

``_cfdcore.DevicePressureCorrector2`` against ``_cfdcore.PressureCorrector2``,
``DeviceMultigrid2`` against ``Multigrid2`` and the device's functions against
the CPU core's, given the same inputs, every value bit for bit: the equation
(the coefficients and the faces' d), the right-hand side and its projection,
the correction by a given p', the operator, every level of the hierarchy, the
coarsest matrix and its pseudo-inverse, the V-cycle, the preconditioner, the
conjugate gradients and the whole correction with its counts, in every shape
of the device's graph. On prompt 87's meshes, the cavity's and small rooms, closed
and with planted outlets, the planted inputs of ``tests/test_core_pressure.py``
(faces without a correction, negative and NaN diagonals among them), and its
planted coarsest systems; then the refusals, and a steady solve under ``cuda``
against one under ``core``. The CPU core is the device's reference of first
resort; its own parity with the NumPy reference is ``test_core_pressure.py``'s.

The module is skipped where ``_cfdcore`` is not built (an error under
``CFD_CORE_REQUIRED=1``) and where it was built without ``CFD_CORE_CUDA`` or
finds no device (a failure under ``CFD_REQUIRE_CUDA=1``).
"""

import copy
import os
from types import SimpleNamespace

import numpy as np
import pytest

from src import core_backend
from src.config import MULTIGRID, PRESSURE_JACOBI
from src.mesh import FLUID, SOLID
from src.pressure import RESIDUAL_FLOOR, PressureCorrector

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
    """Why the device's correction cannot run here, or None when it can."""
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
    _assert_same_solve,
    _raw,
    _whole,
)
from tests.test_core_pressure import (  # noqa: E402 -- after the module's skips
    CAVITY,
    COARSEST,
    FIELDS,
    FIVE,
    LEVELS,
    NAMES,
    SEED,
    SPREADS,
    Room,
    _closed,
    _open,
    _planted,
    _small_room,
    _system,
    planted_coarsest,
)

pytestmark = [pytest.mark.parity, pytest.mark.integration, pytest.mark.cuda]

COUNTS = ("iterations", "reached_cap", "products", "residual_norm")
# The device's shapes: the V-cycle's one-block kernel from levels of at most so
# many cells, and the coarsest pseudo-inverse on the device or by the CPU core.
SHAPES = [(600, False), (0, False), (100000, False), (600, True)]


def _bits(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def _differ(a: object, b: object) -> int:
    """How many values of two arrays differ in any of their 64 bits; -1 for shapes."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        return -1
    return int(np.count_nonzero(_bits(x) != _bits(y)))


def _device(
    room: Room, block_cells: int = 600, on_host: bool = False
) -> "_cfdcore.DevicePressureCorrector2":
    """The device's corrector built from the room's own arguments, in a shape."""
    config = room.config
    grid = core_backend.core_grid(room.mesh)
    return _cfdcore.DevicePressureCorrector2(
        grid,
        room.mesh.dx_cell,
        room.mesh.dy_cell,
        _outlets(room),
        FLUID,
        config.rho,
        config.alpha_pressure,
        config.pressure_rtol,
        RESIDUAL_FLOOR * room.reference.flux_scale,
        config.max_pressure_iter,
        config.pressure_preconditioner,
        LEVELS,
        block_cells=block_cells,
        coarsest_on_host=on_host,
    )


def _outlets(room: Room) -> list[np.ndarray]:
    """The left, right, bottom and top edges' outlets the room's corrector holds."""
    r = room.reference
    return [r._out_left, r._out_right, r._out_bottom, r._out_top]


def _rooms(name: str, preconditioner: str = MULTIGRID) -> list[Room]:
    return [_closed(name, preconditioner), _open(name, preconditioner)]


def _same_correction(got: dict, expected: dict) -> dict[str, object]:
    """What differs between two corrections' outputs, by name; empty where nothing does."""
    out: dict[str, object] = {}
    for name in FIELDS:
        if got[name] is not None or expected[name] is not None:
            n = _differ(got[name], expected[name])
            if n != 0:
                out[name] = n
    for name in COUNTS:
        a, b = got[name], expected[name]
        same = _differ(a, b) == 0 if isinstance(a, float) else a == b
        if not same:
            out[name] = (a, b)
    return out


# ---- The equation, the right-hand side and the correction by a given p' -------


@pytest.mark.parametrize("faces", ["unknowns", "some", "any"])
@pytest.mark.parametrize("spread", list(SPREADS))
@pytest.mark.parametrize("name", NAMES)
def test_the_equation_and_the_correction_by_a_given_p_prime_are_the_cores(
    name: str, spread: str, faces: str
) -> None:
    """Coefficients, d, the right-hand side and apply, closed and open (prediction (a))."""
    rng = np.random.default_rng([SEED, 103, NAMES.index(name), len(spread), len(faces)])
    for room in _rooms(name):
        device = _device(room)
        assert device.needs_pin == room.core.needs_pin
        assert device.pin_cell == room.core.pin_cell
        inputs = _planted(room, rng, SPREADS[spread], faces)
        with np.errstate(all="ignore"):
            expected = room.core.coefficients(*inputs.diagonals)
        got = device.coefficients(*inputs.diagonals)
        assert {n: _differ(got[n], expected[n]) for n in FIVE} == dict.fromkeys(FIVE, 0)
        assert [
            _differ(a, b)
            for a, b in zip(
                device.face_d(*inputs.diagonals),
                room.core.face_d(*inputs.diagonals),
                strict=True,
            )
        ] == [0, 0]
        assert (
            _differ(
                device.right_hand_side(*inputs.stars, *inputs.diagonals),
                room.core.right_hand_side(*inputs.stars, *inputs.diagonals),
            )
            == 0
        )
        solved = rng.standard_normal(inputs.p.shape)
        got = device.apply(*inputs.arguments, solved)
        expected = room.core.apply(*inputs.arguments, solved)
        assert {n: _differ(got[n], expected[n]) for n in FIELDS} == dict.fromkeys(
            FIELDS, 0
        )


# ---- The whole correction -------------------------------------------------------


# Each preconditioner with each shape it has: jacobi forms no coarsest level, so
# the option of the coarsest pseudo-inverse on the host is not one of its.
SOLVES = [
    (preconditioner, shape)
    for preconditioner in (PRESSURE_JACOBI, MULTIGRID)
    for shape in SHAPES
    if preconditioner == MULTIGRID or not shape[1]
]


@pytest.mark.parametrize(
    ("preconditioner", "shape"),
    SOLVES,
    ids=[f"{p}-block{s[0]}-host{int(s[1])}" for p, s in SOLVES],
)
@pytest.mark.parametrize("name", NAMES)
def test_a_correction_is_the_cores_bit_for_bit(
    name: str, preconditioner: str, shape: tuple[int, bool]
) -> None:
    """Every field and count of a correction, closed and open, in every shape (prediction (a))."""
    rng = np.random.default_rng([SEED, 1031, NAMES.index(name)])
    for room in _rooms(name, preconditioner):
        device = _device(room, *shape)
        for _call in range(2):
            inputs = _planted(room, rng)
            expected = room.core.correct(*inputs.arguments)
            got = device.correct(*inputs.arguments)
            assert _same_correction(got, expected) == {}
            # Without p' crossing back: the same fields and counts.
            again = device.correct(*inputs.arguments, with_p_prime=False)
            assert again["p_prime"] is None
            assert _same_correction(again, {**expected, "p_prime": None}) == {}
        assert device.recordings() == 1


@pytest.mark.parametrize("opened", [False, True], ids=["closed", "open"])
@pytest.mark.parametrize("ny", [1, 2, 3, 5, 9, 16, 17])
def test_small_rooms_of_every_shape_are_the_cores(ny: int, opened: bool) -> None:
    """Rows and columns of one cell, odd sides, at the cap and to the stop."""
    rng = np.random.default_rng([SEED, 1032, ny, int(opened)])
    for nx in (1, 2, 7, 8, 9, 33):
        if nx * ny < 2:
            continue
        for max_iter in (1, 3, 400):
            # A row or a column of one cell with SOLID cells in it is parted.
            solid = 0.0 if min(nx, ny) == 1 else 0.15
            room = _small_room(ny, nx, rng, opened, solid=solid, max_iter=max_iter)
            for shape in SHAPES:
                device = _device(room, *shape)
                inputs = _planted(room, rng)
                expected = room.core.correct(*inputs.arguments)
                assert (
                    _same_correction(device.correct(*inputs.arguments), expected) == {}
                )


def test_a_change_of_shape_keeps_every_bit() -> None:
    """The shape changed on one corrector: the graph is recorded again, the bits are the same."""
    room = _closed(CAVITY)
    rng = np.random.default_rng([SEED, 1033])
    inputs = _planted(room, rng)
    expected = room.core.correct(*inputs.arguments)
    device = _device(room)
    for block, on_host in [(0, False), (40, True), (2400, False), (600, True)]:
        device.block_cells = block
        device.coarsest_on_host = on_host
        assert (device.block_cells, device.coarsest_on_host) == (block, on_host)
        assert _same_correction(device.correct(*inputs.arguments), expected) == {}
    nodes = device.nodes()
    assert nodes["outside"] > 0 and nodes["per_iteration"] > 0


# ---- The multigrid, the operator, the conjugate gradients ----------------------


@pytest.mark.parametrize("block_cells", [0, 40, 600, 100000])
@pytest.mark.parametrize("name", NAMES)
def test_the_hierarchy_and_a_cycle_are_the_cores(name: str, block_cells: int) -> None:
    """Every level's arrays and smoother, the coarsest matrix and inverse, a V-cycle."""
    rng = np.random.default_rng([SEED, 1034, NAMES.index(name)])
    for room in _rooms(name):
        _c, five = _system(room, _planted(room, rng))
        for sweeps in (1, 2, 3):
            levels = (LEVELS[0], sweeps, *LEVELS[2:])
            core = _cfdcore.Multigrid2(*five, levels)
            device = _cfdcore.DeviceMultigrid2(*five, levels, block_cells=block_cells)
            for got, expected in zip(device.levels(), core.levels(), strict=True):
                for key in (*FIVE, "smoother"):
                    if expected[key] is None:
                        assert got[key] is None
                    else:
                        assert _differ(got[key], expected[key]) == 0, key
            assert _differ(device.coarsest_matrix(), core.coarsest_matrix()) == 0
            assert _differ(device.coarsest_inverse(), core.coarsest_inverse()) == 0
            r = rng.standard_normal(five[0].shape)
            assert _differ(device.cycle(r), core.cycle(r)) == 0


@pytest.mark.parametrize("project", [False, True])
@pytest.mark.parametrize("preconditioner", [PRESSURE_JACOBI, MULTIGRID])
@pytest.mark.parametrize("name", NAMES)
def test_the_operator_the_preconditioner_and_the_solve_are_the_cores(
    name: str, preconditioner: str, project: bool
) -> None:
    """apply_operator, the preconditioner and pressure_cg at the cap and to the stop."""
    rng = np.random.default_rng([SEED, 1035, NAMES.index(name), int(project)])
    for room in _rooms(name):
        _c, five = _system(room, _planted(room, rng))
        x = rng.standard_normal(five[0].shape)
        assert (
            _differ(
                _cfdcore.device_apply_operator(*five, x),
                _cfdcore.apply_operator(*five, x),
            )
            == 0
        )
        r = np.where(five[0] > 0.0, rng.standard_normal(five[0].shape), 0.0)
        assert (
            _differ(
                _cfdcore.device_pressure_precondition(
                    *five, r, preconditioner, project, LEVELS
                ),
                _cfdcore.pressure_precondition(
                    *five, r, preconditioner, project, LEVELS
                ),
            )
            == 0
        )
        for rtol, max_iter in ((1e-9, 400), (0.0, 1), (0.0, 4)):
            arguments = (*five, r, rtol, 0.0, max_iter, preconditioner, project, LEVELS)
            got = _cfdcore.device_pressure_cg(*arguments)
            expected = _cfdcore.pressure_cg(*arguments)
            assert _differ(got["x"], expected["x"]) == 0
            assert {k: got[k] for k in COUNTS} == {k: expected[k] for k in COUNTS}
        zero = _cfdcore.device_pressure_cg(
            *five, np.zeros_like(r), 1e-9, 0.0, 400, preconditioner, project, LEVELS
        )
        assert zero["iterations"] == 0 and not zero["x"].any()


@pytest.mark.parametrize("shape", COARSEST, ids=lambda s: f"{s[0]}x{s[1]}")
def test_the_pseudo_inverse_of_planted_coarsest_systems_is_the_cores(
    shape: tuple[int, int],
) -> None:
    """Closed (singular), parted by SOLID cells and with an outlet's term (prediction (a))."""
    for _case, five in planted_coarsest(shape):
        matrix = _cfdcore.Multigrid2(*five, LEVELS).coarsest_matrix()
        for rcond in (core_backend.PINV_RCOND, 0.0, 1e-6):
            assert (
                _differ(
                    _cfdcore.device_pseudo_inverse(matrix, rcond),
                    _cfdcore.pseudo_inverse(matrix, rcond),
                )
                == 0
            )
    for bad in (np.nan, np.inf):
        matrix = np.eye(6) * 2.0
        matrix[0, 0] = bad
        assert np.isnan(
            _cfdcore.device_pseudo_inverse(matrix, core_backend.PINV_RCOND)
        ).all()


# ---- The refusals ---------------------------------------------------------------


def _raised(call: object) -> tuple[type, str] | None:
    try:
        call()
    # Any exception: its type and its words are what the two correctors are compared by.
    except Exception as error:
        return type(error), str(error)
    return None


def _renamed(raised: tuple[type, str] | None) -> tuple[type, str] | None:
    if raised is None:
        return None
    return raised[0], raised[1].replace(
        "DevicePressureCorrector2", "PressureCorrector2"
    )


def test_the_constructions_refusals_are_the_cores() -> None:
    """Components the correction cannot solve, keys out of range, arrays of another kind."""
    room = _open(NAMES[0])
    mesh = room.mesh
    flags = _outlets(room)
    base = [
        core_backend.core_grid(mesh),
        mesh.dx_cell,
        mesh.dy_cell,
        flags,
        FLUID,
        1.2,
        0.3,
        1e-9,
        0.0,
        100,
        MULTIGRID,
        LEVELS,
    ]
    ny, nx = mesh.cell_type.shape
    closed = [np.zeros(n, dtype=bool) for n in (ny, ny, nx, nx)]
    for at, value in [
        (1, mesh.dx_cell[:-1]),
        (1, np.where(np.arange(nx) == 0, -1.0, mesh.dx_cell)),
        (3, flags[:3]),
        (3, [flags[0], flags[1], flags[2], np.zeros(nx + 1, dtype=bool)]),
        (5, 0.0),
        (6, float("nan")),
        (7, 1.0),
        (8, -1.0),
        (9, 0),
        (9, True),
        (10, "conjugate"),
        (11, (0, 1, 0.5, 1e-12, 1e-15)),
        (11, (64, 1, 0.5)),
    ]:
        changed = list(base)
        changed[at] = value
        expected = _raised(lambda c=changed: _cfdcore.PressureCorrector2(*c))
        assert expected is not None, at
        assert _renamed(
            _raised(lambda c=changed: _cfdcore.DevicePressureCorrector2(*c))
        ) == (expected), at
    # The device's own: a shape that is not one.
    with pytest.raises(ValueError, match="block_cells"):
        _cfdcore.DevicePressureCorrector2(*base, block_cells=-1)
    jacobi = list(base)
    jacobi[10] = PRESSURE_JACOBI
    with pytest.raises(ValueError, match="no coarsest level"):
        _cfdcore.DevicePressureCorrector2(*jacobi, coarsest_on_host=True)
    two = SimpleNamespace(
        **{k: getattr(mesh, k) for k in ("x", "xc", "y", "yc", "dx_cell", "dy_cell")}
    )
    cell_type = mesh.cell_type.copy()
    cell_type[:, nx // 2] = SOLID  # a wall parting a closed room in two
    two.cell_type = cell_type
    parted = [core_backend.core_grid(two), *base[1:3], closed, *base[4:]]
    expected = _raised(lambda: _cfdcore.PressureCorrector2(*parted))
    assert expected is not None and "connected components" in expected[1]
    assert (
        _renamed(_raised(lambda: _cfdcore.DevicePressureCorrector2(*parted)))
        == expected
    )


def test_the_calls_refusals_and_statuses_are_the_cores() -> None:
    """Arrays of another shape, a system not dominant and a division by zero."""
    room = _closed(NAMES[0])
    device = _device(room)
    rng = np.random.default_rng([SEED, 1036])
    inputs = _planted(room, rng)
    cut = np.ascontiguousarray
    for args in [
        (cut(inputs.u_star[:, :-1]), inputs.v_star, *inputs.diagonals, inputs.p),
        (*inputs.stars, inputs.a_p_u, cut(inputs.a_p_v[:-1]), inputs.p),
        (*inputs.stars, *inputs.diagonals, cut(inputs.p[:-1])),
        (*inputs.stars, *inputs.diagonals, inputs.p.astype(np.float32)),
    ]:
        expected = _raised(lambda a=args: room.core.correct(*a))
        assert expected is not None
        got = _raised(lambda a=args: device.correct(*a))
        if expected[0] is TypeError:
            # nanobind's refusal of an array's kind names each method's signature.
            assert got is not None and got[0] is TypeError
        else:
            assert _renamed(got) == expected
    # A system not dominant, and p . A p of zero, through the five-point solve.
    _c, five = _system(room, inputs)
    five = [a.copy() for a in five]
    five[0][2, 3] *= 0.5
    r = np.ones_like(five[0])
    args = (*five, r, 1e-9, 0.0, 100, MULTIGRID, False, LEVELS)
    expected = _raised(lambda: _cfdcore.pressure_cg(*args))
    assert expected is not None and "dominant" in expected[1]
    assert _raised(lambda: _cfdcore.device_pressure_cg(*args)) == expected
    pair = [np.array([[1.0, 1.0]]), np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])]
    pair += [np.zeros((1, 2)), np.zeros((1, 2))]
    args = (*pair, np.ones((1, 2)), 1e-9, 0.0, 100, PRESSURE_JACOBI, False, LEVELS)
    expected = _raised(lambda: _cfdcore.pressure_cg(*args))
    assert expected is not None and "division_by_zero" in expected[1]
    assert _raised(lambda: _cfdcore.device_pressure_cg(*args)) == expected


# ---- A steady solve under cuda ----------------------------------------------------


@pytest.mark.parametrize(("name", "mode"), CASES)
def test_a_steady_solve_under_cuda_is_the_cores(name: str, mode: str) -> None:
    """Flow2 with the device's correction against the CPU core's: every field and record."""
    raw = _raw(name, mode, max_simple_iter=60)
    solves = {}
    for backend in ("core", "cuda"):
        keyed = copy.deepcopy(raw)
        keyed["solver"]["backend"] = backend
        solves[backend], _kept = _whole(core_backend.CoreSolver, keyed)
    assert solves["cuda"]._modules.device is not None
    assert solves["core"]._modules.device is None
    _assert_same_solve(solves["cuda"], solves["core"])
    for key in ("pressure_iterations", "pressure_products"):
        assert solves["cuda"].rule_readings[key] == solves["core"].rule_readings[key]


def test_a_flow2_refuses_a_device_correction_of_another_grid_or_kind() -> None:
    """The device argument of Flow2: a corrector on another grid, or another object."""
    raw = _raw("cavity", "laminar", max_simple_iter=5)
    raw["solver"]["backend"] = "cuda"
    solver, _ = _whole(core_backend.CoreSolver, raw)
    modules = solver._modules
    config = solver._config
    arguments = [
        modules.grid,
        modules.predictor,
        modules.corrector,
        modules.outlets,
        None,
        None,
        FLUID,
        config.mu,
        config.rho,
        config.mu / config.rho,
        1.0,
        solver.reference_velocity,
        ("velocity_step", 1e-6),
        None,
    ]
    _cfdcore.Flow2(*arguments, device=modules.device)
    other = PressureCorrector(solver._mesh, config, solver._boundary)
    elsewhere = core_backend.device_pressure_corrector(
        solver._mesh, config, solver._boundary, other
    )
    with pytest.raises(ValueError, match="another grid"):
        _cfdcore.Flow2(*arguments, device=elsewhere)
    with pytest.raises(TypeError, match="DevicePressureCorrector2"):
        _cfdcore.Flow2(*arguments, device=modules.corrector)

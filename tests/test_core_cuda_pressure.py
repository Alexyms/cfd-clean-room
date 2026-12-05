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

import collections
import copy
import dataclasses
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src import core_backend
from src.boundary_staggered import StaggeredBoundary
from src.config import MULTIGRID, PRESSURE_JACOBI
from src.mesh import FLUID, SOLID
from src.pressure import RESIDUAL_FLOOR, PressureCorrector
from src.solver_staggered import StaggeredSolver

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
    SMALL,
    _assert_same_solve,
    _configured,
    _raw,
    _whole,
)
from tests.test_core_pressure import (  # noqa: E402 -- after the module's skips
    CAVITY,
    COARSEST,
    EDGES,
    FIELDS,
    FIVE,
    LEVELS,
    NAMES,
    SEED,
    SPREADS,
    Room,
    _closed,
    _handed,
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


def _arguments(room: Room, **changed: object) -> tuple[object, ...]:
    """The arguments both correctors are built from: the room's own, some replaced.

    Parameters
    ----------
    room : Room
        Supplies the mesh, the outlets and the configuration.
    **changed : object
        Any of ``rtol``, ``floor``, ``max_iter`` and ``method`` in place of the
        room's own.
    """
    config = room.config
    keys = {
        "rtol": config.pressure_rtol,
        "floor": RESIDUAL_FLOOR * room.reference.flux_scale,
        "max_iter": config.max_pressure_iter,
        "method": config.pressure_preconditioner,
        **changed,
    }
    return (
        core_backend.core_grid(room.mesh),
        room.mesh.dx_cell,
        room.mesh.dy_cell,
        _outlets(room),
        FLUID,
        config.rho,
        config.alpha_pressure,
        keys["rtol"],
        keys["floor"],
        keys["max_iter"],
        keys["method"],
        LEVELS,
    )


def _device(
    room: Room, block_cells: int = 600, on_host: bool = False, **changed: object
) -> "_cfdcore.DevicePressureCorrector2":
    """The device's corrector built from the room's own arguments, in a shape."""
    return _cfdcore.DevicePressureCorrector2(
        *_arguments(room, **changed), block_cells=block_cells, coarsest_on_host=on_host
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


# ---- The conjugate gradients' restart after a missed confirmation ----------------

# Relative tolerances at the edge of what double precision reaches, where the
# recursion's residual meets the stop and the true residual does not: the loop
# confirms a stop on the true residual, restarts its direction from it where it
# misses, and counts the confirmation as a product. The CPU core's own module
# reaches the branch by LEVELS_OF_RTOL (test_core_pressure.py); a device whose
# restart, or whose count of the products after a miss, was wrong would pass
# every tolerance above 1e-12 (prompt 103b, test B1).
RESTART_RTOLS = (1e-14, 1e-15, 1e-16)
RESTART_CAPS = (400, 12)
RESTART_SHAPES = [
    (2, 5),
    (3, 7),
    (9, 13),
    (12, 40),
    (9, 9),
    (30, 33),
    (5, 33),
    (17, 12),
]
# The least a sweep must take of each ending, so that a change of the planted
# rooms or of the arithmetic that stops them reaching the branch fails here and
# does not leave the tests below checking nothing.
RESTART_LEAST = {("stop", True): 4, ("cap", True): 8}


def _ending(got: dict) -> tuple[str, bool]:
    """How a solve ended, and whether a confirmation missed on the way.

    A stop is confirmed on the true residual once at least, and the solve's
    products are its iterations and its confirmations; at the cap they are the
    iterations, the confirmations that missed and the cap's own. Either way
    the products beyond the iterations and one are the misses.
    """
    missed = got["products"] - got["iterations"] - 1
    return ("cap" if got["reached_cap"] else "stop", missed > 0)


def _outcome(call: object) -> object:
    """What a solve returned, or the breakdown it raised by type and words."""
    try:
        return call()
    except _cfdcore.PressureBreakdown as error:
        return type(error), str(error)


def _restart_rooms(preconditioner: str) -> list[tuple[bool, Room, object]]:
    """Small rooms of RESTART_SHAPES, closed and open, with a planted correction each."""
    out = []
    for opened in (False, True):
        for index, shape in enumerate(RESTART_SHAPES):
            rng = np.random.default_rng(
                [SEED, 1037, int(opened), len(preconditioner), index]
            )
            room = _small_room(*shape, rng, opened, preconditioner)
            out.append((opened, room, _planted(room, rng)))
    return out


@pytest.mark.parametrize("preconditioner", [PRESSURE_JACOBI, MULTIGRID])
def test_the_solve_restarts_after_a_missed_confirmation_as_the_core_does(
    preconditioner: str,
) -> None:
    """pressure_cg at the edge of double precision: counts, flag and x the core's (test B1)."""
    endings: collections.Counter = collections.Counter()
    for opened, room, inputs in _restart_rooms(preconditioner):
        _c, five = _system(room, inputs)
        f = _handed(room, inputs)
        for rtol, cap in itertools.product(RESTART_RTOLS, RESTART_CAPS):
            arguments = (*five, f, rtol, 0.0, cap, preconditioner, not opened, LEVELS)
            expected = _outcome(lambda a=arguments: _cfdcore.pressure_cg(*a))
            got = _outcome(lambda a=arguments: _cfdcore.device_pressure_cg(*a))
            if isinstance(expected, tuple):
                assert got == expected
                continue
            assert _differ(got["x"], expected["x"]) == 0
            assert {k: got[k] for k in COUNTS} == {k: expected[k] for k in COUNTS}
            endings[_ending(expected)] += 1
    for ending, least in RESTART_LEAST.items():
        assert endings[ending] >= least, (ending, dict(endings))


@pytest.mark.parametrize(
    ("preconditioner", "on_host"),
    [(PRESSURE_JACOBI, False), (MULTIGRID, False), (MULTIGRID, True)],
    ids=["jacobi", "multigrid", "multigrid-host-inverse"],
)
def test_a_correction_restarts_after_a_missed_confirmation_as_the_core_does(
    preconditioner: str, on_host: bool
) -> None:
    """The corrector in each form of its graph, to the edge of double precision (test B1)."""
    endings: collections.Counter = collections.Counter()
    for _opened, room, inputs in _restart_rooms(preconditioner):
        for rtol, cap in itertools.product(RESTART_RTOLS, RESTART_CAPS):
            # No floor: the stop is the tolerance's alone, which is the one a
            # missed confirmation needs.
            changed = {"rtol": rtol, "floor": 0.0, "max_iter": cap}
            core = _cfdcore.PressureCorrector2(*_arguments(room, **changed))
            device = _device(room, 600, on_host, **changed)
            arguments = inputs.arguments
            expected = _outcome(lambda c=core, a=arguments: c.correct(*a))
            got = _outcome(lambda d=device, a=arguments: d.correct(*a))
            if isinstance(expected, tuple):
                assert got == expected
                continue
            assert _same_correction(got, expected) == {}
            endings[_ending(expected)] += 1
    for ending, least in RESTART_LEAST.items():
        assert endings[ending] >= least, (ending, dict(endings))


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
    """The solve under cuda, its corrections the device's, against the CPU core's."""
    raw = _raw(name, mode, max_simple_iter=60)
    solves = {}
    for backend in ("core", "cuda"):
        keyed = copy.deepcopy(raw)
        keyed["solver"]["backend"] = backend
        solves[backend], _kept = _whole(core_backend.CoreSolver, keyed)
    assert solves["core"]._modules.device is None
    _assert_solved_on_the_device(solves)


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
    # The device's corrector among the device's modules (prompt 105).
    _cfdcore.Flow2(*arguments, device=modules.device.corrector)
    other = PressureCorrector(solver._mesh, config, solver._boundary)
    elsewhere = core_backend.device_pressure_corrector(
        solver._mesh, config, solver._boundary, other
    )
    with pytest.raises(ValueError, match="another grid"):
        _cfdcore.Flow2(*arguments, device=elsewhere)
    with pytest.raises(TypeError, match="DevicePressureCorrector2"):
        _cfdcore.Flow2(*arguments, device=modules.corrector)


def _one_outlet_raw(edge: str, **solver: object) -> dict:
    """The flow tests' small room with its pressure outlet on one edge alone.

    The room has an outlet on every edge, which a corrector handed two edges'
    flags in each other's order solves the same; with one edge's alone the
    order is read (prompt 103b, test B2).
    """
    raw = _raw(SMALL, "laminar", **solver)
    raw["boundaries"] = {
        name: spec
        for name, spec in raw["boundaries"].items()
        if spec["type"] != "pressure_outlet" or spec["location"] == edge
    }
    return raw


def _solved_under(raw: dict) -> dict[str, StaggeredSolver]:
    """A steady solve of one configuration under each backend."""
    solves = {}
    for backend in ("core", "cuda"):
        keyed = copy.deepcopy(raw)
        keyed["solver"]["backend"] = backend
        solves[backend], _kept = _whole(core_backend.CoreSolver, keyed)
    return solves


def _assert_solved_on_the_device(solves: dict[str, StaggeredSolver]) -> None:
    """The cuda solve is the core's, and its corrections were the device's own."""
    # Since prompt 105 the whole outer iteration is the device's under cuda: the
    # corrections are recorded into the device flow solve's graph of a chunk, which
    # the solver keeps for the march. A solve whose outer iteration ran on the CPU
    # core keeps none.
    flow = solves["cuda"].device_flow
    assert isinstance(flow, _cfdcore.DeviceFlow2)
    assert flow.recordings >= 1
    _assert_same_solve(solves["cuda"], solves["core"])
    for key in ("pressure_iterations", "pressure_products"):
        assert solves["cuda"].rule_readings[key] == solves["core"].rule_readings[key]


@pytest.mark.parametrize("cap", [None, 2], ids=["to the stop", "capped"])
@pytest.mark.parametrize("edge", EDGES)
def test_a_steady_solve_with_an_outlet_on_one_edge_is_the_cores(
    edge: str, cap: int | None
) -> None:
    """Each edge's outlet alone, to the stop and at a cap that binds (test B2)."""
    keys: dict[str, object] = {"max_simple_iter": 15}
    if cap is not None:
        keys["max_pressure_iter"] = cap
    raw = _one_outlet_raw(edge, **keys)
    mesh, config = _configured(copy.deepcopy(raw))
    outlets = StaggeredBoundary(mesh, config).pressure_outlets()
    assert {e: bool(o.is_outlet.any()) for e, o in outlets.items()} == {
        e: e == edge for e in EDGES
    }
    solves = _solved_under(raw)
    _assert_solved_on_the_device(solves)
    if cap is not None:
        # The cap binds where the solve says it did, and the solve is the core's.
        assert solves["core"].pressure_cap_hits > 0
        assert solves["cuda"].pressure_cap_hits == solves["core"].pressure_cap_hits


@pytest.mark.parametrize(("name", "mode"), CASES)
def test_a_capped_steady_solve_under_cuda_is_the_cores(name: str, mode: str) -> None:
    """The product room and the cavity at a cap of three iterations a correction (test B2)."""
    raw = _raw(name, mode, max_simple_iter=15, max_pressure_iter=3)
    solves = _solved_under(raw)
    _assert_solved_on_the_device(solves)
    assert solves["core"].pressure_cap_hits > 0
    assert solves["cuda"].pressure_cap_hits == solves["core"].pressure_cap_hits


# ---- The eigensolver's status, and a CUDA error in a correction ----------------

# Finite matrices whose rotations cannot turn: two eigenvalues so far apart that
# the square of their difference overflows, with a coupling large enough that
# the pair is not taken for orthogonal. t comes out zero, nothing rotates, and
# the sweeps run out, which is the status not_converged (prompt 103b, review S2).
RUNAWAY = [
    np.array([[1e155, 1e149], [1e149, 1e145]]),
    np.array([[1e155, 1e150, 0.0], [1e150, 1e146, 0.0], [0.0, 0.0, 1.0]]),
]


def test_a_matrix_whose_rotations_overflow_is_not_converged_as_the_core_says() -> None:
    """pseudo_inverse of finite matrices the eigensolver runs out of sweeps on."""
    for matrix in RUNAWAY:
        assert np.isfinite(matrix).all()
        expected = _outcome(
            lambda m=matrix: _cfdcore.pseudo_inverse(m, core_backend.PINV_RCOND)
        )
        # The guard: the CPU core ends in the status the device is to share.
        assert isinstance(expected, tuple) and "not_converged" in expected[1]
        got = _outcome(
            lambda m=matrix: _cfdcore.device_pseudo_inverse(m, core_backend.PINV_RCOND)
        )
        assert got == expected


@pytest.mark.parametrize(
    "on_host", [False, True], ids=["device-inverse", "host-inverse"]
)
@pytest.mark.parametrize("opened", [False, True], ids=["closed", "open"])
def test_a_coarsest_level_that_does_not_converge_ends_the_correction_as_the_cores_does(
    opened: bool, on_host: bool
) -> None:
    """Momentum diagonals of 1e-155: the coarsest matrix's entries overflow the rotations."""
    room = _rooms(NAMES[0])[int(opened)]
    rng = np.random.default_rng([SEED, 1038, int(opened)])
    inputs = _planted(room, rng)
    runaway = dataclasses.replace(
        inputs, a_p_u=inputs.a_p_u * 1e-155, a_p_v=inputs.a_p_v * 1e-155
    )
    device = _device(room, 600, on_host)
    expected = _outcome(lambda: room.core.correct(*runaway.arguments))
    assert isinstance(expected, tuple) and "not_converged" in expected[1]
    assert _outcome(lambda: device.correct(*runaway.arguments)) == expected
    # The failure leaves the corrector as it was: the next correction is the core's.
    assert (
        _same_correction(
            device.correct(*inputs.arguments), room.core.correct(*inputs.arguments)
        )
        == {}
    )


_POISON_CHILD = """
import ctypes, json, sys

import numpy as np

import _cfdcore
from src import core_backend
from tests.test_core_cuda_pressure import _device
from tests.test_core_flow import _configured, _raw, _solver
from tests.test_core_pressure import CAVITY, SEED, _closed, _planted

PTX = b'''
.version 7.0
.target sm_50
.address_size 64
.visible .entry fault()
{
    .reg .u64 %rd<2>;
    .reg .u32 %r<2>;
    mov.u64 %rd1, 0;
    mov.u32 %r1, 1;
    st.global.u32 [%rd1], %r1;
    ret;
}
'''


def poison():
    # A kernel that stores through a null pointer, on the context the module
    # runs in: its fault is sticky, so every later call of the process fails.
    cuda = ctypes.CDLL("libcuda.so.1")
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    assert cuda.cuModuleLoadData(ctypes.byref(module), PTX) == 0
    assert cuda.cuModuleGetFunction(ctypes.byref(function), module, b"fault") == 0
    assert cuda.cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, None, None, None) == 0
    return cuda.cuCtxSynchronize()


def failure(call):
    try:
        call()
    except _cfdcore.DeviceError as error:
        return {
            "kind": error.kind,
            "error": error.error,
            "call": error.call,
            "message": error.message,
            "text": str(error),
            "runtime": isinstance(error, RuntimeError),
        }
    return None


scenario = sys.argv[1]
room = _closed(CAVITY)
inputs = _planted(room, np.random.default_rng([SEED, 1039]))
if scenario == "solve":
    raw = _raw("cavity", "laminar", max_simple_iter=5)
    raw["solver"]["backend"] = "cuda"
    mesh, config = _configured(raw)
    solver = _solver(core_backend.CoreSolver, mesh, config)
    poisoned = poison()
    raised = failure(solver.solve_steady)
else:
    device = _device(room)
    if scenario == "replay":
        device.correct(*inputs.arguments)
    poisoned = poison()
    raised = failure(lambda: device.correct(*inputs.arguments))
print(json.dumps({"poisoned": poisoned, "raised": raised}))
"""


@pytest.mark.parametrize("scenario", ["record", "replay", "solve"])
def test_a_cuda_error_in_a_correction_is_a_device_error(scenario: str) -> None:
    """A fault in the context ends the correction as _cfdcore.DeviceError (review S2).

    The fault is made from outside the module, by the driver, in a process of its
    own because it is sticky: ``record`` meets it as the first correction records
    its graph, ``replay`` as a recorded graph is launched, and ``solve`` as the
    flow solve's first correction, which must carry it out of ``solve_steady``.
    """
    root = Path(__file__).resolve().parents[1]
    ran = subprocess.run(
        [sys.executable, "-c", _POISON_CHILD, scenario],
        capture_output=True,
        text=True,
        cwd=root,
        timeout=600,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr[-2000:]
    result = json.loads(ran.stdout.strip().splitlines()[-1])
    # 700 is cudaErrorIllegalAddress: the fault itself, so the test made one.
    assert result["poisoned"] == 700
    raised = result["raised"]
    assert raised is not None, "the correction returned after the context was faulted"
    assert raised["kind"] == "device_error"
    assert raised["error"] == 700
    assert raised["call"] and raised["message"] and raised["runtime"]
    assert raised["text"].startswith("device_error: ")


# ---- Corners the planted inputs above do not reach (test S3) --------------------


@pytest.mark.parametrize("zero", [0.0, -0.0], ids=["+0", "-0"])
def test_the_right_hand_side_of_velocities_at_rest_is_the_cores(zero: float) -> None:
    """A closed room at rest: the mean's sum starts from +0.0, so no value is -0.0."""
    for name in NAMES[:3]:
        room = _closed(name)
        inputs = _planted(room, np.random.default_rng([SEED, 1040]))
        rest = tuple(np.full_like(a, zero) for a in inputs.stars)
        got = _device(room).right_hand_side(*rest, *inputs.diagonals)
        expected = room.core.right_hand_side(*rest, *inputs.diagonals)
        assert _differ(got, expected) == 0


def test_a_pin_cell_without_an_equation_is_corrected_as_the_core_does() -> None:
    """The pin's own update, where its cell has no diagonal on any of its four faces."""
    room = _closed(NAMES[0])
    assert room.core.needs_pin
    device = _device(room)
    j, i = room.core.pin_cell
    rng = np.random.default_rng([SEED, 1041])
    inputs = _planted(room, rng)
    a_u, a_v = inputs.a_p_u.copy(), inputs.a_p_v.copy()
    a_u[j, i] = a_u[j, i + 1] = 0.0
    a_v[j, i] = a_v[j + 1, i] = 0.0
    bare = dataclasses.replace(inputs, a_p_u=a_u, a_p_v=a_v)
    # The guard: no equation at the pin, in the core's own assembly.
    assert room.core.coefficients(a_u, a_v)["a_p"][j, i] == 0.0
    solved = rng.standard_normal(inputs.p.shape)
    got = device.apply(*bare.arguments, solved)
    expected = room.core.apply(*bare.arguments, solved)
    assert {n: _differ(got[n], expected[n]) for n in FIELDS} == dict.fromkeys(FIELDS, 0)


def test_a_value_above_the_diagonal_is_not_read_by_the_pseudo_inverse() -> None:
    """The CPU core reads the lower triangle alone: a NaN or an infinity above it is no matter."""
    rng = np.random.default_rng([SEED, 1042])
    b = rng.standard_normal((6, 4))
    matrix = b @ b.T
    expected = _cfdcore.pseudo_inverse(matrix, core_backend.PINV_RCOND)
    assert np.isfinite(expected).all()
    for bad in (np.nan, np.inf, -np.inf):
        above = matrix.copy()
        above[0, 3] = bad
        got = _cfdcore.device_pseudo_inverse(above, core_backend.PINV_RCOND)
        assert _differ(got, expected) == 0
        assert (
            _differ(_cfdcore.pseudo_inverse(above, core_backend.PINV_RCOND), expected)
            == 0
        )


# Rooms of the tester's fuzz (prompt 103's test round, seeds 164 and 431) where a
# hierarchy of one level meets cells without an equation: SOLID cells whose edges
# carry outlet flags. The solve of the single level must leave those cells at zero;
# left unmasked it answered 5.7e-169 at one and -1.9e-13 at another, and the
# correction's count of iterations changed. Each is (x faces, y faces, cell types,
# outlets as left, right, bottom, top, rho, alpha, rtol, floor, cap, levels).
ONE_LEVEL_ROOMS = {
    "a column of four cells, two SOLID between": (
        [0.0, 0.06445987921826125],
        [
            0.0,
            0.05652342848665846,
            0.11904329662996421,
            0.1881957528292363,
            0.26468443299457156,
        ],
        [[FLUID], [SOLID], [SOLID], [FLUID]],
        [[False, False, True, False], [True, True, True, False], [False], [False]],
        (1.0, 0.8760626179972671, 0.999, 1e-09, 400, (64, 1, 1.0 / 3.0, 1e-06, 1e-15)),
    ),
    "three by two cells, three SOLID": (
        [0.0, 0.16197905292360798, 0.32395810584721596, 0.48593715877082394],
        [0.0, 0.14730500645640623, 0.29461001291281247],
        [[FLUID, FLUID, SOLID], [SOLID, FLUID, SOLID]],
        [[False, False], [False, False], [True, True, True], [False, False, False]],
        (0.7737737947400556, 0.7, 1e-13, 1e-13, 8, (64, 2, 0.8, 1e-06, 0.0)),
    ),
}


@pytest.mark.parametrize(
    "on_host", [False, True], ids=["device-inverse", "host-inverse"]
)
@pytest.mark.parametrize("room", list(ONE_LEVEL_ROOMS))
def test_a_hierarchy_of_one_level_leaves_solid_cells_at_zero_as_the_core_does(
    room: str, on_host: bool
) -> None:
    """Outlet flags at the edges of SOLID cells, one level: every draw of the planted inputs."""
    x, y, types, outlets, keys = ONE_LEVEL_ROOMS[room]
    rho, alpha, rtol, floor, cap, levels = keys
    cell = np.array(types, dtype=np.int32)
    x, y = np.array(x), np.array(y)
    grid = _cfdcore.Grid2(
        x, 0.5 * (x[:-1] + x[1:]), y, 0.5 * (y[:-1] + y[1:]), cell, SOLID
    )
    arguments = (
        grid,
        np.diff(x),
        np.diff(y),
        [np.array(flags, dtype=bool) for flags in outlets],
        FLUID,
        rho,
        alpha,
        rtol,
        floor,
        cap,
        MULTIGRID,
        levels,
    )
    core = _cfdcore.PressureCorrector2(*arguments)
    device = _cfdcore.DevicePressureCorrector2(*arguments, coarsest_on_host=on_host)
    standing = SimpleNamespace(mesh=SimpleNamespace(cell_type=cell))
    rng = np.random.default_rng([SEED, 1043, len(room), int(on_host)])
    compared = 0
    for faces in ("unknowns", "some", "any"):
        for _draw in range(15):
            inputs = _planted(standing, rng, faces=faces)
            expected = _outcome(lambda i=inputs: core.correct(*i.arguments))
            got = _outcome(lambda i=inputs: device.correct(*i.arguments))
            if isinstance(expected, tuple):
                assert got == expected
                continue
            assert _same_correction(got, expected) == {}
            compared += 1
    assert compared >= 10, compared


def _equal_but_for_nan_bits(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two arrays are NaN in the same places and equal in every bit elsewhere."""
    nan = np.isnan(a)
    return bool(np.array_equal(nan, np.isnan(b))) and _differ(a[~nan], b[~nan]) == 0


def test_a_nan_in_a_velocity_is_a_nan_in_the_same_places_as_the_cores() -> None:
    """The right-hand side and the correction of a predicted velocity that holds a NaN.

    The CPU core's invalid operations write a NaN with its sign bit set and the
    device's without (ADR-018 C), so two NaNs differ in that bit and in no other
    value. The comparison reads whether a value is a NaN, not a NaN's bits; no
    state the solver accepts holds one.
    """
    room = _closed(NAMES[0])
    inputs = _planted(room, np.random.default_rng([SEED, 1044]))
    u = inputs.u_star.copy()
    u[3, 5] = np.nan
    device = _device(room)
    expected = room.core.right_hand_side(u, inputs.v_star, *inputs.diagonals)
    got = device.right_hand_side(u, inputs.v_star, *inputs.diagonals)
    # The guard: the NaN reaches the right-hand side the two are to share.
    assert np.isnan(expected).any()
    assert _equal_but_for_nan_bits(got, expected)
    arguments = (u, inputs.v_star, *inputs.diagonals, inputs.p)
    expected = _outcome(lambda: room.core.correct(*arguments))
    got = _outcome(lambda: device.correct(*arguments))
    if isinstance(expected, tuple):
        assert got == expected
        return
    assert all(
        _equal_but_for_nan_bits(got[name], expected[name])
        for name in FIELDS
        if name != "p_prime"
    )
    assert {k: got[k] for k in ("iterations", "reached_cap", "products")} == {
        k: expected[k] for k in ("iterations", "reached_cap", "products")
    }

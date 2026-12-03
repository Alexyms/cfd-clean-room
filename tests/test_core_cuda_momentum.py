"""The momentum predictor on the device against the CPU core's (prompt 104, ADR-018 C and K, 7).

``_cfdcore.DeviceMomentumPredictor2`` against ``_cfdcore.MomentumPredictor2``,
built from the same arguments and handed the same inputs, every output bit for
bit: u*, v* and both diagonals of ``predict``; each component's neighbour
coefficients, diagonal and source (at the unknowns) of ``coefficients``; and
``stencil_viscosity``. On prompt 87's meshes and the vents' and the shelf's,
with the planted flows of ``tests/test_core_momentum.py`` (values over
fourteen decades, smooth fields, signed zeros), air's viscosity, a field, a
wall viscosity and both, one sweep and several, planted edges and vents, and
small grids of every row length with planted SOLID cells; one predictor
through calls of every kind; the resident call; prompt 92's captured calls
where their records are on this machine; and the refusals. The CPU core is the
device's reference of first resort; its own parity with the NumPy reference is
``test_core_momentum.py``'s.

"Equal" is the 64 bits equal, or both values NaNs (ADR-018 C, the rule of round
1 of prompt 103): the planted inputs hold NaNs where the reference does not
read them, and a NaN the device's arithmetic makes is its own.

The module is skipped where ``_cfdcore`` is not built (an error under
``CFD_CORE_REQUIRED=1``) and where it was built without ``CFD_CORE_CUDA`` or
finds no device (a failure under ``CFD_REQUIRE_CUDA=1``).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from src import core_backend
from src.momentum import MomentumPredictor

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
    """Why the device's predictor cannot run here, or None when it can."""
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
import tests.test_core_momentum as cpu_tests  # noqa: E402 -- after the module's skips
from tests.test_core_momentum import (  # noqa: E402 -- after the module's skips
    FLOWS,
    OUTPUTS,
    ROW_HEIGHTS,
    ROW_WIDTHS,
    SEED,
    SWEEPS,
    VISCOSITIES,
    Inputs,
    PlantedBoundary,
    _boundary,
    _planted,
    _solver_config,
)
from tests.test_core_parity import ALL_MESHES, MESHES, _mesh  # noqa: E402

pytestmark = [pytest.mark.parity, pytest.mark.integration, pytest.mark.cuda]

ROOT = Path(__file__).resolve().parents[1]
# Prompt 92's captured calls (docs/reports/probe92/probe92.py capture), records
# of this machine and not files of the repository.
CAPTURES = ROOT / "results" / "builder92" / "captures"
CAPTURED = ("product80", "vents80", "cavity40", "annex216")


def _device_predictor(
    mesh: object, config: object, boundary: object
) -> "_cfdcore.DeviceMomentumPredictor2":
    """The device's predictor from the arguments ``core_backend.momentum_predictor`` hands the CPU core's."""
    edges = boundary.tangential_conditions()
    vents = boundary.vent_faces()
    return _cfdcore.DeviceMomentumPredictor2(
        core_backend.core_grid(mesh),
        mesh.dx_cell,
        mesh.dy_cell,
        mesh.dx_face,
        mesh.dy_face,
        config.rho,
        config.mu,
        config.alpha_velocity,
        config.momentum_sweeps,
        [
            (edges[e].is_dirichlet, edges[e].value, edges[e].wall_distance)
            for e in ("bottom", "top", "left", "right")
        ],
        vents.normal_u if vents.any else None,
        vents.normal_v if vents.any else None,
    )


class Pair:
    """The reference's predictor (which the planted inputs read), the CPU core's and the device's."""

    def __init__(self, mesh: object, config: object, boundary: object) -> None:
        self.mesh = mesh
        self.reference = MomentumPredictor(mesh, config, boundary)
        self.core = core_backend.momentum_predictor(mesh, config, boundary)
        self.device = _device_predictor(mesh, config, boundary)


def _small_pair(ny: int, nx: int, rng: np.random.Generator, sweeps: int) -> Pair:
    """``test_core_momentum``'s small room, its draws the same, with the device's predictor."""
    made: dict[str, tuple[object, object, object]] = {}
    room = cpu_tests._room

    def kept(mesh: object, config: object, boundary: object) -> object:
        made["arguments"] = (mesh, config, boundary)
        return room(mesh, config, boundary)

    cpu_tests._room = kept
    try:
        cpu_tests._small_room(ny, nx, rng, sweeps)
    finally:
        cpu_tests._room = room
    return Pair(*made["arguments"])


def _differ(a: np.ndarray, b: np.ndarray, where: np.ndarray | None = None) -> int:
    """Entries that differ in their 64 bits but are not both NaNs; -1 for shapes or dtypes."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return -1
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    differ = (a.view(np.uint64) != b.view(np.uint64)) & ~(np.isnan(a) & np.isnan(b))
    if where is not None:
        differ &= where
    return int(np.count_nonzero(differ))


def _assert_predict_same(pair: Pair, inputs: Inputs) -> dict[str, np.ndarray]:
    """Every output of the device's predict is the CPU core's; returns the CPU core's."""
    args = (inputs.u, inputs.v, inputs.p, inputs.mu_eff, inputs.wall_mu)
    expected = dict(zip(OUTPUTS, pair.core.predict(*args), strict=True))
    got = dict(zip(OUTPUTS, pair.device.predict(*args), strict=True))
    differ = {name: _differ(expected[name], got[name]) for name in OUTPUTS}
    assert differ == dict.fromkeys(OUTPUTS, 0)
    return expected


def _assert_coefficients_same(pair: Pair, inputs: Inputs) -> None:
    """Both components' equations, the source at the unknowns."""
    for c in (1, 0, 1):
        args = (c, inputs.u, inputs.v, inputs.p, inputs.mu_eff, inputs.wall_mu)
        expected = pair.core.coefficients(*args)
        got = pair.device.coefficients(*args)
        unknown = expected["a_p"] > 0.0
        for key in ("a_p", "a_s_plus", "a_s_minus", "a_t_plus", "a_t_minus"):
            assert _differ(expected[key], got[key]) == 0, (c, key)
        assert _differ(expected["source"], got["source"], unknown) == 0, (c, "source")


# ---- predict and the equations ----------------------------------------------


@pytest.mark.parametrize("flow", FLOWS)
@pytest.mark.parametrize("viscosity", VISCOSITIES)
@pytest.mark.parametrize("sweeps", SWEEPS)
@pytest.mark.parametrize("name", list(ALL_MESHES))
def test_predict_is_the_cores_bit_for_bit(
    name: str, sweeps: int, viscosity: str, flow: str
) -> None:
    """u*, v* and both diagonals under the room's own boundary (prediction (b))."""
    rng = np.random.default_rng(
        [SEED, 104, sweeps, VISCOSITIES.index(viscosity), FLOWS.index(flow), len(name)]
    )
    pair = Pair(_mesh(name), _solver_config(name, sweeps), _boundary(name))
    _assert_predict_same(pair, _planted(pair, flow, viscosity, rng))


@pytest.mark.parametrize("viscosity", VISCOSITIES)
@pytest.mark.parametrize("alpha", [0.5, 0.7, 1.0])
@pytest.mark.parametrize("vents", [False, True])
@pytest.mark.parametrize("name", ["80x30", "160x60-stretched", "40x15-uniform-open"])
def test_planted_edges_and_vents_are_the_cores(
    name: str, vents: bool, alpha: float, viscosity: str
) -> None:
    """Dirichlet and zero-gradient edges of planted values, and vents, every path."""
    rng = np.random.default_rng([SEED, 104, 2, int(vents), int(10 * alpha), len(name)])
    mesh = _mesh(name)
    pair = Pair(mesh, _solver_config(name, 3, alpha), PlantedBoundary(mesh, rng, vents))
    for flow in FLOWS:
        inputs = _planted(pair, flow, viscosity, rng)
        _assert_predict_same(pair, inputs)
        _assert_coefficients_same(pair, inputs)


@pytest.mark.parametrize("ny", ROW_HEIGHTS)
@pytest.mark.parametrize("nx", ROW_WIDTHS)
def test_every_row_length_is_the_cores(nx: int, ny: int) -> None:
    """Small grids with SOLID cells, edges and vents anywhere, every path and sweep count."""
    rng = np.random.default_rng([SEED, 104, 3, nx, ny])
    for viscosity in VISCOSITIES:
        for sweeps in (1, 2, 5):
            pair = _small_pair(ny, nx, rng, sweeps)
            for solid_faces in ("zero", "any"):
                flow = FLOWS[int(rng.integers(len(FLOWS)))]
                inputs = _planted(pair, flow, viscosity, rng, solid_faces)
                _assert_predict_same(pair, inputs)
                _assert_coefficients_same(pair, inputs)


@pytest.mark.parametrize("viscosity", VISCOSITIES)
@pytest.mark.parametrize("name", list(MESHES))
def test_the_coefficients_are_the_cores(name: str, viscosity: str) -> None:
    """The neighbour coefficients, the diagonal and the source of each component."""
    rng = np.random.default_rng([SEED, 104, 5, VISCOSITIES.index(viscosity), len(name)])
    mesh = _mesh(name)
    pair = Pair(mesh, _solver_config(name, 1), PlantedBoundary(mesh, rng))
    _assert_coefficients_same(pair, _planted(pair, "decades", viscosity, rng))


@pytest.mark.parametrize("name", ["80x30", "80x30-vents-shelf", "160x60-stretched"])
def test_the_stencil_viscosity_is_the_cores(name: str) -> None:
    """The wall stencil's viscosity of a field, beside the obstacles and the edges."""
    rng = np.random.default_rng([SEED, 104, 6, len(name)])
    pair = Pair(_mesh(name), _solver_config(name, 1), _boundary(name))
    mu_eff = _planted(pair, "smooth", "field", rng).mu_eff
    expected = pair.core.stencil_viscosity(mu_eff)
    got = pair.device.stencil_viscosity(mu_eff)
    assert set(got) == {"u", "v"}
    assert {key: _differ(expected[key], got[key]) for key in got} == {"u": 0, "v": 0}


def test_one_predictor_through_calls_of_every_kind_is_each_calls_own() -> None:
    """A call leaves nothing the next reads: the kinds alternate on one predictor."""
    name = "80x30-vents"
    rng = np.random.default_rng([SEED, 104, 7])
    pair = Pair(_mesh(name), _solver_config(name, 3), _boundary(name))
    for viscosity in (*VISCOSITIES, *reversed(VISCOSITIES), "air"):
        _assert_predict_same(pair, _planted(pair, "decades", viscosity, rng))
    for field, wall in ((False, False), (True, False), (False, True), (True, True)):
        assert pair.device.recordings(field, wall) == 1


def test_the_resident_call_is_predicts() -> None:
    """upload, launch and download give predict's outputs, on new arguments each time."""
    name = "160x60"
    rng = np.random.default_rng([SEED, 104, 8])
    pair = Pair(_mesh(name), _solver_config(name, 10), _boundary(name))
    for _ in range(3):
        inputs = _planted(pair, "smooth", "field-wall", rng)
        expected = pair.core.predict(
            inputs.u, inputs.v, inputs.p, inputs.mu_eff, inputs.wall_mu
        )
        pair.device.upload(inputs.u, inputs.v, inputs.p, inputs.mu_eff, inputs.wall_mu)
        pair.device.launch(True, True)
        pair.device.synchronize()
        got = pair.device.download()
        assert [_differ(a, b) for a, b in zip(expected, got, strict=True)] == [0] * 4
    # Two components, three passes and ten sweeps each.
    assert pair.device.nodes(True, True) == 26
    assert pair.device.time_resident(True, True) > 0.0


# ---- prompt 92's captured calls ----------------------------------------------


def _captured(name: str) -> list[dict[str, np.ndarray]]:
    calls: dict[str, dict[str, np.ndarray]] = {}
    with np.load(CAPTURES / f"{name}.npz") as z:
        for key in z.files:
            call, part = key.split("/")
            calls.setdefault(call, {})[part] = z[key]
    return [dict(value, call=key) for key, value in calls.items()]


@pytest.mark.parametrize("name", CAPTURED)
def test_the_captured_calls_are_the_cores(name: str) -> None:
    """Prompt 92's calls of the reference's solves, on the device and the CPU core (prediction (c))."""
    if not (CAPTURES / f"{name}.npz").exists():
        pytest.skip(f"prompt 92's captures are not on this machine: {CAPTURES}")
    sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe92"))
    import probe92

    config = probe92.case_config(name)
    mesh, boundary, _solver = probe92.solver_of(config)
    pair = Pair(mesh, config, boundary)
    predicts = 0
    for call in _captured(name):
        if str(call["call"]).startswith("stencil"):
            expected = pair.core.stencil_viscosity(call["mu_eff"])
            got = pair.device.stencil_viscosity(call["mu_eff"])
            assert {k: _differ(expected[k], got[k]) for k in got} == {"u": 0, "v": 0}
            continue
        wall = None
        if "wall_u" in call:
            wall = {"u": call["wall_u"], "v": call["wall_v"]}
        args = (call["u"], call["v"], call["p"], call.get("mu_eff"), wall)
        expected = pair.core.predict(*args)
        got = pair.device.predict(*args)
        assert [_differ(a, b) for a, b in zip(expected, got, strict=True)] == [0] * 4
        predicts += 1
    assert predicts == 10


# ---- the refusals ------------------------------------------------------------


def _raised(call: object) -> tuple[type, str] | None:
    try:
        call()
    except Exception as error:
        return type(error), str(error)
    return None


def test_the_refusals_are_the_cores() -> None:
    """Construction and calls refused with the CPU core's types and messages."""
    name = "80x30"
    mesh = _mesh(name)
    config = _solver_config(name, 2)
    boundary = _boundary(name)
    pair = Pair(mesh, config, boundary)
    rng = np.random.default_rng([SEED, 104, 9])
    good = _planted(pair, "decades", "field-wall", rng)
    bad_field = good.mu_eff.copy()
    bad_field[~np.isnan(bad_field)] *= -1.0
    cases = [
        (good.u[:, :-1], good.v, good.p, None, None),
        (good.u, good.v, good.p[1:], None, None),
        (good.u, good.v, good.p, bad_field, None),
        (good.u, good.v, good.p, good.mu_eff, {"u": good.wall_mu["u"]}),
        (good.u, good.v, good.p, good.mu_eff[:, 1:], None),
        (np.asfortranarray(good.u), good.v, good.p, None, None),
        (good.u.astype(np.float32), good.v, good.p, None, None),
    ]
    for args in cases:
        expected = _raised(lambda a=args: pair.core.predict(*a))
        assert expected is not None
        got = _raised(lambda a=args: pair.device.predict(*a))
        assert got is not None
        # nanobind's own refusal of an argument's type names the class it was
        # handed to, and names upload where upload is called.
        assert (
            got[0],
            got[1].replace("DeviceMomentumPredictor2", "MomentumPredictor2"),
        ) == expected
        uploaded = _raised(lambda a=args: pair.device.upload(*a))
        assert uploaded is not None and uploaded[0] is expected[0]
        if "incompatible function arguments" not in expected[1]:
            assert uploaded[1] == expected[1]
    raised = _raised(
        lambda: pair.device.predict(good.u, good.v, good.p, None, None, object())
    )
    assert raised is not None and raised[0] is NotImplementedError

    edges = boundary.tangential_conditions()
    tangential = [
        (edges[e].is_dirichlet, edges[e].value, edges[e].wall_distance)
        for e in ("bottom", "top", "left", "right")
    ]
    grid = core_backend.core_grid(mesh)
    base = [
        grid,
        mesh.dx_cell,
        mesh.dy_cell,
        mesh.dx_face,
        mesh.dy_face,
        config.rho,
        config.mu,
        config.alpha_velocity,
        config.momentum_sweeps,
        tangential,
    ]
    changes = {5: -1.0, 6: float("nan"), 7: 1.5, 8: 0, 9: tangential[:3]}
    for at, value in changes.items():
        args = list(base)
        args[at] = value
        expected = _raised(lambda a=args: _cfdcore.MomentumPredictor2(*a))
        assert expected is not None
        assert _raised(lambda a=args: _cfdcore.DeviceMomentumPredictor2(*a)) == expected

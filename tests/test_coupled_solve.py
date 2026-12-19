"""The coupled k-epsilon solve in the staggered solver (ECR-002 step 6, item 3).

ADR-012 D's outer iteration: the momentum prediction with mu + rho nu_t and
the wall functions' viscosity on the wall faces, the pressure correction, one
k and eps step on the corrected faces, the under-relaxed eddy viscosity. Here
the first outer iteration is rebuilt by hand from the public pieces and
compared bit for bit with the solver's; the refusals, the positivity error's
iteration, and what the solver exposes. VAL-016 is in
tests/test_turbulent_channel.py. Each planted defect of prompt 45's list for
commit B fails a test here (docs/reports/probe45/plant45.py).
"""

import math
from collections.abc import Callable
from itertools import pairwise

import numpy as np
import pytest

from src import solver_staggered
from src.boundary_staggered import StaggeredBoundary
from src.config import SimConfig
from src.mesh import FLUID, SOLID, Mesh
from src.momentum import MomentumPredictor
from src.pressure import PressureCorrector
from src.solver_staggered import FlowState, StaggeredSolver, rule_version, wall_friction
from src.staggered import FaceVelocities, allocate_fields
from src.stopping import ErrorEstimateRule, ImbalanceSummary
from src.turbulence import (
    E_WALL,
    KAPPA,
    VARIANTS,
    Y_STAR_FLOOR,
    KEpsilonModel,
    PositivityError,
    TurbulenceBoundary,
    TurbulenceConditions,
    TurbulenceState,
)
from tests import couette_reference
from tests.vent_cases import DISCHARGE, EXHAUST, INTAKE, vent_raw
from validation.transport_cases import AIR, PARTICLES, SOLVER_BLOCK

ALPHA_TURBULENCE = 0.6


def _channel(
    max_simple_iter: int = 1,
    turbulence: bool = True,
    inlet: bool = True,
    inlets: dict | None = None,
) -> SimConfig:
    """A short channel, 1.2 by 0.3 m on 12 by 6 cells, one obstacle on the floor.

    Inlet on the left at 2 m/s, pressure outlet on the right, walls at rest
    above and below. ``inlet`` False closes the left edge; ``inlets`` takes
    the left edge's segments in place of the one inlet.
    """
    boundaries = {
        "outlet": {
            "type": "pressure_outlet",
            "location": "right",
            "y_start": 0.0,
            "y_end": 0.3,
        }
    }
    if inlets is not None:
        boundaries |= inlets
    elif inlet:
        boundaries["inlet"] = {
            "type": "velocity_inlet",
            "location": "left",
            "y_start": 0.0,
            "y_end": 0.3,
            "velocity": 2.0,
            **(
                {"turbulence_intensity": 0.05, "dissipation_length": 0.03}
                if turbulence
                else {}
            ),
        }
    raw = {
        "domain": {"width": 1.2, "height": 0.3, "nx": 12, "ny": 6},
        "fluid": AIR,
        "particles": PARTICLES,
        "solver": {
            **SOLVER_BLOCK,
            "max_simple_iter": max_simple_iter,
            "stopping_rule": "error_estimate",
        },
        "boundaries": boundaries,
        "obstacles": [
            {
                "name": "step",
                "x_start": 0.5,
                "x_end": 0.7,
                "y_start": 0.0,
                "y_end": 0.05,
            }
        ],
        "sensors": [{"name": "centre", "x": 0.6, "y": 0.15}],
        "thresholds": {"5e-06": 100.0},
    }
    if turbulence:
        raw["turbulence"] = {
            "model": "k_epsilon",
            "wall_treatment": "scalable_wall_functions",
            "cfl_number": 0.5,
            "alpha_turbulence": ALPHA_TURBULENCE,
            "max_iter": 500,
            "tol": 1.0e-12,
        }
    return SimConfig.from_dict(raw)


# The left inlet split in two, 2 m/s below and 1 m/s above, with different k
# and eps, so the inflow-weighted start is not either inlet's.
TWO_INLETS = {
    "low": {
        "type": "velocity_inlet",
        "location": "left",
        "y_start": 0.0,
        "y_end": 0.15,
        "velocity": 2.0,
        "turbulence_intensity": 0.05,
        "dissipation_length": 0.03,
    },
    "high": {
        "type": "velocity_inlet",
        "location": "left",
        "y_start": 0.15,
        "y_end": 0.3,
        "velocity": 1.0,
        "turbulence_intensity": 0.2,
        "dissipation_length": 0.3,
    },
}


def _solver(config: SimConfig) -> tuple[Mesh, StaggeredBoundary, StaggeredSolver]:
    mesh = Mesh(config)
    boundary = StaggeredBoundary(mesh, config)
    return mesh, boundary, StaggeredSolver(mesh, config, boundary)


@pytest.mark.integration
class TestTheOuterIteration:
    """ADR-012 D's order, rebuilt by hand from the public pieces, bit for bit."""

    def test_the_first_outer_iteration(self) -> None:
        config = _channel(max_simple_iter=1)
        mesh, boundary, solver = _solver(config)
        solver.solve_steady()

        model = KEpsilonModel(mesh, config)
        walls = TurbulenceBoundary(mesh, config, boundary)
        predictor = MomentumPredictor(mesh, config, boundary)
        corrector = PressureCorrector(mesh, config, boundary)
        start = model.initial(*walls.initial_values())
        k_in = 1.5 * (0.05 * 2.0) ** 2
        np.testing.assert_array_equal(start.k[mesh.cell_type != 1], k_in)

        u, v, p = allocate_fields(mesh)
        boundary.apply_normal_velocity(u, v)
        u[:, -1] = u[:, -2]  # the pressure outlet's copy
        mu_eff = config.mu + config.rho * start.nu_t
        mu_eff[mesh.cell_type == 1] = config.mu
        wall_mu = walls.wall_viscosity(start.k, predictor.stencil_viscosity(mu_eff))
        prediction = predictor.predict(u, v, p, mu_eff=mu_eff, wall_mu=wall_mu)
        corrected = corrector.correct(prediction, p)
        faces = FaceVelocities.copy_of(corrected.u, corrected.v)
        stepped = model.step(start, faces, walls.conditions(start, faces))
        nu_t = (1.0 - ALPHA_TURBULENCE) * start.nu_t + ALPHA_TURBULENCE * stepped.nu_t

        assert solver.face_velocities is not None
        np.testing.assert_array_equal(solver.face_velocities.u, corrected.u)
        np.testing.assert_array_equal(solver.face_velocities.v, corrected.v)
        state = solver.turbulence_state
        assert state is not None
        np.testing.assert_array_equal(state.k, stepped.k)
        np.testing.assert_array_equal(state.eps, stepped.eps)
        np.testing.assert_array_equal(state.nu_t, nu_t)
        # The relaxation is visible: the step's own nu_t is not the state's.
        assert not np.array_equal(state.nu_t, stepped.nu_t)

    def test_the_wall_functions_reach_the_prediction(self) -> None:
        """The prediction with the wall viscosity differs from the one without."""
        config = _channel()
        mesh, boundary, _ = _solver(config)
        model = KEpsilonModel(mesh, config)
        walls = TurbulenceBoundary(mesh, config, boundary)
        predictor = MomentumPredictor(mesh, config, boundary)
        start = model.initial(*walls.initial_values())
        u, v, p = allocate_fields(mesh)
        boundary.apply_normal_velocity(u, v)
        mu_eff = config.mu + config.rho * start.nu_t
        default = predictor.stencil_viscosity(mu_eff)
        wall_mu = walls.wall_viscosity(start.k, default)
        changed = wall_mu["u"] != default["u"]
        np.testing.assert_array_equal(changed, walls.wall_faces["u"])
        with_walls = predictor.predict(u, v, p, mu_eff=mu_eff, wall_mu=wall_mu)
        without = predictor.predict(u, v, p, mu_eff=mu_eff)
        assert not np.array_equal(with_walls.a_p_u, without.a_p_u)


@pytest.mark.integration
class TestWhatTheSolverExposes:
    def test_the_state_is_read_only_and_the_stage_is_timed(self) -> None:
        _, _, solver = _solver(_channel(max_simple_iter=3))
        assert solver.turbulence_state is None
        solver.solve_steady()
        state = solver.turbulence_state
        assert isinstance(state, TurbulenceState)
        for array in (state.k, state.eps, state.nu_t):
            assert not array.flags.writeable
        assert set(solver.stage_seconds) == {
            "momentum",
            "pressure",
            "turbulence",
            "correct",
        }
        assert solver.stage_seconds["turbulence"] > 0.0

    def test_a_laminar_solve_has_no_turbulence_state(self) -> None:
        _, _, solver = _solver(_channel(max_simple_iter=3, turbulence=False))
        solver.solve_steady()
        assert solver.turbulence_state is None
        assert set(solver.stage_seconds) == {"momentum", "pressure", "correct"}

    def test_the_rule_version_is_recorded(self) -> None:
        """5 with condition (e), 3 without; the function agrees without a solver."""
        config, laminar_config = _channel(), _channel(turbulence=False)
        _, _, coupled = _solver(config)
        _, _, laminar = _solver(laminar_config)
        assert laminar.rule_version == rule_version(laminar_config) == 6
        assert coupled.rule_version == rule_version(config) == 6

    def test_condition_e_receives_the_largest_change_of_nu_t(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each outer iteration hands the rule the largest nu_t change over live cells.

        Test 45 B1: the step (e) is fed was pinned by nothing. The eddy
        viscosity before and after each of four outer iterations is taken
        from solves capped at 1, 2, 3 and 4 iterations (the solve is
        deterministic) and from the start state, and the largest change is
        formed here; the rule records what the solver passed it.
        """
        passed, _, mesh, history = _four_outer_iterations(monkeypatch)
        live = mesh.cell_type != 1
        expected = [
            float(np.abs(after[live] - before[live]).max())
            for before, after in pairwise(history)
        ]
        assert passed == expected
        # Not every change is in one row of cells, so a step over part of the
        # field would show.
        rows = {
            int(np.argmax(np.abs(after - before).max(axis=1)))
            for before, after in pairwise(history)
        }
        assert rows != {0}

    def test_condition_e_scales_by_the_median_of_the_iterate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each outer iteration's scale is nu plus the median nu_t of its live air cells.

        ADR-012 E, amended 2026-10-11 (rule version 5), and prompt 121 (rule
        version 6, AUD-05): the median is over every non-SOLID cell, the ring
        of air along the domain's edges with them. The scale is formed here
        from the solves capped at 1 to 4 iterations, and it changes from one
        iteration to the next, so a scale formed once at the first iteration
        fails. Defects caught: the first iteration's median kept; the median
        over the FLUID cells alone (version 5's); the inlet scale.
        """
        _, scales, mesh, history = _four_outer_iterations(monkeypatch)
        config = _channel()
        live = mesh.cell_type != SOLID
        fluid = mesh.cell_type == FLUID
        assert not np.array_equal(fluid, live)
        nu = config.mu / config.rho
        expected = [nu + float(np.median(after[live])) for after in history[1:]]
        assert scales == expected
        assert len(set(scales)) == len(scales)
        fluid_only = [nu + float(np.median(after[fluid])) for after in history[1:]]
        assert scales != fluid_only
        # The scale until 2026-10-11: the inlet's C_mu k^2 / eps, from its keys
        # (ADR-012 C's inlet rule, k = 1.5 (I U)^2 and eps = k^1.5 / l_e).
        k_in = 1.5 * (0.05 * 2.0) ** 2
        eps_in = k_in**1.5 / 0.03
        inlet = VARIANTS[config.turbulence.variant].c_mu * k_in**2 / eps_in
        assert all(scale != pytest.approx(nu + inlet) for scale in scales)


def _four_outer_iterations(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[float], list[float], Mesh, list[np.ndarray]]:
    """What condition (e) receives over four outer iterations, and nu_t around them.

    Returns the viscosity steps and scales the rule received, the channel's
    mesh, and the eddy viscosity at the start and after each of the four
    iterations, from solves capped at 1, 2, 3 and 4 (the solve is
    deterministic).
    """
    steps: list[float] = []
    scales: list[float] = []

    class Recording(ErrorEstimateRule):
        def update(
            self,
            step: float,
            imbalance: Callable[[], ImbalanceSummary],
            viscosity_step: float | None = None,
            nu_scale: float | None = None,
            *,
            pressure_capped: bool,
            solves_converged: bool,
        ) -> bool:
            assert viscosity_step is not None and nu_scale is not None
            steps.append(viscosity_step)
            scales.append(nu_scale)
            return super().update(
                step,
                imbalance,
                viscosity_step=viscosity_step,
                nu_scale=nu_scale,
                pressure_capped=pressure_capped,
                solves_converged=solves_converged,
            )

    n = 4
    with monkeypatch.context() as patch:
        patch.setattr(solver_staggered, "ErrorEstimateRule", Recording)
        _, _, solver = _solver(_channel(max_simple_iter=n))
        solver.solve_steady()
    assert len(steps) == len(scales) == n

    config = _channel()
    mesh, boundary, _ = _solver(config)
    start = KEpsilonModel(mesh, config).initial(
        *TurbulenceBoundary(mesh, config, boundary).initial_values()
    )
    history = [np.array(start.nu_t)]
    for cap in range(1, n + 1):
        _, _, capped = _solver(_channel(max_simple_iter=cap))
        capped.solve_steady()
        assert capped.turbulence_state is not None
        history.append(np.array(capped.turbulence_state.nu_t))
    return steps, scales, mesh, history


@pytest.mark.unit
class TestRefusals:
    def test_a_prescribed_eddy_viscosity_is_refused_with_the_model_on(self) -> None:
        mesh, _, solver = _solver(_channel())
        with pytest.raises(ValueError, match="one source of nu_t"):
            solver.solve_steady(eddy_viscosity=np.zeros(mesh.cell_type.shape))
        assert solver.residual_history == []

    def test_a_coupled_solve_needs_an_inlet_that_admits_air(self) -> None:
        config = _channel(inlet=False)
        mesh = Mesh(config)
        with pytest.raises(ValueError, match="no velocity inlet admits air"):
            StaggeredSolver(mesh, config, StaggeredBoundary(mesh, config))

    def test_a_positivity_error_names_the_outer_iteration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, _, solver = _solver(_channel(max_simple_iter=5))
        calls = []
        real_step = KEpsilonModel.step

        def step(
            self: KEpsilonModel,
            state: TurbulenceState,
            faces: FaceVelocities,
            conditions: TurbulenceConditions,
            dt: float | None = None,
        ) -> TurbulenceState:
            calls.append(1)
            if len(calls) == 3:
                raise PositivityError("k is not positive and finite at 1 cell", -1.0)
            return real_step(self, state, faces, conditions, dt)

        monkeypatch.setattr(KEpsilonModel, "step", step)
        with pytest.raises(PositivityError, match="outer iteration 2: k is not") as err:
            solver.solve_steady()
        assert err.value.minimum == -1.0


@pytest.mark.integration
def test_the_coupled_solve_converges_with_a_discharge_an_intake_and_an_exhaust() -> (
    None
):
    """ADR-014 J through the k-epsilon solve: the vents held, k and eps positive."""
    raw = vent_raw(
        {"discharge": DISCHARGE, "intake": INTAKE, "exhaust": EXHAUST},
        turbulence=True,
        solver={
            "max_simple_iter": 3000,
            "mass_imbalance_tol": 1.0e-10,
            "momentum_sweeps": 10,
            "alpha_velocity": 0.5,
        },
    )
    config = SimConfig.from_dict(raw)
    mesh = Mesh(config)
    solver = StaggeredSolver(mesh, config, StaggeredBoundary(mesh, config))
    solver.solve_steady()
    assert solver.stop_reason == "error_estimate_and_continuity"
    faces = solver.face_velocities
    assert faces is not None
    assert faces.v[4, 7] == faces.v[4, 8] == 0.5
    assert faces.u[1, 6] == 0.5 and faces.u[2, 10] == -0.4
    state = solver.turbulence_state
    assert state is not None
    live = mesh.cell_type != SOLID
    assert (state.k[live] > 0.0).all() and (state.eps[live] > 0.0).all()


# ---------------------------------------------------------------------------
# Prompt 121: the wall cells' terms, the wall friction and rule version 6's wiring


@pytest.mark.unit
class TestTheWallCellsAtTheVirtualDistance:
    """AUD-03: the held eps and the production at y~ = max(y*, y*_0) nu / u_k.

    The channel's floor row away from the step has one wall face each (the
    bottom edge); its k is planted so that some of those cells lie below
    y*_0 and some above. Each cell's values are formed here by hand from the
    method's statement (ANSYS CFX theory guide 2.8.1.1): u_k = C_mu^(1/4)
    k^(1/2), y* = u_k y_P / nu, y~* = max(y*, y*_0), y~ = y~* nu / u_k,
    tau_w / rho = u_k kappa |U_P| / ln(E y~*), eps = u_k^3 / (kappa y~) and
    P = (tau_w / rho)^2 / (kappa u_k y~). Defects caught: the raw y_P below
    the floor (the earlier eps and P), the equilibrium production linear in
    the slip, the floor's y~ taken as y_P everywhere.
    """

    def test_floor_cells_match_the_hand_formulas(self) -> None:
        config = _channel()
        mesh, boundary, _ = _solver(config)
        model = KEpsilonModel(mesh, config)
        walls = TurbulenceBoundary(mesh, config, boundary)
        ny, nx = mesh.cell_type.shape
        rng = np.random.default_rng(121)
        k = np.where(
            mesh.cell_type != SOLID, 10.0 ** rng.uniform(-7.0, -2.0, (ny, nx)), 0.0
        )
        eps = np.where(mesh.cell_type != SOLID, 1e-3, 0.0)
        state = model.state(k, eps)
        u = rng.uniform(0.1, 2.0, (ny, nx + 1))
        v = np.zeros((ny + 1, nx))
        faces = FaceVelocities.copy_of(u, v)
        got = walls.conditions(state, faces)
        c_mu = VARIANTS[config.turbulence.variant].c_mu
        nu = config.mu / config.rho
        y_p = float(mesh.yc[0] - mesh.y[0])
        below = above = 0
        for i in range(nx):
            if mesh.cell_type[0, i] == SOLID or mesh.cell_type[1, i] == SOLID:
                continue
            if (i > 0 and mesh.cell_type[0, i - 1] == SOLID) or (
                i + 1 < nx and mesh.cell_type[0, i + 1] == SOLID
            ):
                continue
            u_k = c_mu**0.25 * math.sqrt(k[0, i])
            y_star = u_k * y_p / nu
            floored = max(y_star, Y_STAR_FLOOR)
            y_tilde = floored * nu / u_k
            slip = abs(0.5 * (u[0, i] + u[0, i + 1]))
            shear = u_k * KAPPA * slip / math.log(E_WALL * floored)
            assert got.eps_wall[0, i] == pytest.approx(
                u_k**3 / (KAPPA * y_tilde), rel=1e-12
            )
            assert got.production[0, i] == pytest.approx(
                shear * shear / (KAPPA * u_k * y_tilde), rel=1e-12
            )
            below += y_star < Y_STAR_FLOOR
            above += y_star >= Y_STAR_FLOOR
        assert below > 0 and above > 0


@pytest.mark.unit
class TestTheWallFriction:
    """``solver_staggered.wall_friction``: the friction velocity at every wall face (prompt 121)."""

    def test_coupled_is_u_k_of_the_air_cell_beside_each_wall_face(self) -> None:
        """Every face with air on one side reads u_k of that cell; every other face 0.

        Defects caught: C_mu's power wrong; a face read from the cell across
        it; the step's (obstacle's) faces or the domain edge's left out; a face
        between two air cells given a value.
        """
        config = _channel()
        mesh, boundary, _ = _solver(config)
        ny, nx = mesh.cell_type.shape
        rng = np.random.default_rng(7)
        air = mesh.cell_type != SOLID
        k = np.where(air, rng.uniform(1e-4, 1e-2, (ny, nx)), 0.0)
        flow = FlowState(
            u=np.zeros((ny, nx + 1)),
            v=np.zeros((ny + 1, nx)),
            p=np.zeros((ny, nx)),
            k=k,
            eps=np.where(air, 1e-3, 0.0),
            nu_t=np.zeros((ny, nx)),
        )
        got = wall_friction(mesh, config, boundary, flow)
        c_mu = VARIANTS[config.turbulence.variant].c_mu
        expected_u = np.zeros((ny, nx + 1))
        expected_v = np.zeros((ny + 1, nx))
        for j in range(ny):
            for i in range(nx + 1):
                left = i > 0 and air[j, i - 1]
                right = i < nx and air[j, i]
                if left != right:
                    cell = (j, i - 1) if left else (j, i)
                    expected_u[j, i] = c_mu**0.25 * math.sqrt(k[cell])
        for j in range(ny + 1):
            for i in range(nx):
                low = j > 0 and air[j - 1, i]
                high = j < ny and air[j, i]
                if low != high:
                    cell = (j - 1, i) if low else (j, i)
                    expected_v[j, i] = c_mu**0.25 * math.sqrt(k[cell])
        assert np.allclose(got.u, expected_u, rtol=1e-14, atol=0.0)
        assert np.allclose(got.v, expected_v, rtol=1e-14, atol=0.0)
        assert (got.u[:, 0] > 0).all() and (got.v[0, ~air[0]] == 0.0).all()
        assert got.v[1, 6] > 0.0  # the step's top

    def test_laminar_is_the_wall_shears(self) -> None:
        """Without k: (nu |U_P - U_wall| / y_P)^(1/2), the paper's equation 19 at the node.

        Defects caught: the tangential component swapped for the normal one; the
        distance the cell's width, not half of it.
        """
        config = _channel(turbulence=False)
        mesh, boundary, _ = _solver(config)
        ny, nx = mesh.cell_type.shape
        rng = np.random.default_rng(8)
        u = rng.uniform(-1.0, 1.0, (ny, nx + 1))
        v = rng.uniform(-1.0, 1.0, (ny + 1, nx))
        flow = FlowState(u=u, v=v, p=np.zeros((ny, nx)))
        got = wall_friction(mesh, config, boundary, flow)
        nu = config.mu / config.rho
        # The top wall, at rest: each top cell's u along it over half its height.
        for i in range(nx):
            along = 0.5 * (u[ny - 1, i] + u[ny - 1, i + 1])
            y_p = float(mesh.y[ny] - mesh.yc[ny - 1])
            assert got.v[ny, i] == pytest.approx(
                math.sqrt(nu * abs(along) / y_p), rel=1e-14
            )
        # The step's west side: the cell left of it, v along it, half a width.
        j, i = 0, 4
        assert mesh.cell_type[j, i + 1] == SOLID and mesh.cell_type[j, i] != SOLID
        along = 0.5 * (v[j, i] + v[j + 1, i])
        x_p = float(mesh.x[i + 1] - mesh.xc[i])
        assert got.u[j, i + 1] == pytest.approx(
            math.sqrt(nu * abs(along) / x_p), rel=1e-14
        )


def _short_couette(**solver: object) -> SimConfig:
    """Plane Couette flow, 8 rows by 20 gaps long: a coupled solve that stops in ~200 outer."""
    raw = couette_reference.case_raw("couette", "standard", 8, 20.0, 1.0, 0.25)
    raw["solver"].update(solver)
    return SimConfig.from_dict(raw)


@pytest.mark.integration
class TestRuleVersionSixInTheCoupledSolve:
    """The solver hands the rule what version 6 reads (prompt 121, AUD-20)."""

    def test_unconverged_k_and_eps_solves_never_stop_the_solve(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every k and eps solve reported short of its stop: the solve runs to its cap.

        The control, with the solves left to report themselves, stops by the
        rule. Defect caught: the solver passing solves_converged=True whatever
        the model says (version 5 never read it).
        """
        free = _solver(_short_couette())[2]
        free.solve_steady()
        assert free.stop_reason == "error_estimate_and_continuity"
        cap = len(free.residual_history) + 30
        _, _, solver = _solver(_short_couette(max_simple_iter=cap))
        model = solver._model
        step = model.step

        def unconverged(*args: object, **kwargs: object) -> object:
            out = step(*args, **kwargs)
            model.solves_converged = False
            return out

        monkeypatch.setattr(model, "step", unconverged)
        solver.solve_steady()
        assert solver.stop_reason == "max_simple_iter"
        assert (
            solver.residual_history[: len(free.residual_history)]
            == free.residual_history
        )

    def test_a_checkpoint_inside_the_hold_resumes_to_the_same_stop(self) -> None:
        """ADR-014 D: the hold's count goes into the checkpoint and comes back.

        A checkpoint taken after the conditions first hold, before the hold
        ends, resumes to the stop the uninterrupted solve reaches, on the same
        outer iteration. Defect caught: the count not kept (the resumed solve
        stops hold - 1 iterations late).
        """
        config = _short_couette()
        whole = _solver(config)[2]
        whole.solve_steady()
        stop = len(whole.residual_history)
        assert whole.converged and config.hold == 10
        cut = _solver(_short_couette(max_simple_iter=stop - 4))[2]
        cut.solve_steady()
        checkpoint = cut.steady_checkpoint
        assert checkpoint is not None and checkpoint.held == config.hold - 4
        resumed = _solver(config)[2]
        resumed.solve_steady(resume=checkpoint)
        assert resumed.converged and len(resumed.residual_history) == stop
        assert resumed.residual_history == whole.residual_history

"""Tests of the quick estimate and of the choice over room states (prompt 126; REQ-D09).

The dust's matrix is checked on the vented room at 160x60 cells with a flow made
here: the potential flow through the room's own openings, which passes the same
air through every one of them as the solver's flow does and balances every cell.
No solver runs, so these tests need no run file. The estimate against the full
batches is the gate's (tests/test_planned_failures.py).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.sparse as sp
import yaml
from scipy.sparse.linalg import spsolve

from src import quick_estimate as qe
from src import release_batch as rb
from src.boundary_staggered import StaggeredBoundary
from src.config import SimConfig
from src.io_manager import FlowStateRefusedError, RunFile, required_stop
from src.mesh import SOLID, Mesh
from src.scenarios import flow_fingerprint
from src.solver_staggered import ConvergenceRecord, FlowState, SteadyCheckpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import room_states as rs  # noqa: E402 -- scripts/ is not a package; path set above

CONFIGS = ROOT / "configs"
STATES = CONFIGS / "decision" / "room_states.yaml"
NU_T = 1.0e-3  # m^2/s, about the product's own away from the walls


@pytest.fixture(scope="module")
def spec() -> qe.StatesSpec:
    """The committed states file."""
    return qe.load_states(STATES)


@pytest.fixture(scope="module")
def setup(spec: qe.StatesSpec) -> rb.BatchSetup:
    """The designed room's batch, at the product grid."""
    return rb.setup(rb.load_spec(spec.batch))


@pytest.fixture(scope="module")
def plan(setup: rb.BatchSetup) -> qe.ReleasePlan:
    """The batch's releases."""
    return qe.release_plan(setup)


def room(**boundaries: dict | None) -> SimConfig:
    """The vented room at 160x60, with boundaries or their keys changed, or removed where None."""
    raw = yaml.safe_load((CONFIGS / "clean_room_vents.yaml").read_text("utf-8"))
    raw["domain"] |= {"nx": 160, "ny": 60}
    for name, change in boundaries.items():
        if change is None:
            del raw["boundaries"][name]
        else:
            merged = raw["boundaries"][name] | change
            raw["boundaries"][name] = {k: v for k, v in merged.items() if v is not None}
    return SimConfig.from_dict(raw)


def through_flow(config: SimConfig) -> qe.SettledFlow:
    """The potential flow through the room's openings, balanced in every air cell."""
    mesh = Mesh(config)
    ny, nx = mesh.cell_type.shape
    u, v = np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    StaggeredBoundary(mesh, config).apply_normal_velocity(u, v)
    air = mesh.cell_type != SOLID
    row = np.full((ny, nx), -1)
    row[air] = np.arange(air.sum())
    dx, dy = float(mesh.dx_cell[0]), float(mesh.dy_cell[0])
    net = ((u[:, 1:] - u[:, :-1]) * dy + (v[1:] - v[:-1]) * dx)[air]
    inner_u, inner_v = air[:, :-1] & air[:, 1:], air[:-1] & air[1:]
    low = np.concatenate([row[:, :-1][inner_u], row[:-1][inner_v]])
    high = np.concatenate([row[:, 1:][inner_u], row[1:][inner_v]])
    faces = np.arange(low.size)
    ones = np.ones(low.size)
    step = sp.csr_array(
        (
            np.concatenate([ones, -ones]),
            (np.tile(faces, 2), np.concatenate([low, high])),
        ),
        shape=(low.size, int(air.sum())),
    )
    # Each face's flow is the potential's step across it (square cells), and a
    # cell's faces together carry what its openings do not. One cell is held at
    # zero, since the potential is known to a constant.
    system = sp.csc_matrix(step.T @ step)
    potential = np.zeros(net.size)
    potential[1:] = spsolve(system[1:, 1:], -net[1:])
    flow = step @ potential
    u[:, 1:-1][inner_u] = flow[: inner_u.sum()] / dy
    v[1:-1][inner_v] = flow[inner_u.sum() :] / dx
    return qe.SettledFlow(config, mesh, u, v, np.where(air, NU_T, 0.0))


@pytest.fixture(scope="module")
def flow() -> qe.SettledFlow:
    """The vented room's through-flow."""
    return through_flow(room())


@pytest.fixture(scope="module")
def transport(flow: qe.SettledFlow, spec: qe.StatesSpec) -> qe.DustTransport:
    """The matrix on that flow."""
    return qe.DustTransport(flow, spec.estimate.central_share)


def few(plan: qe.ReleasePlan, count: int) -> qe.ReleasePlan:
    """The plan with ``count`` of its releases, spread over the room."""
    chosen = np.linspace(0, len(plan.boxes) - 1, count).round().astype(int)
    return dataclasses.replace(plan, boxes=plan.boxes[chosen])


@pytest.mark.unit
class TestTheMatrix:
    """Conservation, the fan, and what the matrix refuses."""

    def test_the_flow_made_here_balances_every_cell(self, flow: qe.SettledFlow) -> None:
        """The fixture itself: the supply's 3.15 m^2/s in, and no cell gains or loses air."""
        mesh = flow.mesh
        across, up = flow.u * mesh.dy_cell[:, None], flow.v * mesh.dx_cell[None, :]
        net = across[:, 1:] - across[:, :-1] + up[1:] - up[:-1]
        assert np.abs(net[mesh.cell_type != SOLID]).max() < 1e-12
        assert -up[-1].sum() == pytest.approx(3.15)

    def test_dust_released_is_in_the_air_or_has_left(
        self, transport: qe.DustTransport, plan: qe.ReleasePlan, spec: qe.StatesSpec
    ) -> None:
        """To 1e-10 of the release at three times: while it lasts, after it, and at the end.

        No release leaves the march (a floor of zero), so the last time holds
        what the later steps did too. What left is summed from the air the
        openings take, step by step.
        """
        kept = dataclasses.replace(few(plan, 5), floor=0.0)
        left = np.zeros(5)
        errors: dict[float, np.ndarray] = {}

        def watch(
            time: float, step: float, active: np.ndarray, field: np.ndarray
        ) -> None:
            nonlocal left
            assert active.size == 5
            left = left + step * (transport.outflow @ field)
            released = plan.emission * min(time, plan.duration)
            if time in (10.0, 60.0, plan.end):
                airborne = transport.volume @ field
                errors[time] = np.abs(airborne + left - released) / released
                if time == 10.0:
                    assert (airborne > 0.05 * released).all()

        cells = np.argwhere(transport.mesh.cell_type != SOLID)[:1]
        qe.march(transport, kept, cells, spec.estimate, watch=watch)
        assert sorted(errors) == [10.0, 60.0, plan.end]
        for time, error in errors.items():
            assert error.max() < 1e-10, time

    def test_the_air_that_leaves_is_the_outlets(
        self, flow: qe.SettledFlow, transport: qe.DustTransport
    ) -> None:
        """The returns, the hood and the etch exhaust, not the fan's intake: the supply's air."""
        mesh = flow.mesh
        out = (
            np.maximum(-flow.v[0], 0.0) @ mesh.dx_cell
            + np.maximum(flow.u[:, -1], 0.0) @ mesh.dy_cell
            + 0.25 * 0.4  # the etch chamber's exhaust: m/s over m
        )
        assert transport.outflow.sum() == pytest.approx(out, rel=1e-12)
        assert out == pytest.approx(3.15)

    def test_a_fan_returns_the_dust_it_draws(
        self, flow: qe.SettledFlow, transport: qe.DustTransport, spec: qe.StatesSpec
    ) -> None:
        """A mass balance over the rack's fan, on a field made at random.

        What the fan draws is the intake faces' flow times the concentration in
        front of each. What it returns is the difference from the same room
        whose discharge blows clean air, and lies in the cells above the
        discharge alone, at one concentration.
        """
        clean = room(rack_discharge={"recirculate_from": None, "hepa_filtered": True})
        without = qe.DustTransport(
            dataclasses.replace(flow, config=clean), spec.estimate.central_share
        )
        assert [f.name for f in transport.fans] == ["rack_discharge"]
        assert without.fans == ()
        field = np.random.default_rng(1).random(transport.air.size) * 1.0e4
        mesh = flow.mesh
        grid = np.zeros(mesh.cell_type.size)
        grid[transport.air] = field
        grid = grid.reshape(mesh.cell_type.shape)
        # The intake: the rack's left side, x 1.5 m, y 0.2 to 1.4 m, 0.25 m/s.
        rows = np.flatnonzero((mesh.yc > 0.2) & (mesh.yc < 1.4))
        column = int(np.flatnonzero(mesh.xc < 1.5)[-1])
        drawn = 0.25 * mesh.dy_cell[rows] @ grid[rows, column]
        gained = (without.matrix - transport.matrix) @ field
        assert gained.sum() == pytest.approx(drawn, rel=1e-12)
        # The discharge: the rack's top, y 2 m, x 1.6 to 2.2 m, 0.5 m/s.
        above = int(np.flatnonzero(mesh.yc > 2.0)[0])
        columns = np.flatnonzero((mesh.xc > 1.6) & (mesh.xc < 2.2))
        there = np.zeros(mesh.cell_type.shape)
        there[above, columns] = 0.5 * mesh.dx_cell[columns] * drawn / 0.30
        assert gained == pytest.approx(there.ravel()[transport.air], abs=1e-9)

    def test_a_fan_carries_dust_over_the_rack(
        self, transport: qe.DustTransport, plan: qe.ReleasePlan, spec: qe.StatesSpec
    ) -> None:
        """In the march too: with no flow but the fan's, dust at the intake comes out on top."""
        still = room(etch_exhaust=None, hood_exhaust=None)
        flow = through_flow(still)
        only_fan = dataclasses.replace(
            flow, u=np.zeros_like(flow.u), v=np.zeros_like(flow.v), nu_t=0.0 * flow.nu_t
        )
        StaggeredBoundary(flow.mesh, still).apply_normal_velocity(
            only_fan.u, only_fan.v
        )
        only_fan.v[[0, -1]] = 0.0
        closed = qe.DustTransport(only_fan, spec.estimate.central_share)
        box = np.array([[1.4, 1.5, 0.5, 0.6]])
        one = dataclasses.replace(plan, boxes=box)
        above = [[int(np.flatnonzero(flow.mesh.yc > 2.0)[0]), 38]]
        assert flow.mesh.xc[38] == pytest.approx(1.925)
        assert qe.march(closed, one, np.array(above), spec.estimate).detected.all()
        # The same room whose fan returns clean air.
        clean = room(
            etch_exhaust=None,
            hood_exhaust=None,
            rack_discharge={"recirculate_from": None, "hepa_filtered": True},
        )
        filtered = qe.DustTransport(
            dataclasses.replace(only_fan, config=clean), spec.estimate.central_share
        )
        assert not qe.march(
            filtered, one, np.array(above), spec.estimate
        ).detected.any()

    def test_a_uniform_field_stays_uniform_where_no_clean_air_enters(
        self, flow: qe.SettledFlow, transport: qe.DustTransport
    ) -> None:
        """The fluxes of a constant field are the air's: each cell loses what clean air brings."""
        mesh = flow.mesh
        gain = np.zeros(mesh.cell_type.shape)
        gain[-1] = np.maximum(-flow.v[-1], 0.0) * mesh.dx_cell
        lost = transport.matrix @ np.ones(transport.air.size)
        assert lost == pytest.approx(gain.ravel()[transport.air], abs=1e-12)

    def test_the_spread_is_the_eddy_viscosity_over_schmidt(
        self, flow: qe.SettledFlow, spec: qe.StatesSpec
    ) -> None:
        """Still air: the coupling of two neighbours is the harmonic mean of nu_t over 0.7."""
        nu_t = flow.nu_t.copy()
        nu_t[30, 5] = 4.0 * NU_T
        still = dataclasses.replace(flow, u=0.0 * flow.u, v=0.0 * flow.v, nu_t=nu_t)
        matrix = qe.DustTransport(still, spec.estimate.central_share).matrix
        row = {c: n for n, c in enumerate(np.flatnonzero(flow.mesh.cell_type != SOLID))}
        a, b, c = (row[30 * 160 + i] for i in (4, 5, 6))
        # Square cells, so the area over the distance is one.
        assert -matrix[a, b] == pytest.approx(1.6 * NU_T / 0.7)
        assert -matrix[b, c] == pytest.approx(1.6 * NU_T / 0.7)
        assert -matrix[a, row[30 * 160 + 3]] == pytest.approx(NU_T / 0.7)

    def test_cells_of_different_sizes_are_weighed_by_their_sizes(
        self, plan: qe.ReleasePlan
    ) -> None:
        """On a stretched mesh the central face value lies on the line between the centres.

        And a release spreads by volume: each cell of its box fills at one rate.
        """
        raw = yaml.safe_load((CONFIGS / "clean_room_vents.yaml").read_text("utf-8"))
        raw["domain"] |= {"nx": 160, "ny": 60}
        raw["mesh"] = {axis: {"stretch_ratio": 1.03} for axis in ("x", "y")}
        # The fan's two openings no longer match on these faces.
        for name in ("rack_intake", "rack_discharge"):
            del raw["boundaries"][name]
        config = SimConfig.from_dict(raw)
        mesh = Mesh(config)
        ny, nx = mesh.cell_type.shape
        carried = qe.DustTransport(
            qe.SettledFlow(
                config,
                mesh,
                np.full((ny, nx + 1), 0.2),
                np.full((ny + 1, nx), -0.3),
                np.zeros((ny, nx)),
            ),
            central_share=1.0,
        )
        j, i = 40, 20
        here, right, above = carried.rows_of(np.array([(j, i), (j, i + 1), (j + 1, i)]))
        dx, dy = mesh.dx_cell, mesh.dy_cell
        assert dx[i] != pytest.approx(dx[i + 1], rel=0.01)
        assert carried.matrix[here, right] == pytest.approx(
            0.2 * dy[j] * dx[i] / (dx[i] + dx[i + 1])
        )
        assert carried.matrix[here, above] == pytest.approx(
            -0.3 * dx[i] * dy[j] / (dy[j] + dy[j + 1])
        )
        # What the lower cell loses by the face is the upper one's gain.
        assert -carried.matrix[right, here] == pytest.approx(
            0.2 * dy[j] * dx[i + 1] / (dx[i] + dx[i + 1])
        )
        assert -carried.matrix[above, here] == pytest.approx(
            -0.3 * dx[i] * dy[j + 1] / (dy[j] + dy[j + 1])
        )
        rate = carried.source(few(plan, 1))[:, 0] / carried.volume
        filled = rate[rate > 0.0]
        assert np.ptp(carried.volume[rate > 0.0]) > 0.0
        assert filled == pytest.approx(filled[0])

    def test_a_flow_of_another_mesh_is_refused(
        self, flow: qe.SettledFlow, spec: qe.StatesSpec
    ) -> None:
        for name in ("u", "v", "nu_t"):
            cut = dataclasses.replace(flow, **{name: getattr(flow, name)[:-1]})
            with pytest.raises(ValueError, match=rf"the flow's {name} is"):
                qe.DustTransport(cut, spec.estimate.central_share)

    def test_a_filtered_fan_is_refused(
        self, flow: qe.SettledFlow, spec: qe.StatesSpec
    ) -> None:
        config = room(rack_discharge={"hepa_filtered": True})
        with pytest.raises(ValueError, match="rack_discharge is filtered"):
            qe.DustTransport(
                dataclasses.replace(flow, config=config), spec.estimate.central_share
            )

    def test_a_place_in_a_machine_is_refused(self, transport: qe.DustTransport) -> None:
        with pytest.raises(ValueError, match="SOLID"):
            transport.rows_of(np.array([[5, 40]]))


@pytest.mark.unit
class TestTheMarch:
    """What the march reads, against the same equation solved apart."""

    def test_the_readings_are_the_equations(
        self,
        transport: qe.DustTransport,
        plan: qe.ReleasePlan,
        spec: qe.StatesSpec,
    ) -> None:
        """Each release alone, stepped here with its own solves and read by hand."""
        three = few(plan, 3)
        air = np.argwhere(transport.mesh.cell_type != SOLID)
        places = air[::7]
        got = qe.march(transport, three, places, spec.estimate)
        rows = transport.rows_of(places)
        schedule = [0.5] * 140 + [2.0] * 260
        lu = {dt: transport.factor(dt) for dt in (0.5, 2.0)}
        for n in range(3):
            field = np.zeros(transport.air.size)
            source = transport.source(three)[:, n]
            seen = np.zeros(rows.size, dtype=bool)
            dirty_until, time, clean = 0.0, 0.0, 0.0
            for dt in schedule:
                emitting = time < 30.0 - 1e-9
                field = lu[dt].solve(
                    field * transport.volume / dt + (source if emitting else 0.0)
                )
                time += dt
                seen |= field[rows] >= plan.floor
                if field.max() >= plan.limit:
                    dirty_until = time
                    clean = math.inf
                elif math.isinf(clean):
                    clean = time
            assert time == pytest.approx(590.0)
            assert got.detected[n].tolist() == seen.tolist()
            assert dirty_until > 0.0
            assert got.clean[n] == (clean if clean <= 530.0 else math.inf)
        # What makes it bite: places that detect a release and places that do not.
        assert (got.detected.any(axis=1) & ~got.detected.all(axis=1)).all()

    def test_the_answer_does_not_depend_on_the_threads(
        self, transport: qe.DustTransport, plan: qe.ReleasePlan, spec: qe.StatesSpec
    ) -> None:
        many = few(plan, 40)
        places = np.argwhere(transport.mesh.cell_type != SOLID)[::50]
        one = qe.march(transport, many, places, spec.estimate, threads=1)
        four = qe.march(transport, many, places, spec.estimate, threads=4)
        assert np.array_equal(one.detected, four.detected)
        assert np.array_equal(one.clean, four.clean)

    def test_a_release_leaves_once_every_cell_is_below_the_floor(
        self, transport: qe.DustTransport, plan: qe.ReleasePlan, spec: qe.StatesSpec
    ) -> None:
        """No sooner: at the step before it left, some cell stood at the floor or above."""
        peaks: dict[int, float] = {}
        gone: dict[int, float] = {}

        def watch(
            time: float, step: float, active: np.ndarray, field: np.ndarray
        ) -> None:
            for n in set(peaks) - set(active.tolist()) - set(gone):
                gone[n] = peaks[n]
            peaks.update(zip(active.tolist(), field.max(axis=0).tolist(), strict=True))

        five = few(plan, 5)
        qe.march(transport, five, np.array([[59, 0]]), spec.estimate, watch=watch)
        assert gone
        assert all(peak < plan.floor for peak in gone.values())

    def test_a_room_dirty_near_the_end_is_not_shown_clean(
        self, transport: qe.DustTransport, plan: qe.ReleasePlan, spec: qe.StatesSpec
    ) -> None:
        """Clean at t is shown only where t and the hold fit before the run's end."""
        one = few(plan, 1)
        place = np.array([[59, 0]])
        clean = float(qe.march(transport, one, place, spec.estimate).clean[0])
        assert 0.0 < clean < 530.0
        for hold, shown in ((590.0 - clean, clean), (590.5 - clean, math.inf)):
            held = dataclasses.replace(one, hold=hold)
            assert qe.march(transport, held, place, spec.estimate).clean[0] == shown

    def test_a_room_dirty_to_the_end_is_not_shown_clean(
        self, transport: qe.DustTransport, plan: qe.ReleasePlan, spec: qe.StatesSpec
    ) -> None:
        """Never below the limit after its first reading above it: no time, not zero."""
        one = dataclasses.replace(few(plan, 1), limit=1.0e-300, end=90.0, hold=1.0)
        made = qe.march(transport, one, np.array([[59, 0]]), spec.estimate)
        assert made.clean.tolist() == [math.inf]

    def test_a_room_at_the_class_limit_is_not_clean(
        self, transport: qe.DustTransport, plan: qe.ReleasePlan, spec: qe.StatesSpec
    ) -> None:
        """The limit put at the air's highest reading, then just above it: clean from the start."""
        one = few(plan, 1)
        highest = 0.0

        def watch(
            time: float, step: float, active: np.ndarray, field: np.ndarray
        ) -> None:
            nonlocal highest
            highest = max(highest, float(field.max()))

        place = np.array([[59, 0]])
        qe.march(transport, one, place, spec.estimate, watch=watch)
        clean = []
        for limit in (highest, np.nextafter(highest, math.inf)):
            at = dataclasses.replace(one, limit=float(limit))
            clean.append(qe.march(transport, at, place, spec.estimate).clean[0])
        assert clean[0] > 0.0 and clean[1] == 0.0

    def test_a_reading_at_the_floor_detects(
        self, transport: qe.DustTransport, plan: qe.ReleasePlan, spec: qe.StatesSpec
    ) -> None:
        """REQ-D02's "reaches": the floor put at a place's own highest reading, and just above."""
        one = few(plan, 1)
        cell = np.argwhere(transport.source(one)[:, 0] > 0.0)[0, 0]
        place = np.array([np.unravel_index(transport.air[cell], transport.shape)])
        highest = 0.0

        def watch(
            time: float, step: float, active: np.ndarray, field: np.ndarray
        ) -> None:
            nonlocal highest
            highest = max(highest, *field[cell].tolist())

        qe.march(transport, one, place, spec.estimate, watch=watch)
        for floor, seen in ((highest, True), (np.nextafter(highest, math.inf), False)):
            at = dataclasses.replace(one, floor=float(floor))
            made = qe.march(transport, at, place, spec.estimate)
            assert made.detected.tolist() == [[seen]]

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"first_step": 0.6}, "do not divide"),
            ({"later_step": 7.0}, "do not divide"),
            ({"later_from": 20.0, "later_step": 5.0}, "must end on"),
            ({"first_step": 7.0}, "must end on"),
        ],
    )
    def test_steps_that_miss_a_time_are_refused(
        self,
        transport: qe.DustTransport,
        plan: qe.ReleasePlan,
        spec: qe.StatesSpec,
        change: dict,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            qe.march(
                transport,
                few(plan, 1),
                np.array([[59, 0]]),
                dataclasses.replace(spec.estimate, **change),
            )


@pytest.mark.unit
class TestWhatIsReadFromTheBatch:
    def test_the_plan_is_the_batchs(
        self, setup: rb.BatchSetup, plan: qe.ReleasePlan
    ) -> None:
        """The release, the floor and the run of configs/decision/release_batch_vents.yaml."""
        assert plan.emission == 3.0e4  # the three classes of 0.5 um and up
        assert plan.duration == 30.0
        assert plan.floor == setup.spec.default_floor == pytest.approx(706.7, abs=0.05)
        assert plan.limit == 3520.0
        assert (plan.end, plan.hold) == (590.0, 60.0)
        assert np.array_equal(plan.boxes, setup.spots.boxes)
        assert len(plan.boxes) == 407

    def test_a_source_is_the_emission_over_its_box(
        self, transport: qe.DustTransport, plan: qe.ReleasePlan
    ) -> None:
        source = transport.source(few(plan, 7))
        assert source.sum(axis=0) == pytest.approx(np.full(7, 3.0e4))
        for column in source.T:
            density = (column / transport.volume)[column > 0]
            assert density == pytest.approx(np.full(density.size, density[0]))

    def test_a_box_in_a_machine_is_refused(
        self, transport: qe.DustTransport, plan: qe.ReleasePlan
    ) -> None:
        inside = dataclasses.replace(plan, boxes=np.array([[1.8, 1.9, 1.0, 1.1]]))
        with pytest.raises(ValueError, match="holds no air"):
            transport.source(inside)


def written_flow(path: Path, config: SimConfig, stop: str, version: int) -> Path:
    """A run file with a flow of ``config`` that ended by ``stop`` under ``version``."""
    mesh = Mesh(config)
    ny, nx = mesh.cell_type.shape
    state = FlowState(
        u=np.zeros((ny, nx + 1)),
        v=np.zeros((ny + 1, nx)),
        p=np.zeros((ny, nx)),
        k=np.ones((ny, nx)),
        eps=np.ones((ny, nx)),
        nu_t=np.full((ny, nx), NU_T),
        stop_reason=stop,
        outer=1,
    )
    record = ConvergenceRecord(
        residual_history=(1.0,),
        velocity_steps=(),
        viscosity_steps=(),
        stopping_rule=config.stopping_rule,
        rule_version=version,
        readings={},
    )
    RunFile(path).write_flow_state(
        flow_fingerprint(config),
        state,
        wall_seconds=1.0,
        stage_seconds={},
        rule_readings={},
        convergence=record,
    )
    return path


def left_at_cap(path: Path, config: SimConfig, fall: float) -> None:
    """A run file whose flow stopped at its cap, its residual down ``fall`` times."""
    ny, nx = Mesh(config).cell_type.shape
    cap = config.max_simple_iter
    history = np.full(cap, 1.0e-3)
    history[-1] = history[-3001] / fall
    state = FlowState(
        u=np.zeros((ny, nx + 1)),
        v=np.zeros((ny + 1, nx)),
        p=np.zeros((ny, nx)),
        k=np.ones((ny, nx)),
        eps=np.ones((ny, nx)),
        nu_t=np.full((ny, nx), NU_T),
        stop_reason="max_simple_iter",
        outer=cap,
    )
    checkpoint = SteadyCheckpoint(
        state=state,
        residual_history=tuple(history),
        velocity_steps=(),
        viscosity_steps=(),
        rule_version=6,
        pressure_cap_hits=0,
        eddy_viscosity_sha256=None,
        held=0,
    )
    with h5py.File(path, "a"):  # the run file the checkpoint file stands beside
        pass
    RunFile(path).write_steady_checkpoint(checkpoint, flow_fingerprint(config))


@pytest.mark.integration
class TestTheRefusal:
    """A flow its stopping rule did not stop gives no estimate."""

    def test_a_settled_flow_is_read(self, tmp_path: Path) -> None:
        config = room()
        rule = required_stop(config.stopping_rule, True)
        path = written_flow(
            tmp_path / "run.h5", config, rule.stop_reason, rule.rule_version
        )
        read = qe.settled_flow(path, config)
        assert (read.nu_t == NU_T).all()
        with pytest.raises(KeyError, match="holds no flow state"):
            qe.settled_flow(path, room(hood_exhaust=None))

    def test_a_laminar_flow_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Nothing in it spreads the dust."""
        config = room()
        path = written_flow(
            tmp_path / "run.h5", config, "error_estimate_and_continuity", 6
        )
        read = RunFile.read_flow_state

        def laminar(run: RunFile, *args: object) -> object:
            stored = read(run, *args)
            state = dataclasses.replace(stored.state, k=None, eps=None, nu_t=None)
            return dataclasses.replace(stored, state=state)

        monkeypatch.setattr(RunFile, "read_flow_state", laminar)
        with pytest.raises(ValueError, match="no eddy viscosity"):
            qe.settled_flow(path, config)

    @pytest.mark.parametrize("what", ["cap", "version"])
    def test_an_unsettled_flow_is_refused(self, tmp_path: Path, what: str) -> None:
        config = room()
        rule = required_stop(config.stopping_rule, True)
        stop = "max_iterations" if what == "cap" else rule.stop_reason
        version = rule.rule_version - (what == "version")
        path = written_flow(tmp_path / "run.h5", config, stop, version)
        with pytest.raises(FlowStateRefusedError):
            qe.settled_flow(path, config)


@pytest.mark.unit
class TestTheStates:
    """``configs/decision/room_states.yaml`` and what each state is."""

    def test_the_states_are_the_prompts(self, spec: qe.StatesSpec) -> None:
        """Twelve planned, four held back, two whose flow does not settle."""
        assert [len(spec.group(g)) for g in qe.GROUPS] == [12, 4, 2]
        assert spec.counts == (4, 8)
        assert spec.normal == "normal"

    def test_normal_running_is_the_room_as_designed(self, spec: qe.StatesSpec) -> None:
        base = yaml.safe_load(spec.base.read_text("utf-8"))
        (normal,) = [s for s in spec.states if s.name == spec.normal]
        assert qe.state_mapping(base, normal) == base

    def test_every_vent_off_is_the_default_room(self, spec: qe.StatesSpec) -> None:
        base = yaml.safe_load(spec.base.read_text("utf-8"))
        (off,) = [s for s in spec.states if s.name == "vents_off"]
        default = yaml.safe_load(
            (CONFIGS / "clean_room_default.yaml").read_text("utf-8")
        )
        assert qe.state_mapping(base, off) == default

    def test_the_failed_room_is_made_of_the_same_removals(
        self, spec: qe.StatesSpec
    ) -> None:
        """The room prompt 124 wrote out by hand, from its three removals."""
        base = yaml.safe_load(spec.base.read_text("utf-8"))
        state = qe.RoomState(
            "failed",
            "x",
            qe.PLANNED,
            ("floor_return_2", "floor_return_3"),
            ((3.4, 4.8),),
        )
        failed = yaml.safe_load(
            (CONFIGS / "clean_room_vents_failed.yaml").read_text("utf-8")
        )
        assert qe.state_mapping(base, state) == failed

    def test_every_state_loads_and_is_another_flow(self, spec: qe.StatesSpec) -> None:
        """Each state's configuration is accepted, and no two share a flow."""
        prints = {flow_fingerprint(rs.state_config(spec, s)) for s in spec.states}
        assert len(prints) == len(spec.states) == 18

    def test_what_a_state_removes_must_be_there(self, spec: qe.StatesSpec) -> None:
        base = yaml.safe_load(spec.base.read_text("utf-8"))
        state = qe.RoomState("x", "x", qe.PLANNED, ("floor_return_9",), ())
        with pytest.raises(ValueError, match="no boundary floor_return_9"):
            qe.state_mapping(base, state)
        for span in ((0.0, 1.0), (7.0, 7.9)):
            state = qe.RoomState("x", "x", qe.PLANNED, (), (span,))
            with pytest.raises(ValueError, match="not all in the room"):
                qe.state_mapping(base, state)
        twice = qe.RoomState("x", "x", qe.PLANNED, (), ((2.0, 3.0), (2.5, 3.5)))
        with pytest.raises(ValueError, match="not all in the room"):
            qe.state_mapping(base, twice)

    def test_a_file_of_something_else_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "states.yaml"
        path.write_text("- normal\n", encoding="utf-8")
        with pytest.raises(ValueError, match="no room_states section"):
            qe.load_states(path)

    def test_the_fall_of_the_residual_is_over_the_last_iterations(self) -> None:
        history = [8.0, 100.0, 6.0, 4.0]
        assert qe.residual_fall(history, 2) == 25.0
        assert qe.residual_fall(history, 3) == 2.0
        with pytest.raises(ValueError, match="do not show a fall over the last 4"):
            qe.residual_fall(history, 4)

    @pytest.mark.parametrize(
        ("path", "value", "error", "match"),
        [
            (("batch",), "release_batch.yaml", ValueError, "not a batch of"),
            (("estimate", "first_step"), 0.0, ValueError, "first_step is out of range"),
            (
                ("estimate", "later_step"),
                True,
                TypeError,
                "later_step must be a number",
            ),
            (("estimate", "central_share"), 1.5, ValueError, "central_share is out"),
            (("continued", "to"), 2.0e4, TypeError, "to must be a whole number"),
            (("continued", "fall"), 0.5, ValueError, "fall is out of range"),
            (("gate",), None, TypeError, "gate must be a mapping"),
            (("gate", "pairs_agree"), None, TypeError, "pairs_agree must be a number"),
            (("gate", "seed"), 1.5, TypeError, "seed must be a whole number"),
            (("gate", "layouts"), 1, ValueError, "layouts must be at least 2"),
            (("continued", "to"), True, TypeError, "to must be a whole number"),
            (("gate", "sensors"), True, TypeError, "sensors must be a whole number"),
            (("gate", "seed"), False, TypeError, "seed must be a whole number"),
            (("counts",), [], TypeError, "counts must be a list"),
            (("counts",), [0], ValueError, "counts.n must be at least 1"),
            (("normal",), "hood_off", ValueError, "normal must be a planned state"),
            (("normal_weight",), -1, ValueError, "normal_weight is out of range"),
            (
                ("planned", "normal", "words"),
                "",
                TypeError,
                "words must be a non-empty",
            ),
            (("planned", "normal", "moves"), [1], ValueError, "unknown keys: moves"),
            (
                ("planned", "hood_off", "remove"),
                "hood",
                TypeError,
                "a list of boundary",
            ),
            (("planned", "hood_off"), None, TypeError, "hood_off must be a mapping"),
            (
                ("held_back", "hood_off"),
                {"words": "x", "remove": ["hood_exhaust"]},
                ValueError,
                "names a state twice",
            ),
            (
                ("planned", "filters_left_out", "filters_missing"),
                "0.5 to 1.9",
                TypeError,
                "must be a list of .x_start, x_end.",
            ),
            (
                ("planned", "filters_left_out", "filters_missing"),
                [[1.9, 0.5]],
                ValueError,
                "end is out of range",
            ),
            (
                ("planned", "filters_left_out", "filters_missing"),
                [0.5, 1.9],
                TypeError,
                "must be .x_start, x_end. in metres",
            ),
        ],
    )
    def test_a_file_that_says_something_else_is_refused(
        self,
        tmp_path: Path,
        path: tuple[str, ...],
        value: object,
        error: type[Exception],
        match: str,
    ) -> None:
        document = yaml.safe_load(STATES.read_text("utf-8"))
        top = document["room_states"]
        top["base"] = str(CONFIGS / "clean_room_vents.yaml")
        top["batch"] = str(CONFIGS / "decision" / "release_batch_vents.yaml")
        if path == ("batch",):
            value = str(CONFIGS / "decision" / str(value))
        at = top
        for key in path[:-1]:
            at = at[key]
        at[path[-1]] = value
        file = tmp_path / "states.yaml"
        file.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        with pytest.raises(error, match=match):
            qe.load_states(file)


@pytest.mark.unit
class TestTheChoice:
    """One layout over several states (REQ-D09)."""

    @staticmethod
    def states(seed: int, count: int = 3) -> list[np.ndarray]:
        """Small states of differing spots, over the same twelve places."""
        rng = np.random.default_rng(seed)
        return [rng.random((20 + 5 * n, 12)) < 0.2 for n in range(count)]

    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("weights", [None, [5.0, 1.0, 0.5]])
    def test_two_places_are_the_best_of_every_pair(
        self, seed: int, weights: list[float] | None
    ) -> None:
        states = self.states(seed)
        w = np.array(weights or [1.0, 1.0, 1.0])
        w = w / w.sum()
        pairs = {
            pair: sum(
                part * s[:, pair].any(axis=1).mean()
                for part, s in zip(w, states, strict=True)
            )
            for pair in itertools.combinations(range(12), 2)
        }
        got = qe.choose(states, 2, weights)
        assert got.share == pytest.approx(max(pairs.values()), abs=1e-12)
        assert pairs[tuple(sorted(got.places))] == pytest.approx(got.share, abs=1e-12)

    def test_a_swap_mends_what_greedy_takes_first(self) -> None:
        """Place 0 sees the most alone, and 1 with 2 see everything together."""
        seen = np.zeros((8, 3), dtype=bool)
        seen[[0, 1, 2, 4, 5], 0] = True
        seen[:4, 1] = True
        seen[4:, 2] = True
        got = qe.choose([seen], 2)
        assert sorted(got.places) == [1, 2]
        assert got.share == 1.0

    def test_a_state_of_no_weight_does_not_count(self) -> None:
        first, second, _ = self.states(9)
        assert qe.choose([first, second], 3, [1.0, 0.0]) == qe.choose([first], 3)
        assert qe.choose([first, second], 3) != qe.choose([first], 3)

    def test_the_first_of_two_like_places_is_taken(self) -> None:
        seen = np.array([[False, True, True], [False, True, True]])
        assert qe.choose([seen], 1).places == (1,)

    def test_a_release_counts_when_any_one_sensor_sees_it(self) -> None:
        """Of three releases, each of two places sees one of its own; no place sees the third."""
        seen = np.array([[True, False], [False, True], [False, False]])
        assert qe.share(seen, [0, 1]) == pytest.approx(2 / 3)
        assert qe.share(seen, [1]) == pytest.approx(1 / 3)

    def test_no_place_is_used_twice(self) -> None:
        """Place 0 sees every release, so no other place adds one; each is still a new place."""
        seen = np.array([[True, False, False], [True, False, True]])
        for count in (2, 3):
            assert len(set(qe.choose([seen], count).places)) == count

    def test_what_it_cannot_choose_over_is_refused(self) -> None:
        states = self.states(1)
        for bad, match in (
            (([], 1), "at least one"),
            (([states[0], states[1][:, :5]], 1), "same places"),
            ((states, 0), "count must be"),
            ((states, 13), "count must be"),
            ((states, 1, [1.0, 1.0]), "one per state"),
            ((states, 1, [1.0, -1.0, 1.0]), "not negative"),
            ((states, 1, [0.0, 0.0, 0.0]), "not all zero"),
        ):
            with pytest.raises(ValueError, match=match):
                qe.choose(*bad)


@pytest.mark.unit
class TestTheGate:
    """The comparison with a full batch, and each of its limits."""

    GOOD = qe.GateReading(0.99, -0.02, 0.01, 0.05, 40.0, 41.0, 16, 18)

    def test_a_good_estimate_holds(self, spec: qe.StatesSpec) -> None:
        assert self.GOOD.fails(spec.gate) == []

    def test_an_estimate_at_every_limit_holds(self, spec: qe.StatesSpec) -> None:
        gate = spec.gate
        at = qe.GateReading(
            pairs_agree=gate.pairs_agree,
            share_mean=-gate.share_mean,
            share_sd=gate.share_sd,
            share_worst=1.0,
            median_full=1.0,
            median_estimate=1.0,
            not_clean_full=10,
            not_clean_estimate=10 + gate.not_clean,
        )
        assert at.fails(gate) == []

    @pytest.mark.parametrize(
        ("times", "median"),
        [
            ([4.0, 1.0, 3.0], 3.0),
            ([4.0, 1.0, 3.0, 2.0], 2.5),
            ([1.0, 2.0, math.inf], 2.0),
            ([1.0, 2.0, math.inf, math.inf], math.inf),
        ],
    )
    def test_the_median_by_hand(self, times: list[float], median: float) -> None:
        assert qe._median(np.array(times)) == median

    @pytest.mark.parametrize(
        ("change", "name"),
        [
            ({"pairs_agree": 0.979}, "pairs_agree"),
            ({"share_mean": -0.031}, "share_mean"),
            ({"share_mean": 0.031}, "share_mean"),
            ({"share_sd": 0.0151}, "share_sd"),
            ({"median_estimate": 42.1}, "median"),
            ({"median_estimate": 37.9}, "median"),
            ({"median_estimate": math.inf, "median_full": math.inf}, "median"),
            ({"not_clean_estimate": 22}, "not_clean"),
            ({"not_clean_estimate": 10}, "not_clean"),
        ],
    )
    def test_each_limit_fails_alone(
        self, spec: qe.StatesSpec, change: dict, name: str
    ) -> None:
        assert dataclasses.replace(self.GOOD, **change).fails(spec.gate) == [name]

    def test_the_readings_by_hand(self, spec: qe.StatesSpec) -> None:
        """One more spot of ten detected at one place; the layouts all hold it or not."""
        full = np.zeros((10, 4), dtype=bool)
        full[[0, 1, 2], [0, 1, 2]] = True
        made = full.copy()
        made[9] = True
        gate = dataclasses.replace(spec.gate, layouts=5, sensors=2, drawn_from=2)
        got = qe.compare(
            qe.Estimate(full, np.array([1.0, 3.0] + [math.inf] * 2 + [2.0] * 6)),
            qe.Estimate(made, np.array([1.0, 3.0] + [math.inf] * 3 + [4.0] * 5)),
            gate,
        )
        assert got.pairs_agree == pytest.approx(36 / 40)
        assert got.share_mean == pytest.approx(0.1)
        assert got.share_sd == pytest.approx(0.0, abs=1e-12)
        assert got.share_worst == pytest.approx(0.1)
        assert (got.median_full, got.median_estimate) == (2.0, 4.0)
        assert (got.not_clean_full, got.not_clean_estimate) == (2, 3)

    def test_other_spots_are_refused(self, spec: qe.StatesSpec) -> None:
        a = qe.Estimate(np.zeros((3, 2), dtype=bool), np.zeros(3))
        b = qe.Estimate(np.zeros((4, 2), dtype=bool), np.zeros(4))
        with pytest.raises(ValueError, match="are not the estimate's"):
            qe.compare(a, b, spec.gate)

    def test_the_layouts_are_good_and_varied(self, spec: qe.StatesSpec) -> None:
        rng = np.random.default_rng(0)
        detected = rng.random((200, 300)) < np.linspace(0.0, 0.3, 300)
        layouts = qe.varied_layouts(detected, spec.gate)
        assert len(layouts) == 400 and {len(x) for x in layouts} == {4}
        assert len({tuple(x) for x in layouts}) > 390
        # Every place after the first is among the sixty that add the most.
        for layout in layouts[:20]:
            for n in range(1, 4):
                left = ~detected[:, layout[:n]].any(axis=1)
                gain = detected[left].sum(axis=0)
                assert (gain > gain[layout[n]]).sum() < 60

    def test_a_layout_is_drawn_from_as_many_places_as_asked(
        self, spec: qe.StatesSpec
    ) -> None:
        """No place adds a release, so the best three are the first three, each drawn."""
        gate = dataclasses.replace(spec.gate, layouts=60, sensors=2, drawn_from=3)
        layouts = qe.varied_layouts(np.zeros((4, 6), dtype=bool), gate)
        assert {second for _, second in layouts} == {0, 1, 2}


@pytest.mark.unit
class TestTheScript:
    """``scripts/room_states.py``: the states' files, the coarse plant and the records."""

    def test_the_coarse_plant_keeps_the_air(
        self, flow: qe.SettledFlow, spec: qe.StatesSpec
    ) -> None:
        """Halved again, the made flow passes the same air and still balances its cells."""
        (normal,) = [s for s in spec.states if s.name == spec.normal]
        document = rs.state_document(spec, normal)
        document["domain"] |= {"nx": 160, "ny": 60}
        coarse = rs.coarsened(flow, document)
        assert coarse.mesh.cell_type.shape == (30, 80)
        assert -coarse.v[-1] @ coarse.mesh.dx_cell == pytest.approx(3.15)
        assert coarse.nu_t[29, 0] == pytest.approx(NU_T)

    def test_a_record_reads_back_and_another_march_is_refused(
        self, tmp_path: Path, spec: qe.StatesSpec, setup: rb.BatchSetup
    ) -> None:
        config = room()
        rule = required_stop(config.stopping_rule, True)
        run = written_flow(
            tmp_path / "run.h5", config, rule.stop_reason, rule.rule_version
        )
        quick = dataclasses.replace(
            spec,
            estimate=dataclasses.replace(
                spec.estimate, first_step=5.0, later_step=260.0
            ),
        )
        one = dataclasses.replace(
            setup,
            spots=dataclasses.replace(
                setup.spots, boxes=np.array([[0.4, 0.6, 1.0, 1.2]])
            ),
        )
        flow = through_flow(config)
        path = tmp_path / "estimate_x.h5"
        made = rs.estimate(flow, run, quick, one, np.array([[21, 10]]), 1, path)
        assert made.estimate.detected.tolist() == [[True]]
        assert made.fingerprint == flow_fingerprint(config)
        assert (made.outer, made.flow_seconds, made.threads) == (1, 1.0, 1)
        assert (
            rs.read(path, quick).estimate.clean.tolist() == made.estimate.clean.tolist()
        )
        with pytest.raises(ValueError, match="another first_step"):
            rs.read(path, spec)

    def test_a_kept_flow_is_found_by_its_fingerprint(self, tmp_path: Path) -> None:
        config = room()
        run = written_flow(tmp_path / "kept.h5", config, "max_iterations", 1)
        own = tmp_path / "own.h5"
        assert rs.flow_file(config, own, [run]) == run
        assert rs.flow_file(room(hood_exhaust=None), own, [run]) is None

    def test_a_capped_flow_goes_on_only_while_it_settles(
        self, tmp_path: Path, spec: qe.StatesSpec, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The runner gets each state's own room; one rule decides at the cap for all.

        Three states meet it. The residual of the first fell tenfold over the last
        3,000 iterations, and it settles later; that of the second fell a little
        less, and it is not continued; the third is continued and never settles.
        """
        names = ("hood_off", "return_1_blocked", "filters_litho_out", "vents_off")
        by_name = {s.name: s for s in spec.states}
        states = [by_name[name] for name in (*names, "normal")]
        falls = {"return_1_blocked": 10.0, "filters_litho_out": 9.9, "vents_off": 50.0}
        ran: list[tuple[str, str, int]] = []

        def runner(arguments: list[str], log: Path) -> int:
            scenario, how, file = arguments
            config = SimConfig(scenario)
            name = Path(file).stem
            ran.append((name, how, config.max_simple_iter))
            assert flow_fingerprint(config) == flow_fingerprint(
                rs.state_config(spec, by_name[name])
            )
            assert config.backend == "cuda"
            if name == "hood_off" or (name, how) == ("return_1_blocked", "--restart"):
                written_flow(Path(file), config, "error_estimate_and_continuity", 6)
                return 0
            left_at_cap(Path(file), config, falls[name])
            return 1

        monkeypatch.setattr(rs.rb, "script_runner", runner)
        kept = written_flow(
            tmp_path / "kept.h5",
            rs.state_config(spec, states[-1]),
            "error_estimate_and_continuity",
            6,
        )
        out = tmp_path / "out"
        assert rs.solve(spec, states, out, [kept]) == 1
        assert ran == [
            ("hood_off", "--out", 15000),
            ("return_1_blocked", "--out", 15000),
            ("return_1_blocked", "--restart", 20000),
            ("filters_litho_out", "--out", 15000),
            ("vents_off", "--out", 15000),
            ("vents_off", "--restart", 20000),
        ]
        capped = rs.read_capped(out)
        assert {n: (c["settled"], c["continued"]) for n, c in capped.items()} == {
            "return_1_blocked": (True, True),
            "filters_litho_out": (False, False),
            "vents_off": (False, True),
        }
        assert {n: c["fall"] for n, c in capped.items()} == pytest.approx(falls)
        assert capped["filters_litho_out"]["outer"] == 15000
        assert capped["vents_off"]["outer"] == 20000
        # Asked again, nothing is run: each is held, or known not to settle.
        assert rs.solve(spec, states, out, [kept]) == 1
        assert len(ran) == 6

    def test_a_flow_left_at_the_cap_is_judged_without_a_run(
        self, tmp_path: Path, spec: qe.StatesSpec, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A solve that an earlier call took to the cap: its own history decides."""
        (state,) = [s for s in spec.states if s.name == "filters_litho_out"]
        left_at_cap(tmp_path / f"{state.name}.h5", rs.state_config(spec, state), 1.2)
        monkeypatch.setattr(
            rs.rb, "script_runner", lambda *a: pytest.fail("no run was due")
        )
        assert rs.solve(spec, [state], tmp_path, []) == 1
        entry = rs.read_capped(tmp_path)[state.name]
        assert (entry["settled"], entry["seconds"]) == (False, None)

    def test_a_refused_run_ends_the_solves(
        self, tmp_path: Path, spec: qe.StatesSpec, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran = []
        monkeypatch.setattr(
            rs.rb, "script_runner", lambda arguments, log: ran.append(arguments) or 3
        )
        assert rs.solve(spec, spec.group(qe.HELD_BACK), tmp_path, []) == 3
        assert len(ran) == 1
        assert rs.read_capped(tmp_path) == {}

    def test_a_state_without_a_settled_flow_gets_no_estimate(
        self, tmp_path: Path, spec: qe.StatesSpec, capsys: pytest.CaptureFixture
    ) -> None:
        """Named, and no file written: REQ-D09's state without a share."""
        states = [s for s in spec.states if s.name in ("hood_off", "etch_exhaust_off")]
        written_flow(
            tmp_path / "hood_off.h5",
            rs.state_config(spec, states[1]),
            "max_iterations",
            6,
        )
        assert states[1].name == "hood_off"
        assert rs.estimate_states(spec, states, tmp_path, 1) == 1
        said = capsys.readouterr().out
        assert "hood_off: no answer" in said and "etch_exhaust_off: no answer" in said
        assert not list(tmp_path.glob("estimate_*"))

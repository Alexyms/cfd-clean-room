"""Time integration: tier 1's scenarios and tier 2's transient flow (ADR-014 A).

A scenario's run (ADR-014 G, step 4). The scenario manager turns the events
into intervals, each with one steady flow state keyed by its fingerprint.
Each distinct state is solved once and kept in the run file: the first from
rest unless a run file holds it, each later one warm-started from the state
of the interval before it (``solve_steady(initial=...)``), and a return to a
state already held costs nothing. The particles are then marched through the
intervals at one step for every class, so the frames and the sensors share a
clock. Nothing is discretised here: the flow is the steady solver's, the
step is the transport solver's, and the event model is the scenario
manager's.

The hand-over. At a switch the class fields are carried across unchanged and
a transport solver is built on the new interval's concentration boundary
with the budgets the last one held (``TransportSolver.restore_budgets``), so
the budget's current mass is the same number. The eddy viscosity the
transport reads switches with the faces. ``stable_dt`` is recomputed on the
new faces, the smallest over the classes, and the interval is divided into
the fewest equal steps no larger: step i of an interval from t0 is at
``t0 + i dt`` and its last step is at the interval's end exactly, so a
switch lands on a step boundary and no time is accumulated.

The sources. An interval's sources are ``ScenarioManager.sources_at`` at its
start, constant over it since every event starts and ends on an interval
boundary, passed as ``solve_timestep``'s ``sources`` so the budget books them
in its source slot; a class with no active source is passed None, the step
without one, bitwise.

The records (ADR-014 D). The run file holds the merged mapping, every flow
state, the frames at step 0, every ``output_interval`` steps and at the last step, the
budgets with them, and the sensor readings of every step, held and appended
at each frame and before each checkpoint (prompt 64's decision 3), so a
restart leaves no gap whatever the two intervals are.

The alerts (ADR-015 C). With sensors, the alert monitor
(``monitor.AlertMonitor``) reads every sensor after every step, the initial
fields at step 0 included, from fields already made read-only; its readings
are the ones the run file stores, and its alert table is written whole to
``/transport/alerts/`` with each append of them. Its state joins the
checkpoint's carried arrays, so a restart continues an open alert.

The arrival maps (ADR-015 D, step 3). Every run keeps them
(``monitor.ArrivalTracker``): per contaminating event of the plan
(``monitor.contaminating_events``), channel and non-SOLID cell, the first
step time at or after the event's onset at which the cell's channel reading
is at or above its threshold, read from the initial fields at step 0 and after every
step beside the monitor and the recovery tracker. The tracker's state joins
the checkpoint's carried arrays, so every run now carries them; the maps are
written to ``/arrival/`` at each checkpoint and at the end. With sensors the
record carries each sensor's latency per event, the monitor's
(``AlertMonitor.latencies``) and the map's at the sensor's cell, which agree
to the step (REQ-A04). With
``checkpoint_interval`` the march's checkpoint is rewritten every that many
steps and at the last, after that step's frame, and a steady solve hands its
own checkpoint at the same cadence. A restart checks the configuration,
reuses the flow states, resumes a capped steady solve, and continues the
march from its checkpoint on the plan the checkpoint was written on (the
checkpoint records the plan's start), bitwise the uninterrupted run; with a
later ``t_end`` the interval the checkpoint lies in is divided again from the
checkpoint's time, and a restart under a ``t_end`` at or before it is
refused.

The clean-out (ADR-014 C, a scenario with an initial event). A sensor reads
the cell containing it, the one below or to the left of it when it sits on
a face (``monitor.sensor_cells``, re-exported here). A channel (the sum of
a class and every larger class, ADR-015 C) is within spec when every sensor
reads it below its threshold, the room when every channel is.
Updated every step and carried in the checkpoint (prompt 64's decision 1):
the last step time each cell's channel was at or above its threshold, when
each sensor and the free-area mean first fell to a hundredth of the initial
level, and the start of the current within-spec stretch per class and for
the room. With ``scenario.hold_time`` the run stops once the room has held
within spec that long (decision 2). At the end the recovery outputs are
written to ``/recovery/``.

Tier 2 (ADR-014 G, step 6b). A configuration with a ``transient`` section
runs the flow itself through time: ``StaggeredSolver.solve_transient`` from
the initial state given (the state at rest when none) to ``solver.t_end`` in
steps of ``solver.dt``, laminar, no particles. The run file holds the faces
and pressure at step 0, every ``output_interval`` steps and at the last, and
one row per step (``io_manager.StepSeries``): the outer count, the worst
imbalance, the capped corrections and, with ``transient.forces``, the drag
and lift on the obstacle and their coefficients (``forces.ForceGauge``). With
``checkpoint_interval`` the checkpoint holds the step's faces and pressure
and the step before's, every that many steps and at the last, after that
step's rows; a restart resumes from it (``TransientResume``), bitwise the
uninterrupted march, or marches again from the run file's step-0 frame when
there is none. At the end the Strouhal number is read from the lift
coefficient's last ten periods (``forces.strouhal``) where there are ten, and
the drag coefficient is its mean over the same window, or the last step's.
"""

import logging
import math
import os
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from src.boundary_staggered import StaggeredBoundary
from src.config import COMPILED_BACKENDS, Initial, SimConfig
from src.core_backend import CoreMarch, device_stages, steady_solver
from src.forces import ForceGauge, StrouhalReading, strouhal
from src.io_manager import (
    CUMULATIVE,
    OPEN_STEP,
    AlertTable,
    ArrivalRecord,
    FlowStop,
    RecoveryRecord,
    RunFile,
    StepSeries,
)
from src.io_manager import required_stop as io_required_stop
from src.march_records import (
    DEFINED_RTOL,
    HUNDRED_TO_ONE,
    IntervalPlan,
    MarchStep,
    copies_of,
)
from src.mesh import SOLID, Mesh
from src.monitor import (
    COUNTING_STATE,
    Alert,
    AlertMonitor,
    ArrivalTracker,
    channel_sums,
    checked_channels,
    contaminating_events,
    sensor_cells,
)
from src.monitor import SENSOR_FACE_RTOL as SENSOR_FACE_RTOL
from src.particles import ParticlePhysics
from src.scenarios import ConcentrationBoundary, Interval, ScenarioManager
from src.solver_staggered import (
    FlowState,
    StaggeredSolver,
    SteadyCheckpoint,
    TransientResume,
    TransientStep,
    TransientStepError,
    wall_friction,
)
from src.solver_transport import MassBudget, TransportSolver
from src.staggered import FaceVelocities, WallFriction, allocate_fields

logger = logging.getLogger(__name__)

# The sections and solver keys a steady flow solve does not read, so a state
# kept in another run file is this run's state when every other key agrees
# and the fingerprint does. The boundaries are compared by the fingerprint.
# solver.backend is not among them: a state solved on one backend is not
# copied into a run on the other (ADR-017 E).
FLOW_FREE_SECTIONS: tuple[str, ...] = (
    "scenario",
    "boundaries",
    "transport",
    "particles",
    "sensors",
    "thresholds",
    "placement",
)
FLOW_FREE_SOLVER_KEYS: tuple[str, ...] = (
    "dt",
    "t_end",
    "output_interval",
    "checkpoint_interval",
    "max_simple_iter",
)
# How a run came by each of its flow states.
REST = "rest"
WARM = "warm"
RESUMED = "resumed"
RUN_FILE = "run file"
KEPT = "kept"
SOLVED_ORIGINS: tuple[str, ...] = (REST, WARM, RESUMED)


class FlowNotConvergedError(RuntimeError):
    """A flow state stopped without converging; the march does not start on it.

    A state capped at ``max_simple_iter`` leaves its steady checkpoint in the
    checkpoint file, so a restart under a larger cap continues the solve. A
    state whose fields went non-finite leaves nothing.

    Parameters
    ----------
    fingerprint : str
        The state's key.
    stop_reason : str or None
        The solve's ``stop_reason``.
    outer : int
        Outer iterations taken.
    """

    def __init__(self, fingerprint: str, stop_reason: str | None, outer: int) -> None:
        self.fingerprint = fingerprint
        self.stop_reason = stop_reason
        self.outer = outer
        super().__init__(
            f"flow state {fingerprint[:12]} stopped by {stop_reason} after {outer} "
            "outer iterations without converging; the march needs a converged "
            "state (raise solver.max_simple_iter and restart to continue a capped "
            "solve)"
        )


@dataclass(frozen=True)
class Provenance:
    """What a run file's ``/config`` records about where the run was made.

    Parameters
    ----------
    commit, started, machine : str
        The commit, the start time and the machine.
    concurrent : int
        Processes running beside the run, non-negative.
    """

    commit: str
    started: str
    machine: str
    concurrent: int

    @classmethod
    def here(cls, commit: str = "unknown", concurrent: int = 0) -> "Provenance":
        """This machine now, with the commit and process count given.

        Parameters
        ----------
        commit : str, optional
            The commit the code was taken from; ``scripts/run_scenario.py``
            asks git.
        concurrent : int, optional
            Processes running beside the run.

        Returns
        -------
        Provenance
            The start time to the second and ``platform.node()``.
        """
        return cls(
            commit=commit,
            started=datetime.now().isoformat(timespec="seconds"),
            machine=platform.node(),
            concurrent=concurrent,
        )


@dataclass(frozen=True)
class FlowSolve:
    """How a run came by one of its flow states.

    Parameters
    ----------
    fingerprint : str
        The state's key.
    origin : str
        ``REST``, ``WARM`` (from the state named by ``warm_from``),
        ``RESUMED`` (a capped solve continued from the checkpoint file),
        ``RUN_FILE`` (read from the run file a restart continues) or
        ``KEPT`` (read from another run's file, ``flows_from``).
    outer : int
        Outer iterations of the solve that produced it (all of them for a
        resumed solve).
    stop_reason : str or None
        That solve's stop.
    wall_seconds : float
        Wall time of the solve in this run; the kept solve's for a state
        read from a file.
    warm_from : str or None
        The fingerprint a warm start began from.
    """

    fingerprint: str
    origin: str
    outer: int
    stop_reason: str | None
    wall_seconds: float
    warm_from: str | None = None

    @property
    def solved(self) -> bool:
        """Whether this run solved the state rather than reading it."""
        return self.origin in SOLVED_ORIGINS


@dataclass(frozen=True, eq=False)
class RunRecord:
    """What a run did, as ``scripts/run_scenario.py`` summarises it.

    Parameters
    ----------
    path : Path
        The run file.
    intervals : tuple[IntervalPlan, ...]
        Every interval as planned from t = 0; a restart that divided one
        again from its checkpoint lists that part as ``resumed_plan``.
    flows : tuple[FlowSolve, ...]
        One per distinct flow state, in the order the intervals first meet
        them.
    steps : int
        Steps taken by the end, the run's count.
    t_final : float
        Simulated time at the end, seconds.
    held : bool
        Whether a clean-out stopped because the room held within spec.
    wall_seconds : float
        Wall time of this call.
    budgets : tuple[MassBudget, ...]
        Copies of the budgets at the end, one per class.
    recovery : RecoveryRecord or None
        A clean-out's outputs; None for a scenario without an initial event.
    arrival : ArrivalRecord
        The arrival maps at the end (ADR-015 D), as ``/arrival/`` holds
        them.
    restarted_from : int or None
        The checkpoint step a restart continued from, 0 for a restart that
        found none and marched again; None for a new run.
    resumed_plan : IntervalPlan or None
        The interval a restart divided again from its checkpoint's time.
    alerts : tuple[Alert, ...]
        Every alert of the run, a restart's before its checkpoint included,
        in ``AlertMonitor.alerts``' order; empty without sensors.
    latencies : np.ndarray or None
        [events, channels, sensors], each sensor's detection latency per
        event of ``arrival``, the monitor's (``AlertMonitor.latencies``),
        seconds from the onset, inf where the sensor is not at or above its
        threshold by ``t_final`` (REQ-A04); None without sensors.
    map_latencies : np.ndarray or None
        The same read from the arrival maps at each sensor's cell
        (``map_latencies``); it equals ``latencies`` to the step.
    """

    path: Path
    intervals: tuple[IntervalPlan, ...]
    flows: tuple[FlowSolve, ...]
    steps: int
    t_final: float
    held: bool
    wall_seconds: float
    budgets: tuple[MassBudget, ...]
    recovery: RecoveryRecord | None
    arrival: ArrivalRecord
    restarted_from: int | None = None
    resumed_plan: IntervalPlan | None = None
    alerts: tuple[Alert, ...] = ()
    latencies: np.ndarray | None = None
    map_latencies: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class TransientMarchStep:
    """What a tier-2 run's ``on_step`` is handed after each step's writes.

    Parameters
    ----------
    record : TransientStep
        The solver's record of the step.
    state : FlowState
        The faces and pressure the step reached.
    c_d, c_l : float
        The drag and lift coefficients on the configured obstacle; NaN
        without ``transient.forces``.
    """

    record: TransientStep
    state: FlowState
    c_d: float
    c_l: float


@dataclass(frozen=True, eq=False)
class TransientRunRecord:
    """What a tier-2 run did, as ``scripts/run_scenario.py`` summarises it.

    Parameters
    ----------
    path : Path
        The run file.
    steps : int
        Steps taken by the end, the run's count.
    t_final : float
        Simulated time at the end, s.
    wall_seconds : float
        Wall time of this call.
    outer_mean, outer_max : float, int
        The outer iterations per step over every step the run file holds.
    strouhal : StrouhalReading or None
        From the lift coefficient's last ten periods; None without forces or
        with fewer than ten periods.
    strouhal_refusal : str or None
        Why ``strouhal`` is None: no forces configured, or the instrument's
        refusal.
    drag_coefficient : float or None
        The mean C_D over the Strouhal window, or the last step's when there
        is no reading; None without forces.
    restarted_from : int or None
        The checkpoint step a restart continued from, 0 for one that found
        none and marched again; None for a new run.
    """

    path: Path
    steps: int
    t_final: float
    wall_seconds: float
    outer_mean: float
    outer_max: int
    strouhal: StrouhalReading | None
    strouhal_refusal: str | None
    drag_coefficient: float | None
    restarted_from: int | None = None


def alert_table(monitor: AlertMonitor) -> AlertTable:
    """The monitor's alerts as the run file's table, in ``alerts``' order.

    Parameters
    ----------
    monitor : AlertMonitor
        The run's monitor.

    Returns
    -------
    AlertTable
        One row per alert, ``OPEN_STEP`` and NaN for an open alert's
        step_off and t_off.
    """
    alerts = monitor.alerts
    index = {name: s for s, name in enumerate(monitor.names)}
    return AlertTable(
        names=monitor.names,
        step_on=[a.step_on for a in alerts],
        step_off=[OPEN_STEP if a.step_off is None else a.step_off for a in alerts],
        size_class=[a.size_class for a in alerts],
        sensor=[index[a.sensor] for a in alerts],
        t_on=[a.t_on for a in alerts],
        t_off=[np.nan if a.t_off is None else a.t_off for a in alerts],
        reading_on=[a.reading_on for a in alerts],
        peak=[a.peak for a in alerts],
        peak_t=[a.peak_t for a in alerts],
        counting=CUMULATIVE,
    )


def map_latencies(
    arrival: ArrivalRecord, cells: Sequence[tuple[int, int]]
) -> np.ndarray:
    """The arrival maps' latency at each sensor's cell (REQ-A04, ADR-015 D).

    Parameters
    ----------
    arrival : ArrivalRecord
        The run's maps.
    cells : Sequence[tuple[int, int]]
        The (j, i) each sensor reads (``sensor_cells``).

    Returns
    -------
    np.ndarray
        [events, channels, sensors]: the cell's first time at or above the
        channel's threshold at or after the event's onset, minus the onset;
        inf where the cell was not reached by the end.
    """
    rows = np.array([j for j, _ in cells], dtype=np.intp)
    cols = np.array([i for _, i in cells], dtype=np.intp)
    return arrival.first_above[:, :, rows, cols] - arrival.onsets[:, None, None]


def air_change_rate(state: FlowState, mesh: Mesh) -> float:
    """N, the inflow through the domain's edges over the free area, 1/s.

    Parameters
    ----------
    state : FlowState
        A flow state of the run's mesh.
    mesh : Mesh
        Supplies the face lengths and the cell types.

    Returns
    -------
    float
        The volumetric inflow per metre of depth over the non-SOLID area
        (ADR-014 C's well-mixed rate, T6). A vent's discharge is the room's
        own air and is not counted.
    """
    u, v = state.u, state.v
    dy, dx = mesh.dy_cell, mesh.dx_cell
    inflow = (
        np.sum(np.clip(u[:, 0], 0.0, None) * dy)
        + np.sum(np.clip(-u[:, -1], 0.0, None) * dy)
        + np.sum(np.clip(v[0, :], 0.0, None) * dx)
        + np.sum(np.clip(-v[-1, :], 0.0, None) * dx)
    )
    free = float(np.outer(dy, dx)[mesh.cell_type != SOLID].sum())
    return float(inflow) / free


def flow_inputs(mapping: Mapping[str, object]) -> dict[str, object]:
    """The parts of a configuration mapping a steady flow solve reads, but its boundaries.

    Parameters
    ----------
    mapping : Mapping[str, object]
        A merged configuration mapping.

    Returns
    -------
    dict[str, object]
        A copy without ``FLOW_FREE_SECTIONS`` and the solver's
        ``FLOW_FREE_SOLVER_KEYS``. Two runs whose flow inputs are equal
        solve the same state for the same fingerprint.
    """
    out = {k: v for k, v in mapping.items() if k not in FLOW_FREE_SECTIONS}
    solver = out.get("solver")
    if isinstance(solver, Mapping):
        out["solver"] = {
            k: v for k, v in solver.items() if k not in FLOW_FREE_SOLVER_KEYS
        }
    return out


def _first_flow_difference(
    kept: dict[str, object], ours: dict[str, object]
) -> str | None:
    """The first section or section.key where two flow inputs differ, in KEPT's order."""
    for section in list(kept) + [s for s in ours if s not in kept]:
        a, b = kept.get(section), ours.get(section)
        if a == b:
            continue
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            for key in list(a) + [
                k for k in b if k not in a
            ]:  # pragma: no branch -- two dicts that differ differ at a key
                if a.get(key) != b.get(key) or (key in a) != (key in b):
                    return f"{section}.{key}"
        return section
    return None


class RecoveryTracker:
    """A clean-out's recovery readings, updated every step (ADR-014 C).

    Parameters
    ----------
    thresholds, initial : Sequence[float]
        Per class: the threshold and the initial level C0, particles per
        cubic metre.
    cells : Sequence[tuple[int, int]]
        The (j, i) each sensor reads (``sensor_cells``); at least one.
    live : np.ndarray
        [ny, nx] bool, the non-SOLID cells.
    hold_time : float or None
        ``scenario.hold_time``.
    channels : Sequence[Sequence[int]]
        ``SimConfig.channel_classes``: per channel, the classes it sums.

    Raises
    ------
    ValueError
        If there is no sensor, the per-class sequences differ in length, or
        the channels are not ``monitor.checked_channels``'.

    Notes
    -----
    Within spec means every channel below its threshold: channel k's
    reading, the sum of class k and every larger class (ADR-015 C), below
    class k's threshold. The local recovery field reads the same channels,
    since it records when a cell was last at or above a threshold. The
    100:1 times compare each class with its own initial level and stay per
    class. Within spec means below, so the local field's "above" is "not
    below": a cell exactly at its threshold has not recovered. The
    tracker's arrays are its whole state (``state`` and ``restore``), so a
    restart from a checkpoint continues it bitwise.
    """

    def __init__(
        self,
        thresholds: Sequence[float],
        initial: Sequence[float],
        cells: Sequence[tuple[int, int]],
        live: np.ndarray,
        hold_time: float | None,
        *,
        channels: Sequence[Sequence[int]],
    ) -> None:
        if not cells:
            raise ValueError(
                "a clean-out needs at least one sensor: the room is within spec when "
                "every sensor reads below its threshold (ADR-014 C)"
            )
        if len(thresholds) != len(initial):
            raise ValueError(
                f"{len(thresholds)} thresholds and {len(initial)} initial levels"
            )
        self._thresholds = np.asarray(thresholds, dtype=np.float64)
        self._channels = checked_channels(channels, self._thresholds.shape[0])
        self._initial = np.asarray(initial, dtype=np.float64)
        self._target = self._initial / HUNDRED_TO_ONE
        self._defined = self._initial >= HUNDRED_TO_ONE * self._thresholds * (
            1.0 - DEFINED_RTOL
        )
        self._rows = np.array([j for j, _ in cells])
        self._cols = np.array([i for _, i in cells])
        self._live = live
        self._hold = hold_time
        n = self._thresholds.shape[0]
        self.last_above = np.full((n, *live.shape), np.nan)
        self.sensor_time = np.full((n, len(cells)), np.nan)
        self.mean_time = np.full(n, np.nan)
        self.class_since = np.full(n, np.nan)
        self.room_since = np.full((), np.nan)
        self.t = np.full((), np.nan)

    def update(
        self, t: float, fields: Mapping[int, np.ndarray], means: Sequence[float]
    ) -> None:
        """Read the fields after a step (or the initial fields at t = 0).

        Parameters
        ----------
        t : float
            The step's time, seconds, above the last update's.
        fields : Mapping[int, np.ndarray]
            Class to its field, [ny, nx].
        means : Sequence[float]
            Per class, the free-area mean: the content over the non-SOLID
            area.
        """
        readings = np.array([fields[k][self._rows, self._cols] for k in fields])
        sums = channel_sums(fields, self._channels)
        for k, threshold in enumerate(self._thresholds):
            above = (sums[k] >= threshold) & self._live
            self.last_above[k][above] = t
        channel_readings = np.array(
            [sums[k][self._rows, self._cols] for k in range(len(sums))]
        )
        within = (channel_readings < self._thresholds[:, None]).all(axis=1)
        self.class_since = np.where(
            within, np.where(np.isnan(self.class_since), t, self.class_since), np.nan
        )
        if within.all():
            if np.isnan(self.room_since):
                self.room_since = np.full((), t)
        else:
            self.room_since = np.full((), np.nan)
        reached = (readings <= self._target[:, None]) & self._defined[:, None]
        first = reached & np.isnan(self.sensor_time)
        self.sensor_time[first] = t
        fell = (np.asarray(means) <= self._target) & self._defined
        self.mean_time[fell & np.isnan(self.mean_time)] = t
        self.t = np.full((), t)

    def held(self) -> bool:
        """Whether the room has been within spec for the hold time.

        Returns
        -------
        bool
            True once the room's current within-spec stretch has lasted
            ``hold_time``; False without a hold.
        """
        if self._hold is None or np.isnan(self.room_since):
            return False
        return bool(self.t - self.room_since >= self._hold)

    def state(self) -> dict[str, np.ndarray]:
        """The tracker's arrays, for the march's checkpoint.

        Returns
        -------
        dict[str, np.ndarray]
            Name to array, the arrays themselves (``RunFile.checkpoint``
            copies them as it writes).
        """
        return {
            "last_above": self.last_above,
            "sensor_time": self.sensor_time,
            "mean_time": self.mean_time,
            "class_since": self.class_since,
            "room_since": self.room_since,
            "t": self.t,
        }

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Continue from ``state()`` as a checkpoint carried it.

        Parameters
        ----------
        state : Mapping[str, np.ndarray]
            The checkpoint's carried arrays, by ``state()``'s names; copied.

        Raises
        ------
        KeyError
            If an array is missing.
        ValueError
            If an array's shape is not this tracker's.
        """
        for name, mine in self.state().items():
            given = np.array(state[name], dtype=np.float64)
            if given.shape != mine.shape:
                raise ValueError(
                    f"the checkpoint's {name} has shape {given.shape}; this run's "
                    f"is {mine.shape}"
                )
            setattr(self, name, given)

    def _recovered(self, since: np.ndarray) -> np.ndarray:
        """The start of a stretch that reaches the end, if it lasted the hold."""
        if self._hold is None:
            return since
        return np.where(self.t - since >= self._hold, since, np.nan)

    def record(self, names: Sequence[str], rate: float, held: bool) -> RecoveryRecord:
        """The recovery outputs at the end of the run.

        Parameters
        ----------
        names : Sequence[str]
            The sensors' names.
        rate : float
            N, ``air_change_rate`` of the first interval's flow state.
        held : bool
            Whether the run stopped on the hold.

        Returns
        -------
        RecoveryRecord
            The room's and each channel's recovery time: the start of the
            within-spec stretch that reaches the end of the run, NaN when
            the room is not within spec at the end or, with a hold, when the
            stretch is shorter than it. The 100:1 times per class, NaN where
            not defined or not reached; their ratio to ln(100) / N for the
            free-area mean; and the local field per channel, zero where a
            cell's channel was never at or above its threshold, inf where it
            still is, NaN in SOLID cells, with its maximum over the
            non-SOLID cells. Counting ``CUMULATIVE``.
        """
        local = self.last_above.copy()
        live = np.broadcast_to(self._live, local.shape)
        local[live & (local == self.t)] = np.inf
        local[live & np.isnan(local)] = 0.0
        largest = np.array([np.max(field[self._live]) for field in local])
        well_mixed = math.log(HUNDRED_TO_ONE) / rate
        return RecoveryRecord(
            sensor_names=tuple(names),
            thresholds=self._thresholds,
            initial=self._initial,
            hold_time=self._hold,
            held=held,
            t_final=float(self.t),
            air_change_rate=rate,
            well_mixed_time=well_mixed,
            room_recovery_time=float(self._recovered(self.room_since)),
            recovery_time=self._recovered(self.class_since),
            defined=self._defined,
            sensor_time=self.sensor_time,
            mean_time=self.mean_time,
            ratio=self.mean_time / well_mixed,
            local_recovery=local,
            local_recovery_max=largest,
            counting=CUMULATIVE,
        )


def smallest_stable_dt(
    solver: TransportSolver, faces: FaceVelocities, n_classes: int
) -> float:
    """The smallest ``stable_dt`` over the classes, the one step every class takes.

    Parameters
    ----------
    solver : TransportSolver
        Answers ``stable_dt(faces, k)``.
    faces : FaceVelocities
        The interval's faces.
    n_classes : int
        The configured classes.

    Returns
    -------
    float
        Seconds; inf when nothing moves. The classes differ by their
        settling velocities, so the largest would step a faster-settling
        class past its bound.
    """
    return min(solver.stable_dt(faces, k) for k in range(n_classes))


def plan_interval(
    index: int,
    interval: Interval,
    stable_dt: float,
    t_start: float | None = None,
) -> IntervalPlan:
    """Divide an interval into the fewest equal steps no larger than ``stable_dt``.

    Parameters
    ----------
    index : int
        The interval's index.
    interval : Interval
        One of ``ScenarioManager.intervals()``.
    stable_dt : float
        The smallest ``stable_dt`` over the classes on its faces; inf when
        nothing moves.
    t_start : float, optional
        Where the plan starts; the interval's start when None (a restart
        divides the rest of an interval from its checkpoint's time).

    Returns
    -------
    IntervalPlan
        At least one step.
    """
    t0 = interval.t_start if t_start is None else t_start
    span = interval.t_end - t0
    steps = max(1, math.ceil(span / stable_dt))
    # The division can round dt one ulp above the bound, which solve_timestep
    # refuses; one more step brings it back under.
    while span / steps > stable_dt:
        steps += 1
    return IntervalPlan(
        index=index,
        t_start=t0,
        t_end=interval.t_end,
        fingerprint=interval.fingerprint,
        events=interval.events,
        steps=steps,
        dt=span / steps,
        stable_dt=stable_dt,
    )


def _rule_readings(solver: StaggeredSolver, mesh: Mesh) -> dict[str, float]:
    """What the solver shows of its stop: the last residual and the continuity."""
    live = mesh.cell_type != SOLID
    imbalance = solver.last_mass_imbalance[live]
    return {
        "residual": float(solver.residual_history[-1]),
        "worst_imbalance": float(np.max(np.abs(imbalance))),
        "signed_imbalance": float(np.sum(imbalance)),
        "pressure_cap_hits": float(solver.pressure_cap_hits),
    }


class _Run:
    """One call of ``run``: the state the phases share."""

    def __init__(
        self,
        config: SimConfig,
        run: RunFile,
        on_step: Callable[[MarchStep], None] | None,
    ) -> None:
        self.config = config
        self.run = run
        self.on_step = on_step
        self.mesh = Mesh(config)
        self.manager = ScenarioManager(config, self.mesh)
        self.intervals = self.manager.intervals()
        self.n_classes = len(config.particle_sizes)
        self.live = self.mesh.cell_type != SOLID
        self.free_area = float(
            np.outer(self.mesh.dy_cell, self.mesh.dx_cell)[self.live].sum()
        )
        self.cells = sensor_cells(config, self.mesh)
        self.names = [sensor.name for sensor in config.sensors]
        self.states: dict[str, FlowState] = {}
        # Prompt 120 (AUD-14): set by run() from its argument.
        self.accept_unconverged_flow = False
        # Each state this run solved on the device, by fingerprint: the solve
        # whose resident fields the device's march copies on the device (prompt
        # 105); a state read from a file, or solved elsewhere, has none.
        self.device_flows: dict[str, object] = {}
        self.flows: list[FlowSolve] = []
        # Each step's (step, sweeps [classes], capped [classes]) since the last
        # write, the implicit solve's counts (ADR-018 I); written by ``flush``
        # with the sensor readings, so the two end at one step.
        self.sweep_rows: list[tuple[int, np.ndarray, np.ndarray]] = []
        # False for the restart of a file that holds no counts up to its
        # checkpoint's step (written before prompt 99, ``run``): a record from
        # the checkpoint on would read as the run's counts. They stay unknown.
        self.records_sweeps = True
        spec = config.scenario
        assert spec is not None
        self.tracker: RecoveryTracker | None = None
        if any(isinstance(event.change, Initial) for event in spec.events):
            initial = self.manager.initial_fields()
            self.tracker = RecoveryTracker(
                config.class_thresholds("the clean-out's recovery"),
                [float(initial[k][self.live][0]) for k in range(self.n_classes)],
                self.cells,
                self.live,
                spec.hold_time,
                channels=config.channel_classes(),
            )
        # Built after the tracker so a clean-out without a class's threshold
        # is refused naming the recovery, as before the monitor existed.
        self.monitor: AlertMonitor | None = None
        if config.sensors:
            self.monitor = AlertMonitor(config, self.mesh)
        # Built last, so a run refused for a class's threshold names the
        # recovery or the monitor where it has them, as before the maps.
        self.events = contaminating_events(spec)
        self.arrival = ArrivalTracker(
            config.class_thresholds("the arrival maps"),
            self.live,
            [onset for _, onset in self.events],
            channels=config.channel_classes(),
        )

    # -- Flow states ---------------------------------------------------------

    def flow_states(self, kept: RunFile | None, restart: bool) -> None:
        """Every distinct flow state, read, kept, resumed or solved, in interval order."""
        held = set(self.run.flow_fingerprints())
        kept_held = set(kept.flow_fingerprints()) if kept is not None else set()
        steady: tuple[str, SteadyCheckpoint] | None = None
        if restart:
            try:
                steady = self.run.read_steady_checkpoint()
            except KeyError:
                steady = None
        previous: tuple[str, FlowState] | None = None
        for interval in self.intervals:
            key = interval.fingerprint
            if key not in self.states:
                if key in held:
                    self._read(self.run, key, RUN_FILE, interval.config)
                elif key in kept_held:
                    assert kept is not None
                    self._read(kept, key, KEPT, interval.config, copy=True)
                else:
                    resume = None
                    if steady is not None and steady[0] == key:
                        resume = steady[1]
                    self._solve(interval, previous, resume)
            previous = (key, self.states[key])

    def _read(
        self,
        source: RunFile,
        key: str,
        origin: str,
        config: SimConfig,
        copy: bool = False,
    ) -> None:
        """A state from a run file; with ``copy`` written into this run's.

        The state must have stopped by the interval's rule, at its current
        version (prompt 120, AUD-14), unless the run accepts an unconverged
        flow, when it is read whatever its stop, a warning is logged and the
        state is recorded in this run's file.

        Raises
        ------
        FlowStateRefusedError
            If the state's stop or rule version is not the rule's and the run
            does not accept an unconverged flow.
        """
        required = required_stop(config)
        if self.accept_unconverged_flow:
            record = source.read_flow_state(key)
            version = (
                None if record.convergence is None else record.convergence.rule_version
            )
            if record.state.stop_reason != required.stop_reason or (
                required.rule_version is not None and version != required.rule_version
            ):
                logger.warning(
                    "ACCEPTED AN UNCONVERGED FLOW: state %s stopped by %s under rule "
                    "version %s, not by %s under %s (--accept-unconverged-flow)",
                    key[:12],
                    record.state.stop_reason,
                    version,
                    required.stop_reason,
                    required.rule_version,
                )
                self.run.record_accepted_flow(key, record.state.stop_reason, version)
        else:
            record = source.read_flow_state(key, required)
        if copy:
            self.run.write_flow_state(
                key,
                record.state,
                wall_seconds=record.wall_seconds,
                stage_seconds=record.stage_seconds,
                rule_readings=record.rule_readings,
                convergence=record.convergence,
            )
        self.states[key] = record.state
        self.flows.append(
            FlowSolve(
                key,
                origin,
                record.state.outer,
                record.state.stop_reason,
                record.wall_seconds,
            )
        )
        logger.info("flow state %s: %s", key[:12], origin)

    def _solve(
        self,
        interval: Interval,
        previous: tuple[str, FlowState] | None,
        resume: SteadyCheckpoint | None,
    ) -> None:
        """Solve an interval's state: resumed, warm from the one before it, or from rest."""
        key = interval.fingerprint
        config = interval.config
        solver = steady_solver(
            self.mesh,
            config,
            StaggeredBoundary(self.mesh, config),
            reference=StaggeredSolver,
        )
        writer = None
        if config.checkpoint_interval is not None:
            writer = partial(self.run.write_steady_checkpoint, fingerprint=key)
        if resume is not None:
            origin, initial, warm_from = RESUMED, None, None
        elif previous is None:
            origin, initial, warm_from = REST, None, None
        else:
            origin, initial, warm_from = WARM, previous[1], previous[0]
        logger.info("flow state %s: solving (%s)", key[:12], origin)
        started = perf_counter()
        solver.solve_steady(initial=initial, resume=resume, on_checkpoint=writer)
        wall = perf_counter() - started
        outer = len(solver.residual_history)
        state = solver.flow_state
        if state is None:
            raise FlowNotConvergedError(key, solver.stop_reason, outer)
        if not solver.converged:
            assert solver.steady_checkpoint is not None
            self.run.write_steady_checkpoint(solver.steady_checkpoint, key)
            raise FlowNotConvergedError(key, solver.stop_reason, outer)
        self.run.write_flow_state(
            key,
            state,
            wall_seconds=wall,
            stage_seconds=solver.stage_seconds,
            rule_readings=_rule_readings(solver, self.mesh),
            convergence=solver.convergence,
        )
        self.states[key] = state
        device_flow = getattr(solver, "device_flow", None)
        if device_flow is not None:
            self.device_flows[key] = device_flow
        self.flows.append(
            FlowSolve(key, origin, outer, solver.stop_reason, wall, warm_from)
        )
        logger.info(
            "flow state %s: %s after %d outer iterations, %.1f s",
            key[:12],
            solver.stop_reason,
            outer,
            wall,
        )

    # -- The march -----------------------------------------------------------

    def transport(self, interval: Interval) -> TransportSolver:
        """A transport solver on an interval's concentration boundary."""
        config = interval.config
        return TransportSolver(
            self.mesh,
            config,
            ParticlePhysics(config),
            self.conditions(interval),
        )

    def conditions(self, interval: Interval) -> ConcentrationBoundary:
        """An interval's concentration boundary, its deposition at its flow state's friction.

        The type is named through scenarios, which builds each interval's: the
        model connects time_integration to scenarios, not to boundary_concentration.
        """
        return self.manager.conditions_for(interval, self.friction(interval))

    def friction(self, interval: Interval) -> WallFriction:
        """The friction velocity at the wall faces of an interval's flow state (prompt 121)."""
        config = interval.config
        return wall_friction(
            self.mesh,
            config,
            StaggeredBoundary(self.mesh, config),
            self.states[interval.fingerprint],
        )

    def faces(self, key: str) -> FaceVelocities:
        """A flow state's faces, as the transport solver takes them."""
        state = self.states[key]
        return FaceVelocities.copy_of(np.array(state.u), np.array(state.v))

    def plans(self) -> list[IntervalPlan]:
        """Every interval divided from its start, stable_dt on each state's faces."""
        stable: dict[str, float] = {}
        out = []
        for index, interval in enumerate(self.intervals):
            key = interval.fingerprint
            if key not in stable:
                solver = self.transport(interval)
                faces = self.faces(key)
                stable[key] = smallest_stable_dt(solver, faces, self.n_classes)
            out.append(plan_interval(index, interval, stable[key]))
        return out

    def observe(
        self,
        step: int,
        t: float,
        fields: Mapping[int, np.ndarray],
        pending: list[tuple[int, float, np.ndarray, np.ndarray]],
    ) -> tuple[Alert, ...]:
        """The monitor's update after a step; its readings join PENDING.

        Returns the alerts the step opened or closed, empty without sensors.
        """
        if self.monitor is None:
            return ()
        return self.noted(self.monitor.update(step, t, fields), step, t, pending)

    def noted(
        self,
        alerts: tuple[Alert, ...],
        step: int,
        t: float,
        pending: list[tuple[int, float, np.ndarray, np.ndarray]],
    ) -> tuple[Alert, ...]:
        """The monitor's readings after an update join PENDING, its new alerts the log.

        Returns ALERTS.
        """
        assert self.monitor is not None
        pending.append((step, t, self.monitor.readings, self.monitor.channel_readings))
        for alert in alerts:
            if alert.is_open:
                logger.info(
                    "alert: %s, channel %d, at or above threshold at t = %.6g s "
                    "(step %d)",
                    alert.sensor,
                    alert.size_class,
                    alert.t_on,
                    alert.step_on,
                )
        return alerts

    def carried(self) -> dict[str, np.ndarray]:
        """The trackers' and the monitor's states, for the checkpoint."""
        out = self.arrival.state()
        for part in (self.tracker, self.monitor):
            if part is not None:
                out.update(part.state())
        return out

    def arrival_record(self, t: float) -> ArrivalRecord:
        """The arrival maps at time t, the last step's, named by the plan's events."""
        return self.arrival.record([name for name, _ in self.events], t)

    def means(self, fields: Mapping[int, np.ndarray]) -> list[float]:
        """Every class's free-area mean."""
        return [
            MassBudget.in_domain(fields[k], self.mesh) / self.free_area for k in fields
        ]

    def march(
        self,
        plans: list[IntervalPlan],
        start: tuple[int, int],
        fields: dict[int, np.ndarray],
        budgets: Sequence[MassBudget],
        step: int,
        t: float,
    ) -> tuple[dict[int, np.ndarray], tuple[MassBudget, ...], int, float, bool]:
        """Step every class from (plan, step within it) to the end or the hold.

        After each step, in this order: the new fields are made read-only;
        the alert monitor reads them; the arrival tracker; then, in a
        clean-out, the recovery tracker, whose hold may end the run; the
        frame and the held readings are written when the step is an output
        step or the last; the arrival maps and the checkpoint when it is a
        checkpoint step or the last, after that step's frame; and
        ``on_step`` is called last. The compiled core's march copies this
        order (tests/test_core_march.py).

        Returns the fields, budgets, step count and time at the end, and
        whether the hold stopped it.
        """
        config = self.config
        output, cadence = config.output_interval, config.checkpoint_interval
        pending: list[tuple[int, float, np.ndarray, np.ndarray]] = []
        held = self.tracker is not None and self.tracker.held()
        first_plan, first_i = start
        current = tuple(budgets)
        for p in range(first_plan, len(plans)):
            if held:
                break
            plan = plans[p]
            interval = self.intervals[plan.index]
            solver = self.transport(interval)
            solver.restore_budgets(current)
            faces = self.faces(plan.fingerprint)
            nu_t = self.states[plan.fingerprint].nu_t
            rates = self.manager.sources_at(interval.t_start)
            sources = {k: rates[k] if rates[k].any() else None for k in rates}
            for i in range(first_i + 1 if p == first_plan else 1, plan.steps + 1):
                stepped: dict[int, np.ndarray] = {}
                sweeps = np.zeros(self.n_classes, dtype=np.int64)
                capped = np.zeros(self.n_classes, dtype=bool)
                for k, c in fields.items():
                    stepped[k] = solver.solve_timestep(
                        c,
                        faces,
                        k,
                        plan.dt,
                        sources=sources[k],
                        eddy_viscosity=nu_t,
                    )
                    # The class's own solve, read before the next class's.
                    sweeps[k] = solver.last_diffusion_sweeps
                    capped[k] = not solver.diffusion_converged
                fields = stepped
                for c in fields.values():
                    c.flags.writeable = False
                step += 1
                t = plan.time(i)
                self.sweep_rows.append((step, sweeps, capped))
                alerts = self.observe(step, t, fields, pending)
                self.arrival.update(t, fields)
                if self.tracker is not None:
                    means = [b.current / self.free_area for b in solver.budget]
                    self.tracker.update(t, fields, means)
                    held = self.tracker.held()
                last = held or (p == len(plans) - 1 and i == plan.steps)
                if step % output == 0 or last:
                    self.run.write_frame(step, t, fields, solver.budget)
                    self.flush(pending)
                if cadence is not None and (step % cadence == 0 or last):
                    self.flush(pending)
                    self.run.write_arrival(self.arrival_record(t))
                    self.run.checkpoint(
                        step,
                        t,
                        fields,
                        solver.budget,
                        plan.fingerprint,
                        recovery=self.carried(),
                        plan_start=plan.t_start,
                    )
                if self.on_step is not None:
                    self.on_step(
                        MarchStep(
                            step,
                            t,
                            plan.dt,
                            plan.index,
                            fields,
                            copies_of(solver.budget),
                            alerts,
                        )
                    )
                if held:
                    break
            current = tuple(solver.budget)
        self.flush(pending)
        return fields, copies_of(current), step, t, held

    def flush(self, pending: list[tuple[int, float, np.ndarray, np.ndarray]]) -> None:
        """Append the held readings, channels and sweep counts, replace the alert table.

        Empties PENDING and ``sweep_rows``. The sweep counts are written with
        or without sensors (ADR-018 I), unless ``records_sweeps`` is False.
        """
        if pending and self.monitor is not None:
            self.run.write_sensor_readings(
                np.array([row[0] for row in pending]),
                np.array([row[1] for row in pending]),
                np.array([row[2] for row in pending]),
                self.names,
                channels=np.array([row[3] for row in pending]),
            )
            self.run.write_alerts(alert_table(self.monitor))
        pending.clear()
        if self.sweep_rows:
            if self.records_sweeps:
                self.run.write_sweep_counts(
                    np.array([row[0] for row in self.sweep_rows], dtype=np.int64),
                    np.array([row[1] for row in self.sweep_rows]),
                    np.array([row[2] for row in self.sweep_rows]),
                )
            self.sweep_rows.clear()

    def write_alert_table(self) -> None:
        """Replace the run file's alert table with the monitor's.

        The core's march writes its rows through its own ``flush``
        (``core_backend.CoreMarch.flush``, prompt 107) and its alert table
        through this, the table ``flush`` writes; the reference's ``flush`` is
        unchanged.
        """
        assert self.monitor is not None
        self.run.write_alerts(alert_table(self.monitor))

    def resume_point(
        self,
        plans: list[IntervalPlan],
        t: float,
        plan_start: float | None,
    ) -> tuple[list[IntervalPlan], tuple[int, int], IntervalPlan | None]:
        """Where a march checkpointed at time t continues.

        The interval holding t, at the step whose time t is, on the plan the
        checkpoint was written on: the interval's own, or, when the
        checkpoint's ``plan_start`` is later than the interval's start, the
        interval divided again from there by the restart that wrote it.
        When t is on neither (a later t_end moved the last interval's end),
        the rest of the interval is divided again from t.
        """
        for p, plan in enumerate(plans):
            if not plan.t_start <= t < plan.t_end:
                continue
            interval = self.intervals[plan.index]
            written = plan
            if plan_start is not None and plan.t_start < plan_start <= t:
                written = plan_interval(
                    plan.index, interval, plan.stable_dt, t_start=plan_start
                )
            i = round((t - written.t_start) / written.dt)
            if 0 <= i < written.steps and written.time(i) == t:
                if written is plan:
                    return plans, (p, i), None
                return [*plans[:p], written, *plans[p + 1 :]], (p, i), written
            again = plan_interval(plan.index, interval, plan.stable_dt, t_start=t)
            logger.info(
                "restart: interval %d divided again from %r s into %d steps",
                plan.index,
                t,
                again.steps,
            )
            return [*plans[:p], again, *plans[p + 1 :]], (p, 0), again
        # run refuses a checkpoint at or past t_end, so t lies in some interval.
        raise AssertionError(f"the checkpoint's t = {t!r} s lies in no interval")


class CoreRun(CoreMarch, _Run):
    """``_Run`` with the march stepped through the compiled core (ADR-017 E).

    The reference's run (``_Run``: the flow states, the plans, the monitor, the
    frames, the checkpoints, the restart and the end records) with
    ``core_backend.CoreMarch``'s march and set-up in front of it. Composed here,
    on the reference's side, so that ``core_backend`` does not import this module
    (prompt 96b).

    Parameters
    ----------
    config : SimConfig
        The run's configuration (a scenario section and a transport section).
    run : RunFile
        The run file.
    on_step : Callable[[MarchStep], None] or None
        Called after every step's writes, as the reference calls it.
    """


def required_stop(config: SimConfig) -> FlowStop:
    """The stop a march requires of a flow state it reads (prompt 120, AUD-14).

    The configured rule's stop, at the version a solver built from the
    configuration applies (``solver_staggered.rule_version``).
    """
    return io_required_stop(config.stopping_rule, config.turbulence is not None)


def _run_state(
    config: SimConfig,
    run: RunFile,
    on_step: Callable[[MarchStep], None] | None,
) -> _Run:
    """The state of one call of ``run`` on the configuration's backend (ADR-017 E).

    Under ``reference`` the march is ``_Run.march``; under ``core`` and ``cuda``
    it is the compiled core's (``CoreRun``; under cuda with the stages of
    ``core_backend.DEVICE_STAGES`` on the device: the march, prompt 102, and
    the flow solve, prompt 105, ADR-018 J), the rest of the run the same code.
    """
    if config.backend in COMPILED_BACKENDS:
        return CoreRun(config, run, on_step)
    return _Run(config, run, on_step)


def _counts_reach(run_file: RunFile, step: int) -> bool:
    """Whether the run file holds the sweep counts of every step from 1 to STEP.

    A restart continues them only then (ADR-018 I): a file written before
    prompt 99 holds none, and counts from the checkpoint on would be a window
    that reads as the whole run's.
    """
    counts = run_file.read_sweep_counts()
    return counts is not None and np.array_equal(
        counts.steps, np.arange(1, step + 1, dtype=np.int64)
    )


def run(
    config: SimConfig,
    run_file: str | os.PathLike[str] | None = None,
    *,
    restart: str | os.PathLike[str] | None = None,
    flows_from: str | os.PathLike[str] | None = None,
    on_step: Callable[[MarchStep], None]
    | Callable[[TransientMarchStep], None]
    | None = None,
    provenance: Provenance | None = None,
    initial: FlowState | None = None,
    accept_unconverged_flow: bool = False,
) -> RunRecord | TransientRunRecord:
    """Run a scenario under tier 1 or a transient flow under tier 2 (ADR-014 A, D).

    Parameters
    ----------
    config : SimConfig
        A configuration with a scenario section and a transport section
        (tier 1), or with a transient section (tier 2, ``_run_transient``).
    run_file : str or Path, optional
        A new run's file; neither it nor its checkpoint file may exist.
    restart : str or Path, optional
        The run file of a run to continue: its configuration must be this
        one but for ``io_manager.RESTART_EXCLUDED_KEYS`` and
        ``RESTART_EXCLUDED_SECTIONS``. Exactly one of
        ``run_file`` and ``restart``.
    flows_from : str or Path, optional
        A new run's source of kept flow states: another run file whose
        configuration agrees with this one on everything the flow solve
        reads (``flow_inputs``). A state it holds under an interval's
        fingerprint is copied in and not solved.
    on_step : Callable[[MarchStep], None], optional
        Called after every step's writes, with a MarchStep under tier 1 and
        a TransientMarchStep under tier 2. It must not change what it is
        handed; an exception it raises ends the run there, as a crash would.
    provenance : Provenance, optional
        Written to a new run's ``/config``; ``Provenance.here()`` when None.
    initial : FlowState, optional
        Tier 2 only: a new run's state at t = 0 (the state at rest when
        None), stored as its step-0 frame. Refused under tier 1 and on a
        restart, which reads the run file's.
    accept_unconverged_flow : bool, optional
        Tier 1: march on a flow state read from ``flows_from`` or from the
        run file a restart continues though its configured rule did not
        stop it (prompt 120, AUD-14), logged as a warning and recorded in
        the run file (``RunFile.accepted_flows``). False refuses it.

    Returns
    -------
    RunRecord or TransientRunRecord
        Tier 1's record, or tier 2's (see that class).

    Tier 1 returns RunRecord
        The intervals as planned, the flow states and how each was had,
        the steps and time at the end, whether the hold stopped it, the
        budgets, a clean-out's recovery outputs, and for a restart the
        checkpoint step it continued from and any interval it divided
        again.

    Raises
    ------
    ValueError
        Without a scenario section; with both or neither of ``run_file`` and
        ``restart``; when a new run's files exist; with ``flows_from`` on a
        restart, or a ``flows_from`` file whose flow inputs differ (the
        message names the first key); for a restart under another
        configuration (``RunFile.check_restart``), from a checkpoint whose
        budgets carry no leftover (written before prompt 78, ADR-016; checked
        first), from a checkpoint without ``monitor.COUNTING_STATE`` (the
        per-class code's, before prompt 81; checked second), or under a ``t_end`` at or before the checkpoint's time (the
        message names both); for a
        sensor in a SOLID cell, a clean-out without sensors or thresholds,
        sensors without a threshold for every class (the alert monitor's),
        or any run without a threshold for every class (the arrival maps').
    KeyError
        For a restart from a checkpoint that carries no arrival maps (one
        written before ADR-015 step 3), or, for a run with sensors, no alert
        monitor state (before step 2).
    FlowNotConvergedError
        When a flow state stops at its cap or goes non-finite.
    ConservationBreachError
        When a class's accumulated leftover reaches REQ-T05's limit
        (``TransportSolver.solve_timestep``, ADR-016); the run file and the
        checkpoint file hold what was written before the step.
    TransientStepError
        Under tier 2, when a step reaches ``transient.step_cap`` or goes
        non-finite; the rows of the steps before it are written first.
    """
    if (run_file is None) == (restart is None):
        raise ValueError("give exactly one of run_file (a new run) and restart")
    if config.transient is not None:
        if flows_from is not None:
            raise ValueError("flows_from is tier 1's; a transient run solves its flow")
        if initial is not None and restart is not None:
            raise ValueError(
                "initial is a new run's state at t = 0; a restart reads its run file's"
            )
        return _run_transient(config, run_file, restart, on_step, provenance, initial)
    if initial is not None:
        raise ValueError("initial is tier 2's; a scenario's flow states are solved")
    if config.scenario is None:
        raise ValueError(
            "time_integration.run runs a scenario (tier 1) or a transient flow (tier "
            "2); the configuration has no scenario section and no transient section"
        )
    if restart is not None and flows_from is not None:
        raise ValueError(
            "flows_from is for a new run; a restart reuses the flow states its run "
            "file holds"
        )
    started = perf_counter()
    mapping = config.merged_mapping()
    checkpoint = None
    if restart is not None:
        run_path = RunFile(restart)
        try:
            checkpoint = run_path.read_checkpoint()
        except KeyError:
            checkpoint = None
        # Before the configuration's check, which a file this old fails as
        # well, so the refusal names the reason that cannot be mended.
        if checkpoint is not None and any(
            b.leftover is None for b in checkpoint.budgets
        ):
            raise ValueError(
                f"restart refused: {run_path.checkpoint_path}'s budgets were written "
                "before the implicit solve's leftover was booked (prompt 78), so the "
                "leftover accumulated before the restart is unknown and REQ-T05's "
                "bound cannot be carried across it (ADR-016); run it again from the "
                "start"
            )
        # Before the configuration's check too: a march checkpoint of the
        # per-class code carries maps, alerts and recovery times made on
        # another counting, and continuing them would join the two in one run.
        # A checkpoint without the maps at all predates them, and the
        # tracker's restore says so.
        if (
            checkpoint is not None
            and "first_above" in checkpoint.recovery
            and COUNTING_STATE not in checkpoint.recovery
        ):
            raise ValueError(
                f"restart refused: {run_path.checkpoint_path} was written by the "
                "per-class code, before the cumulative channels of prompt 81 "
                "(ADR-015 C); its arrival maps, alerts and recovery readings compare "
                "each class alone with its threshold, so the run cannot continue on "
                "the channels; run it again from the start"
            )
        run_path.check_restart(mapping, device_stages(config))
        if checkpoint is not None and checkpoint.t >= config.t_end:
            raise ValueError(
                f"restart refused: the checkpoint is at t = {checkpoint.t!r} s (step "
                f"{checkpoint.step}), at or past solver.t_end ({config.t_end!r} s); a "
                "restart continues a run to a later t_end"
            )
    else:
        assert run_file is not None
        run_path = RunFile(run_file)
        for path in (run_path.path, run_path.checkpoint_path):
            if path.exists():
                raise ValueError(
                    f"{path} exists; a new run writes new files (pass restart= to "
                    "continue a run)"
                )
    kept = None
    if flows_from is not None:
        kept = RunFile(flows_from)
        difference = _first_flow_difference(
            flow_inputs(kept.read_config().mapping), flow_inputs(mapping)
        )
        if difference is not None:
            raise ValueError(
                f"flows_from: {difference} differs from the configuration "
                f"{kept.path} was run with, so its flow states are not this run's"
            )
    state = _run_state(config, run_path, on_step)
    state.accept_unconverged_flow = accept_unconverged_flow
    if restart is None:
        given = provenance if provenance is not None else Provenance.here()
        run_path.write_config(
            mapping,
            commit=given.commit,
            started=given.started,
            machine=given.machine,
            concurrent=given.concurrent,
            device_stages=device_stages(config),
        )
    state.flow_states(kept, restart is not None)
    plans = state.plans()
    logger.info(
        "scenario: %d intervals, %d steps planned, %d flow states",
        len(plans),
        sum(p.steps for p in plans),
        len(state.flows),
    )

    restarted_from = None
    resumed_plan = None
    if checkpoint is not None:
        restarted_from = checkpoint.step
        run_path.discard_after(checkpoint.step)
        state.records_sweeps = _counts_reach(run_path, checkpoint.step)
        if not state.records_sweeps:
            logger.info(
                "restart: %s holds no sweep counts up to step %d (written before "
                "prompt 99); the run's counts stay unknown",
                run_path.path,
                checkpoint.step,
            )
        fields = checkpoint.fields
        for c in fields.values():
            c.flags.writeable = False
        budgets: Sequence[MassBudget] = checkpoint.budgets
        if state.tracker is not None:
            state.tracker.restore(checkpoint.recovery)
        if state.monitor is not None:
            # The table a crash left may hold alerts after the checkpoint.
            state.monitor.restore(checkpoint.recovery)
            run_path.write_alerts(alert_table(state.monitor))
        state.arrival.restore(checkpoint.recovery)
        run_path.write_arrival(state.arrival_record(checkpoint.t))
        march_plans, start, resumed_plan = state.resume_point(
            plans, checkpoint.t, checkpoint.plan_start
        )
        step, t = checkpoint.step, checkpoint.t
    else:
        if restart is not None:
            restarted_from = 0
            run_path.discard_march()
        fields = state.manager.initial_fields()
        for c in fields.values():
            c.flags.writeable = False
        budgets = tuple(MassBudget() for _ in range(state.n_classes))
        run_path.write_frame(0, 0.0, fields, budgets)
        pending: list[tuple[int, float, np.ndarray, np.ndarray]] = []
        state.observe(0, 0.0, fields, pending)
        state.flush(pending)
        state.arrival.update(0.0, fields)
        if state.tracker is not None:
            state.tracker.update(0.0, fields, state.means(fields))
        march_plans, start, step, t = plans, (0, 0), 0, 0.0

    fields, budgets, step, t, held = state.march(
        march_plans, start, fields, budgets, step, t
    )

    recovery = None
    if state.tracker is not None:
        rate = air_change_rate(state.states[state.intervals[0].fingerprint], state.mesh)
        recovery = state.tracker.record(state.names, rate, held)
        run_path.write_recovery(recovery)
    arrival = state.arrival_record(t)
    run_path.write_arrival(arrival)
    latencies = mapped = None
    if state.monitor is not None:
        latencies = state.monitor.latencies(arrival.onsets.tolist())
        mapped = map_latencies(arrival, state.cells)
    return RunRecord(
        path=run_path.path,
        intervals=tuple(plans),
        flows=tuple(state.flows),
        steps=step,
        t_final=t,
        held=held,
        wall_seconds=perf_counter() - started,
        budgets=tuple(budgets),
        recovery=recovery,
        arrival=arrival,
        restarted_from=restarted_from,
        resumed_plan=resumed_plan,
        alerts=() if state.monitor is None else state.monitor.alerts,
        latencies=latencies,
        map_latencies=mapped,
    )


def _transient_rows(
    rows: list[tuple[TransientStep, float, float, float, float]],
) -> StepSeries:
    """The held step rows as a StepSeries."""
    return StepSeries(
        step=np.array([r[0].step for r in rows], dtype=np.int64),
        outer=np.array([r[0].outer for r in rows], dtype=np.int64),
        pressure_cap_hits=np.array(
            [r[0].pressure_cap_hits for r in rows], dtype=np.int64
        ),
        t=np.array([r[0].t for r in rows], dtype=np.float64),
        worst_imbalance=np.array(
            [r[0].worst_imbalance for r in rows], dtype=np.float64
        ),
        drag=np.array([r[1] for r in rows], dtype=np.float64),
        lift=np.array([r[2] for r in rows], dtype=np.float64),
        c_d=np.array([r[3] for r in rows], dtype=np.float64),
        c_l=np.array([r[4] for r in rows], dtype=np.float64),
    )


def _run_transient(
    config: SimConfig,
    run_file: str | os.PathLike[str] | None,
    restart: str | os.PathLike[str] | None,
    on_step: Callable[[TransientMarchStep], None] | None,
    provenance: Provenance | None,
    initial: FlowState | None,
) -> TransientRunRecord:
    """Run a transient flow under tier 2 (ADR-014 G, step 6b); see ``run``."""
    started = perf_counter()
    spec = config.transient
    assert spec is not None
    mapping = config.merged_mapping()
    mesh = Mesh(config)
    boundary = StaggeredBoundary(mesh, config)
    solver = StaggeredSolver(mesh, config, boundary)
    gauge = None
    if spec.forces is not None:
        gauge = ForceGauge(
            mesh, config, spec.forces.obstacle, spec.forces.reference_velocity
        )
    n_steps = round(config.t_end / config.dt)
    output, cadence = config.output_interval, config.checkpoint_interval

    resume: TransientResume | None = None
    restarted_from = None
    if restart is not None:
        run_path = RunFile(restart)
        run_path.check_restart(mapping)
        try:
            t_checkpoint, resume = run_path.read_transient_checkpoint()
        except KeyError:
            resume = None
        if resume is not None:
            if resume.step >= n_steps:
                raise ValueError(
                    f"restart refused: the checkpoint is at t = {t_checkpoint!r} s (step "
                    f"{resume.step}), at or past solver.t_end ({config.t_end!r} s); a "
                    "restart continues a run to a later t_end"
                )
            restarted_from = resume.step
            run_path.discard_after(resume.step)
            start = None
        else:
            restarted_from = 0
            frames = run_path.read_transient_frames()
            run_path.discard_after(0)
            start = FlowState(u=frames.u[0], v=frames.v[0], p=frames.p[0])
    else:
        assert run_file is not None
        run_path = RunFile(run_file)
        for path in (run_path.path, run_path.checkpoint_path):
            if path.exists():
                raise ValueError(
                    f"{path} exists; a new run writes new files (pass restart= to "
                    "continue a run)"
                )
        given = provenance if provenance is not None else Provenance.here()
        run_path.write_config(
            mapping,
            commit=given.commit,
            started=given.started,
            machine=given.machine,
            concurrent=given.concurrent,
        )
        if initial is None:
            u, v, p = allocate_fields(mesh)
        else:
            u, v, p = np.array(initial.u), np.array(initial.v), np.array(initial.p)
        # The boundary's normal velocities written as the march will write
        # them, so the stored step 0 is the level the first step reads.
        boundary.apply_normal_velocity(u, v)
        start = FlowState(u=u, v=v, p=p)
        run_path.write_transient_frame(0, 0.0, start.u, start.v, start.p)

    pending: list[tuple[TransientStep, float, float, float, float]] = []
    held = {"previous": start if resume is None else resume.state}

    def flush() -> None:
        if pending:
            run_path.write_step_series(_transient_rows(pending))
            pending.clear()

    def handle(record: TransientStep, state: FlowState) -> None:
        nan = float("nan")
        drag = lift = c_d = c_l = nan
        if gauge is not None:
            forces = gauge.forces(state.u, state.v, state.p)
            drag, lift = forces.drag, forces.lift
            c_d, c_l = gauge.coefficients(forces)
        pending.append((record, drag, lift, c_d, c_l))
        last = record.step == n_steps
        if record.step % output == 0 or last:
            run_path.write_transient_frame(
                record.step, record.t, state.u, state.v, state.p
            )
            flush()
        if cadence is not None and (record.step % cadence == 0 or last):
            flush()
            run_path.write_transient_checkpoint(
                record.step, record.t, state, held["previous"]
            )
        held["previous"] = state
        if on_step is not None:
            on_step(TransientMarchStep(record, state, c_d, c_l))

    try:
        solver.solve_transient(
            config.dt,
            config.t_end,
            initial=start,
            resume=resume,
            step_tol=spec.step_tol,
            step_cap=spec.step_cap,
            scheme=spec.scheme,
            on_step=handle,
        )
    except TransientStepError:
        flush()
        raise
    flush()

    series = run_path.read_step_series()
    reading, refusal, c_d_mean = None, None, None
    if gauge is None:
        refusal = "no transient.forces configured"
    else:
        try:
            assert spec.forces is not None
            reading = strouhal(
                series.t, series.c_l, gauge.height, spec.forces.reference_velocity
            )
        except ValueError as err:
            refusal = str(err)
        if reading is not None:
            window = series.t >= reading.crossings[0]
            c_d_mean = float(np.mean(series.c_d[window]))
        else:
            c_d_mean = float(series.c_d[-1])
    return TransientRunRecord(
        path=run_path.path,
        steps=int(series.step[-1]),
        t_final=float(series.t[-1]),
        wall_seconds=perf_counter() - started,
        outer_mean=float(np.mean(series.outer)),
        outer_max=int(np.max(series.outer)),
        strouhal=reading,
        strouhal_refusal=refusal,
        drag_coefficient=c_d_mean,
        restarted_from=restarted_from,
    )

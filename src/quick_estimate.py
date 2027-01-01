"""A quick estimate of every release in a room state, and one layout for many states (REQ-D09).

On a solved, settled flow the dust is carried by a linear equation, so one
factorised matrix marches every release at once: minutes for a state of the room
that a full batch of releases (``src/release_batch.py``) takes a night for.
What it says is an estimate, and every share computed from it is labelled one.

What is kept of the transport model (ADR-011, ADR-012 decision 8): one particle
channel, the counter's, carried on the solver's own face velocities and spread by
the eddy viscosity over the turbulent Schmidt number, implicit in time; clean
inlets; outlets that take what the air carries; a machine's fan that returns the
air it draws, dust included.

What is left out:

- settling and deposition: over the minutes a release takes to clear, both are
  small beside the ventilation at the counter's size (0.5 um and up);
- Brownian diffusion, orders of magnitude below the eddy diffusivity;
- the limiter on the face values, which depends on the field and would make the
  equation non-linear. The face value is a fixed blend of central and upwind
  (``EstimateSpec.central_share``), so a field can fall slightly below zero.

It is made on the grid the flow was solved on. Every number a release batch states
(the release, the spots, the places, the noise floor, the class limit, the run's
length) comes from that batch's configuration (``release_plan``).
"""

import copy
import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import yaml
from scipy.sparse.linalg import SuperLU, splu

from src import release_batch as rb
from src.boundary_registry import BoundaryRegistry
from src.boundary_vents import vent_runs
from src.config import SimConfig
from src.io_manager import RunFile, required_stop
from src.mesh import SOLID, Mesh
from src.scenarios import flow_fingerprint

# The groups of a states file: chosen over, scored on alone, and tried.
PLANNED = "planned"
HELD_BACK = "held_back"
UNSETTLED = "unsettled"
GROUPS = (PLANNED, HELD_BACK, UNSETTLED)
# Releases solved together: a fixed number, so that an answer does not depend on
# how many processors share the work.
BLOCK = 16
# The least gain in the mean share that a swap must bring, so that rounding does
# not send the search round in circles.
LEAST_GAIN = 1e-12


# ---------------------------------------------------------------------------
# The states and the estimate's own numbers


@dataclass(frozen=True)
class EstimateSpec:
    """The estimate's march and scheme.

    Parameters
    ----------
    first_step, later_step : float
        Seconds a step, before ``later_from`` and after it.
    later_from : float
        Seconds after the release's start.
    central_share : float
        The central face value's share of the advective flux, 0 to 1; the rest
        is upwind.
    """

    first_step: float
    later_step: float
    later_from: float
    central_share: float


@dataclass(frozen=True)
class ContinueSpec:
    """When a flow at the room's iteration cap goes on (``still_settling``).

    Parameters
    ----------
    to : int
        The later cap, outer iterations.
    over : int
        The last iterations looked at.
    fall : float
        The least fall of the residual over them, times.
    """

    to: int
    over: int
    fall: float


@dataclass(frozen=True)
class GateSpec:
    """What the estimate must reproduce of a full batch (prompt 126, section 0).

    Parameters
    ----------
    pairs_agree : float
        The least share of the place and release pairs that agree.
    share_mean, share_sd : float
        The most the layouts' shares may differ, estimate less full: the size
        of the mean and the standard deviation, fractions.
    median : float
        The most the median clean time may differ, as a fraction of the full
        batch's.
    not_clean : int
        The most the number of spots not shown clean may differ.
    layouts, sensors, drawn_from, seed : int
        The layouts compared (``varied_layouts``).
    """

    pairs_agree: float
    share_mean: float
    share_sd: float
    median: float
    not_clean: int
    layouts: int
    sensors: int
    drawn_from: int
    seed: int


@dataclass(frozen=True)
class RoomState:
    """One steady state of the room: what is removed from the room as designed.

    Parameters
    ----------
    name : str
        Its key in the states file.
    words : str
        Its name in plain words.
    group : str
        One of ``GROUPS``.
    remove : tuple[str, ...]
        Boundary segments taken out; each opening becomes a wall.
    filters_missing : tuple[tuple[float, float], ...]
        Spans of x, metres, whose ceiling filters are out.
    """

    name: str
    words: str
    group: str
    remove: tuple[str, ...]
    filters_missing: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class StatesSpec:
    """A states file (``configs/decision/room_states.yaml``), validated.

    Parameters
    ----------
    path, base, batch : Path
        The file, the room as designed and its release batch.
    estimate : EstimateSpec
    continued : ContinueSpec
    gate : GateSpec
    counts : tuple[int, ...]
        The numbers of sensors to choose.
    normal : str
        The planned state that is normal running.
    normal_weight : float
        Normal running's weight in the second weighting.
    states : tuple[RoomState, ...]
        Every state, in the file's order.
    """

    path: Path
    base: Path
    batch: Path
    estimate: EstimateSpec
    continued: ContinueSpec
    gate: GateSpec
    counts: tuple[int, ...]
    normal: str
    normal_weight: float
    states: tuple[RoomState, ...]

    def group(self, name: str) -> tuple[RoomState, ...]:
        """The states of one group, in the file's order."""
        return tuple(s for s in self.states if s.group == name)


def _section(section: Mapping, key: str, where: str) -> Mapping:
    value = section.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"{where}.{key} must be a mapping")
    return value


def _number(
    section: Mapping,
    key: str,
    where: str,
    least: float = 0.0,
    most: float = math.inf,
    open_low: bool = True,
) -> float:
    """A number in (least, most], or in [least, most] with ``open_low`` False."""
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{where}.{key} must be a number")
    low = value > least if open_low else value >= least
    if not (math.isfinite(value) and low and value <= most):
        raise ValueError(f"{where}.{key} is out of range: {value}")
    return float(value)


def _whole(section: Mapping, key: str, where: str, least: int = 1) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where}.{key} must be a whole number")
    if value < least:
        raise ValueError(f"{where}.{key} must be at least {least}, got {value}")
    return value


def _text(section: Mapping, key: str, where: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value:
        raise TypeError(f"{where}.{key} must be a non-empty string")
    return value


def _state(name: str, group: str, entry: object) -> RoomState:
    """One state's entry, checked for its form; ``state_mapping`` checks it against the room."""
    where = f"room_states.{group}.{name}"
    if not isinstance(entry, Mapping):
        raise TypeError(f"{where} must be a mapping")
    unknown = sorted(set(entry) - {"words", "remove", "filters_missing"})
    if unknown:
        raise ValueError(f"{where} has unknown keys: {', '.join(map(str, unknown))}")
    remove = entry.get("remove", [])
    if not isinstance(remove, list) or not all(isinstance(r, str) for r in remove):
        raise TypeError(f"{where}.remove must be a list of boundary names")
    spans = entry.get("filters_missing", [])
    if not isinstance(spans, list):
        raise TypeError(f"{where}.filters_missing must be a list of [x_start, x_end]")
    read = []
    for n, span in enumerate(spans):
        at = f"{where}.filters_missing[{n}]"
        if not isinstance(span, list) or len(span) != 2:
            raise TypeError(f"{at} must be [x_start, x_end] in metres")
        ends = {"start": span[0], "end": span[1]}
        start = _number(ends, "start", at, open_low=False)
        read.append((start, _number(ends, "end", at, least=start)))
    return RoomState(
        name=name,
        words=_text(entry, "words", where),
        group=group,
        remove=tuple(remove),
        filters_missing=tuple(read),
    )


def load_states(path: str | os.PathLike[str]) -> StatesSpec:
    """Read and check a states file.

    Parameters
    ----------
    path : str or Path
        Its ``base`` and ``batch`` are relative to it.

    Returns
    -------
    StatesSpec

    Raises
    ------
    TypeError, ValueError
        On a missing key, a wrong type, a value out of range, a batch of
        another room than ``base``, a state named twice, or a normal state that
        is not planned or that removes something.
    """
    path = Path(path)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, Mapping):
        raise ValueError(f"{path}: no room_states section")
    where = "room_states"
    top = _section(document, where, str(path))
    base = (path.parent / _text(top, "base", where)).resolve()
    batch = (path.parent / _text(top, "batch", where)).resolve()
    if rb.load_spec(batch).base != base:
        raise ValueError(f"{where}.batch is not a batch of {where}.base's room")
    march = _section(top, "estimate", where)
    at = f"{where}.estimate"
    estimate = EstimateSpec(
        first_step=_number(march, "first_step", at),
        later_step=_number(march, "later_step", at),
        later_from=_number(march, "later_from", at),
        central_share=_number(march, "central_share", at, most=1.0, open_low=False),
    )
    later = _section(top, "continued", where)
    at = f"{where}.continued"
    continued = ContinueSpec(
        to=_whole(later, "to", at),
        over=_whole(later, "over", at),
        fall=_number(later, "fall", at, least=1.0),
    )
    limits = _section(top, "gate", where)
    at = f"{where}.gate"
    gate = GateSpec(
        pairs_agree=_number(limits, "pairs_agree", at, most=1.0),
        share_mean=_number(limits, "share_mean", at, most=1.0),
        share_sd=_number(limits, "share_sd", at, most=1.0),
        median=_number(limits, "median", at, most=1.0),
        not_clean=_whole(limits, "not_clean", at, least=0),
        layouts=_whole(limits, "layouts", at, least=2),
        sensors=_whole(limits, "sensors", at),
        drawn_from=_whole(limits, "drawn_from", at),
        seed=_whole(limits, "seed", at, least=0),
    )
    counts = top.get("counts")
    if not isinstance(counts, list) or not counts:
        raise TypeError(f"{where}.counts must be a list of whole numbers")
    states = [
        _state(str(name), group, entry)
        for group in GROUPS
        for name, entry in _section(top, group, where).items()
    ]
    names = [s.name for s in states]
    if len(set(names)) != len(names):
        raise ValueError(f"{where} names a state twice")
    normal = _text(top, "normal", where)
    if not any(
        s.name == normal
        and s.group == PLANNED
        and not s.remove
        and not s.filters_missing
        for s in states
    ):
        raise ValueError(
            f"{where}.normal must be a planned state that removes nothing, got {normal}"
        )
    return StatesSpec(
        path=path,
        base=base,
        batch=batch,
        estimate=estimate,
        continued=continued,
        gate=gate,
        counts=tuple(_whole({"n": c}, "n", f"{where}.counts") for c in counts),
        normal=normal,
        normal_weight=_number(top, "normal_weight", where),
        states=tuple(states),
    )


def residual_fall(residuals: Sequence[float], over: int) -> float:
    """How many times the residual fell over its last ``over`` iterations.

    Parameters
    ----------
    residuals : sequence of float
        One per outer iteration, the solve's whole history.
    over : int

    Raises
    ------
    ValueError
        If the history is not longer than ``over``.
    """
    if len(residuals) <= over:
        raise ValueError(
            f"{len(residuals)} iterations do not show a fall over the last {over}"
        )
    return float(residuals[-1 - over] / residuals[-1])


def _without_span(
    boundaries: dict[str, dict], start: float, end: float, where: str
) -> dict[str, dict]:
    """The boundaries with the ceiling filters over a span taken out.

    A segment the span cuts keeps its pieces, named after it.
    """
    out: dict[str, dict] = {}
    covered = 0.0
    for name, segment in boundaries.items():
        if segment.get("location") != "top" or not segment.get("hepa_filtered"):
            out[name] = segment
            continue
        low, high = float(segment["x_start"]), float(segment["x_end"])
        covered += max(0.0, min(high, end) - max(low, start))
        if end <= low or start >= high:
            out[name] = segment
            continue
        if low < start:
            out[f"{name}_left"] = {**segment, "x_end": start}
        if end < high:
            out[f"{name}_right"] = {**segment, "x_start": end}
    if not math.isclose(covered, end - start, rel_tol=1e-9):
        raise ValueError(
            f"{where}: filters over x {start} to {end} m are not all in the room"
        )
    return out


def state_mapping(base: Mapping, state: RoomState) -> dict:
    """The configuration of a state: the room as designed with parts removed.

    Parameters
    ----------
    base : Mapping
        The room as designed, a parsed configuration file. Not changed.
    state : RoomState

    Returns
    -------
    dict
        A new mapping, equal to ``base`` but for its boundaries.

    Raises
    ------
    ValueError
        If the state removes a boundary the room does not have, or filters
        where there are none.
    """
    out = copy.deepcopy(dict(base))
    boundaries = dict(out["boundaries"])
    for name in state.remove:
        if name not in boundaries:
            raise ValueError(f"{state.name}: the room has no boundary {name}")
        del boundaries[name]
    for start, end in state.filters_missing:
        boundaries = _without_span(boundaries, start, end, state.name)
    out["boundaries"] = boundaries
    return out


# ---------------------------------------------------------------------------
# The releases, read from the batch


@dataclass(frozen=True)
class ReleasePlan:
    """What every estimate shares: the releases and how they are read.

    Parameters
    ----------
    boxes : np.ndarray
        [spots, 4] float64, each release's box, metres (x0, x1, y0, y1).
    emission : float
        The channel's emission, particles per second per metre of depth.
    duration : float
        Seconds a release lasts from its start.
    floor : float
        The noise floor, the least reading that detects, particles per m^3.
    limit : float
        The class limit, particles per m^3.
    end : float
        Seconds after the release's start at which the longest run ends.
    hold : float
        Seconds a room must stay clean before the run's end to be shown clean.
    """

    boxes: np.ndarray
    emission: float
    duration: float
    floor: float
    limit: float
    end: float
    hold: float


def release_plan(setup: rb.BatchSetup) -> ReleasePlan:
    """The releases of a batch, for the estimate.

    Parameters
    ----------
    setup : release_batch.BatchSetup
        ``release_batch.setup`` of the batch's configuration.
    """
    spec = setup.spec
    return ReleasePlan(
        boxes=setup.spots.boxes,
        emission=spec.release_size * sum(setup.emission[k] for k in setup.classes),
        duration=setup.duration,
        floor=spec.default_floor,
        limit=setup.class_limit,
        end=spec.cap - setup.onset,
        hold=spec.hold,
    )


# ---------------------------------------------------------------------------
# The matrix of one settled flow


@dataclass(frozen=True, eq=False)
class SettledFlow:
    """A solved flow the stopping rule stopped, on its mesh.

    Parameters
    ----------
    config : SimConfig
    mesh : Mesh
    u, v : np.ndarray
        Face velocities, m/s, [ny, nx+1] and [ny+1, nx].
    nu_t : np.ndarray
        [ny, nx] eddy viscosity, m^2/s.
    """

    config: SimConfig
    mesh: Mesh
    u: np.ndarray
    v: np.ndarray
    nu_t: np.ndarray


def settled_flow(run: str | os.PathLike[str], config: SimConfig) -> SettledFlow:
    """A room's flow from a run file, refused unless its stopping rule stopped it.

    The refusal is the release batch's own (``io_manager.required_stop``): the
    stop the configured rule names, under the version the solver applies now.

    Parameters
    ----------
    run : str or Path
        A run file of ``scripts/run_scenario.py``.
    config : SimConfig
        The room; its flow is found by its fingerprint.

    Raises
    ------
    KeyError
        If the file holds no flow of this room.
    FlowStateRefusedError
        If the flow stopped at its iteration cap, or under another rule.
    ValueError
        If the flow holds no eddy viscosity.
    """
    turbulent = config.turbulence is not None
    required = required_stop(config.stopping_rule, turbulent)
    state = RunFile(Path(run)).read_flow_state(flow_fingerprint(config), required).state
    if state.nu_t is None:
        raise ValueError(f"{run}: the flow holds no eddy viscosity to spread the dust")
    return SettledFlow(config, Mesh(config), state.u, state.v, state.nu_t)


@dataclass(frozen=True, eq=False)
class Fan:
    """One machine's fan: the air cells it draws from and returns to.

    Parameters
    ----------
    name : str
        The discharge's segment.
    drawn : np.ndarray
        [air] float64, m^2/s per metre of depth: the air each cell loses to it.
    returned : np.ndarray
        [air] float64, m^2/s per metre of depth: the air each cell gains from it.
    """

    name: str
    drawn: np.ndarray
    returned: np.ndarray


class DustTransport:
    """The matrix that carries the dust on one settled flow, for any number of releases.

    Parameters
    ----------
    flow : SettledFlow
    central_share : float
        ``EstimateSpec.central_share``.

    Attributes
    ----------
    mesh : Mesh
        The flow's.
    air : np.ndarray
        [air] int64, the flat indices of the cells that are not SOLID; every
        array of a cell's value here is in this order.
    volume : np.ndarray
        [air] float64, m^2 per metre of depth.
    matrix : scipy.sparse.csr_array
        [air, air] m^2/s: times the concentrations, what each cell loses, a
        fan's return counted as a gain.
    outflow : np.ndarray
        [air] m^2/s: the air each cell loses out of the room for good.
    fans : tuple[Fan, ...]
        The recirculating fans.

    Raises
    ------
    ValueError
        If the flow's arrays are not of the mesh's shape, or a fan's discharge
        is filtered: a filter passes a share that differs with the particle's
        size, which one channel does not hold.

    Notes
    -----
    The equation of a cell i of volume V_i is

        V_i dC_i/dt + sum_f (q_f C_f - G_f (C_j - C_i)) = S_i

    over its faces f, with q_f the outward flow and C_f the face value. Written
    face by face, what one cell loses its neighbour gains, so between cells dust
    is conserved to the solve's rounding whatever the flow's continuity error. A
    fan returns the air of its discharge at the mean concentration of the air it
    draws, so the dust it returns is the dust it draws only as far as the flow
    discharges what it draws, and the matrix's columns sum to ``outflow`` only
    then. The conductance is
    G_f = A_f / (d_i / D_i + d_j / D_j) with D = nu_t / Sc_t, the harmonic face
    value the transport solver takes, and there is none through a wall or an
    opening.
    """

    def __init__(self, flow: SettledFlow, central_share: float) -> None:
        mesh, config = flow.mesh, flow.config
        ny, nx = mesh.cell_type.shape
        shapes = {"u": (ny, nx + 1), "v": (ny + 1, nx), "nu_t": (ny, nx)}
        for name, shape in shapes.items():
            got = getattr(flow, name).shape
            if got != shape:
                raise ValueError(f"the flow's {name} is {got}, the mesh wants {shape}")
        solid = mesh.cell_type == SOLID
        self.shape = (ny, nx)
        self.air = np.flatnonzero(~solid)
        self._row = np.full(ny * nx, -1, dtype=np.int64)
        self._row[self.air] = np.arange(self.air.size)
        self.mesh = mesh
        self.volume = np.outer(mesh.dy_cell, mesh.dx_cell).ravel()[self.air]
        diffusivity = flow.nu_t / config.transport.turbulent_schmidt
        across = flow.u * mesh.dy_cell[:, None]
        up = flow.v * mesh.dx_cell[None, :]
        entries = [
            *self._interior(across, diffusivity, solid, 1, central_share),
            *self._interior(up, diffusivity, solid, 0, central_share),
        ]
        leaving = self._leaving(across, up, solid)
        self.fans = self._fans(config, across, up)
        entries.append((np.arange(self.air.size),) * 2 + (leaving,))
        for fan in self.fans:
            to, frm = np.nonzero(fan.returned)[0], np.nonzero(fan.drawn)[0]
            gain = np.outer(fan.returned[to], fan.drawn[frm] / fan.drawn.sum())
            entries.append(
                (np.repeat(to, frm.size), np.tile(frm, to.size), -gain.ravel())
            )
        rows, cols, values = (
            np.concatenate(part) for part in zip(*entries, strict=True)
        )
        size = self.air.size
        self.matrix = sp.csr_array((values, (rows, cols)), shape=(size, size))
        self.outflow = leaving - sum((fan.drawn for fan in self.fans), np.zeros(size))

    def _interior(
        self,
        flux: np.ndarray,
        diffusivity: np.ndarray,
        solid: np.ndarray,
        axis: int,
        central_share: float,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The entries of the faces between two air cells along one axis."""
        mesh = self.mesh
        cells = np.arange(solid.size).reshape(solid.shape)
        low = (slice(None), slice(None, -1)) if axis else (slice(None, -1), slice(None))
        high = (slice(None), slice(1, None)) if axis else (slice(1, None), slice(None))
        inner = (slice(None), slice(1, -1)) if axis else (slice(1, -1), slice(None))
        between = ~solid[low] & ~solid[high]
        faces, centres = (mesh.x, mesh.xc) if axis else (mesh.y, mesh.yc)
        reach_low, reach_high = faces[1:-1] - centres[:-1], centres[1:] - faces[1:-1]
        if axis:
            area = np.broadcast_to(mesh.dy_cell[:, None], between.shape)
        else:
            area = np.broadcast_to(mesh.dx_cell[None, :], between.shape)
            reach_low, reach_high = reach_low[:, None], reach_high[:, None]
        d_low, d_high = diffusivity[low], diffusivity[high]
        below = reach_low * d_high + reach_high * d_low
        conductance = np.divide(
            area * d_low * d_high, below, out=np.zeros_like(below), where=below > 0.0
        )[between]
        q = flux[inner][between]
        # The central value on the face, the two centres weighted by distance.
        to_high = np.broadcast_to(reach_low / (reach_low + reach_high), between.shape)[
            between
        ]
        upwind = 1.0 - central_share
        from_low = central_share * q * (1.0 - to_high) + upwind * np.maximum(q, 0.0)
        from_high = central_share * q * to_high + upwind * np.minimum(q, 0.0)
        a, b = self._row[cells[low][between]], self._row[cells[high][between]]
        for row, sign in ((a, 1.0), (b, -1.0)):
            yield row, a, sign * (from_low + conductance)
            yield row, b, sign * (from_high - conductance)

    def _leaving(
        self, across: np.ndarray, up: np.ndarray, solid: np.ndarray
    ) -> np.ndarray:
        """[air] m^2/s: what each cell loses through the room's and the machines' openings."""
        beyond = np.pad(solid, 1, constant_values=True)
        lost = (
            np.maximum(across[:, 1:], 0.0) * beyond[1:-1, 2:]
            + np.maximum(-across[:, :-1], 0.0) * beyond[1:-1, :-2]
            + np.maximum(up[1:, :], 0.0) * beyond[2:, 1:-1]
            + np.maximum(-up[:-1, :], 0.0) * beyond[:-2, 1:-1]
        )
        return lost.ravel()[self.air]

    def _fans(
        self, config: SimConfig, across: np.ndarray, up: np.ndarray
    ) -> tuple[Fan, ...]:
        """The recirculating pairs, from the vents' faces and the flow through them."""
        runs = {
            r.name: r for r in vent_runs(self.mesh, config, BoundaryRegistry(config))
        }
        out = []
        for run in runs.values():
            if not run.is_inlet or run.spec.recirculate_from is None:
                continue
            if run.spec.hepa_filtered:
                raise ValueError(
                    f"{run.name} is filtered: the estimate returns all the dust a fan draws"
                )
            sides = []
            for vent in (runs[run.spec.recirculate_from], run):
                share = np.zeros(self.air.size)
                for j, i in zip(vent.rows, vent.cols, strict=True):
                    flux = (across if vent.component == "u" else up)[j, i]
                    before = (j, i - 1) if vent.component == "u" else (j - 1, i)
                    at = [
                        self._row[np.ravel_multi_index(c, self.shape)]
                        for c in (before, (j, i))
                    ]
                    (cell,) = [row for row in at if row >= 0]
                    share[cell] += abs(flux)
                sides.append(share)
            out.append(Fan(run.name, *sides))
        return tuple(out)

    def rows_of(self, cells: np.ndarray) -> np.ndarray:
        """The place in ``air`` of each (j, i) of ``cells``.

        Raises
        ------
        ValueError
            If a cell is SOLID.
        """
        cells = np.asarray(cells)
        rows = self._row[np.ravel_multi_index((cells[:, 0], cells[:, 1]), self.shape)]
        if (rows < 0).any():
            raise ValueError("a place lies in a SOLID cell")
        return rows

    def source(self, plan: ReleasePlan) -> np.ndarray:
        """[air, spots] particles per second per metre of depth, each release over its box.

        Spread over the air cells whose centres the box holds, by volume, as a
        scenario's source is (``release_batch.footprint``).

        Raises
        ------
        ValueError
            If a box holds no air cell's centre.
        """
        out = np.zeros((self.air.size, len(plan.boxes)))
        for n, box in enumerate(plan.boxes):
            inside = rb.footprint(self.mesh, box).ravel()[self.air]
            if not inside.any():
                raise ValueError(f"the release box {list(box)} holds no air")
            share = np.where(inside, self.volume, 0.0)
            out[:, n] = plan.emission * share / share.sum()
        return out

    def factor(self, step: float) -> SuperLU:
        """The factorised matrix of one implicit step of ``step`` seconds."""
        return splu(sp.csc_matrix(sp.diags_array(self.volume / step) + self.matrix))


# ---------------------------------------------------------------------------
# The march


@dataclass(frozen=True, eq=False)
class Estimate:
    """What the estimate says of one state.

    Parameters
    ----------
    detected : np.ndarray
        [spots, places] bool: the release's channel reached the noise floor there.
    clean : np.ndarray
        [spots] float64: seconds from the release's start until every air cell
        is below the class limit to the end; inf where the run does not show it.
    """

    detected: np.ndarray
    clean: np.ndarray


# Called after each step with the time, the step, the releases still marched and
# their fields, [air, those] particles per m^3.
Watch = Callable[[float, float, np.ndarray, np.ndarray], None]


def _steps(spec: EstimateSpec, end: float) -> list[tuple[float, int]]:
    """(step, how many) before ``later_from`` and after it, to ``end``."""
    out = []
    start = 0.0
    for step, stop in ((spec.first_step, spec.later_from), (spec.later_step, end)):
        count = round((stop - start) / step)
        if count < 1 or not math.isclose(count * step, stop - start, rel_tol=1e-9):
            raise ValueError(
                f"steps of {step} s do not divide {start} to {stop} s of the march"
            )
        out.append((step, count))
        start = stop
    return out


def march(
    transport: DustTransport,
    plan: ReleasePlan,
    places: np.ndarray,
    spec: EstimateSpec,
    *,
    threads: int = 1,
    watch: Watch | None = None,
) -> Estimate:
    """March every release at once and read what the places and the room see.

    Implicit steps (backward Euler). A release leaves the march once it has
    ended and every cell is below both the noise floor and the class limit: no
    reading after that can detect it or count the room as dirty.

    Parameters
    ----------
    transport : DustTransport
    plan : ReleasePlan
    places : np.ndarray
        [places, 2] int, the (j, i) cells read.
    spec : EstimateSpec
    threads : int
        How many share the solves. The answer does not depend on it.
    watch : callable or None
        ``Watch``, for a check of the march.

    Returns
    -------
    Estimate

    Raises
    ------
    ValueError
        If the steps do not divide the march, or the release does not end on a
        first step.
    """
    schedule = _steps(spec, plan.end)
    emitting = round(plan.duration / spec.first_step)
    if (
        not math.isclose(emitting * spec.first_step, plan.duration, rel_tol=1e-9)
        or plan.duration > spec.later_from
    ):
        raise ValueError("the release must end on one of the march's first steps")
    rows = transport.rows_of(places)
    source = transport.source(plan)
    active = np.arange(len(plan.boxes))
    field = np.zeros_like(source)
    detected = np.zeros((active.size, rows.size), dtype=bool)
    clean = np.zeros(active.size)
    dirty = np.zeros(active.size, dtype=bool)
    nothing = min(plan.floor, plan.limit)
    time, taken = 0.0, 0
    with ThreadPoolExecutor(threads) as pool:
        for step, count in schedule:
            solve = transport.factor(step).solve
            held = transport.volume[:, None] / step
            for _ in range(count):
                right = field * held
                taken += 1
                if taken <= emitting:
                    right += source[:, active]
                blocks = [right[:, n : n + BLOCK] for n in range(0, active.size, BLOCK)]
                field = np.concatenate(list(pool.map(solve, blocks)), axis=1)
                time += step
                if watch is not None:
                    watch(time, step, active, field)
                readings = field[rows].T
                detected[active] |= readings >= plan.floor
                peak = field.max(axis=0)
                now = peak >= plan.limit
                # The first step after the last dirty one.
                clean[active[dirty[active] & ~now]] = time
                dirty[active] = now
                if taken > emitting:
                    going = peak >= nothing
                    active, field = active[going], field[:, going]
                    if not active.size:
                        break
            if not active.size:
                break
    clean[dirty] = math.inf
    clean[plan.end - clean < plan.hold] = math.inf
    return Estimate(detected=detected, clean=clean)


# ---------------------------------------------------------------------------
# The estimate against a full batch


def varied_layouts(detected: np.ndarray, spec: GateSpec) -> list[list[int]]:
    """Good layouts unlike one another: a random first place, then draws among the best.

    Parameters
    ----------
    detected : np.ndarray
        [spots, places] bool, the full batch's.
    spec : GateSpec
        ``layouts``, ``sensors``, ``drawn_from`` and ``seed``.
    """
    rng = np.random.default_rng(spec.seed)
    counted = detected.astype(np.float32)
    places = detected.shape[1]
    out = []
    for _ in range(spec.layouts):
        layout = [int(rng.integers(places))]
        while len(layout) < spec.sensors:
            left = ~detected[:, layout].any(axis=1)
            gain = left.astype(np.float32) @ counted
            best = np.argsort(-gain, kind="stable")[: spec.drawn_from]
            layout.append(int(rng.choice(best)))
        out.append(layout)
    return out


@dataclass(frozen=True)
class GateReading:
    """How one room's estimate compares with its full batch.

    Parameters
    ----------
    pairs_agree : float
        The share of the place and release pairs on which both say the same.
    share_mean, share_sd, share_worst : float
        The layouts' shares, estimate less full: the mean, the standard
        deviation and the largest size.
    median_full, median_estimate : float
        The median clean times, seconds.
    not_clean_full, not_clean_estimate : int
        The spots not shown clean.
    """

    pairs_agree: float
    share_mean: float
    share_sd: float
    share_worst: float
    median_full: float
    median_estimate: float
    not_clean_full: int
    not_clean_estimate: int

    def fails(self, spec: GateSpec) -> list[str]:
        """The criteria this room's estimate does not meet; empty when the gate holds."""
        off = abs(self.median_estimate - self.median_full)
        checks = {
            "pairs_agree": self.pairs_agree >= spec.pairs_agree,
            "share_mean": abs(self.share_mean) <= spec.share_mean,
            "share_sd": self.share_sd <= spec.share_sd,
            # A median that is not finite is no agreement.
            "median": off <= spec.median * self.median_full < math.inf,
            "not_clean": abs(self.not_clean_estimate - self.not_clean_full)
            <= spec.not_clean,
        }
        return [name for name, holds in checks.items() if not holds]


def compare(full: Estimate, estimate: Estimate, spec: GateSpec) -> GateReading:
    """One room's estimate against its full batch, on the same spots and places.

    Parameters
    ----------
    full : Estimate
        What the full batch's records say, in the estimate's form.
    estimate : Estimate
    spec : GateSpec

    Raises
    ------
    ValueError
        If the two are not on the same spots and places.
    """
    if full.detected.shape != estimate.detected.shape:
        raise ValueError(
            f"the full batch's {full.detected.shape} spots and places are not the "
            f"estimate's {estimate.detected.shape}"
        )
    layouts = varied_layouts(full.detected, spec)
    off = np.array(
        [share(estimate.detected, x) - share(full.detected, x) for x in layouts]
    )
    return GateReading(
        pairs_agree=float((full.detected == estimate.detected).mean()),
        share_mean=float(off.mean()),
        share_sd=float(off.std()),
        share_worst=float(np.abs(off).max()),
        median_full=_median(full.clean),
        median_estimate=_median(estimate.clean),
        not_clean_full=int(np.isinf(full.clean).sum()),
        not_clean_estimate=int(np.isinf(estimate.clean).sum()),
    )


def _median(times: np.ndarray) -> float:
    """The median, inf when half or more are; of an even count the middle two's mean."""
    ordered = np.sort(times)
    n = ordered.size
    return float((ordered[(n - 1) // 2] + ordered[n // 2]) / 2.0)


# ---------------------------------------------------------------------------
# The choice


@dataclass(frozen=True)
class Choice:
    """A layout chosen over some states.

    Parameters
    ----------
    places : tuple[int, ...]
        The chosen places, indices into the usable ones, in the order chosen.
    share : float
        The weighted mean over the states of the share of the spots detected.
    """

    places: tuple[int, ...]
    share: float


def share(detected: np.ndarray, layout: Sequence[int]) -> float:
    """The share of the spots that at least one place of the layout detects."""
    return float(detected[:, list(layout)].any(axis=1).mean())


def choose(
    states: Sequence[np.ndarray], count: int, weights: Sequence[float] | None = None
) -> Choice:
    """One layout with a large mean share over the states: greedy, then single swaps.

    Places are added one at a time, each the one that raises the weighted mean
    share the most (the first on a tie); then each is taken out in turn and the
    best place put in its stead, until no single swap raises the share. No single
    swap improves the answer, but it is a search: a layout that differs in two
    places or more may still be better.

    Parameters
    ----------
    states : sequence of np.ndarray
        One [spots, places] bool per state, over the same places.
    count : int
        The number of sensors.
    weights : sequence of float or None
        One per state, not negative; every state counts the same when None.

    Raises
    ------
    ValueError
        If there is no state, the states differ in their places, the count is
        not between 1 and the number of places, or the weights are not one per
        state, not negative and not all zero.
    """
    if not states or len({s.shape[1] for s in states}) != 1:
        raise ValueError("the states must be on the same places, and at least one")
    places = states[0].shape[1]
    if not 1 <= count <= places:
        raise ValueError(f"count must be 1 to {places}, got {count}")
    weight = np.ones(len(states)) if weights is None else np.asarray(weights, float)
    if weight.shape != (len(states),) or not (weight >= 0).all() or not weight.any():
        raise ValueError("weights must be one per state, not negative, not all zero")
    detected = np.concatenate(states)
    counted = detected.astype(np.float64)
    each = np.repeat(
        weight / weight.sum() / [len(s) for s in states], [len(s) for s in states]
    )

    def best_beside(others: list[int]) -> tuple[int, float]:
        """The best place to add to some others, and the mean share with it."""
        seen = detected[:, others].any(axis=1)
        gain = np.where(seen, 0.0, each) @ counted
        gain[others] = -1.0
        # Gains equal but for the rounding of their sums are a tie.
        place = int(np.nonzero(gain >= gain.max() - LEAST_GAIN)[0][0])
        return place, float(each[seen].sum() + gain[place])

    layout: list[int] = []
    reached = 0.0
    while len(layout) < count:
        place, reached = best_beside(layout)
        layout.append(place)
    swapped = True
    while swapped:
        swapped = False
        for n in range(count):
            place, now = best_beside(layout[:n] + layout[n + 1 :])
            if now > reached + LEAST_GAIN:
                layout[n], reached, swapped = place, now, True
    return Choice(tuple(layout), reached)

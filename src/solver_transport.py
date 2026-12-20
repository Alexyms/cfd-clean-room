"""Transport of one particle class on the staggered face velocities (ADR-011 B, C, D, F).

Phase 3 (REQ-T01, T03 to T08, T11, T12, N01). Concentration ``C_k`` sits at the
cell centres with the pressure, number of particles per cubic metre, and is
advected by the face velocities the velocity solver exposes (REQ-S13): the
flux through the face ``u[j, i]`` is ``u dy_cell[j]`` times a face
concentration, with no interpolation of the velocity, so a uniform field
drifts only at the rate the stopping rule's per-cell imbalance sets
(REQ-T11). One call advances one class by one explicit step.

The step (ADR-011 C). Advection is forward Euler with the face value below;
``stable_dt`` bounds the step so that the sum of the two directional Courant
numbers in the worst cell is ``cfl_number``, at most 1/2, where each update
is a convex combination of neighbouring values and the field stays within its
bounds (REQ-T12). Diffusion and the deposition sink are backward Euler, one
Jacobi solve to ``diffusion_tol`` within ``max_diffusion_iter`` sweeps, so a
step can never take a cell below zero. Sources are added after the advection
update and before the implicit solve.

The face value (ADR-011 B). QUICK's quadratic through the upstream,
downstream and next-upstream nodes, evaluated by ``quick_face_values`` with
Lagrange weights from the node positions, then clamped by the UMIST limiter,
``psi(r) = max(0, min(2r, (1 + 3r) / 4, psi_quick, 2))`` with
``r = (C_C - C_U) / (C_D - C_C)``. On a uniform mesh ``psi_quick`` is
``(3 + r) / 4`` and the limiter is Lien and Leschziner's; on a stretched mesh
the quadratic is the one the node positions give and the clamp is applied to
it. Where the downstream difference is zero the ratio is undefined and the
face value is ``C_C``; without that guard the scheme is not exact on a
uniform field. ``advection_scheme: upwind`` takes ``C_C`` everywhere, the
comparison scheme. The face value, the advective flux and the implicit
solve are ``src/scalar_scheme.py``'s, shared with the k-epsilon model; this
module passes them the class's fluxes, conductances and deposition sink.

Boundaries (ADR-011 E). The solver reads a ConcentrationFaces and imposes
nothing of its own. At a domain face the sign of the face flux decides:
inward, the face carries ``inflow_u`` or ``inflow_v``, placed at the face as
Leonard's boundary node so the first interior face's stencil reads the inlet
value at its physical location; outward, the face value is the upwind cell's
with no stencil. A wall face has zero flux, which the velocity layer
guarantees for the velocity solver's fields; a face between a non-SOLID and
a SOLID cell, and a domain face behind a SOLID edge cell, carries no
advective flux whatever velocity it holds, so no field can carry mass into a
SOLID cell. No diffusion crosses any of them. A far-upstream node that falls
in a SOLID cell is read as the upstream cell's value, the zero-gradient wall
rule the domain edges use. SOLID cells are zero after every step.

Turbulent diffusion (ADR-012 F, REQ-T13). Called with an ``eddy_viscosity``
field, the diffusivity of a class on an interior face is its Brownian
coefficient plus ``nu_t / Sc_t``, the same for every class: the classes are
tracers to the turbulence. ``nu_t`` is given per cell; the face value is
the distance-weighted harmonic mean of the two cell values, which is zero
when either is. It reaches computation as the conductance of the implicit
solve and nowhere else; the advection, settling, deposition and budget are
the laminar path's, and a wall face keeps the Brownian deposition rule
(ADR-012 decision 7). Called without the field the arithmetic is the
laminar path's, bit for bit (REQ-S16).

Equipment vents (ADR-014 J, step 0b). A vent face bounds a SOLID cell and
carries a flux all the same: the conditions name it (``vent_u``,
``vent_v``), the solver advects through it with the face value
``scalar_scheme.advective_flux`` gives a vent (the inflow value into the
room, the room cell's value out of it) and books the flux in the budget's
inflow or outflow as at a domain face. No diffusion, settling or drift
crosses it. A discharge that recirculates (prompt 61's amendment) carries,
for each class, the flux-weighted mean of the cells its intake draws from,
in the field the step starts from, times the fraction it passes: the intake
books it as outflow and the discharge as inflow, so the pair nets to zero
when the two flows are equal and nothing is filtered.

Settling (ADR-011 D). The class's settling velocity is subtracted from the
vertical face velocity on the faces ``settling_v`` marks, horizontal faces
between two non-SOLID cells and, from prompt 121 (AUD-30), the horizontal
openings (a domain top or bottom face of an inlet that admits air or of an
outlet), so particles fall through a floor return with the air and the
budget books them as outflow; every other
horizontal face, a wall's, removes through ``deposition_v`` once, the floor
value including settling (REQ-T09). ``v_ext`` is a per-class drift velocity in FaceVelocities shape,
added on the interior faces between two non-SOLID cells, both components;
None reads as zero (REQ-T06, ADR-007).

The budget (ADR-011 F). ``MassBudget``, one per class, is written by the
solver from the face fluxes it subtracts from the cells and the source array
it adds, in the same step, and by nothing else; a restarted march hands back
the totals its checkpoint carried with ``restore_budgets`` and steps on
(ADR-014 D, step 3). ``DEPOSIT_SURFACES`` names the budget's deposition
slots in their order, which the run file's ``BUDGET_TERMS``
(src/io_manager.py) and the compiled core's ``transport::slot_names`` copy.

The conservation budget (ADR-016, REQ-T05). The implicit solve stops on its
largest cell residual, and the field it returns is short of the backward
Euler solution by a part whose sum is not zero: ``dt sum_P r_P``, the
leftover, which the budget books as its own term, so that with every term
booked it closes to rounding. Each step's solve stops only when its
leftover is also within ``leftover_share * conservation_limit * S_n * dt /
t_end``, ``S_n`` the class's particles supplied with this step's inflow and
source booked; the supply never falls, so the leftover accumulated to any
``t <= t_end`` is at most ``leftover_share * conservation_limit * S(t) * t /
t_end``. A step that leaves the accumulated leftover at
``conservation_limit`` times the supply or more raises
ConservationBreachError, the backstop for a solve the sweep cap stopped
before its share held. ``FieldHistory`` is the
output contract for Phase 7's animation; the solver never calls it, since it
does not own the loop.

The solver reads ``settling_velocity`` and ``diffusion_coeff`` of ``physics``
and ``faces_for`` of ``boundary``, and nothing else of either; the protocols
``ParticleProperties`` and ``ScalarConditions`` say so in the signature, so a
validation case may hand it objects of its own that answer those calls
(validation/transport_cases.py). ParticlePhysics and ConcentrationBoundary
are the production types.
"""

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from os import PathLike
from typing import Protocol

import numpy as np

from src.boundary_concentration import (
    SURFACE_CEILING,
    SURFACE_FLOOR,
    SURFACE_WALL,
    ConcentrationBoundary,
    ConcentrationFaces,
)
from src.config import (
    DEPOSITION_CEILING,
    DEPOSITION_FLOOR,
    DEPOSITION_WALL,
    UPWIND,
    SimConfig,
)
from src.mesh import SOLID, Mesh
from src.particles import ParticlePhysics
from src.scalar_scheme import JACOBI, advective_flux, implicit_step, mesh_axes
from src.staggered import FaceVelocities, p_shape, u_shape, v_shape

logger = logging.getLogger(__name__)

# The budget's deposition slots. The first three are domain surfaces, booked
# by the face's surface code; OBSTACLE is every depositing face between a
# non-SOLID and a SOLID cell, whatever its orientation (ADR-011 F).
OBSTACLE = "obstacle"
DEPOSIT_SURFACES: tuple[str, ...] = (
    DEPOSITION_FLOOR,
    DEPOSITION_CEILING,
    DEPOSITION_WALL,
    OBSTACLE,
)
_DOMAIN_SURFACE: dict[int, str] = {
    SURFACE_FLOOR: DEPOSITION_FLOOR,
    SURFACE_CEILING: DEPOSITION_CEILING,
    SURFACE_WALL: DEPOSITION_WALL,
}


@dataclass
class MassBudget:
    """The particle count of one class, as the solver books it (ADR-011 F).

    Every term is a number of particles per metre of depth, since ``C`` is
    a number concentration and the depth is one metre. Written by
    ``TransportSolver.solve_timestep`` only, and set whole from a checkpoint
    by ``TransportSolver.restore_budgets``; tests and Phase 4 read it.

    Parameters
    ----------
    initial : float or None
        ``in_domain`` of the field first handed to the solver; None before
        the first step.
    inflow : float
        Cumulative particles carried in through domain faces and discharge
        vents (ADR-014 J).
    outflow : float
        Cumulative particles carried out through domain faces and exhaust
        vents, a recirculating discharge's intake included.
    source : float
        Cumulative ``sum(sources V) dt``.
    deposited : dict[str, float]
        Cumulative deposition by surface: floor, ceiling, wall, obstacle.
    current : float or None
        ``in_domain`` of the field the last step returned; None before it.
    leftover : float or None
        Cumulative leftover of the implicit solve (ADR-016): each step adds
        ``ImplicitResult.leftover``, ``dt`` times the sum of the solve's final
        residual over the non-SOLID cells, the particles the unfinished
        solve took from the field beyond the deposition it books. None when
        unknown: a budget read from a run file written before the term was
        booked (prompt 78), whose residual then still holds it.
    leftover_absolute : float or None
        The running sum of the absolute value of each step's leftover
        (prompt 121, AUD-06): a step's gain cannot cancel another step's loss
        in it, as it can in ``leftover``. Not a term of the closure. None when
        unknown: a budget read from a run file written before it was booked.
    """

    initial: float | None = None
    inflow: float = 0.0
    outflow: float = 0.0
    source: float = 0.0
    deposited: dict[str, float] = field(
        default_factory=lambda: dict.fromkeys(DEPOSIT_SURFACES, 0.0)
    )
    current: float | None = None
    leftover: float | None = 0.0
    leftover_absolute: float | None = 0.0

    @staticmethod
    def in_domain(C_k: np.ndarray, mesh: Mesh) -> float:  # noqa: N803 -- the contract's name for the class field (SYSTEM.md section 4)
        """Particles in the domain: ``sum(C V)`` over non-SOLID cells.

        Parameters
        ----------
        C_k : np.ndarray
            Concentration, shape [ny, nx].
        mesh : Mesh
            Supplies the cell widths and ``cell_type``. The BOUNDARY ring
            holds concentration and carries every inlet and outlet, so it
            counts; a sum over FLUID alone would omit it (ADR-011 F).

        Returns
        -------
        float
            The content, particles per metre of depth.
        """
        volumes = np.outer(mesh.dy_cell, mesh.dx_cell)
        return float(np.sum((C_k * volumes)[mesh.cell_type != SOLID]))

    def residual(self) -> float:
        """``initial + inflow + source - outflow - deposited - leftover - current``.

        With every term booked it closes to rounding (ADR-016). With the
        leftover unknown (None) the term is left out, and the residual is
        the one a budget read before prompt 78 always had, the leftover in it.

        Raises
        ------
        ValueError
            Before the first step, when there is nothing to balance.
        """
        if self.initial is None or self.current is None:
            raise ValueError("the budget has no field yet; step one first")
        residual = (
            self.initial
            + self.inflow
            + self.source
            - self.outflow
            - sum(self.deposited.values())
        )
        if self.leftover is not None:
            residual -= self.leftover
        return residual - self.current

    def supplied(self) -> float:
        """``initial + inflow + source``, the particles supplied so far.

        Raises
        ------
        ValueError
            Before the first step, when no initial content is booked.
        """
        if self.initial is None:
            raise ValueError("the budget has no field yet; step one first")
        return self.initial + self.inflow + self.source

    def relative(self) -> float:
        """``residual()`` over ``supplied()``, the particles supplied.

        Raises
        ------
        ValueError
            Before the first step, or when nothing was supplied and the
            ratio is undefined.
        """
        residual = self.residual()
        supplied = self.supplied()
        if supplied == 0.0:
            raise ValueError("no particles were supplied; the ratio is undefined")
        return residual / supplied

    def leftover_relative(self) -> float:
        """``leftover`` over ``supplied()``, what REQ-T05's limit is set against.

        Raises
        ------
        ValueError
            Before the first step, when the leftover is unknown, or when
            nothing was supplied and the ratio is undefined.
        """
        if self.leftover is None:
            raise ValueError(
                "the leftover is unknown: the budget was written before it was "
                "booked (prompt 78)"
            )
        supplied = self.supplied()
        if supplied == 0.0:
            raise ValueError("no particles were supplied; the ratio is undefined")
        return self.leftover / supplied


@dataclass(frozen=True)
class LeftoverAccount:
    """A class's leftover over a run, stated apart from the booking's closure (AUD-06).

    The leftover is physical: the particles an unfinished implicit solve
    took from the field or added to it, which the budget books as a term of
    its own (ADR-016). ``closure`` is what the booking leaves once that term
    is booked, rounding when every term is; ``signed`` and ``absolute`` are
    the particles themselves. A signed sum lets a step's gain cancel another
    step's loss, so the running sum of its absolute value is stated beside
    it (prompt 120).

    Parameters
    ----------
    supplied : float
        Particles supplied by the last frame read, per metre of depth.
    closure : float
        The last frame's ``residual()`` over ``supplied``.
    signed : float
        The last frame's accumulated leftover over ``supplied``.
    absolute : float
        The running sum of each step's absolute leftover to the last frame
        (``MassBudget.leftover_absolute``, booked every step since prompt
        121), over ``supplied``. For frames that do not hold it (a run file
        written before), the sum over the frames read of the absolute change
        of the accumulated leftover from the frame before, over ``supplied``:
        a lower bound on the steps' own sum, equal where each interval's
        steps keep one sign (``by_step`` False).
    frames : int
        The frames read.
    by_step : bool
        Whether ``absolute`` is the steps' own sum.
    """

    supplied: float
    closure: float
    signed: float
    absolute: float
    frames: int
    by_step: bool


def leftover_account(budgets: Sequence[MassBudget]) -> LeftoverAccount:
    """A class's leftover account from its budget at each stored frame, in order.

    Parameters
    ----------
    budgets : Sequence[MassBudget]
        One class's budget at each frame of a run, the run's first frame
        first, as ``RunFile.read_frames`` gives them.

    Returns
    -------
    LeftoverAccount

    Raises
    ------
    ValueError
        If no frame is given, a frame's leftover is unknown (a budget
        written before it was booked, prompt 78), or nothing was supplied by
        the last frame.
    """
    if not budgets:
        raise ValueError("no frame to account")
    previous = 0.0
    moved = 0.0
    for budget in budgets:
        if budget.leftover is None:
            raise ValueError(
                "the leftover is unknown: the budget was written before it was "
                "booked (prompt 78)"
            )
        moved += abs(budget.leftover - previous)
        previous = budget.leftover
    last = budgets[-1]
    supplied = last.supplied()
    if supplied == 0.0:
        raise ValueError("no particles were supplied; the ratio is undefined")
    by_step = last.leftover_absolute is not None
    absolute = last.leftover_absolute if last.leftover_absolute is not None else moved
    return LeftoverAccount(
        supplied=supplied,
        closure=last.residual() / supplied,
        signed=previous / supplied,
        absolute=absolute / supplied,
        frames=len(budgets),
        by_step=by_step,
    )


class ConservationBreachError(RuntimeError):
    """A class's accumulated leftover reached REQ-T05's limit (ADR-016).

    ``TransportSolver.solve_timestep`` raises it after the step that took
    ``abs(leftover)`` to ``conservation_limit`` times the class's supplied
    particles. The per-step share keeps a run below a tenth of that, so it
    fires only when a solve stopped at its sweep cap before its share held.

    Parameters
    ----------
    size_class : int
        The class.
    leftover : float
        Its accumulated leftover, particles per metre of depth.
    supplied : float
        Its particles supplied, ``MassBudget.supplied()``.
    limit : float
        ``transport.conservation_limit``.
    """

    def __init__(
        self, size_class: int, leftover: float, supplied: float, limit: float
    ) -> None:
        self.size_class = size_class
        self.leftover = leftover
        self.supplied = supplied
        self.limit = limit
        super().__init__(
            f"class {size_class}: the implicit solve's accumulated leftover "
            f"{leftover:.6g} reached transport.conservation_limit ({limit:g}) of "
            f"the {supplied:.6g} particles supplied (REQ-T05); a solve stopped "
            "at max_diffusion_iter before its share held"
        )


class FieldHistory:
    """Concentration fields recorded every N steps, Phase 7's animation input.

    Parameters
    ----------
    every : int
        Record when ``step % every == 0``; ``config.output_interval``.

    Attributes
    ----------
    frames : list[tuple[int, float, dict[int, np.ndarray]]]
        ``(step, t, fields)`` per recorded step, the fields copied.

    Raises
    ------
    TypeError
        If ``every`` is not an int (a bool is not one here).
    ValueError
        If ``every`` is not positive.
    """

    def __init__(self, every: int) -> None:
        if isinstance(every, bool) or not isinstance(every, int):
            raise TypeError(f"every must be an int, got {type(every).__name__}")
        if every <= 0:
            raise ValueError(f"every must be positive, got {every}")
        self.every: int = every
        self.frames: list[tuple[int, float, dict[int, np.ndarray]]] = []

    def record(self, step: int, t: float, fields: dict[int, np.ndarray]) -> None:
        """Keep a copy of every class field when the step is on the interval.

        Parameters
        ----------
        step : int
            The time step index, zero at the initial field.
        t : float
            Simulated time in seconds.
        fields : dict[int, np.ndarray]
            Class index to its field, [ny, nx]. Copied, so a later step
            cannot change a recorded frame.
        """
        if step % self.every != 0:
            return
        copies = {
            int(k): np.array(C, dtype=np.float64, copy=True) for k, C in fields.items()
        }
        self.frames.append((step, float(t), copies))

    def save(self, path: str | PathLike[str]) -> None:
        """Write the frames as one npz file.

        Parameters
        ----------
        path : str or PathLike
            Destination; numpy appends ``.npz`` if it is missing.

        Notes
        -----
        Keys: ``steps`` [n_frames] int64, ``times`` [n_frames] float64, and
        ``C_<k>`` [n_frames, ny, nx] float64 for every class ``k`` present.
        Every frame must carry the same classes.

        Raises
        ------
        ValueError
            With no frames, or when the frames do not all carry the same
            classes.
        """
        if not self.frames:
            raise ValueError("no frames to save")
        classes = sorted(self.frames[0][2])
        for step, _, fields in self.frames:
            if sorted(fields) != classes:
                raise ValueError(f"frame at step {step} carries other classes")
        arrays: dict[str, np.ndarray] = {
            "steps": np.array([f[0] for f in self.frames], dtype=np.int64),
            "times": np.array([f[1] for f in self.frames], dtype=np.float64),
        }
        for k in classes:
            arrays[f"C_{k}"] = np.stack([f[2][k] for f in self.frames])
        np.savez(path, **arrays)


def _harmonic_mean(
    low: np.ndarray, high: np.ndarray, d_low: np.ndarray, d_high: np.ndarray
) -> np.ndarray:
    """Distance-weighted harmonic mean of two cell values at the face between them.

    Parameters
    ----------
    low, high : np.ndarray
        The non-negative cell values on the two sides, same shape.
    d_low, d_high : np.ndarray
        Distances from the face to the two cell centres, positive,
        broadcastable to the shape of ``low``.

    Returns
    -------
    np.ndarray
        ``(d_low + d_high) / (d_low / low + d_high / high)``, and zero where
        either value is zero.

    Notes
    -----
    Evaluated as ``(d_low + d_high) low high / (d_low high + d_high low)``,
    the same number for positive values, so that a zero on either side gives
    zero without a division by zero.
    """
    denominator = d_low * high + d_high * low
    safe = np.where(denominator > 0.0, denominator, 1.0)
    return np.where(denominator > 0.0, (d_low + d_high) * low * high / safe, 0.0)


class ParticleProperties(Protocol):
    """What the solver reads of a particle model: ParticlePhysics satisfies it.

    A validation case may hand the solver a stand-in that fixes both values
    (validation.transport_cases.ScalarPhysics).
    """

    def settling_velocity(self, size_class: int) -> float:
        """Settling velocity of the class in m/s, positive downward."""
        ...

    def diffusion_coeff(self, size_class: int) -> float:
        """Diffusion coefficient of the class in m^2/s."""
        ...


class ScalarConditions(Protocol):
    """What the solver reads of a boundary layer: ConcentrationBoundary satisfies it.

    A validation case may hand the solver a stand-in that returns the faces
    it built (validation.transport_cases.FixedConditions).
    """

    def faces_for(self, size_class: int) -> ConcentrationFaces:
        """The scalar condition at every face for one class."""
        ...


class TransportSolver:
    """Advance one particle class one step on the staggered face velocities.

    Parameters
    ----------
    mesh : Mesh
        The computational mesh, uniform or stretched.
    config : SimConfig
        Must carry a ``transport`` section: cfl_number, advection_scheme,
        max_diffusion_iter, diffusion_tol, conservation_limit,
        leftover_share, and, for a call with an eddy viscosity field,
        turbulent_schmidt. Supplies the class count, and ``t_end``, the
        horizon the leftover's share is spread over (ADR-016).
    physics : ParticlePhysics or ParticleProperties
        Supplies ``settling_velocity`` and ``diffusion_coeff`` per class;
        nothing else of it is read.
    boundary : ConcentrationBoundary or ScalarConditions
        Supplies ``faces_for(size_class)``, the scalar condition at every
        face; nothing else of it is read. Both are read for every class at
        construction.

    Attributes
    ----------
    budget : list[MassBudget]
        One per class, written by ``solve_timestep`` only, and set whole
        from a checkpoint by ``restore_budgets``.
    last_diffusion_sweeps : int
        Jacobi sweeps the last implicit solve took.
    diffusion_converged : bool
        Whether the last implicit solve's stop held within the cap: its
        largest residual within ``diffusion_tol`` and its leftover within
        the step's share.
    last_leftover : float
        The last implicit solve's leftover, ``ImplicitResult.leftover``.
    last_leftover_bound : float
        The share the last step gave its leftover (ADR-016).

    Raises
    ------
    ValueError
        Without a transport section, or when a class's ConcentrationFaces
        is not shaped for the mesh, not of the dtype the contract names,
        not finite, or holds a negative inflow concentration or deposition
        velocity.
    """

    def __init__(
        self,
        mesh: Mesh,
        config: SimConfig,
        physics: ParticlePhysics | ParticleProperties,
        boundary: ConcentrationBoundary | ScalarConditions,
    ) -> None:
        if config.transport is None:
            raise ValueError(
                "the transport solver needs a transport section in the configuration"
            )
        spec = config.transport
        self._mesh = mesh
        self._cfl = spec.cfl_number
        self._upwind = spec.advection_scheme == UPWIND
        self._max_sweeps = spec.max_diffusion_iter
        self._tol = spec.diffusion_tol
        self._limit = spec.conservation_limit
        self._share = spec.leftover_share
        self._horizon = config.t_end
        self._schmidt = spec.turbulent_schmidt
        self._u_shape = u_shape(mesh)
        self._v_shape = v_shape(mesh)
        self._p_shape = p_shape(mesh)
        self._n_classes = len(config.particle_sizes)

        solid = mesh.cell_type == SOLID
        self._solid = solid
        self._live = ~solid
        self._volume = np.outer(mesh.dy_cell, mesh.dx_cell)
        # Faces with an advective flux: both cells non-SOLID, or one non-SOLID
        # edge cell at a domain face.
        live_u = np.ones(self._u_shape, dtype=bool)
        live_u[:, 0] = ~solid[:, 0]
        live_u[:, -1] = ~solid[:, -1]
        live_u[:, 1:-1] = ~solid[:, :-1] & ~solid[:, 1:]
        live_v = np.ones(self._v_shape, dtype=bool)
        live_v[0, :] = ~solid[0, :]
        live_v[-1, :] = ~solid[-1, :]
        live_v[1:-1, :] = ~solid[:-1, :] & ~solid[1:, :]
        self._live_u, self._live_v = live_u, live_v
        # Interior faces between two non-SOLID cells: where diffusion crosses
        # and where v_ext acts.
        inner_u = np.zeros(self._u_shape, dtype=bool)
        inner_u[:, 1:-1] = live_u[:, 1:-1]
        inner_v = np.zeros(self._v_shape, dtype=bool)
        inner_v[1:-1, :] = live_v[1:-1, :]
        self._inner_u, self._inner_v = inner_u, inner_v
        self._area_u = np.broadcast_to(mesh.dy_cell[:, None], self._u_shape)
        self._area_v = np.broadcast_to(mesh.dx_cell[None, :], self._v_shape)
        # Diffusive conductance per unit D: A_f / d_face on the inner faces.
        self._conductance_u = np.where(
            inner_u, self._area_u / mesh.dx_face[None, :], 0.0
        )
        self._conductance_v = np.where(
            inner_v, self._area_v / mesh.dy_face[:, None], 0.0
        )
        # Distances from an interior face to the two cell centres it joins,
        # for the harmonic mean of nu_t. The mesh's own coordinates, so the
        # weights hold on a stretched mesh.
        self._reach_x = (mesh.x[1:-1] - mesh.xc[:-1], mesh.xc[1:] - mesh.x[1:-1])
        self._reach_y = (mesh.y[1:-1] - mesh.yc[:-1], mesh.yc[1:] - mesh.y[1:-1])

        self._axis_x, self._axis_y = mesh_axes(mesh)

        self._settling = [
            float(physics.settling_velocity(k)) for k in range(self._n_classes)
        ]
        self._diffusion = [
            float(physics.diffusion_coeff(k)) for k in range(self._n_classes)
        ]
        self._faces = [boundary.faces_for(k) for k in range(self._n_classes)]
        for k, faces in enumerate(self._faces):
            self._check_conditions(faces, k)
        # The vents carry a flux through faces of SOLID cells (ADR-014 J). Every
        # class names the same faces; None without vents, so the step runs the
        # lines it always ran.
        self._vent_u: np.ndarray | None = self._faces[0].vent_u
        self._vent_v: np.ndarray | None = self._faces[0].vent_v
        self._vents = self._vent_u is not None and self._vent_v is not None
        if self._vents:
            for k, faces in enumerate(self._faces):
                if not (
                    np.array_equal(faces.vent_u, self._vent_u)
                    and np.array_equal(faces.vent_v, self._vent_v)
                ):
                    raise ValueError(
                        f"class {k} names other vent faces than class 0; the vents "
                        "are the room's, the same for every class"
                    )
            self._live_u = live_u | self._vent_u
            self._live_v = live_v | self._vent_v
            # Which side of each vent face is the obstacle, for the budget.
            self._solid_low_u = np.zeros(self._u_shape, dtype=bool)
            self._solid_low_u[:, 1:-1] = solid[:, :-1]
            self._solid_high_u = np.zeros(self._u_shape, dtype=bool)
            self._solid_high_u[:, 1:-1] = solid[:, 1:]
            self._solid_low_v = np.zeros(self._v_shape, dtype=bool)
            self._solid_low_v[1:-1, :] = solid[:-1, :]
            self._solid_high_v = np.zeros(self._v_shape, dtype=bool)
            self._solid_high_v[1:-1, :] = solid[1:, :]
        # Deposition per class: v_d A_f on every depositing face, and the sum
        # over a cell's faces that sits in its implicit diagonal. Each
        # depositing face has one non-SOLID neighbour, so adding a face to
        # both its cells and zeroing SOLID cells books it once.
        self._deposit_u = [f.deposition_u * self._area_u for f in self._faces]
        self._deposit_v = [f.deposition_v * self._area_v for f in self._faces]
        self._deposit_cell = [
            np.where(
                solid,
                0.0,
                du[:, :-1] + du[:, 1:] + dv[:-1, :] + dv[1:, :],
            )
            for du, dv in zip(self._deposit_u, self._deposit_v, strict=True)
        ]
        self.budget: list[MassBudget] = [MassBudget() for _ in range(self._n_classes)]
        self.last_diffusion_sweeps: int = 0
        self.diffusion_converged: bool = True
        self.last_leftover: float = 0.0
        self.last_leftover_bound: float = 0.0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def restore_budgets(self, budgets: Sequence[MassBudget]) -> None:
        """Continue the budgets a checkpointed march carried (ADR-014 D, step 3).

        A restarted march sets each class's budget to the one its checkpoint
        holds and then steps on, so the next step books onto the totals the
        interrupted march had reached; ``solve_timestep`` writes the budget
        from then on, as before.

        Parameters
        ----------
        budgets : Sequence[MassBudget]
            One per class, in class order; copied, so a later change to an
            argument cannot reach the solver's.

        Raises
        ------
        TypeError
            If an element is not a MassBudget.
        ValueError
            If there is not one per class, a budget's ``deposited`` keys are
            not the four deposition surfaces, or its leftover is unknown (a
            budget written before the leftover was booked: the bound on the
            accumulated leftover cannot be carried across the restart).
        """
        if len(budgets) != self._n_classes:
            raise ValueError(
                f"restore_budgets needs one budget per class ({self._n_classes}), "
                f"got {len(budgets)}"
            )
        for k, budget in enumerate(budgets):
            if not isinstance(budget, MassBudget):
                raise TypeError(
                    f"budget {k} must be a MassBudget, got {type(budget).__name__}"
                )
            if tuple(budget.deposited) != DEPOSIT_SURFACES:
                raise ValueError(
                    f"budget {k} books deposition to {list(budget.deposited)}, not "
                    f"{list(DEPOSIT_SURFACES)}"
                )
            if budget.leftover is None:
                raise ValueError(
                    f"budget {k}'s leftover is unknown: it was written before the "
                    "implicit solve's leftover was booked (prompt 78), so the "
                    "accumulated leftover before the restart is unknown and REQ-T05's "
                    "bound cannot be carried across it (ADR-016)"
                )
            if budget.leftover_absolute is None:
                raise ValueError(
                    f"budget {k}'s leftover_absolute is unknown: it was written "
                    "before the leftover's running absolute sum was booked "
                    "(prompt 121), so the sum before the restart is unknown"
                )
        self.budget = [replace(b, deposited=dict(b.deposited)) for b in budgets]

    def stable_dt(
        self,
        faces: FaceVelocities,
        size_class: int,
        v_ext: FaceVelocities | None = None,
    ) -> float:
        """The largest step the explicit advection of this class is stable at.

        Parameters
        ----------
        faces : FaceVelocities
            The air's face velocities.
        size_class : int
            Index into the configured particle sizes.
        v_ext : FaceVelocities, optional
            Per-class drift increment on the faces; None is zero.

        Returns
        -------
        float
            ``cfl_number`` over the largest, across non-SOLID cells, of
            ``max(|u_w|, |u_e|) / dx_cell + max(|v_s|, |v_n|) / dy_cell``,
            the advecting velocities carrying the class's settling increment
            and ``v_ext``, and masked to zero on every face that carries no
            flux, so a face of a SOLID cell does not set the bound. The sum,
            not the larger, of the two directional
            rates: the unsplit update is a convex combination only when
            their sum is at most 1/2 (ADR-011 B). Infinite when nothing
            moves.

        Raises
        ------
        TypeError
            If ``size_class`` is not an int (a bool is not one here).
        IndexError
            If ``size_class`` is outside the configured classes.
        ValueError
            If ``faces`` or ``v_ext`` is not shaped for the mesh or holds a
            value that is not finite.
        """
        k = self._check_class(size_class)
        u_adv, v_adv = self._advecting_velocities(faces, k, v_ext)
        mesh = self._mesh
        rate = (
            np.maximum(np.abs(u_adv[:, :-1]), np.abs(u_adv[:, 1:]))
            / mesh.dx_cell[None, :]
            + np.maximum(np.abs(v_adv[:-1, :]), np.abs(v_adv[1:, :]))
            / mesh.dy_cell[:, None]
        )
        worst = float(rate[self._live].max()) if self._live.any() else 0.0
        if worst == 0.0:
            return float("inf")
        return self._cfl / worst

    def solve_timestep(
        self,
        C_k: np.ndarray,  # noqa: N803 -- the contract's name for the class field (SYSTEM.md section 4)
        faces: FaceVelocities,
        size_class: int,
        dt: float,
        v_ext: FaceVelocities | None = None,
        sources: np.ndarray | None = None,
        *,
        eddy_viscosity: np.ndarray | None = None,
    ) -> np.ndarray:
        """Advance one class by one step and book the budget.

        Parameters
        ----------
        C_k : np.ndarray
            Concentration of the class, shape [ny, nx], particles per cubic
            metre. Not modified.
        faces : FaceVelocities
            The air's face velocities.
        size_class : int
            Index into the configured particle sizes.
        dt : float
            The step, seconds, at most ``stable_dt``.
        v_ext : FaceVelocities, optional
            Per-class drift increment on the faces; None is zero (REQ-T06).
        sources : np.ndarray, optional
            Rate of the class, [ny, nx], particles per cubic metre per
            second, non-negative, zero in SOLID cells; None is zero. Added as
            ``sources dt`` and ``sum(sources V) dt`` is booked.
        eddy_viscosity : np.ndarray, optional
            Turbulent viscosity per cell, ``nu_t`` in m^2/s (kinematic),
            float64, shape [ny, nx], finite and non-negative in every
            non-SOLID cell; values in SOLID cells are not read. None is the
            laminar path, bitwise. With a field, every interior face between
            two non-SOLID cells diffuses with ``D_B + nu_f / Sc_t``, where
            ``nu_f`` is the harmonic mean of the two cell values weighted by
            the distances from the face to the cell centres, and zero when
            either cell's value is zero. Every other face is unchanged, so a
            wall face's flux and deposition keep the Brownian rule.

        Returns
        -------
        np.ndarray
            The new field, [ny, nx], float64, C-contiguous, zero in SOLID
            cells.

        Notes
        -----
        The implicit solve is handed the bound ``leftover_share *
        conservation_limit * S_n * dt / t_end``, evaluated left to right in
        that order, with ``S_n = initial + inflow + source`` after this
        step's inflow and source are booked and ``t_end`` the
        configuration's. The refusal after the step is raised when the
        accumulated leftover is not zero and its magnitude is at least
        ``conservation_limit * S_n``, so a class supplied nothing, whose
        leftover is zero, is not refused.

        Raises
        ------
        ConservationBreachError
            After the step, when the class's accumulated leftover has reached
            ``conservation_limit`` times its particles supplied (ADR-016).
            The budget holds the step; the field is not returned.
        TypeError
            If ``size_class`` or ``dt`` is a bool (Python's, numpy's, or for
            ``dt`` a 0-d bool array), or ``size_class`` is not an int, or
            ``eddy_viscosity`` is not a float64 ndarray.
        IndexError
            If ``size_class`` is outside the configured classes.
        ValueError
            If ``dt`` is not finite and positive or exceeds ``stable_dt``, a
            shape does not fit the mesh, an array holds a value that is not
            finite, a source is negative or sits in a SOLID cell, an eddy
            viscosity is negative or not finite in a non-SOLID cell, or an
            eddy viscosity is given and ``transport.turbulent_schmidt`` is
            not configured. Every check runs before any arithmetic, so a bad
            input leaves the budget untouched.
        """
        k = self._check_class(size_class)
        c = np.array(C_k, dtype=np.float64, order="C", copy=True)
        if c.shape != self._p_shape:
            raise ValueError(f"expected C_k of shape {self._p_shape}, got {c.shape}")
        if not np.isfinite(c).all():
            raise ValueError("C_k must be finite")
        # A 0-d bool array is neither a bool nor an np.bool_ and would step
        # with dt = 1.0.
        if isinstance(dt, (bool, np.bool_)) or (
            isinstance(dt, np.ndarray) and dt.dtype == np.bool_
        ):
            raise TypeError("dt must be a number, not a bool")
        if not math.isfinite(dt):
            raise ValueError(f"dt must be finite, got {dt}")
        if not dt > 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        limit = self.stable_dt(faces, k, v_ext)
        # Written as "not dt <= limit" so that a limit that is not a number
        # could never let a step through; the finite checks on the faces make
        # such a limit impossible, and this form costs nothing.
        if not dt <= limit:
            raise ValueError(
                f"dt {dt} exceeds stable_dt {limit} for class {k}; the explicit "
                "advection step is a convex combination only below it"
            )
        rate = None
        if sources is not None:
            rate = np.asarray(sources, dtype=np.float64)
            if rate.shape != self._p_shape:
                raise ValueError(
                    f"expected sources of shape {self._p_shape}, got {rate.shape}"
                )
            if not np.isfinite(rate).all():
                raise ValueError("sources must be finite")
            if np.any(rate < 0.0):
                raise ValueError("sources must be non-negative (ADR-011 B)")
            if np.any(rate[self._solid] != 0.0):
                raise ValueError("a source sits in a SOLID cell")
        nu_t = None
        if eddy_viscosity is not None:
            nu_t = self._check_eddy_viscosity(eddy_viscosity)
        c[self._solid] = 0.0
        budget = self.budget[k]
        mesh = self._mesh
        if budget.initial is None:
            budget.initial = MassBudget.in_domain(c, mesh)

        conditions = self._faces[k]
        u_adv, v_adv = self._advecting_velocities(faces, k, v_ext)
        flux_u = u_adv * self._area_u
        flux_v = v_adv * self._area_v
        if self._vents:
            inflow_u, inflow_v = self._recirculated(c, flux_u, flux_v, conditions)
            adv_u = advective_flux(
                c, flux_u, inflow_u, self._axis_x, self._upwind, self._vent_u
            )
            adv_v = advective_flux(
                c.T,
                flux_v.T,
                inflow_v.T,
                self._axis_y,
                self._upwind,
                np.ascontiguousarray(self._vent_v.T),
            ).T
        else:
            adv_u = advective_flux(
                c, flux_u, conditions.inflow_u, self._axis_x, self._upwind
            )
            adv_v = advective_flux(
                c.T, flux_v.T, conditions.inflow_v.T, self._axis_y, self._upwind
            ).T
        divergence = adv_u[:, 1:] - adv_u[:, :-1] + adv_v[1:, :] - adv_v[:-1, :]
        c_star = c - dt * divergence / self._volume
        if rate is not None:
            # After the advection update and before the implicit solve, so a
            # source in a floor cell deposits in the same step (ADR-011 C).
            c_star += dt * rate
            budget.source += float(np.sum(rate * self._volume)) * dt
        c_star[self._solid] = 0.0

        # Boundary bookkeeping from the fluxes just applied: a positive flux
        # points toward increasing coordinate, so it enters at the low face
        # and leaves at the high face.
        inflow = (
            np.sum(np.where(flux_u[:, 0] > 0.0, adv_u[:, 0], 0.0))
            - np.sum(np.where(flux_u[:, -1] < 0.0, adv_u[:, -1], 0.0))
            + np.sum(np.where(flux_v[0, :] > 0.0, adv_v[0, :], 0.0))
            - np.sum(np.where(flux_v[-1, :] < 0.0, adv_v[-1, :], 0.0))
        )
        outflow = (
            -np.sum(np.where(flux_u[:, 0] < 0.0, adv_u[:, 0], 0.0))
            + np.sum(np.where(flux_u[:, -1] > 0.0, adv_u[:, -1], 0.0))
            - np.sum(np.where(flux_v[0, :] < 0.0, adv_v[0, :], 0.0))
            + np.sum(np.where(flux_v[-1, :] > 0.0, adv_v[-1, :], 0.0))
        )
        if self._vents:
            vent_in, vent_out = self._vent_fluxes(adv_u, adv_v, flux_u, flux_v)
            inflow += vent_in
            outflow += vent_out
        budget.inflow += float(inflow) * dt
        budget.outflow += float(outflow) * dt

        if nu_t is None:
            g_u = self._diffusion[k] * self._conductance_u
            g_v = self._diffusion[k] * self._conductance_v
        else:
            nu_u, nu_v = self._face_eddy_viscosity(nu_t)
            g_u = (self._diffusion[k] + nu_u / self._schmidt) * self._conductance_u
            g_v = (self._diffusion[k] + nu_v / self._schmidt) * self._conductance_v
        # The step's share of REQ-T05 (ADR-016): f L S_n dt / T, S_n the
        # particles supplied with this step's inflow and source booked. S
        # never falls, so the leftover accumulated to any t <= T is at most
        # f L S(t) t / T. Evaluated left to right in this order.
        supplied = budget.initial + budget.inflow + budget.source
        bound = self._share * self._limit * supplied * dt / self._horizon
        c_new, leftover = self._implicit_step(c_star, dt, g_u, g_v, k, bound)
        budget.leftover += leftover
        budget.leftover_absolute += abs(leftover)
        self._book_deposition(c_new, dt, k, conditions)
        budget.current = MassBudget.in_domain(c_new, mesh)
        if budget.leftover != 0.0 and abs(budget.leftover) >= self._limit * supplied:
            raise ConservationBreachError(k, budget.leftover, supplied, self._limit)
        return np.ascontiguousarray(c_new)

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def _check_class(self, size_class: int) -> int:
        if isinstance(size_class, bool) or not isinstance(size_class, int):
            raise TypeError(
                f"size_class must be an int, got {type(size_class).__name__}"
            )
        if not 0 <= size_class < self._n_classes:
            raise IndexError(
                f"size_class {size_class} out of range [0, {self._n_classes - 1}]"
            )
        return size_class

    def _check_pair(self, u: np.ndarray, v: np.ndarray, what: str) -> None:
        if u.shape != self._u_shape or v.shape != self._v_shape:
            raise ValueError(
                f"{what} must have shapes u {self._u_shape} and v {self._v_shape}, "
                f"got u {u.shape} and v {v.shape}"
            )
        if not (np.isfinite(u).all() and np.isfinite(v).all()):
            raise ValueError(f"{what} must be finite")

    def _check_eddy_viscosity(self, field: np.ndarray) -> np.ndarray:
        """The eddy viscosity as the solver reads it, or a refusal before any arithmetic.

        Returns a copy with SOLID cells set to zero, so no value there is
        read: the harmonic mean treats a zero as no diffusion across the face.
        """
        if self._schmidt is None:
            raise ValueError(
                "an eddy_viscosity field needs transport.turbulent_schmidt in the "
                "configuration (REQ-T13)"
            )
        if not isinstance(field, np.ndarray) or field.dtype != np.float64:
            got = field.dtype if isinstance(field, np.ndarray) else type(field).__name__
            raise TypeError(f"eddy_viscosity must be a float64 ndarray, got {got}")
        if field.shape != self._p_shape:
            raise ValueError(
                f"expected eddy_viscosity of shape {self._p_shape}, got {field.shape}"
            )
        live = field[self._live]
        if not np.isfinite(live).all():
            raise ValueError("eddy_viscosity must be finite in every non-SOLID cell")
        if np.any(live < 0.0):
            raise ValueError("eddy_viscosity must be non-negative (ADR-012 F)")
        return np.where(self._live, field, 0.0)

    def _check_conditions(self, faces: ConcentrationFaces, k: int) -> None:
        """Shapes, dtypes and finiteness of a class's faces, before any arithmetic.

        The dtypes are exactly the boundary_concentration contract's: float64
        for the carried and deposition velocities, int32 for the surface
        codes, bool for the settling mask.
        """
        dtypes = {
            "inflow": np.dtype(np.float64),
            "deposition": np.dtype(np.float64),
            "surface": np.dtype(np.int32),
            "settling": np.dtype(np.bool_),
        }
        for name in (
            "inflow_u",
            "inflow_v",
            "deposition_u",
            "deposition_v",
            "surface_u",
            "surface_v",
            "settling_v",
        ):
            array = getattr(faces, name)
            shape = self._u_shape if name.endswith("_u") else self._v_shape
            if array.shape != shape:
                raise ValueError(
                    f"class {k}: {name} must have shape {shape}, got {array.shape}"
                )
            expected = dtypes[name.rsplit("_", 1)[0]]
            if array.dtype != expected:
                raise ValueError(
                    f"class {k}: {name} must have dtype {expected.name}, got {array.dtype}"
                )
            if expected.kind == "f" and not (
                np.isfinite(array).all() and (array >= 0.0).all()
            ):
                raise ValueError(f"class {k}: {name} must be finite and non-negative")
        if (faces.vent_u is None) != (faces.vent_v is None):
            raise ValueError(f"class {k}: vent_u and vent_v are given together or not")
        for name in ("vent_u", "vent_v"):
            array = getattr(faces, name)
            if array is None:
                continue
            shape = self._u_shape if name == "vent_u" else self._v_shape
            if array.shape != shape or array.dtype != np.bool_:
                raise ValueError(f"class {k}: {name} must be bool of shape {shape}")
        if faces.recirculation and faces.vent_u is None:
            raise ValueError(f"class {k}: a recirculation needs the vent faces")
        for pair in faces.recirculation:
            if not 0.0 <= pair.passed <= 1.0:
                raise ValueError(
                    f"class {k}: a recirculation passes a fraction in [0, 1], got "
                    f"{pair.passed}"
                )

    # ------------------------------------------------------------------
    # The step's parts
    # ------------------------------------------------------------------

    def _advecting_velocities(
        self, faces: FaceVelocities, k: int, v_ext: FaceVelocities | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The class's advecting face velocities: the air's, masked, with settling and v_ext."""
        self._check_pair(faces.u, faces.v, "faces")
        u_adv = np.where(self._live_u, faces.u, 0.0)
        v_adv = np.where(self._live_v, faces.v, 0.0)
        # Settling acts in -y on the faces the boundary layer marks, between
        # two non-SOLID cells and at the horizontal openings; every wall's
        # horizontal face removes through deposition_v once (ADR-011 D).
        v_adv = v_adv - np.where(self._faces[k].settling_v, self._settling[k], 0.0)
        if v_ext is not None:
            self._check_pair(v_ext.u, v_ext.v, "v_ext")
            u_adv = u_adv + np.where(self._inner_u, v_ext.u, 0.0)
            v_adv = v_adv + np.where(self._inner_v, v_ext.v, 0.0)
        return u_adv, v_adv

    def _recirculated(
        self,
        c: np.ndarray,
        flux_u: np.ndarray,
        flux_v: np.ndarray,
        conditions: ConcentrationFaces,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The inflow arrays with each recirculating discharge's value filled in.

        The value is the flux-weighted mean, over the intake's faces, of the
        room cell each draws from, in ``c``, the field this step starts from,
        times the fraction the discharge passes; zero when the intake draws
        nothing.
        """
        if not conditions.recirculation:
            return conditions.inflow_u, conditions.inflow_v
        inflow_u = np.array(conditions.inflow_u, copy=True)
        inflow_v = np.array(conditions.inflow_v, copy=True)
        padded_x = np.pad(c, ((0, 0), (1, 1)))
        padded_y = np.pad(c, ((1, 1), (0, 0)))
        # A vent face's room cell is the one of its two cells that is not SOLID;
        # c is zero in SOLID cells, so the sum of the two is the room cell.
        room_u = padded_x[:, :-1] + padded_x[:, 1:]
        room_v = padded_y[:-1, :] + padded_y[1:, :]
        for pair in conditions.recirculation:
            drawn = (
                np.abs(flux_u[pair.intake_u]).sum()
                + np.abs(flux_v[pair.intake_v]).sum()
            )
            carried = 0.0
            if drawn > 0.0:
                carried = (
                    np.sum(np.abs(flux_u[pair.intake_u]) * room_u[pair.intake_u])
                    + np.sum(np.abs(flux_v[pair.intake_v]) * room_v[pair.intake_v])
                ) / drawn
            inflow_u[pair.discharge_u] = pair.passed * carried
            inflow_v[pair.discharge_v] = pair.passed * carried
        return inflow_u, inflow_v

    def _vent_fluxes(
        self,
        adv_u: np.ndarray,
        adv_v: np.ndarray,
        flux_u: np.ndarray,
        flux_v: np.ndarray,
    ) -> tuple[float, float]:
        """Particles per second into and out of the room through the vent faces."""
        assert self._vent_u is not None and self._vent_v is not None
        vu, vv = self._vent_u, self._vent_v
        into = (
            np.sum(np.where(vu & self._solid_low_u & (flux_u > 0.0), adv_u, 0.0))
            - np.sum(np.where(vu & self._solid_high_u & (flux_u < 0.0), adv_u, 0.0))
            + np.sum(np.where(vv & self._solid_low_v & (flux_v > 0.0), adv_v, 0.0))
            - np.sum(np.where(vv & self._solid_high_v & (flux_v < 0.0), adv_v, 0.0))
        )
        out = (
            np.sum(np.where(vu & self._solid_high_u & (flux_u > 0.0), adv_u, 0.0))
            - np.sum(np.where(vu & self._solid_low_u & (flux_u < 0.0), adv_u, 0.0))
            + np.sum(np.where(vv & self._solid_high_v & (flux_v > 0.0), adv_v, 0.0))
            - np.sum(np.where(vv & self._solid_low_v & (flux_v < 0.0), adv_v, 0.0))
        )
        return float(into), float(out)

    def _face_eddy_viscosity(self, nu_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Face values of nu_t: the harmonic mean of the two cells, distance weighted.

        Parameters
        ----------
        nu_t : np.ndarray
            Eddy viscosity per cell, [ny, nx], zero in SOLID cells.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            The values on the u faces [ny, nx+1] and the v faces [ny+1, nx],
            zero on every domain face.

        Notes
        -----
        ``nu_f = (d_P + d_E) / (d_P / nu_P + d_E / nu_E)`` for a face at
        distance ``d_P`` from P's centre and ``d_E`` from E's (Patankar's
        interface conductivity), evaluated by ``_harmonic_mean``.
        """
        nu_u = np.zeros(self._u_shape)
        nu_v = np.zeros(self._v_shape)
        nu_u[:, 1:-1] = _harmonic_mean(
            nu_t[:, :-1], nu_t[:, 1:], *(r[None, :] for r in self._reach_x)
        )
        nu_v[1:-1, :] = _harmonic_mean(
            nu_t[:-1, :], nu_t[1:, :], *(r[:, None] for r in self._reach_y)
        )
        return nu_u, nu_v

    def _implicit_step(
        self,
        c_star: np.ndarray,
        dt: float,
        g_u: np.ndarray,
        g_v: np.ndarray,
        k: int,
        bound: float,
    ) -> tuple[np.ndarray, float]:
        """Backward Euler diffusion and deposition, by ``scalar_scheme.implicit_step``.

        ``g_u`` and ``g_v`` are the conductances ``G_f = D_f A_f / d_f``,
        formed by the caller: zero on every face but the interior ones
        between non-SOLID cells. The deposition sink of every wall face of P
        is in the diagonal, so the step cannot take a cell below zero
        (ADR-011 C). ``bound`` is the step's share of REQ-T05, the solve's
        ``leftover_bound`` (ADR-016). Returns the field and its leftover;
        records the sweeps, whether the stop held, the leftover and its
        bound, and logs a warning at the cap.
        """
        result = implicit_step(
            c_star,
            self._volume,
            dt,
            g_u,
            g_v,
            self._deposit_cell[k],
            self._solid,
            self._tol,
            self._max_sweeps,
            method=JACOBI,
            leftover_bound=bound,
        )
        if not result.converged:
            logger.warning(
                "implicit diffusion solve stopped at max_diffusion_iter %d",
                self._max_sweeps,
            )
        self.last_diffusion_sweeps = result.iterations
        self.diffusion_converged = result.converged
        self.last_leftover = result.leftover
        self.last_leftover_bound = bound
        return result.field, result.leftover

    def _book_deposition(
        self, c_new: np.ndarray, dt: float, k: int, conditions: ConcentrationFaces
    ) -> None:
        """Add ``v_d A_f C_P dt`` of every depositing face to its surface's slot.

        ``C_P`` is the depositing face's one non-SOLID neighbour, read as the
        sum of its two neighbours over a zero-padded field, since the other
        is SOLID or outside. Domain faces (index 0 and n along the normal)
        book to the surface their code names; interior faces are obstacle
        faces and book to ``obstacle`` whatever their code (ADR-011 F).
        """
        deposited = self.budget[k].deposited
        padded_x = np.pad(c_new, ((0, 0), (1, 1)))
        padded_y = np.pad(c_new, ((1, 1), (0, 0)))
        flux_u = self._deposit_u[k] * dt * (padded_x[:, :-1] + padded_x[:, 1:])
        flux_v = self._deposit_v[k] * dt * (padded_y[:-1, :] + padded_y[1:, :])
        deposited[OBSTACLE] += float(flux_u[:, 1:-1].sum() + flux_v[1:-1, :].sum())
        for code, name in _DOMAIN_SURFACE.items():
            deposited[name] += float(
                flux_u[:, 0][conditions.surface_u[:, 0] == code].sum()
                + flux_u[:, -1][conditions.surface_u[:, -1] == code].sum()
                + flux_v[0, :][conditions.surface_v[0, :] == code].sum()
                + flux_v[-1, :][conditions.surface_v[-1, :] == code].sum()
            )

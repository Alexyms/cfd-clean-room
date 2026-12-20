#!/usr/bin/env python
"""Compare a scenario run with the reference's run of it: ADR-017 H's verdict (REQ-N03 level 2).

Run from the repository root with the project's interpreter, where the run
files' scenario bases resolve (the machine the runs were made on):

    python scripts/compare_runs.py REFERENCE.h5 OTHER.h5
    python scripts/compare_runs.py REFERENCE.h5 OTHER.h5 --json out.json

Two run files of one scenario in; ADR-017 H's verdict out, item by item. The
items are its three criteria:

1. *every decision equal*: each arrival time of the maps (per event, channel
   and cell), each alert's opening and closing step at the file's sensors and
   so each sensor's latency (``AlertMonitor.latencies`` on the table), each
   clear time of the all-clear units at its frame (``placement.clear_units``),
   the clean-out's recovery times, the run's end (steps, time, the hold), and
   every class's verdict against REQ-T05; a decision is equal only when it
   falls at the same step or the same frame, so a time in steps moves by the
   difference of the indexes of the steps it falls on, a clear time by that of
   the stored frames, and a time reached in one run only is a move of infinity;
2. *every field inside its limit*, read in the three tiers: each flow field of
   each flow state, the class fields over every stored frame (and pointwise
   where the reference reads at least a hundredth of the class's threshold),
   the sensor channels at every step, and the change in the accumulated
   leftover over the supply at the end, each as its largest difference over
   the reference's largest magnitude; and the budget closing to 1e-12 of the
   supply on every stored frame, not tiered;
3. *every stop within one*: each flow state's outer count and stop reason.

Each flow state's convergence record (REQ-V04: its residual at every outer
iteration, its stopping rule's window and the values the rule read at the stop)
is not compared, and the report says so in a line of its own
(``NOT_COMPARED``), so that its silence never reads as the convergence
matching. Two backends do the same arithmetic in different orders, so the
residuals of two runs can differ in their last bits at any iteration, and the
paths to a stop legitimately differ with them; what a comparison of
backends reads of a solve is its stop (criterion 3) and the fields it ended at
(criterion 2).

A field between its measured spread and its limit passes only when the stop
counts explain it (ADR-017 H). A flow field is explained when some flow state's
outer count differs by one and none by more, the kind of change that moved the
probe's flow fields that far. An outer count one apart moved the class fields
by 2.7e-11 at most in the probe, inside their first tier, and what moved them
further was a Jacobi sweep. From prompt 99 a run file records each step's sweep
counts (``/transport/sweeps/``, ADR-018 I), and the comparator counts, per
class, the steps whose counts differ between the two runs (``count_flips``,
reported for every pair). A class field (the concentration over the frames, its
pointwise reading, the leftover's change) in the middle tier is explained when,
for every class whose difference lies above the spread, that class's count of
differing steps is above zero and its difference is at most that count times
the largest effect of one flipped stop measured on the grid (``ONE_FLIP``, with
its provenance). The effect was measured in one room, the product room, at
the five product scenarios' settings of the step and the stop, and applies to a
run of that room at those settings alone: both are identified by what the run
file's stored configuration holds (``room_fingerprint``). In another room or at
another setting (the base file's ``cfl_number`` of 0.1 among them), on a grid
with no measured effect, or where either file holds no counts (every
file before prompt 99), the middle tier is not explained: the field is read as
beyond the limit, its line says why, and it goes to the step's report. A field
beyond its limit fails whatever the counts. The sensor channels keep that
reading whatever the counts.

A grid's own measured spreads may replace ``BAND``'s, as on 320x120, but no
spread may exceed its limit: ``compare`` refuses such a band (``check_band``),
since a field inside its spread passes and the limit would not bound it.

``compare_placement`` gives the decisions that read several scenarios at once:
the searched layouts' cells under each rule and pool, their order, and every
unit's latency of the file's four sensors and of each searched layout.

The measures and their tests come from prompt 85's probe
(``docs/reports/probe85/tables85.py``), with what test 85 S1 found unpinned
pinned in ``tests/test_compare_runs.py``: the signs, a move that straddles a
threshold, a field in each tier and a failing verdict of each kind, and (test 96
B2) a planted run-file test for every item the comparator reports. Prompt 96
built it; step 6b scores 320x120 with it.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402 -- follows sys.path.insert
    MEAN,
    MOUNT_FREE,
    MOUNT_STAND,
    WORST_CASE,
    SimConfig,
)
from src.io_manager import (  # noqa: E402 -- follows sys.path.insert
    CONFIG,
    DEVICE_RESUMES_ATTR,
    DEVICE_STAGES_ATTR,
    OPEN_STEP,
    AlertTable,
    RecoveryRecord,
    RunFile,
    SweepCounts,
)
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert
from src.monitor import ALERT_COLUMNS, AlertMonitor, sensor_cells  # noqa: E402
from src.placement import (  # noqa: E402 -- follows sys.path.insert
    ClearUnits,
    RunArrival,
    arrival_from_run,
    candidates,
    clear_units,
    detection_units,
    given_layout,
    rank,
    room_clear,
    scenario_end,
    search,
)
from src.solver_staggered import FlowState  # noqa: E402 -- follows sys.path.insert
from src.solver_transport import MassBudget  # noqa: E402 -- follows sys.path.insert

# ADR-017 H: (the measured spread, the limit) per field. The spreads are the
# largest prompt 85's probe measured (its P8; the sensor channels P2's, as
# ADR-017 H takes them); the limits ten times them rounded up to a decade.
FLOW_FIELDS: tuple[str, ...] = ("u", "v", "p", "k", "eps", "nu_t")
FLOW_SPREAD, FLOW_LIMIT = 7.8e-10, 1.0e-8
CONCENTRATION = "concentration"
POINTWISE = "concentration, pointwise"
SENSORS = "sensor channels"
LEFTOVER = "leftover / supplied, change"
BAND: dict[str, tuple[float, float]] = {
    **{name: (FLOW_SPREAD, FLOW_LIMIT) for name in FLOW_FIELDS},
    CONCENTRATION: (2.7e-8, 1.0e-6),
    POINTWISE: (5.8e-8, 1.0e-6),
    SENSORS: (4.7e-8, 1.0e-6),
    LEFTOVER: (3.6e-10, 1.0e-8),
}
# The budget's closure, the reference's own check, not tiered.
CLOSURE = 1.0e-12
# REQ-T05: the budget's residual and the accumulated leftover each below this
# fraction of the particles supplied.
REQ_T05 = 1.0e-4
# The pointwise measure reads cells at or above this fraction of the threshold,
# the decades the alerts and the maps read.
POINTWISE_FLOOR = 0.01
INSIDE, BETWEEN, BEYOND = (
    "inside the spread",
    "between the spread and the limit",
    "beyond the limit",
)
# The kinds of a failing verdict.
DECISION, FIELD, STOP, CLOSED, BUDGET = (
    "a decision differs",
    "a field outside its limit",
    "a stop more than one apart",
    "a budget that does not close",
    "a budget verdict differs",
)
# Why a class field between its spread and its limit fails: the sensor
# channels' note always, a class field's with the reason after it.
MIDDLE_TIER_NOTE = "middle tier, not explained by the run file: for the step's report"
# The reasons a class field's middle tier is not explained by the sweep counts.
COUNTS_UNKNOWN = "the sweep counts are unknown"
GRID_UNMEASURED = "no effect of one flipped stop is measured on this grid"
ROOM_UNMEASURED = (
    "no effect of one flipped stop is measured in this room at these settings"
)
NO_FLIP = "no step's sweep count differs"
EFFECT_EXCEEDED = "the difference exceeds its differing steps times one flip's effect"
EXPLAINED_NOTE = "middle tier, explained by the flipped stops"
# The room and the settings the effects of ONE_FLIP were measured at (Alex,
# 2026-11-29; prompt 100, section 0): the product room of
# configs/clean_room_default.yaml, which every scenario file takes as its base,
# at the five product scenarios' fluid, transport and particle sections. A run
# file holds the configuration it ran under, and the fingerprint reads what that
# configuration says of the room (its width and height, its mesh section, its
# obstacles and its boundaries) and of what sets a class step and its stop: the
# whole transport section (cfl_number, diffusion_tol, max_diffusion_iter,
# leftover_share and conservation_limit among its keys), the whole particles
# section (the classes' sizes and the properties their physics reads) and the
# whole fluid section (prompt 100b: the particle physics reads its viscosity and
# its temperature for each class's settling velocity and diffusivity). The
# effects were measured on the dust release at the scenarios' cfl_number of 0.4
# (prompt 97b); the base file's transport steps at 0.1, so a run of the base file
# reads unmeasured, as does any other setting of any of the three sections. The
# reading errs strict: a key that does not change one flip's effect still makes
# another fingerprint, and the middle tier then fails and goes to the step's
# report, where a wrongly explained one would pass silently. The cell counts are
# the grid, the other part of ONE_FLIP's key; the solver and scenario sections
# are the run's. The fingerprint is a hash, so that an edit of the product room's
# file or of the scenarios' settings moves it and the effects stop applying until
# they are measured again; tests/test_compare_runs.py pins it to the five
# scenarios. A run file stores the mapping with its keys sorted, so the order of
# the boundaries in the configuration file is not something it holds.
#
# Prompt 121 moved the fingerprint: it retired the particles' film thickness and
# changed the deposition and the settling the class fields are computed with.
# ONE_FLIP's effects were measured on the room before it (MEASURED_ROOM) and stay
# keyed to that room, so the product room as it is now (PRODUCT_ROOM) has no
# measured effect and its middle tier goes to the step's report until prompt 97b's
# instrument measures it again.
ROOM_SIZE_KEYS = ("width", "height")
ROOM_SECTIONS = ("mesh", "obstacles", "boundaries")
SETTING_SECTIONS = ("fluid", "transport", "particles")
PRODUCT_ROOM = "4c093279e6e6405e"
MEASURED_ROOM = "b04c9c50f80eee39"
# One flipped Jacobi stop's largest effect per room and grid (room, nx, ny), the
# larger of one sweep more and one fewer at every flipped class-step of the base
# run (ADR-018 I, option 1; Alex's limit per flipped stop, ADR-017 H,
# 2026-11-27): each class field's difference over the reference's largest
# magnitude, as this script measures it. Rounded up at the third digit, so that
# no constant lies below its measurement. Provenance: prompt 97b's instrument on
# the reference's dust release from rest in the product room, as it is and with
# diffusion_tol times 0.99, every flip of the base run replayed with one sweep
# more and one fewer from the same state,
# results/builder97/sweeps/dust_<nx>x<ny>.base.flips.json at fd24efb;
# docs/reports/probe97/tables97.md T17a (both grids) and T22 (320x120). The
# measured largest are 2.5725e-8, 6.8074e-8 and 7.1535e-10 on 320x120 (6,068
# flips replayed), and 4.9143e-8, 1.1006e-7 and 2.2671e-9 on 160x60 (5 flips
# replayed). 80x30 has none: its variant flipped no stop (prompt 85's P1), so no
# effect was measured there. No other room has one, and the product room since
# prompt 121 is another room (above).
ONE_FLIP: dict[tuple[str, int, int], dict[str, float]] = {
    (MEASURED_ROOM, 320, 120): {
        CONCENTRATION: 2.58e-8,
        POINTWISE: 6.81e-8,
        LEFTOVER: 7.16e-10,
    },
    (MEASURED_ROOM, 160, 60): {
        CONCENTRATION: 4.92e-8,
        POINTWISE: 1.11e-7,
        LEFTOVER: 2.27e-9,
    },
}
RULES = (WORST_CASE, MEAN)
FILE_LAYOUT, SURFACE, STAND, FREE = "file's four", "surface", "product", "free"


# The attributes of /config that record how a run ran on the device, not what it
# computed: its stages on the device (ADR-018 J) and its resumes after the
# device's error 719 (prompt 107). Two runs of one scenario compared byte for
# byte (``file_differences``) may differ in these.
RUN_RECORD_ATTRS: tuple[str, ...] = (DEVICE_STAGES_ATTR, DEVICE_RESUMES_ATTR)
# What a run measures and does not compute, left out of a byte-for-byte
# comparison: /config's provenance, and a flow state's times.
PROVENANCE_ATTRS: tuple[str, ...] = ("commit", "started", "machine", "concurrent")
TIMING_ATTRS: tuple[str, ...] = ("wall_seconds",)
# The report's line on what the comparison leaves out (prompt 118, preamble c).
NOT_COMPARED = (
    "not compared: each flow state's convergence record (REQ-V04), since two "
    "backends do the arithmetic in different orders and their residuals and "
    "paths to a stop legitimately differ; the stops and the fields are compared"
)


# ---------------------------------------------------------------------------
# Two run files, byte for byte


@dataclass(frozen=True)
class FileDifferences:
    """What two run files hold apart, dataset by dataset and attribute by attribute.

    Parameters
    ----------
    only_first, only_second : tuple[str, ...]
        The datasets one file holds and the other does not.
    datasets : tuple[str, ...]
        The datasets both hold whose dtype, shape or bytes differ.
    attributes : tuple[str, ...]
        The attributes (``object@name``) that differ, are added or are
        removed, but for those below.
    allowed : tuple[str, ...]
        The differing attributes of ``RUN_RECORD_ATTRS`` on /config, which a
        comparison allows.
    measured : int
        How many measured attributes differ (``PROVENANCE_ATTRS`` on /config,
        a flow state's ``TIMING_ATTRS`` and its ``stage_seconds``), not read.
    """

    only_first: tuple[str, ...]
    only_second: tuple[str, ...]
    datasets: tuple[str, ...]
    attributes: tuple[str, ...]
    allowed: tuple[str, ...]
    measured: int

    @property
    def equal(self) -> bool:
        """Whether the files are equal byte for byte but for the allowed and measured."""
        return not (
            self.only_first or self.only_second or self.datasets or self.attributes
        )


def _file_records(path: str | Path) -> tuple[dict[str, tuple], dict[str, dict]]:
    """Every dataset's (dtype, shape, bytes) and every object's attributes, by path."""
    datasets: dict[str, tuple] = {}
    attrs: dict[str, dict] = {}

    def plain(value: object) -> object:
        if isinstance(value, np.ndarray) and value.dtype.kind in "OSU":
            return ("text", value.shape, tuple(str(x) for x in value.ravel()))
        if isinstance(value, np.ndarray):
            return (value.dtype.str, value.shape, value.tobytes())
        if isinstance(value, np.generic):
            return (value.dtype.str, value.tobytes())
        return value

    def visit(name: str, node: object) -> None:
        if isinstance(node, h5py.Dataset):
            value = node[()]
            raw = value if isinstance(value, bytes) else np.asarray(value).tobytes()
            datasets[name] = (node.dtype.str, node.shape, raw)
        assert isinstance(node, (h5py.Dataset, h5py.Group))
        attrs[name] = {k: plain(v) for k, v in node.attrs.items()}

    with h5py.File(path, "r") as handle:
        attrs["/"] = {k: plain(v) for k, v in handle.attrs.items()}
        handle.visititems(visit)
    return datasets, attrs


def file_differences(first: str | Path, second: str | Path) -> FileDifferences:
    """Two run files compared byte for byte (prompt 107, after prompt 102's probe).

    Every dataset's dtype, shape and bytes, and every attribute's value (an
    array's dtype and bytes). /config's provenance and a flow state's times are
    what a run measures and are counted apart; /config's ``RUN_RECORD_ATTRS`` are
    listed as allowed.

    Parameters
    ----------
    first, second : str or Path
        The run files.

    Returns
    -------
    FileDifferences
        What the files hold apart.
    """
    (fd, fa), (sd, sa) = _file_records(first), _file_records(second)
    attributes: list[str] = []
    allowed: list[str] = []
    measured = 0
    for name in sorted(set(fa) | set(sa)):
        x, y = fa.get(name, {}), sa.get(name, {})
        for key in sorted(set(x) | set(y)):
            if x.get(key, "<absent>") == y.get(key, "<absent>"):
                continue
            if (name == CONFIG and key in PROVENANCE_ATTRS) or (
                name.startswith("flow/")
                and (key in TIMING_ATTRS or name.endswith("/stage_seconds"))
            ):
                measured += 1
            elif name == CONFIG and key in RUN_RECORD_ATTRS:
                allowed.append(f"{name}@{key}")
            else:
                attributes.append(f"{name}@{key}")
    return FileDifferences(
        only_first=tuple(sorted(set(fd) - set(sd))),
        only_second=tuple(sorted(set(sd) - set(fd))),
        datasets=tuple(sorted(k for k in set(fd) & set(sd) if fd[k] != sd[k])),
        attributes=tuple(attributes),
        allowed=tuple(allowed),
        measured=measured,
    )


# ---------------------------------------------------------------------------
# The measures


def relative(a: np.ndarray, b: np.ndarray) -> float:
    """The largest |b - a| over the largest |a|; infinity where the two disagree in kind.

    Parameters
    ----------
    a, b : np.ndarray
        The reference's values and the other run's, of one shape.

    Returns
    -------
    float
        0 when equal (NaN where both are NaN, an infinity where both are the
        same one); infinity when the shapes differ, one is finite where the
        other is not, the two infinities differ, or a is zero everywhere and b
        is not; otherwise max |b - a| over max |a| on the finite entries.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return math.inf
    finite = np.isfinite(a)
    if not np.array_equal(finite, np.isfinite(b)):
        return math.inf
    odd = ~finite
    if not np.array_equal(a[odd], b[odd], equal_nan=True):
        return math.inf
    if not finite.any():
        return 0.0
    diff = float(np.abs(b[finite] - a[finite]).max())
    if diff == 0.0:
        return 0.0
    scale = float(np.abs(a[finite]).max())
    return diff / scale if scale > 0.0 else math.inf


def pointwise(a: np.ndarray, b: np.ndarray, floor: float) -> float:
    """The largest |b - a| / |a| over the entries where |a| is at least FLOOR.

    Infinity when the shapes differ or b is not finite where a is read.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return math.inf
    keep = np.isfinite(a) & (np.abs(a) >= floor)
    if not keep.any():
        return 0.0
    if not np.isfinite(b[keep]).all():
        return math.inf
    return float((np.abs(b[keep] - a[keep]) / np.abs(a[keep])).max())


def check_band(band: Mapping[str, tuple[float, float]] | None = None) -> None:
    """Refuse a band whose measured spread exceeds its limit.

    A spread is the first tier: a field inside it passes whatever its limit. A
    spread above the limit would pass a field beyond the limit, so the limit
    would no longer bound it (ADR-017 H). A caller that sets a grid's own
    spreads, as prompt 97's probe does on 320x120, is refused here.

    Parameters
    ----------
    band : Mapping[str, tuple[float, float]] or None
        (the measured spread, the limit) per field; ``BAND`` when None.

    Raises
    ------
    ValueError
        Naming every field whose spread is negative, not finite or above its
        limit, or whose limit is not finite.
    """
    band = BAND if band is None else band
    wrong = [
        f"{name} (spread {spread!r}, limit {limit!r})"
        for name, (spread, limit) in band.items()
        if not (math.isfinite(limit) and 0.0 <= spread <= limit)
    ]
    if wrong:
        raise ValueError(f"a band's spread exceeds its limit: {'; '.join(wrong)}")


def tier(value: float, name: str) -> str:
    """Which of ADR-017 H's three tiers VALUE falls in for the field NAME."""
    spread, limit = BAND[name]
    if value <= spread:
        return INSIDE
    if value <= limit:
        return BETWEEN
    return BEYOND


def grid_index(grid: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The index of the grid time each time T falls on (a step or a stored frame).

    Parameters
    ----------
    grid : np.ndarray
        [n] increasing times: a run's step times, or the stored frames' times
        from a clear time's unit on. Its first entry may lie a little after a
        time that is read as the first (a clear time of ``t_e`` itself).
    t : np.ndarray
        Times to place, any shape; finite, inf for never, NaN where there is
        none.

    Returns
    -------
    np.ndarray
        The index of the nearest grid time, as float, of t's shape; inf and
        NaN as given. The nearest, not the first at or after, so that a time
        that was added to and subtracted from (``latency + onset``) and so is
        a rounding off its step still falls on that step.
    """
    grid = np.asarray(grid, dtype=np.float64)
    if grid.size < 1:
        raise ValueError("a grid of times needs at least one entry")
    t = np.asarray(t, dtype=np.float64)
    out = np.array(t, copy=True)
    finite = np.isfinite(t)
    above = np.clip(np.searchsorted(grid, t[finite]), 0, grid.size - 1)
    below = np.maximum(above - 1, 0)
    nearer_below = np.abs(t[finite] - grid[below]) < np.abs(t[finite] - grid[above])
    out[finite] = np.where(nearer_below, below, above)
    return out


def moved(
    ref: np.ndarray, other: np.ndarray, spacing: np.ndarray | float
) -> np.ndarray:
    """How far each time moved, in units of SPACING.

    Parameters
    ----------
    ref, other : np.ndarray
        Times of one shape: finite, inf for never, NaN where there is none
        (a SOLID cell).
    spacing : np.ndarray or float
        Each time's unit, broadcast to the shape.

    Returns
    -------
    np.ndarray
        |other - ref| / spacing where both are finite; 0 where both are never;
        infinity where one is never and the other a time (a move across the
        threshold that one run reaches and the other does not); NaN where both
        are NaN; infinity where one is NaN and the other is not.
    """
    ref = np.asarray(ref, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    if ref.shape != other.shape:
        raise ValueError(f"times of shapes {ref.shape} and {other.shape}")
    unit = np.broadcast_to(np.asarray(spacing, dtype=np.float64), ref.shape)
    out = np.full(ref.shape, math.inf)
    both = np.isfinite(ref) & np.isfinite(other)
    out[both] = np.abs(other[both] - ref[both]) / unit[both]
    out[np.isinf(ref) & np.isinf(other)] = 0.0
    out[np.isnan(ref) & np.isnan(other)] = math.nan
    return out


def index_moves(
    ref: np.ndarray,
    other: np.ndarray,
    grid_ref: np.ndarray,
    grid_other: np.ndarray | None = None,
) -> np.ndarray:
    """How many steps or frames each time moved, by the index each falls on.

    A decision is equal only when it falls at the same step or the same frame
    (ADR-017 H, item 1), so a move is the difference of the two indexes, a
    whole number, and never a fraction of a unit that rounds to none.

    Parameters
    ----------
    ref, other : np.ndarray
        Times of one shape, as ``moved`` reads them.
    grid_ref : np.ndarray
        [n] the reference's step times, or the frames' times of a clear time's
        unit.
    grid_other : np.ndarray, optional
        The other run's; ``grid_ref`` when None.

    Returns
    -------
    np.ndarray
        ``moved`` of the two indexes with a unit of 1.
    """
    other_grid = grid_ref if grid_other is None else grid_other
    return moved(grid_index(grid_ref, ref), grid_index(other_grid, other), 1.0)


@dataclass(frozen=True)
class Moves:
    """How a set of decisions moved.

    Parameters
    ----------
    compared : int
        The decisions compared (NaN entries left out).
    one, more : int
        Moved by one step or frame, and by more.
    only : int
        Reached in one run only.
    largest : float
        The largest finite move.
    """

    compared: int
    one: int
    more: int
    only: int
    largest: float

    @property
    def equal(self) -> bool:
        """Whether no decision moved."""
        return self.one == 0 and self.more == 0 and self.only == 0

    @classmethod
    def of(cls, steps: np.ndarray) -> "Moves":
        """The counts of an array of moves (``index_moves``'s whole numbers).

        A move of any size up to one counts as one, so that a fraction of a
        unit never reads as no move.
        """
        s = np.asarray(steps, dtype=np.float64).ravel()
        s = s[~np.isnan(s)]
        finite = s[np.isfinite(s)]
        return cls(
            compared=int(s.size),
            one=int(((finite > 0.0) & (finite <= 1.0)).sum()),
            more=int((finite > 1.0).sum()),
            only=int(np.isinf(s).sum()),
            largest=float(finite.max()) if finite.size else 0.0,
        )


def same_bytes(a: object, b: object) -> bool:
    """Equal shapes, dtypes and bytes, or both None."""
    if a is None or b is None:
        return a is None and b is None
    x, y = np.asarray(a), np.asarray(b)
    return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


@dataclass(frozen=True)
class Flips:
    """Per class, the steps whose Jacobi sweep counts differ between two runs (ADR-018 I).

    Parameters
    ----------
    steps : int
        The steps compared (the two runs' steps are the same).
    differ : tuple[int, ...]
        Per class, the steps whose counts differ.
    more, fewer : tuple[int, ...]
        Per class, those where the other run took more sweeps, and fewer.
    largest : tuple[int, ...]
        Per class, the largest difference of the counts at one step.
    capped_ref, capped_other : tuple[int, ...]
        Per class, the steps whose solve stopped at its cap in each run.
    """

    steps: int
    differ: tuple[int, ...]
    more: tuple[int, ...]
    fewer: tuple[int, ...]
    largest: tuple[int, ...]
    capped_ref: tuple[int, ...]
    capped_other: tuple[int, ...]

    @property
    def total(self) -> int:
        """The differing class-steps over every class."""
        return sum(self.differ)


def _per_class(values: np.ndarray) -> tuple[int, ...]:
    """A [classes] array of counts as a tuple of ints."""
    return tuple(int(x) for x in values)


def count_flips(
    ref: SweepCounts | None, other: SweepCounts | None
) -> tuple[Flips | None, str]:
    """Per class, the steps whose sweep counts differ, or why they cannot be counted.

    Parameters
    ----------
    ref, other : SweepCounts or None
        The two runs' ``/transport/sweeps/``; None for a file without them.

    Returns
    -------
    tuple[Flips or None, str]
        The counts and an empty reason; or None and the reason, which starts
        with ``COUNTS_UNKNOWN``: a file holds no counts (written before prompt
        99), or the two hold counts of other steps or of another number of
        classes, which cannot be matched step by step.
    """
    if ref is None or other is None:
        if ref is None and other is None:
            missing = "neither run file holds any"
        elif ref is None:
            missing = "the reference's run file holds none"
        else:
            missing = "the other run's file holds none"
        return None, f"{COUNTS_UNKNOWN}: {missing}"
    if not np.array_equal(ref.steps, other.steps):
        return None, (
            f"{COUNTS_UNKNOWN}: the two files' counts are of other steps "
            f"({ref.steps.size} and {other.steps.size} steps)"
        )
    if ref.sweeps.shape != other.sweeps.shape:
        return None, (
            f"{COUNTS_UNKNOWN}: the two files' counts are of {ref.sweeps.shape[1:]} "
            f"and {other.sweeps.shape[1:]} classes"
        )
    a = np.asarray(ref.sweeps, dtype=np.int64)
    b = np.asarray(other.sweeps, dtype=np.int64)
    apart = b - a
    largest = np.abs(apart).max(axis=0) if a.shape[0] else np.zeros(a.shape[1], int)
    flips = Flips(
        steps=int(a.shape[0]),
        differ=_per_class((apart != 0).sum(axis=0)),
        more=_per_class((apart > 0).sum(axis=0)),
        fewer=_per_class((apart < 0).sum(axis=0)),
        largest=_per_class(largest),
        capped_ref=_per_class(np.asarray(ref.capped).sum(axis=0)),
        capped_other=_per_class(np.asarray(other.capped).sum(axis=0)),
    )
    return flips, ""


def _canonical(value: object) -> object:
    """VALUE with mappings as dicts, sequences as lists and every number a float.

    So that a width of 8 and one of 8.0, which name one room, hash alike.
    """
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    return float(value)


def room_fingerprint(mapping: Mapping[str, object]) -> str:
    """The room and settings a configuration mapping describes, as a short hash.

    Parameters
    ----------
    mapping : Mapping[str, object]
        A merged configuration mapping, as a run file stores it
        (``RunFile.read_config().mapping``).

    Returns
    -------
    str
        The first 16 hexadecimal digits of the SHA-256 of the JSON of the
        room and the settings of the step and the stop, its keys sorted: the
        domain's ``ROOM_SIZE_KEYS``, the ``ROOM_SECTIONS`` (``mesh``,
        ``obstacles``, ``boundaries``) and the ``SETTING_SECTIONS``
        (``fluid``, ``transport``, ``particles``), each whole. Equal for two mappings of
        one room at one setting at any grid (``PRODUCT_ROOM`` for the five
        product scenarios); a section absent hashes as None.
    """
    domain = mapping.get("domain")
    room: dict[str, object] = {
        "size": (
            {k: domain.get(k) for k in ROOM_SIZE_KEYS}
            if isinstance(domain, Mapping)
            else None
        ),
    }
    for section in (*ROOM_SECTIONS, *SETTING_SECTIONS):
        room[section] = mapping.get(section)
    text = json.dumps(_canonical(room), sort_keys=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


def one_flip_effect(
    ref: SimConfig, other: SimConfig
) -> tuple[Mapping[str, float] | None, str]:
    """One flipped stop's measured effect for a pair's room and grid, or why none is.

    Parameters
    ----------
    ref, other : SimConfig
        The two runs' configurations, loaded from their stored mappings.

    Returns
    -------
    tuple[Mapping[str, float] or None, str]
        The effect per class field and an empty reason; or None and the
        reason: ``ROOM_UNMEASURED`` where either run is not in a room
        ``ONE_FLIP`` holds, ``GRID_UNMEASURED`` where the room is measured on
        other grids only, each followed by the reference's cells.
    """
    rooms = {room_fingerprint(config.merged_mapping()) for config in (ref, other)}
    grid = f"{ref.nx}x{ref.ny}"
    measured = {key[0] for key in ONE_FLIP}
    if len(rooms) != 1 or not rooms <= measured:
        return None, f"{ROOM_UNMEASURED} ({grid})"
    effect = ONE_FLIP.get((rooms.pop(), int(ref.nx), int(ref.ny)))
    if effect is None:
        return None, f"{GRID_UNMEASURED} ({grid})"
    return effect, ""


@dataclass(frozen=True)
class FlipReading:
    """How the sweep counts read a class field's middle tier (ADR-018 I, option 1).

    Parameters
    ----------
    flips : Flips or None
        The pair's counts (``count_flips``); None where they are unknown.
    unknown : str
        Why ``flips`` is None; empty otherwise.
    effect : Mapping[str, float] or None
        One flipped stop's largest effect in the pair's room and grid per class
        field (``ONE_FLIP``); None where none is measured.
    unmeasured : str
        Why ``effect`` is None (``one_flip_effect``); empty otherwise.
    """

    flips: Flips | None
    unknown: str
    effect: Mapping[str, float] | None
    unmeasured: str = ""

    def explains(
        self, band: str, per_class: Sequence[float]
    ) -> tuple[bool, str, list[dict]]:
        """Whether the counts explain a class field whose largest lies in the middle tier.

        Parameters
        ----------
        band : str
            The class field's key of ``BAND`` and ``ONE_FLIP``.
        per_class : Sequence[float]
            Each class's difference, in class order.

        Returns
        -------
        tuple[bool, str, list[dict]]
            Whether every class above the spread is explained; the reason when
            not (``COUNTS_UNKNOWN``, ``ROOM_UNMEASURED``, ``GRID_UNMEASURED``,
            ``NO_FLIP`` or ``EFFECT_EXCEEDED``, naming the classes); and each
            class above the spread with its difference, its differing steps and
            the bound they give, empty where the counts or the effect are
            missing.
        """
        if self.flips is None:
            return False, self.unknown, []
        if self.effect is None:
            return False, self.unmeasured, []
        spread = BAND[band][0]
        one = self.effect[band]
        rows: list[dict] = []
        none: list[int] = []
        exceeded: list[int] = []
        for k, value in enumerate(per_class):
            if not value > spread:
                continue
            differ = self.flips.differ[k] if k < len(self.flips.differ) else 0
            bound = differ * one
            rows.append(
                {
                    "class": k,
                    "difference": value,
                    "differing steps": differ,
                    "bound": bound,
                }
            )
            if differ == 0:
                none.append(k)
            elif not value <= bound:
                exceeded.append(k)
        if none:
            return False, f"{NO_FLIP} for class {none}", rows
        if exceeded:
            return False, f"{EFFECT_EXCEEDED} for class {exceeded}", rows
        return True, "", rows


# ---------------------------------------------------------------------------
# A run file, read


BUDGET_TERMS = ("initial", "inflow", "outflow", "source", "current", "leftover")


@dataclass
class Run:
    """A tier-1 run file's records, as the comparison reads them.

    Parameters
    ----------
    path : Path
        The run file.
    """

    path: Path
    file: RunFile = field(init=False)
    config: SimConfig = field(init=False)
    flows: dict[str, tuple[FlowState, bool]] = field(init=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.file = RunFile(self.path)
        self.config = SimConfig.from_dict(self.file.read_config().mapping)
        self.flows = {}
        for key in self.file.flow_fingerprints():
            self.flows[key] = (self.file.read_flow_state(key).state, False)
        try:
            key, steady = self.file.read_steady_checkpoint()
        except KeyError:
            steady = None
        if steady is not None and key not in self.flows:
            self.flows[key] = (steady.state, True)
        self.marched = True
        try:
            self.frames = self.file.read_frames()
        except KeyError:
            self.marched = False
        self.sensors = self.file.read_sensor_readings() if self.marched else None
        self.alerts = self.file.read_alerts() if self.marched else None
        self.arrival: RunArrival | None = (
            arrival_from_run(self.file) if self.marched else None
        )
        self.recovery = None
        if self.marched:
            try:
                self.recovery = self.file.read_recovery()
            except KeyError:
                self.recovery = None
        # The implicit solve's counts per step and class; None for a file
        # written before prompt 99 (ADR-018 I).
        self.sweeps: SweepCounts | None = (
            self.file.read_sweep_counts() if self.marched else None
        )

    @property
    def step_times(self) -> np.ndarray:
        """Every step's time from the first update on, the sensor table's."""
        assert self.sensors is not None
        return np.asarray(self.sensors.times, dtype=np.float64)

    def budget_rows(self) -> np.ndarray:
        """[frames, classes, terms] of every stored budget, None read as NaN."""
        rows = [
            [
                [
                    *(
                        math.nan if getattr(b, t) is None else float(getattr(b, t))
                        for t in BUDGET_TERMS
                    ),
                    *(float(b.deposited[s]) for s in b.deposited),
                ]
                for b in budgets
            ]
            for budgets in self.frames.budgets
        ]
        return np.array(rows, dtype=np.float64)

    def latencies(self) -> np.ndarray:
        """[events, channels, sensors]: the monitor's latencies, from the alert table.

        ``AlertMonitor.latencies`` on a monitor restored from the table and the
        last update, so the rule is the monitor's own.
        """
        assert self.alerts is not None and self.sensors is not None
        assert self.arrival is not None
        table = self.alerts
        rows = np.array(
            [
                [
                    table.step_on[i],
                    table.t_on[i],
                    math.nan if table.t_off[i] != table.t_off[i] else table.step_off[i],
                    table.t_off[i],
                    table.size_class[i],
                    table.sensor[i],
                    table.reading_on[i],
                    table.peak[i],
                    table.peak_t[i],
                ]
                for i in range(len(table.step_on))
            ],
            dtype=np.float64,
        ).reshape(len(table.step_on), len(ALERT_COLUMNS))
        monitor = AlertMonitor(self.config, Mesh(self.config))
        monitor.restore(
            {
                "alert_rows": rows,
                "alert_step": np.array(float(self.sensors.steps[-1])),
                "alert_t": np.array(float(self.sensors.times[-1])),
                "alert_readings": np.array(self.sensors.readings[-1]),
            }
        )
        return monitor.latencies(np.asarray(self.arrival.onsets).tolist())


# ---------------------------------------------------------------------------
# One pair


@dataclass
class Item:
    """One item of the verdict.

    Parameters
    ----------
    criterion : str
        ``decision``, ``field``, ``stop`` or ``closure``.
    name : str
        What is compared.
    passed : bool
        Whether it meets ADR-017 H.
    detail : dict
        Its numbers.
    """

    criterion: str
    name: str
    passed: bool
    detail: dict


@dataclass
class Comparison:
    """ADR-017 H's verdict on a pair of runs, item by item.

    Parameters
    ----------
    items : list[Item]
        Every decision, field, stop and closure compared.
    bitwise : dict[str, bool or None]
        Per record (flow states, frames, budgets, sensors, alerts, arrival
        maps, recovery, sweep counts), whether the two are equal bit for bit;
        None for the sweep counts of two files that hold none (written before
        prompt 99), which are not known to be equal.
    flips : Flips or None
        Per class, the steps whose sweep counts differ (ADR-018 I); None
        where the counts are unknown.
    flips_unknown : str
        Why ``flips`` is None; empty otherwise.
    """

    items: list[Item]
    bitwise: dict[str, bool | None]
    flips: Flips | None = None
    flips_unknown: str = ""

    @property
    def failures(self) -> list[str]:
        """The kinds of failing verdict, each once, in the criteria's order."""
        kinds = []
        for item in self.items:
            if item.passed:
                continue
            kind = item.detail.get("kind")
            if kind not in kinds:
                kinds.append(kind)
        return kinds

    @property
    def verdict(self) -> str:
        """PASS, or FAIL with the kinds that failed."""
        return "PASS" if not self.failures else "FAIL: " + "; ".join(self.failures)

    @property
    def first_tier(self) -> bool:
        """Whether every field is inside its measured spread."""
        return all(
            item.detail["tier"] == INSIDE
            for item in self.items
            if item.criterion == "field"
        )

    def as_dict(self) -> dict:
        """The comparison as JSON can hold it."""
        return {
            "verdict": self.verdict,
            "first_tier": self.first_tier,
            "bitwise": self.bitwise,
            "flips": None
            if self.flips is None
            else _plain(dataclasses.asdict(self.flips)),
            "flips_unknown": self.flips_unknown,
            "items": [
                {
                    "criterion": i.criterion,
                    "name": i.name,
                    "passed": i.passed,
                    "detail": _plain(i.detail),
                }
                for i in self.items
            ],
        }


def _plain(value: object) -> object:
    """VALUE with numpy scalars and arrays as Python's, infinities and NaN as text."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _reached(ref: np.ndarray, other: np.ndarray) -> tuple[int, int]:
    """How many decisions each run reached: the finite times (never is inf, none NaN)."""
    return int(np.isfinite(ref).sum()), int(np.isfinite(other).sum())


def _clear_reached(ref: ClearUnits, other: ClearUnits) -> tuple[int, int]:
    """How many cells each run read at or above a threshold after t_e: not clear at once.

    A clear time of ``t_e`` itself is a cell no frame from then on reads above,
    a decision nothing was reached for; a later time or infinity (never clear)
    is one a threshold was reached for.
    """
    return (
        int((ref.clear > ref.ends[:, None, None]).sum()),
        int((other.clear > other.ends[:, None, None]).sum()),
    )


def _decision(name: str, moves: Moves, reached: tuple[int, int] | None = None) -> Item:
    """A decision item from its moves, and how many of them each run reached.

    The reach says what ``compared`` covers: a decision never reached in either
    run compares as no move, so "every decision equal" over a run that reaches
    few of them is less than it reads (review 96 S7).
    """
    detail: dict[str, object] = {
        "kind": DECISION,
        "compared": moves.compared,
        "moved one": moves.one,
        "moved more": moves.more,
        "one only": moves.only,
        "largest": moves.largest,
    }
    if reached is not None:
        detail["reached, ref"], detail["reached, other"] = reached
    return Item("decision", name, moves.equal, detail)


def _same(name: str, ref: object, other: object) -> Item:
    """A decision item that is one value on each side."""
    return Item(
        "decision", name, ref == other, {"kind": DECISION, "ref": ref, "other": other}
    )


def compare_stops(ref: Run, other: Run) -> list[Item]:
    """Each flow state's stop reason and outer count (ADR-017 H, item 3)."""
    items = []
    for key in sorted(set(ref.flows) | set(other.flows)):
        a = ref.flows.get(key)
        b = other.flows.get(key)
        if a is None or b is None:
            items.append(
                Item(
                    "stop",
                    f"flow state {key[:12]}",
                    False,
                    {"kind": STOP, "ref": a is not None, "other": b is not None},
                )
            )
            continue
        (sa, capped_a), (sb, capped_b) = a, b
        apart = abs(int(sb.outer) - int(sa.outer))
        items.append(
            Item(
                "stop",
                f"flow state {key[:12]}",
                apart <= 1
                and sa.stop_reason == sb.stop_reason
                and capped_a == capped_b,
                {
                    "kind": STOP,
                    "ref outer": int(sa.outer),
                    "other outer": int(sb.outer),
                    "apart": apart,
                    "ref reason": sa.stop_reason,
                    "other reason": sb.stop_reason,
                    "ref capped": capped_a,
                    "other capped": capped_b,
                },
            )
        )
    return items


def _explained(stops: Sequence[Item]) -> bool:
    """Whether the stops explain a field between the spread and the limit.

    Some flow state's outer count is one apart and none more: the kind and
    number of differing stops that moved the probe's fields that far
    (ADR-017 H). The CG counts are not in a run file; the Jacobi counts are
    (``/transport/sweeps/``), and the class fields are read by them.
    """
    aparts = [item.detail.get("apart", math.inf) for item in stops]
    return bool(aparts) and max(aparts) == 1


def _field(
    name: str,
    value: float,
    band: str,
    explained: bool,
    where: str,
    *,
    explainable: bool = True,
) -> Item:
    """A field item read in its tiers.

    Parameters
    ----------
    name : str
        The field's name.
    value : float
        Its largest difference over the reference's largest magnitude.
    band : str
        The key of ``BAND`` it is read against.
    explained : bool
        Whether the flow states' outer counts explain a middle-tier value
        (``_explained``).
    where : str
        Text added to the item's name.
    explainable : bool
        False for a class field and the sensor channels, whose middle tier
        the outer counts never explain: an outer count one apart moved the
        probe's class fields by 2.7e-11 at most (docs/reports/phase6_design.md,
        the outer-stop variant), and what moved them further was a Jacobi
        sweep. The class fields are read by those (``_class_field``); the
        sensor channels, which this reads, keep the note whatever the counts
        (ADR-017 H). Such a value between its spread and its limit fails.
    """
    level = tier(value, band)
    passed = level == INSIDE or (level == BETWEEN and explained and explainable)
    spread, limit = BAND[band]
    detail: dict[str, object] = {
        "kind": FIELD,
        "difference": value,
        "spread": spread,
        "limit": limit,
        "tier": level,
        "explained by the stops": explained if level == BETWEEN else None,
    }
    if level == BETWEEN and not explainable:
        detail["explained by the stops"] = False
        detail["note"] = MIDDLE_TIER_NOTE
    return Item("field", f"{name}{where}", passed, detail)


def _class_field(
    name: str, per_class: Sequence[float], band: str, reading: FlipReading
) -> Item:
    """A class field item read in its tiers, its middle tier by the sweep counts.

    Parameters
    ----------
    name : str
        The item's name.
    per_class : Sequence[float]
        Each class's difference over the reference's largest magnitude, in
        class order; the item reads the largest.
    band : str
        The key of ``BAND`` (and ``ONE_FLIP``) it is read against.
    reading : FlipReading
        The pair's counts and the grid's effect of one flipped stop.

    Notes
    -----
    A value between the spread and the limit passes only when
    ``reading.explains`` it: every class above the spread has differing steps,
    and its difference is at most their number times one flip's effect on the
    grid (ADR-018 I, option 1). Otherwise it fails as before prompt 99, its
    note naming the reason.
    """
    value = max(per_class) if per_class else 0.0
    level = tier(value, band)
    spread, limit = BAND[band]
    detail: dict[str, object] = {
        "kind": FIELD,
        "difference": value,
        "spread": spread,
        "limit": limit,
        "tier": level,
        "explained by the stops": None,
    }
    passed = level == INSIDE
    if level == BETWEEN:
        explained, why, rows = reading.explains(band, per_class)
        passed = explained
        detail["explained by the stops"] = explained
        detail["per class"] = rows
        if reading.effect is not None:
            detail["one flip"] = reading.effect[band]
        detail["note"] = EXPLAINED_NOTE if explained else f"{MIDDLE_TIER_NOTE} ({why})"
    return Item("field", name, passed, detail)


def compare_flows(ref: Run, other: Run, explained: bool) -> tuple[list[Item], bool]:
    """Each flow field of each flow state both runs hold, and whether all are bitwise."""
    items, bitwise = [], set(ref.flows) == set(other.flows)
    for key in sorted(set(ref.flows) & set(other.flows)):
        a, b = ref.flows[key][0], other.flows[key][0]
        for name in FLOW_FIELDS:
            x, y = getattr(a, name), getattr(b, name)
            if x is None and y is None:
                continue
            if x is None or y is None:
                value = math.inf
            else:
                value = relative(x, y)
                bitwise = bitwise and same_bytes(x, y)
            items.append(_field(name, value, name, explained, f", state {key[:12]}"))
    return items, bitwise


def compare_march(
    ref: Run, other: Run, reading: FlipReading | None = None
) -> tuple[list[Item], dict[str, bool | None]]:
    """The march's decisions, fields and closure; the records' bitwise flags.

    Every field here is a class field, whose middle tier the flow states' outer
    counts do not explain. The concentration, its pointwise reading and the
    leftover's change are read by the sweep counts (``_class_field``, READING,
    the pair's ``flip_reading`` when None); the sensor channels never are
    (``_field``).
    """
    if reading is None:
        reading = flip_reading(ref, other)
    items: list[Item] = []
    flags: dict[str, bool | None] = {}
    if not (ref.marched and other.marched):
        items.append(_same("the march ran", ref.marched, other.marched))
        return items, flags
    counts_r, counts_o = ref.sweeps, other.sweeps
    # Two files before prompt 99 hold no counts to be equal or not: unknown.
    flags["sweep counts"] = (
        None
        if counts_r is None and counts_o is None
        else counts_r is not None
        and counts_o is not None
        and same_bytes(counts_r.steps, counts_o.steps)
        and same_bytes(counts_r.sweeps, counts_o.sweeps)
        and same_bytes(counts_r.capped, counts_o.capped)
    )
    times, times_other = ref.step_times, other.step_times
    flags["step times"] = same_bytes(times, times_other)
    items.append(
        Item(
            "decision",
            "the step times",
            flags["step times"],
            {
                "kind": DECISION,
                "ref steps": int(times.size),
                "other steps": int(times_other.size),
            },
        )
    )
    fr, fo = ref.frames, other.frames
    items.append(_same("the run's last step", int(fr.steps[-1]), int(fo.steps[-1])))
    items.append(_same("the run's last time", float(fr.times[-1]), float(fo.times[-1])))
    rr, ro = ref.recovery, other.recovery
    if rr is not None or ro is not None:
        items.append(
            _same(
                "the hold",
                None if rr is None else bool(rr.held),
                None if ro is None else bool(ro.held),
            )
        )
    # Arrival maps and the file's sensors.
    ar, ao = ref.arrival, other.arrival
    assert ar is not None and ao is not None
    flags["arrival maps"] = same_bytes(ar.maps, ao.maps)
    items.append(
        _decision(
            "arrival times (events x channels x cells)",
            Moves.of(index_moves(ar.maps, ao.maps, times, times_other)),
            _reached(ar.maps, ao.maps),
        )
    )
    alerts_r, alerts_o = ref.alerts, other.alerts
    assert alerts_r is not None and alerts_o is not None
    flags["alerts"] = all(
        same_bytes(getattr(alerts_r, c), getattr(alerts_o, c))
        for c in ("step_on", "step_off", "size_class", "sensor", "t_on", "t_off")
    ) and all(
        same_bytes(getattr(alerts_r, c), getattr(alerts_o, c))
        for c in ("reading_on", "peak", "peak_t")
    )
    items.append(_alerts_item(alerts_r, alerts_o))
    lr, lo = ref.latencies(), other.latencies()
    onsets = np.asarray(ar.onsets, dtype=np.float64)[:, None, None]
    flags["latencies"] = same_bytes(lr, lo)
    items.append(
        _decision(
            "the file's sensors' latencies (events x channels x sensors)",
            Moves.of(index_moves(lr + onsets, lo + onsets, times, times_other)),
            _reached(lr, lo),
        )
    )
    # Clear times, and the clean-out's recovery times.
    if scenario_end(ref.config) is not None:
        cr = clear_units({"run": ref.path})
        co = clear_units({"run": other.path})
        items.append(
            _decision(
                "cells' clear times (channels x cells)",
                Moves.of(_frame_moves(cr, co, cr.clear, co.clear)),
                _clear_reached(cr, co),
            )
        )
        room_r, _ = room_clear(cr)
        room_o, _ = room_clear(co)
        items.append(
            _decision(
                "room clear times (channels)",
                Moves.of(_frame_moves(cr, co, room_r, room_o)),
                (int((room_r > cr.ends).sum()), int((room_o > co.ends).sum())),
            )
        )
    if rr is not None and ro is not None:
        recovery_r = _recovery_times(rr)
        recovery_o = _recovery_times(ro)
        items.append(
            _decision(
                "recovery times (room, channels, sensors, means)",
                Moves.of(index_moves(recovery_r, recovery_o, times, times_other)),
                _reached(recovery_r, recovery_o),
            )
        )
        flags["recovery"] = same_bytes(recovery_r, recovery_o) and same_bytes(
            np.asarray(rr.local_recovery), np.asarray(ro.local_recovery)
        )
    # The budgets: the verdict against REQ-T05, the closure, the leftover.
    end_r = [_budget_end(b) for b in fr.budgets[-1]]
    end_o = [_budget_end(b) for b in fo.budgets[-1]]
    verdict_r = [_verdict(r, lo_) for r, lo_ in end_r]
    verdict_o = [_verdict(r, lo_) for r, lo_ in end_o]
    items.append(
        Item(
            "decision",
            "every class's budget verdict against REQ-T05",
            verdict_r == verdict_o,
            {
                "kind": BUDGET,
                "ref": verdict_r,
                "other": verdict_o,
                "ref leftover / supplied": [lo_ for _, lo_ in end_r],
                "other leftover / supplied": [lo_ for _, lo_ in end_o],
            },
        )
    )
    closure = max(_closure(ref), _closure(other))
    items.append(
        Item(
            "closure",
            "the budget's closure, every stored frame",
            closure <= CLOSURE,
            {
                "kind": CLOSED,
                "ref": _closure(ref),
                "other": _closure(other),
                "limit": CLOSURE,
            },
        )
    )
    br, bo = ref.budget_rows(), other.budget_rows()
    flags["budgets"] = same_bytes(br, bo)
    items.append(
        _class_field(
            "leftover / supplied, change at the end",
            _leftover_changes(end_r, end_o),
            LEFTOVER,
            reading,
        )
    )
    # The class fields and the sensor channels.
    aligned = same_bytes(fr.steps, fo.steps) and same_bytes(fr.times, fo.times)
    flags["frames"] = aligned
    thresholds = np.array(
        ref.config.class_thresholds("the comparison"), dtype=np.float64
    )
    conc, point = [], []
    for k in sorted(fr.fields):
        a, b = fr.fields[k], fo.fields.get(k)
        if b is None or not aligned:
            conc.append(math.inf)
            point.append(math.inf)
            flags["frames"] = False
            continue
        conc.append(relative(a, b))
        point.append(pointwise(a, b, POINTWISE_FLOOR * thresholds[k]))
        flags["frames"] = flags["frames"] and same_bytes(a, b)
    items.append(
        _class_field("concentration, every stored frame", conc, CONCENTRATION, reading)
    )
    items.append(_class_field("concentration, pointwise", point, POINTWISE, reading))
    sr, so = ref.sensors, other.sensors
    assert sr is not None and so is not None
    flags["sensors"] = same_bytes(sr.readings, so.readings) and same_bytes(
        sr.channels, so.channels
    )
    items.append(
        _field(
            "sensor channels, every step",
            relative(sr.channels, so.channels),
            SENSORS,
            False,
            "",
            explainable=False,
        )
    )
    return items, flags


def _frame_moves(
    ref: ClearUnits, other: ClearUnits, clear_ref: np.ndarray, clear_other: np.ndarray
) -> np.ndarray:
    """How many stored frames each unit's clear times moved.

    Parameters
    ----------
    ref, other : ClearUnits
        The two runs' units, one per channel in the same order; each unit's
        ``times`` are the frames its clear times fall on.
    clear_ref, clear_other : np.ndarray
        [units, ...] clear times, one row per unit (a unit's cells, or one
        value per unit).

    Returns
    -------
    np.ndarray
        The moves of every unit, flattened (``index_moves`` on each unit's
        frames, so a move between the last two frames is one even when the
        last frame is closer than the others); one infinity where the two
        runs hold a different number of units.
    """
    if len(ref.times) != len(other.times):
        return np.array([math.inf])
    return np.concatenate(
        [
            index_moves(
                np.asarray(clear_ref[u]),
                np.asarray(clear_other[u]),
                ref.times[u],
                other.times[u],
            ).ravel()
            for u in range(len(ref.times))
        ]
    )


def _alerts_item(ref: AlertTable, other: AlertTable) -> Item:
    """Every alert's opening and closing step, matched by sensor and channel in order."""

    def keyed(table: AlertTable) -> dict[tuple[int, int], list[tuple[float, float]]]:
        out: dict[tuple[int, int], list[tuple[float, float]]] = {}
        for i in range(len(table.step_on)):
            key = (int(table.sensor[i]), int(table.size_class[i]))
            off = table.step_off[i]
            closing = math.inf if int(off) == OPEN_STEP else float(off)
            out.setdefault(key, []).append((float(table.step_on[i]), closing))
        for value in out.values():
            value.sort()
        return out

    a, b = keyed(ref), keyed(other)
    moves: list[float] = []
    for key in sorted(set(a) | set(b)):
        xs, ys = a.get(key, []), b.get(key, [])
        for x, y in zip(xs, ys, strict=False):
            # A step's move; an alert open at the end in one run and closed in
            # the other is a move across the threshold, of infinity.
            moves.extend(moved(np.array(x), np.array(y), 1.0).tolist())
        moves.extend([math.inf] * (2 * abs(len(xs) - len(ys))))
    return _decision(
        "alerts' opening and closing steps",
        Moves.of(np.array(moves)),
        (len(ref.step_on), len(other.step_on)),
    )


def _recovery_times(record: RecoveryRecord) -> np.ndarray:
    """The clean-out's recovery times, one flat array: room, channels, sensors, means."""
    return np.concatenate(
        [
            [float(record.room_recovery_time)],
            np.asarray(record.recovery_time, dtype=np.float64).ravel(),
            np.asarray(record.sensor_time, dtype=np.float64).ravel(),
            np.asarray(record.mean_time, dtype=np.float64).ravel(),
        ]
    )


def _budget_end(b: MassBudget) -> tuple[float, float]:
    """(residual over supply, leftover over supply) of a class's budget; NaN if nothing.

    A class nothing supplied (a release of other sizes) has no ratio to read.
    """
    try:
        return float(b.relative()), float(b.leftover_relative())
    except ValueError:
        return math.nan, math.nan


def _verdict(residual: float, leftover: float) -> bool | None:
    """A class's verdict against REQ-T05: both ratios below it; None if undefined."""
    if math.isnan(residual) or math.isnan(leftover):
        return None
    return abs(residual) < REQ_T05 and abs(leftover) < REQ_T05


def _leftover_changes(
    ref: Sequence[tuple[float, float]], other: Sequence[tuple[float, float]]
) -> list[float]:
    """Each class's change of its leftover over its supply; infinity on a mismatch.

    A class undefined on both sides is a change of 0 (nothing to read); one
    defined on one side only is a change of infinity.
    """
    out = []
    for (_, a), (_, b) in zip(ref, other, strict=True):
        if math.isnan(a) and math.isnan(b):
            out.append(0.0)
        elif math.isnan(a) or math.isnan(b):
            out.append(math.inf)
        else:
            out.append(abs(b - a))
    return out


def _closure(run: Run) -> float:
    """The largest |residual| over the supply, every stored frame with a supply."""
    largest = 0.0
    for budgets in run.frames.budgets:
        for b in budgets:
            try:
                residual = abs(float(b.relative()))
            except ValueError:
                # Nothing supplied yet: nothing to close against.
                continue
            # max() skips a NaN, which would read an open budget as closed.
            largest = math.inf if math.isnan(residual) else max(largest, residual)
    return largest


def compare(ref_path: str | Path, other_path: str | Path) -> Comparison:
    """ADR-017 H's verdict on OTHER against REF, two runs of one scenario.

    Parameters
    ----------
    ref_path, other_path : str or Path
        The reference's run file and the run compared with it.

    Returns
    -------
    Comparison
        Every stop, decision, field and closure, and the bitwise flags.

    Raises
    ------
    ValueError
        When ``BAND`` holds a spread above its limit (``check_band``), before
        either file is read.
    """
    check_band()
    ref, other = Run(Path(ref_path)), Run(Path(other_path))
    stops = compare_stops(ref, other)
    flows, flow_bitwise = compare_flows(ref, other, _explained(stops))
    reading = flip_reading(ref, other)
    march, flags = compare_march(ref, other, reading)
    return Comparison(
        items=[*stops, *flows, *march],
        bitwise={"flow states": flow_bitwise, **flags},
        flips=reading.flips,
        flips_unknown=reading.unknown,
    )


def flip_reading(ref: Run, other: Run) -> FlipReading:
    """The pair's sweep counts and the effect of one flipped stop in their room and grid."""
    flips, unknown = count_flips(ref.sweeps, other.sweeps)
    effect, unmeasured = one_flip_effect(ref.config, other.config)
    return FlipReading(flips, unknown, effect, unmeasured)


# ---------------------------------------------------------------------------
# Several scenarios: the placement


def compare_placement(pairs: Mapping[str, tuple[str | Path, str | Path]]) -> list[Item]:
    """The searched layouts, their order and their units' latencies, both sides.

    Parameters
    ----------
    pairs : Mapping[str, tuple]
        Scenario name to its (reference, other) run files, all on one mesh,
        the first's configuration holding the placement section.

    Returns
    -------
    list[Item]
        Per rule: the cells of the file's four and of each searched pool, the
        layouts' order, and every unit's latency of each layout in steps.
    """
    sides = []
    for side in (0, 1):
        runs = {name: Run(Path(paths[side])) for name, paths in pairs.items()}
        sides.append(runs)
    first = next(iter(sides[0].values()))
    config, mesh = first.config, Mesh(first.config)
    spec = config.placement
    if spec is None:
        raise ValueError("the first run's configuration has no placement section")
    configs = [r.config for r in sides[0].values()]
    surfaces = tuple(m for m in spec.mount if m != MOUNT_STAND)
    pools = {
        SURFACE: candidates(mesh, configs, surfaces, spec.standoff),
        STAND: candidates(
            mesh, configs, spec.mount, spec.standoff, stand_height=spec.stand_height
        ),
        FREE: candidates(mesh, configs, (MOUNT_FREE,), spec.standoff),
    }
    sensors = tuple(sensor_cells(config, mesh))
    results = []
    for runs in sides:
        units = detection_units({name: r.arrival for name, r in runs.items()})
        per_rule = {}
        for rule in RULES:
            cells = {FILE_LAYOUT: sensors}
            for name, pool in pools.items():
                cells[name] = search(units, pool, spec.count, rule).cells
            scored = {n: given_layout(units, c) for n, c in cells.items()}
            name_of = {id(layout): n for n, layout in scored.items()}
            per_rule[rule] = {
                "cells": {n: tuple(sorted(c)) for n, c in cells.items()},
                "order": [name_of[id(layout)] for layout in rank(scored.values())],
                "per_unit": {
                    n: np.array(
                        [
                            min(units.latencies[u, j, i] for j, i in c)
                            for u in range(len(units.labels))
                        ]
                    )
                    for n, c in cells.items()
                },
            }
        results.append((units, per_rule))
    (units_r, ref_rules), (units_o, other_rules) = results
    items: list[Item] = [_same("the detection units", units_r.labels, units_o.labels)]
    for rule in RULES:
        r, o = ref_rules[rule], other_rules[rule]
        for name in r["cells"]:
            items.append(
                _same(
                    f"{rule}: the {name} layout's cells",
                    r["cells"][name],
                    o["cells"][name],
                )
            )
        items.append(_same(f"{rule}: the layouts' order", r["order"], o["order"]))
        moves: list[float] = []
        if units_r.labels != units_o.labels:
            # The units differ: no unit's latency can be read against another's.
            moves.append(math.inf)
        else:
            for name in r["cells"]:
                for u, (scenario, event, _k) in enumerate(units_r.labels):
                    # A latency is read from its own event's onset, in the step
                    # of that time: a later event's step is not the first's.
                    times = []
                    for side, per_rule_side in ((0, r), (1, o)):
                        run = sides[side][scenario]
                        e = list(run.arrival.event_names).index(event)
                        onset = float(run.arrival.onsets[e])
                        times.append(
                            np.array([per_rule_side["per_unit"][name][u] + onset])
                        )
                    moves.extend(
                        index_moves(
                            times[0],
                            times[1],
                            sides[0][scenario].step_times,
                            sides[1][scenario].step_times,
                        ).tolist()
                    )
        items.append(
            _decision(f"{rule}: the layouts' unit latencies", Moves.of(np.array(moves)))
        )
    return items


# ---------------------------------------------------------------------------
# The command line


def report(comparison: Comparison) -> list[str]:
    """The comparison's lines: the verdict, one line per item, and what is not compared.

    The last line is ``NOT_COMPARED``: each flow state's convergence record is
    left out, and the line says so and why (prompt 118, preamble c).
    """
    lines = [f"verdict: {comparison.verdict}"]
    flips = comparison.flips
    if flips is None:
        lines.append(f"  flipped stops: {comparison.flips_unknown}")
    else:
        lines.append(
            f"  flipped stops: {flips.total} class-steps over {flips.steps} steps; "
            f"per class {list(flips.differ)} (more {list(flips.more)}, fewer "
            f"{list(flips.fewer)}, largest {list(flips.largest)}; capped "
            f"{list(flips.capped_ref)} and {list(flips.capped_other)})"
        )
    for item in comparison.items:
        mark = "pass" if item.passed else "FAIL"
        detail = {k: v for k, v in item.detail.items() if k != "kind"}
        lines.append(f"  [{mark}] {item.criterion}: {item.name}: {_plain(detail)}")
    lines.append(
        "bitwise: "
        + ", ".join(
            f"{name} {'unknown' if same is None else 'yes' if same else 'no'}"
            for name, same in comparison.bitwise.items()
        )
    )
    lines.append(NOT_COMPARED)
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Compare two run files and print the verdict; 0 on PASS, 1 on FAIL.

    Parameters
    ----------
    argv : Sequence[str], optional
        The arguments; ``sys.argv[1:]`` when None.

    Returns
    -------
    int
        0 when every item passes, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path, help="the reference's run file")
    parser.add_argument("other", type=Path, help="the run compared with it")
    parser.add_argument("--json", type=Path, help="write the comparison here as JSON")
    args = parser.parse_args(argv)
    comparison = compare(args.reference, args.other)
    print("\n".join(report(comparison)))
    if args.json is not None:
        args.json.write_text(
            json.dumps(comparison.as_dict(), indent=1) + "\n", encoding="utf-8"
        )
    return 0 if comparison.verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

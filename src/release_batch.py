"""The release batch: forward runs of one release at each spot of a lattice (REQ-D01).

Prompt 112 builds the decision tools' records. For the room's normal
operation flow state, the equipment dust scenario's source (its box, its
spectrum, its onset and its duration) is moved to each spot of a lattice over
the air and run forward, all five classes, one release per run, through
``scripts/run_scenario.py`` with the flow state read from a stored run file
(``--flows-from``), so no run solves a flow. Each run's frames are read into a
record of the configured channel per unit release:

- at every candidate sensor cell (``placement.candidates`` over the mountable
  set) and at the configuration's own sensors, the first time the reading
  reaches each level of a ladder, and the reading's peak and when it came;
- for the whole room, at each level, the last time any air cell's reading was
  at or above it, and the room's peak and when it last stood there.

Transport is linear in the amount released and the supply carries no
concentration, so one record per unit release serves every release size: a
release ``s`` times the unit reaches a level ``L`` when the unit release reaches
``L / s``. The unit is the scenario's own release (its emission for its
duration). ``check_background`` refuses a room whose steady background would
break that (a boundary carrying a concentration, a discharge carrying one of
its own), and every record checks that its run's frames before the release
are zero everywhere.

Every time is read from the run file's stored frames, at or after the
release's start, and is stated in seconds from that start: it is resolved to
the frame spacing (``output_interval`` steps), not to the step. The march
records nothing finer for every cell, and recording more would need a change
to the compiled core's march (prompt 112 asks that it not be made). Levels are
compared with ``>=``.

A run is continued in segments (``--restart`` under a later ``t_end``) until
the room's highest reading per unit release, times the largest release size,
has stayed below the class limit for the hold time, or the cap is reached; a
spot that reaches the cap is flagged. Each segment's end is a fixed sequence,
so a spot's runs are the same whether or not the batch was interrupted.

The batch writes one record file per spot, whole under a temporary name and
then moved into place, so a batch killed at any point resumes from the spots
it holds: a spot without a record is run again from its start, and the
records equal an unbroken batch's. The batch file assembles them in spot
order, also written whole and moved into place. Runs write in a working
directory (the Linux file system under WSL2, CLAUDE.md); a run file is kept
only for the prompt 110 positions and removed once its record is written.

The record's contract (every dataset, its shape, dtype and unit, and the
rules its values keep) is the model's item ``CFD_Interfaces::ReleaseRecord``,
generated as ``System-model/generated/RECORDS.json``; ``write_batch`` writes
what it states.
"""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import yaml

from src.config import MOUNT_FREE, MOUNT_STAND, BoundarySpec, SimConfig
from src.decision_reference import (
    IN_NARROW_GAPS,
    ON_DOOR_LEAVES,
    ON_FLOOR_RETURNS,
    ON_MACHINE_VENTS,
    STANDS_NEAR_DOORS,
)
from src.io_manager import RunFile, required_stop
from src.mesh import SOLID, Mesh
from src.monitor import channel_sum, sensor_cells
from src.placement import STANDOFF_RTOL, candidates
from src.scenarios import flow_fingerprint

# The record files' formats: the assembled batch and one spot's.
BATCH_FORMAT = "release_record/1"
SPOT_FORMAT = "release_spot/2"
# The run file's frames group and its per-class datasets (io_manager's layout).
TRANSPORT_GROUP = "transport"
CLASS_PREFIX = "C_"
# A temporary file's suffix: written whole under it, then moved into place.
PARTIAL_SUFFIX = ".partial"
# The runner's exit statuses this batch reads (scripts/run_scenario.py).
EXIT_DONE = 0
EXIT_DEVICE_LOST = 3
# A checkpoint cadence no segment reaches, so the march checkpoints only at
# its last step, the one a later segment continues from.
LAST_STEP_ONLY = 1 << 40
# Each dataset's unit, as the model's ReleaseRecord states it (RECORDS.json),
# written as the dataset's "unit" attribute: readings are per unit release.
UNITS: dict[str, str] = {
    "levels": "m^-3",
    "spot_box": "m",
    "spot_centre": "m",
    "spot_name": "one",
    "spot_extra": "one",
    "spot_run_end": "s",
    "spot_capped": "one",
    "spot_frame_interval": "s",
    "point_cell": "one",
    "point_centre": "m",
    "point_name": "one",
    "point_configured": "one",
    "first_reach": "s",
    "peak": "m^-3",
    "peak_time": "s",
    "room_last_above": "s",
    "clean_sizes": "one",
    "room_clean_since": "s",
    "room_peak": "m^-3",
    "room_peak_time": "s",
}
# Positions on a lattice are rounded to this many decimals of a metre, so the
# lattice's arithmetic leaves no drift (every spacing named is a whole number
# of millimetres).
POSITION_DECIMALS = 6


class BatchError(RuntimeError):
    """A run the batch cannot continue past: refused, failed or not converged."""


class BackgroundError(ValueError):
    """The channel's steady background is not zero, which unit records cannot carry."""


@dataclass(frozen=True)
class BatchSpec:
    """The batch's configuration (``configs/decision/*.yaml``), validated.

    Parameters
    ----------
    path : Path
        The file it was read from.
    base : Path
        The room's configuration, its normal operation.
    scenario : Path
        The release's scenario: its one source event is the release moved.
    backend : str
        ``solver.backend`` of every run.
    spacing : float
        Metres between lattice spots, positive.
    extra_spots : tuple[tuple[float, float], ...]
        Lower-left corners of the boxes added to the lattice (prompt 110's
        positions), metres.
    channel_diameter : float
        The cumulative channel recorded: the channel of the class of this
        diameter, metres.
    lowest_floor : float
        The lowest noise floor a user may set, particles per cubic metre.
    size_range : tuple[float, float]
        The smallest and largest release size, as multiples of the unit.
    levels_per_decade : int
        The ladder's density, at least 8.
    counter : tuple[float, float, float]
        The counter's flow rate (m^3/s), sample time (s) and count: the
        default floor is count / (flow rate x sample time) (REQ-D02).
    first_end, extension, cap, hold : float
        Seconds of room time: the first segment's ``t_end``, each further
        segment's length, the longest run, and the time the room must stay
        clean before a run ends.
    output_interval : int
        Steps between stored frames, the records' time resolution.
    release_size : float
        The size each run releases, a multiple of the unit; records are
        divided by it.
    tolerance : float
        Backtracking's default timing tolerance, seconds (stored for the page).
    device_retries : int
        Fresh starts of a spot after the device's error 719 (exit 3).
    overrides : Mapping[str, object]
        Sections merged into every run's scenario file (a test's grid).
    """

    path: Path
    base: Path
    scenario: Path
    backend: str
    spacing: float
    extra_spots: tuple[tuple[float, float], ...]
    channel_diameter: float
    lowest_floor: float
    size_range: tuple[float, float]
    levels_per_decade: int
    counter: tuple[float, float, float]
    first_end: float
    extension: float
    cap: float
    hold: float
    output_interval: int
    release_size: float
    tolerance: float
    device_retries: int
    overrides: Mapping[str, object] = field(default_factory=dict)

    @property
    def default_floor(self) -> float:
        """REQ-D02's default floor: the count in one sample, particles per cubic metre."""
        flow, sample, count = self.counter
        return count / (flow * sample)

    @property
    def sha256(self) -> str:
        """The configuration file's hash, which every record carries."""
        return file_sha256(self.path)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes, line endings normalised to LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _positive(section: Mapping[str, object], key: str, where: str) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{where}.{key} must be a number, got {value!r}")
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{where}.{key} must be positive and finite, got {value}")
    return value


def _count(section: Mapping[str, object], key: str, where: str, least: int) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where}.{key} must be an int, got {value!r}")
    if value < least:
        raise ValueError(f"{where}.{key} must be at least {least}, got {value}")
    return value


def _mapping(section: Mapping[str, object], key: str, where: str) -> Mapping:
    value = section.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"{where}.{key} must be a mapping, got {value!r}")
    return value


def load_spec(path: str | os.PathLike[str]) -> BatchSpec:
    """Read and check a batch configuration.

    Parameters
    ----------
    path : str or Path
        A ``configs/decision/`` file; its ``base`` and ``scenario`` are
        relative to it.

    Returns
    -------
    BatchSpec

    Raises
    ------
    TypeError, ValueError
        On a missing key, a wrong type or a value out of range.
    """
    path = Path(path)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, Mapping) or not isinstance(
        document.get("batch"), Mapping
    ):
        raise ValueError(f"{path}: no batch section")
    batch = document["batch"]
    for key in ("base", "scenario", "backend"):
        if not isinstance(batch.get(key), str) or not batch[key]:
            raise TypeError(f"batch.{key} must be a non-empty string")
    extras = batch.get("extra_spots", [])
    if not isinstance(extras, list):
        raise TypeError("batch.extra_spots must be a list of [x, y]")
    corners = []
    for i, corner in enumerate(extras):
        if (
            not isinstance(corner, list)
            or len(corner) != 2
            or any(
                isinstance(c, bool) or not isinstance(c, int | float) for c in corner
            )
        ):
            raise TypeError(f"batch.extra_spots[{i}] must be [x, y] in metres")
        corners.append((float(corner[0]), float(corner[1])))
    ladder = _mapping(batch, "ladder", "batch")
    sizes = ladder.get("sizes")
    if not isinstance(sizes, list) or len(sizes) != 2:
        raise TypeError("batch.ladder.sizes must be [smallest, largest]")
    smallest = _positive({"s": sizes[0]}, "s", "batch.ladder.sizes[0]")
    largest = _positive({"s": sizes[1]}, "s", "batch.ladder.sizes[1]")
    if not smallest < largest:
        raise ValueError(
            "batch.ladder.sizes must be [smallest, largest], smallest first"
        )
    counter = _mapping(batch, "counter", "batch")
    run = _mapping(batch, "run", "batch")
    spec = BatchSpec(
        path=path,
        base=(path.parent / batch["base"]).resolve(),
        scenario=(path.parent / batch["scenario"]).resolve(),
        backend=batch["backend"],
        spacing=_positive(batch, "spacing", "batch"),
        extra_spots=tuple(corners),
        channel_diameter=_positive(batch, "channel_diameter", "batch"),
        lowest_floor=_positive(ladder, "lowest_floor", "batch.ladder"),
        size_range=(smallest, largest),
        levels_per_decade=_count(ladder, "levels_per_decade", "batch.ladder", 8),
        counter=(
            _positive(counter, "flow_rate", "batch.counter"),
            _positive(counter, "sample_time", "batch.counter"),
            _positive(counter, "count", "batch.counter"),
        ),
        first_end=_positive(run, "first_end", "batch.run"),
        extension=_positive(run, "extension", "batch.run"),
        cap=_positive(run, "cap", "batch.run"),
        hold=_positive(run, "hold", "batch.run"),
        output_interval=_count(run, "output_interval", "batch.run", 1),
        release_size=_positive(run, "release_size", "batch.run"),
        tolerance=_positive(
            _mapping(batch, "backtracking", "batch"), "tolerance", "batch.backtracking"
        ),
        device_retries=_count(batch, "device_retries", "batch", 0),
        overrides=dict(batch.get("overrides") or {}),
    )
    if spec.cap < spec.first_end:
        raise ValueError("batch.run.cap must be at least batch.run.first_end")
    for name in (spec.base, spec.scenario):
        if not name.is_file():
            raise ValueError(f"{name} is not a file")
    return spec


def with_spacing(spec: BatchSpec, spacing: float) -> BatchSpec:
    """The same batch at another lattice spacing (the gate's projection)."""
    return BatchSpec(**{**spec.__dict__, "spacing": float(spacing)})


def _merged(base: Mapping, changes: Mapping) -> dict:
    """``base`` with ``changes`` merged in, mapping into mapping."""
    out = dict(base)
    for key, value in changes.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _merged(out[key], value)
        else:
            out[key] = value
    return out


def room_config(spec: BatchSpec) -> SimConfig:
    """The room's normal operation configuration, with the batch's overrides."""
    mapping = yaml.safe_load(spec.base.read_text(encoding="utf-8"))
    changes = {k: v for k, v in spec.overrides.items() if k not in ("scenario",)}
    return SimConfig.from_dict(_merged(mapping, changes))


def check_background(config: SimConfig) -> None:
    """Refuse a room whose channel would not rest at zero without the release.

    The decision tools scale one record per unit release by the release's
    size (REQ-D02 to REQ-D06), which holds only when the room's steady
    background is zero everywhere: every inlet's supply clean and no
    discharge carrying a concentration of its own. A recirculating discharge
    carries what its intake draws, which is linear in the field and zero
    while the field is zero, so it is allowed.

    Raises
    ------
    BackgroundError
        Naming the boundary that carries a concentration.
    """
    for name, boundary in config.boundaries.items():
        if boundary.concentration is not None and any(
            value != 0.0 for value in boundary.concentration
        ):
            raise BackgroundError(
                f"boundary {name} carries the concentration {boundary.concentration}: "
                "the room's background is not zero, and a unit release cannot be "
                "scaled by its size"
            )


def clean_sizes(spec: BatchSpec) -> np.ndarray:
    """The release sizes each spot's clean time is recorded at, ascending (prompt 121).

    From the smallest size to the largest, ``levels_per_decade`` to a decade,
    both ends included: S_k = S_0 10^(k / n). With the product's range, 0.01
    to 100 units at eight a decade, every whole decade is among them, the
    page's default of one unit and the two ends included.

    Returns
    -------
    np.ndarray
        [sizes] float64, units of the scenario's release.
    """
    low, high = spec.size_range
    n = spec.levels_per_decade
    count = round(n * math.log10(high / low)) + 1
    sizes = low * 10.0 ** (np.arange(count) / n)
    # The ends exactly as configured, not as the power rounds them.
    sizes[0], sizes[-1] = low, high
    return sizes


def ladder(spec: BatchSpec, class_limit: float) -> np.ndarray:
    """The levels a record reads, per unit release, ascending.

    From the lowest floor over the largest size to the class limit over the
    smallest, ``levels_per_decade`` to a decade: L_k = L_0 10^(k / n) for k
    from 0 until a level reaches the top.

    Returns
    -------
    np.ndarray
        [levels] float64, particles per cubic metre per unit release.
    """
    low = spec.lowest_floor / spec.size_range[1]
    high = class_limit / spec.size_range[0]
    n = spec.levels_per_decade
    count = math.ceil(n * math.log10(high / low) - 1e-9) + 1
    return low * 10.0 ** (np.arange(count) / n)


@dataclass(frozen=True)
class Spots:
    """The release spots: each a box of the scenario's source size.

    Parameters
    ----------
    names : tuple[str, ...]
        ``dust_x<cm>_y<cm>`` from the box's lower-left corner.
    boxes : np.ndarray
        [spots, 4] float64, metres: x_start, x_end, y_start, y_end.
    extra : np.ndarray
        [spots] bool: one of the batch's extra spots (prompt 110's positions).
    """

    names: tuple[str, ...]
    boxes: np.ndarray
    extra: np.ndarray

    @property
    def centres(self) -> np.ndarray:
        """[spots, 2] float64, metres: each box's centre."""
        return np.stack(
            [
                (self.boxes[:, 0] + self.boxes[:, 1]) / 2.0,
                (self.boxes[:, 2] + self.boxes[:, 3]) / 2.0,
            ],
            axis=1,
        )


def spot_name(x: float, y: float) -> str:
    """A spot's name from its box's lower-left corner, as prompt 110 named them."""
    return f"dust_x{round(x * 100):03d}_y{round(y * 100):03d}"


def source_box(spec: BatchSpec) -> tuple[float, float, str, Mapping]:
    """The scenario's source: its width, its height, its event's name and the event."""
    mapping = yaml.safe_load(spec.scenario.read_text(encoding="utf-8"))
    events = [e for e in mapping["scenario"]["events"] if "source" in e]
    if len(events) != 1 or len(mapping["scenario"]["events"]) != 1:
        raise ValueError(
            f"{spec.scenario}: the release scenario holds one source event"
        )
    (event,) = events
    box = event["source"]
    return (
        float(box["x_end"]) - float(box["x_start"]),
        float(box["y_end"]) - float(box["y_start"]),
        str(event["name"]),
        event,
    )


def footprint(mesh: Mesh, box: Sequence[float]) -> np.ndarray:
    """[ny, nx] bool: the cells whose centres lie in the box, edges included.

    The cells a source over the box is spread on (``ScenarioManager``), SOLID
    ones included, which the scenario would leave out and this does not.
    """
    in_x = (box[0] <= mesh.xc) & (mesh.xc <= box[1])
    in_y = (box[2] <= mesh.yc) & (mesh.yc <= box[3])
    return np.outer(in_y, in_x)


def release_spots(spec: BatchSpec, config: SimConfig, mesh: Mesh) -> Spots:
    """The lattice's spots over the air, and the extra spots, ordered by (y, x).

    Lower-left corners at whole multiples of the spacing from the room's
    corner, boxes of the source's size inside the room. A spot is left out
    when its box holds no cell centre, or meets a SOLID cell, or a cell the
    openings exclude (``placement.candidates``' free set: within the
    standoff of an inlet or outlet face). Each extra spot must pass the same
    rule, and one on the lattice is marked extra rather than added twice.

    Raises
    ------
    ValueError
        If an extra spot is left out by the rule.
    """
    width, height, _, _ = source_box(spec)
    placement = config.placement
    assert placement is not None
    free = np.zeros(mesh.cell_type.shape, dtype=bool)
    cells = candidates(mesh, config, [MOUNT_FREE], placement.standoff)
    free[cells[:, 0], cells[:, 1]] = True
    room_x, room_y = float(mesh.x[-1]), float(mesh.y[-1])

    def allowed(x: float, y: float) -> bool:
        box = (x, x + width, y, y + height)
        cover = footprint(mesh, box)
        if not cover.any() or (mesh.cell_type[cover] == SOLID).any():
            return False
        return bool(free[cover].all())

    corners: dict[tuple[float, float], bool] = {}
    i = 0
    while (x := round(i * spec.spacing, POSITION_DECIMALS)) + width <= room_x + 1e-9:
        j = 0
        while (
            y := round(j * spec.spacing, POSITION_DECIMALS)
        ) + height <= room_y + 1e-9:
            if allowed(x, y):
                corners[(x, y)] = False
            j += 1
        i += 1
    for x, y in spec.extra_spots:
        key = (round(x, POSITION_DECIMALS), round(y, POSITION_DECIMALS))
        if not allowed(*key):
            raise ValueError(
                f"the extra spot at ({x}, {y}) meets a SOLID cell or an opening's "
                "exclusion"
            )
        corners[key] = True
    ordered = sorted(corners, key=lambda c: (c[1], c[0]))
    names = tuple(spot_name(x, y) for x, y in ordered)
    if len(set(names)) != len(names):
        raise ValueError("two spots share a name: the spacing is below a centimetre")
    boxes = np.array([(x, x + width, y, y + height) for x, y in ordered], dtype=float)
    extra = np.array([corners[c] for c in ordered], dtype=bool)
    return Spots(names, boxes.reshape(-1, 4), extra)


@dataclass(frozen=True)
class Points:
    """Where a record reads: the candidate sensor cells, then the configured sensors.

    Parameters
    ----------
    cells : np.ndarray
        [points, 2] int64, (j, i).
    names : tuple[str, ...]
        A configured sensor's name, empty for a candidate.
    configured : np.ndarray
        [points] bool.
    centres : np.ndarray
        [points, 2] float64, metres: the cell's centre.
    """

    cells: np.ndarray
    names: tuple[str, ...]
    configured: np.ndarray
    centres: np.ndarray


def record_points(config: SimConfig, mesh: Mesh) -> Points:
    """``placement.candidates`` over the placement section's mountable set, then the sensors.

    The candidates come from the room alone, with no release box excluded: a
    release may happen anywhere, and a sensor in a release's box reads it.
    """
    placement = config.placement
    assert placement is not None
    found = candidates(
        mesh,
        config,
        placement.mount,
        placement.standoff,
        stand_height=placement.stand_height,
    )
    sensors = np.array(sensor_cells(config, mesh), dtype=np.int64).reshape(-1, 2)
    cells = np.concatenate([found, sensors]).astype(np.int64)
    names = ("",) * len(found) + tuple(s.name for s in config.sensors)
    configured = np.concatenate(
        [np.zeros(len(found), dtype=bool), np.ones(len(sensors), dtype=bool)]
    )
    centres = np.stack([mesh.xc[cells[:, 1]], mesh.yc[cells[:, 0]]], axis=1)
    return Points(cells, names, configured, centres)


def stand_only(config: SimConfig, mesh: Mesh, cells: np.ndarray) -> np.ndarray:
    """[points] bool: the cells a sensor could be placed at only on a stand.

    A cell among the placement section's stand candidates and among none of
    its other surfaces' (walls, ceiling, furniture tops and sides), each
    found by ``placement.candidates`` over that surface alone with the
    section's standoff and stand heights.

    Parameters
    ----------
    config : SimConfig
        With a placement section.
    mesh : Mesh
    cells : np.ndarray
        [points, 2] int, (j, i).
    """
    placement = config.placement
    assert placement is not None

    def found(names: list[str]) -> set[tuple[int, int]]:
        if not names:
            return set()
        hits = candidates(
            mesh,
            config,
            names,
            placement.standoff,
            stand_height=placement.stand_height,
        )
        return {(int(j), int(i)) for j, i in hits}

    stands = found([MOUNT_STAND] if MOUNT_STAND in placement.mount else [])
    others = found([name for name in placement.mount if name != MOUNT_STAND])
    return np.array(
        [(int(j), int(i)) in stands - others for j, i in cells], dtype=bool
    ).reshape(len(cells))


def _gap_cells(solid: np.ndarray, faces: np.ndarray, narrowest: float) -> np.ndarray:
    """[lines, cells] bool: each line's runs of air between two walls narrower than ``narrowest``.

    ``solid`` is [lines, cells] along one direction, ``faces`` the cells'
    face coordinates along it ([cells + 1]). A run is bounded by a SOLID cell
    or the domain's edge at each end; its width is the distance between its
    outer faces, compared within a nanometre so a run exactly at the bound
    is kept.
    """
    out = np.zeros(solid.shape, dtype=bool)
    for line in range(solid.shape[0]):
        start = None
        for cell in range(solid.shape[1] + 1):
            air = cell < solid.shape[1] and not solid[line, cell]
            if air and start is None:
                start = cell
            elif not air and start is not None:
                if faces[cell] - faces[start] < narrowest - 1e-9:
                    out[line, start:cell] = True
                start = None
    return out


def _stand_to_door(
    x: np.ndarray,
    y: np.ndarray,
    door: BoundarySpec,
    width: float,
    height: float,
    floor: float,
) -> np.ndarray:
    """[points] metres: how close a stand from the floor to (x, y) comes to a door's leaf.

    The stand is the vertical segment from the floor, ``floor``, up to the
    point; the leaf is the segment of the door's span on its edge. Both are
    straight lines along the axes, so the nearest distance is the gap across
    and the gap along, each zero where the two overlap, put together by
    Pythagoras.
    """
    if door.location in ("left", "right"):
        across = x if door.location == "left" else width - x
        # The stand spans [floor, y] in height; the leaf [y_start, y_end].
        along = np.maximum(0.0, np.maximum(door.y_start - y, floor - door.y_end))
    else:
        along = np.maximum(0.0, np.maximum(door.x_start - x, x - door.x_end))
        across = (
            np.zeros_like(y)
            if door.location == "bottom"
            else np.maximum(0.0, height - y)
        )
    return np.hypot(across, along)


def _on_vents(
    config: SimConfig, x: np.ndarray, y: np.ndarray, standoff: float
) -> np.ndarray:
    """[points] bool: the points within ``standoff`` metres of a machine's vent.

    A vent is a segment on an obstacle's face, which the configuration allows
    to blow in or draw out but not to be a wall; it lies on the face's line,
    over its own span, and the distance is to the nearest point of it. The
    tolerance is the placement's own: a cell centre may sit exactly one
    standoff from a face.
    """
    obstacles = {o.name: o for o in config.obstacles}
    on = np.zeros(x.shape, dtype=bool)
    for segment in config.boundaries.values():
        if segment.location != "obstacle":
            continue
        box = obstacles[segment.obstacle]
        if segment.face in ("left", "right"):
            face = box.x_start if segment.face == "left" else box.x_end
            across, along = x - face, y
            low, high = segment.y_start, segment.y_end
        else:
            face = box.y_start if segment.face == "bottom" else box.y_end
            across, along = y - face, x
            low, high = segment.x_start, segment.x_end
        beyond = np.maximum(0.0, np.maximum(low - along, along - high))
        on |= np.hypot(across, beyond) <= standoff * (1.0 + STANDOFF_RTOL)
    return on


def candidate_exclusions(
    config: SimConfig,
    mesh: Mesh,
    cells: np.ndarray,
    door_segments: Sequence[str],
    narrowest: float,
    door_clearance: float,
) -> dict[str, np.ndarray]:
    """The candidate rules that read the room's geometry, a [points] bool mask each (AUD-09).

    Prompt 120: a stand cannot stand on a floor return's grille (a point
    only a stand can hold whose centre lies over a floor opening's span, the
    opening a bottom segment that is not a wall); a door stays a door in
    normal operation (a point within the placement's standoff of a named
    door segment's leaf, along its span); no one can reach into a gap
    narrower than ``narrowest`` to install or service a sensor (a point in a
    run of air cells, along a row or a column, bounded at both ends by a
    SOLID cell or the domain's edge and narrower than that, or a point only
    a stand holds whose stand stands in such a gap: some cell below it in
    its column is in one). Prompt 121 (Alex, 2026-12-19): no stand within
    ``door_clearance`` of a door, for the door's swing and a clear exit path
    (a point only a stand holds whose stand, from the floor to the point,
    comes within that distance of a named door segment's leaf,
    ``_stand_to_door``). Prompt 124: no sensor on a machine's vent (a point
    within the placement's standoff of an obstacle's opening, ``_on_vents``);
    the mounting search already leaves these out of a room's own candidates
    (``placement.candidates``), so in those the rule leaves out nothing more;
    it is stated for points that come from elsewhere. The names are
    ``decision_reference``'s rules; the height rule is the reference's own.

    Parameters
    ----------
    config : SimConfig
        The room's normal operation, with a placement section.
    mesh : Mesh
    cells : np.ndarray
        [points, 2] int, (j, i).
    door_segments : Sequence[str]
        Boundary segments that are doors.
    narrowest : float
        Metres.
    door_clearance : float
        Metres.

    Raises
    ------
    ValueError
        If a door segment is not one of the configuration's boundaries.
    """
    placement = config.placement
    assert placement is not None
    j, i = cells[:, 0], cells[:, 1]
    x, y = mesh.xc[i], mesh.yc[j]
    stands = stand_only(config, mesh, cells)
    returns = np.zeros(len(cells), dtype=bool)
    doors = np.zeros(len(cells), dtype=bool)
    near_doors = np.zeros(len(cells), dtype=bool)
    width, height = float(mesh.x[-1]), float(mesh.y[-1])
    for segment in config.boundaries.values():
        if segment.location == "bottom" and segment.type != "wall":
            returns |= stands & (segment.x_start <= x) & (x <= segment.x_end)
    for name in door_segments:
        if name not in config.boundaries:
            raise ValueError(f"the door segment {name!r} is not a boundary of the room")
        segment = config.boundaries[name]
        across, along, low, high = {
            "left": (x, y, segment.y_start, segment.y_end),
            "right": (width - x, y, segment.y_start, segment.y_end),
            "bottom": (y, x, segment.x_start, segment.x_end),
            "top": (height - y, x, segment.x_start, segment.x_end),
        }[segment.location]
        doors |= (across <= placement.standoff) & (low <= along) & (along <= high)
        reach = _stand_to_door(x, y, segment, width, height, float(mesh.y[0]))
        near_doors |= stands & (reach <= door_clearance)
    solid = mesh.cell_type == SOLID
    gaps = (
        _gap_cells(solid, mesh.x, narrowest) | _gap_cells(solid.T, mesh.y, narrowest).T
    )
    # Row 0 is the floor's: a cell with a gap cell at or below it in its column.
    footed = np.logical_or.accumulate(gaps, axis=0)
    return {
        ON_FLOOR_RETURNS: returns,
        ON_DOOR_LEAVES: doors,
        IN_NARROW_GAPS: gaps[j, i] | (stands & footed[j, i]),
        STANDS_NEAR_DOORS: near_doors,
        ON_MACHINE_VENTS: _on_vents(config, x, y, placement.standoff),
    }


def channel_of(
    config: SimConfig, diameter: float
) -> tuple[int, tuple[int, ...], float]:
    """The cumulative channel of a diameter: its index, its classes and its limit.

    Returns
    -------
    tuple
        The channel's index, the classes it sums in their order
        (``SimConfig.channel_classes``) and its class's threshold, the class
        limit, particles per cubic metre.
    """
    sizes = [float(s) for s in config.particle_sizes]
    matches = [
        k for k, s in enumerate(sizes) if math.isclose(s, diameter, rel_tol=1e-9)
    ]
    if len(matches) != 1:
        raise ValueError(f"no class of diameter {diameter} m among {sizes}")
    (k,) = matches
    limit = config.class_thresholds("the release batch's channel")[k]
    return k, tuple(config.channel_classes()[k]), float(limit)


def segment_ends(spec: BatchSpec) -> tuple[float, ...]:
    """Every ``t_end`` a spot's runs may reach, in order: the first, then each extension."""
    ends = [spec.first_end]
    while ends[-1] < spec.cap:
        ends.append(min(spec.cap, round(ends[-1] + spec.extension, POSITION_DECIMALS)))
    return tuple(ends)


def spot_scenario(spec: BatchSpec, spots: Spots, index: int, t_end: float) -> dict:
    """The scenario mapping of one spot's run up to ``t_end``.

    The release scenario with its event renamed to the spot, its box moved,
    its emission times the run's size, its base made absolute, ``t_end``,
    the frame cadence, a checkpoint at the last step only, the backend and
    the batch's overrides.
    """
    mapping = yaml.safe_load(spec.scenario.read_text(encoding="utf-8"))
    mapping["scenario"]["base"] = str(spec.base)
    (event,) = mapping["scenario"]["events"]
    event["name"] = spots.names[index]
    x0, x1, y0, y1 = (float(v) for v in spots.boxes[index])
    source = event["source"]
    source["x_start"], source["x_end"] = (
        round(x0, POSITION_DECIMALS),
        round(x1, POSITION_DECIMALS),
    )
    source["y_start"], source["y_end"] = (
        round(y0, POSITION_DECIMALS),
        round(y1, POSITION_DECIMALS),
    )
    if spec.release_size != 1.0:
        source["emission"] = [float(e) * spec.release_size for e in source["emission"]]
    solver = mapping.setdefault("solver", {})
    solver["t_end"] = float(t_end)
    solver["output_interval"] = spec.output_interval
    solver["checkpoint_interval"] = LAST_STEP_ONLY
    solver["backend"] = spec.backend
    return _merged(mapping, spec.overrides)


@dataclass(frozen=True)
class SpotRecord:
    """One spot's record per unit release, read from its run's frames.

    Times are seconds from the release's start; levels are the batch's
    ladder. ``first_reach`` is +inf where the reading never reached the
    level; ``room_last_above`` is -inf where no air cell was ever at or above
    it.

    Parameters
    ----------
    first_reach : np.ndarray
        [points, levels] float64.
    peak, peak_time : np.ndarray
        [points] float64: the highest reading per unit release and the first
        frame time it was read at (+inf for a reading that stayed at zero).
    room_last_above : np.ndarray
        [levels] float64.
    room_clean_since : np.ndarray
        [sizes] float64: for each of ``clean_sizes``, when the room is clean
        after a release of that size, read directly from the frames
        (``clean_since`` at the class limit over the size, prompt 121), so no
        clean time at a recorded size is interpolated between ladder levels.
    room_peak, room_peak_time : float
        The room's highest reading per unit release, and the last frame time
        it stood there.
    run_end : float
        The last frame's time.
    frame_interval : float
        The median spacing of the frames read, seconds.
    capped : bool
        The run reached the cap without the room holding clean.
    segments : tuple[float, ...]
        The ``t_end`` of each run that made the run file.
    """

    first_reach: np.ndarray
    peak: np.ndarray
    peak_time: np.ndarray
    room_last_above: np.ndarray
    room_clean_since: np.ndarray
    room_peak: float
    room_peak_time: float
    run_end: float
    frame_interval: float
    capped: bool
    segments: tuple[float, ...]


@dataclass(frozen=True)
class FrameSeries:
    """A run's channel per unit release at the frames from the release's start.

    Parameters
    ----------
    times : np.ndarray
        [frames] float64, seconds from the release's start.
    readings : np.ndarray
        [frames, points] float64 at the record's points.
    room : np.ndarray
        [frames] float64: the highest over the air cells.
    """

    times: np.ndarray
    readings: np.ndarray
    room: np.ndarray


def frame_series(
    run_path: Path,
    points: Points,
    live: np.ndarray,
    classes: Sequence[int],
    onset: float,
    size: float,
) -> FrameSeries:
    """Read a run file's frames into the channel at the points and over the room.

    Raises
    ------
    BackgroundError
        If any frame before the release's start holds a non-zero channel
        reading in an air cell: the background is not zero.
    """
    with h5py.File(run_path, "r") as run_file:
        group = run_file[TRANSPORT_GROUP]
        times = group["times"][()]
        fields = {k: group[f"{CLASS_PREFIX}{k}"][()] for k in classes}
    channel = channel_sum(fields, classes)
    before = times < onset
    if before.any() and np.any(channel[before][:, live] != 0.0):
        raise BackgroundError(
            f"{run_path}: the channel is not zero before the release starts"
        )
    after = ~before
    channel = channel[after] / size
    readings = channel[:, points.cells[:, 0], points.cells[:, 1]]
    room = channel[:, live].max(axis=1)
    return FrameSeries(times[after] - onset, readings, room)


def spot_record(
    series: FrameSeries,
    levels: np.ndarray,
    clean_levels: np.ndarray,
    capped: bool,
    segments: tuple[float, ...],
) -> SpotRecord:
    """A spot's record from its frame series (``frame_series``).

    ``clean_levels`` are the class limit over each of ``clean_sizes``,
    particles per cubic metre per unit release.
    """
    times, readings, room = series.times, series.readings, series.room
    running = np.maximum.accumulate(readings, axis=0)
    first = np.full((readings.shape[1], levels.size), np.inf)
    for index, level in enumerate(levels):
        hit = running >= level
        reached = hit.any(axis=0)
        first[reached, index] = times[hit.argmax(axis=0)[reached]]
    peak = readings.max(axis=0)
    peak_time = np.where(peak > 0.0, times[readings.argmax(axis=0)], np.inf)
    last = np.full(levels.size, -np.inf)
    for index, level in enumerate(levels):
        above = np.nonzero(room >= level)[0]
        if above.size:
            last[index] = times[above[-1]]
    room_peak = float(room.max())
    at_peak = np.nonzero(room == room_peak)[0]
    room_peak_time = float(times[at_peak[-1]]) if room_peak > 0.0 else -np.inf
    spacing = float(np.median(np.diff(times))) if times.size > 1 else 0.0
    return SpotRecord(
        first_reach=first,
        peak=peak,
        peak_time=peak_time,
        room_last_above=last,
        room_clean_since=np.array(
            [clean_since(series, float(level)) for level in clean_levels]
        ),
        room_peak=room_peak,
        room_peak_time=room_peak_time,
        run_end=float(times[-1]),
        frame_interval=spacing,
        capped=capped,
        segments=segments,
    )


def clean_since(series: FrameSeries, level: float) -> float:
    """When every air cell is below ``level`` for good: the clean time's one definition.

    The first frame after the last one at or above the level, seconds from
    the release's start; 0, the release's start, when no frame was; inf when
    the last frame is (prompt 120, AUD-02: the reference's ``clean_times``
    and the page read the same frame).
    """
    times, room = series.times, series.room
    above = np.nonzero(room >= level)[0]
    if not above.size:
        return 0.0
    if above[-1] == times.size - 1:
        return math.inf
    return float(times[above[-1] + 1])


def held_clean(series: FrameSeries, level: float, hold: float) -> bool:
    """Whether every air cell has stayed below ``level`` for ``hold`` by the last frame.

    Clean from ``clean_since``; held when the last frame is at least ``hold``
    after that.
    """
    return bool(series.times[-1] - clean_since(series, level) >= hold)


# A function that runs scripts/run_scenario.py: the arguments after the script
# and the file its output is appended to; returns the exit status. The tests
# hand in one that can be killed.
Runner = Callable[[list[str], Path], int]


def script_runner(arguments: list[str], log: Path) -> int:
    """Run ``scripts/run_scenario.py`` in a process of its own; its exit status.

    Its output and errors are appended to ``log``.
    """
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_scenario.py"
    with log.open("a", encoding="utf-8") as sink:
        return subprocess.run(
            [sys.executable, str(script), *arguments],
            stdout=sink,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


@dataclass(frozen=True)
class BatchSetup:
    """What every spot shares, worked out once.

    Parameters
    ----------
    spec : BatchSpec
    config : SimConfig
        The room's normal operation.
    mesh : Mesh
    spots : Spots
    points : Points
    levels : np.ndarray
    channel : int
        The channel's index.
    classes : tuple[int, ...]
        The classes it sums, in order.
    class_limit : float
        Particles per cubic metre.
    onset, duration : float
        The release's start and length, seconds.
    emission : tuple[float, ...]
        The unit release's emission per class, particles per second per metre
        of depth.
    fingerprint : str
        The flow state's (``scenarios.flow_fingerprint``).
    """

    spec: BatchSpec
    config: SimConfig
    mesh: Mesh
    spots: Spots
    points: Points
    levels: np.ndarray
    channel: int
    classes: tuple[int, ...]
    class_limit: float
    onset: float
    duration: float
    emission: tuple[float, ...]
    fingerprint: str

    @property
    def live(self) -> np.ndarray:
        """[ny, nx] bool, the air cells."""
        return self.mesh.cell_type != SOLID

    @property
    def key(self) -> str:
        """What a spot's record must have been made under: the configuration, the ladder, the points."""
        digest = hashlib.sha256()
        digest.update(self.spec.sha256.encode())
        digest.update(file_sha256(self.spec.base).encode())
        digest.update(file_sha256(self.spec.scenario).encode())
        digest.update(self.levels.tobytes())
        digest.update(self.clean_sizes.tobytes())
        digest.update(self.points.cells.tobytes())
        return digest.hexdigest()

    @property
    def clean_sizes(self) -> np.ndarray:
        """The sizes each spot's clean time is recorded at (``clean_sizes``)."""
        return clean_sizes(self.spec)


def setup(spec: BatchSpec) -> BatchSetup:
    """Check the background and work out the spots, the points, the ladder and the channel.

    Raises
    ------
    BackgroundError
        If the room's steady background is not zero (``check_background``).
    """
    config = room_config(spec)
    check_background(config)
    mesh = Mesh(config)
    channel, classes, limit = channel_of(config, spec.channel_diameter)
    _, _, _, event = source_box(spec)
    return BatchSetup(
        spec=spec,
        config=config,
        mesh=mesh,
        spots=release_spots(spec, config, mesh),
        points=record_points(config, mesh),
        levels=ladder(spec, limit),
        channel=channel,
        classes=classes,
        class_limit=limit,
        onset=float(event["start"]),
        duration=float(event["duration"]),
        emission=tuple(float(e) for e in event["source"]["emission"]),
        fingerprint=flow_fingerprint(config),
    )


def _write_whole(path: Path, write: Callable[[h5py.File], None]) -> None:
    """Write an HDF5 file under a temporary name and move it over ``path``."""
    partial = path.with_name(path.name + PARTIAL_SUFFIX)
    partial.unlink(missing_ok=True)
    with h5py.File(partial, "w") as handle:
        write(handle)
    os.replace(partial, path)


def write_spot(path: Path, record: SpotRecord, name: str, key: str) -> None:
    """Write one spot's record file whole, then move it into place."""

    def write(handle: h5py.File) -> None:
        handle.attrs["format"] = SPOT_FORMAT
        handle.attrs["name"] = name
        handle.attrs["key"] = key
        handle.attrs["room_peak"] = record.room_peak
        handle.attrs["room_peak_time"] = record.room_peak_time
        handle.attrs["run_end"] = record.run_end
        handle.attrs["frame_interval"] = record.frame_interval
        handle.attrs["capped"] = record.capped
        handle["segments"] = np.array(record.segments, dtype=np.float64)
        handle["first_reach"] = record.first_reach
        handle["peak"] = record.peak
        handle["peak_time"] = record.peak_time
        handle["room_last_above"] = record.room_last_above
        handle["room_clean_since"] = record.room_clean_since

    _write_whole(path, write)


def read_spot(path: Path, key: str) -> SpotRecord:
    """Read a spot's record file, refusing one made under another configuration."""
    with h5py.File(path, "r") as handle:
        if handle.attrs.get("format") != SPOT_FORMAT:
            raise ValueError(f"{path} is not a spot record")
        if handle.attrs.get("key") != key:
            raise ValueError(
                f"{path} was made under another configuration, ladder or set of "
                "points; remove the working directory's records to start again"
            )
        return SpotRecord(
            first_reach=handle["first_reach"][()],
            peak=handle["peak"][()],
            peak_time=handle["peak_time"][()],
            room_last_above=handle["room_last_above"][()],
            room_clean_since=handle["room_clean_since"][()],
            room_peak=float(handle.attrs["room_peak"]),
            room_peak_time=float(handle.attrs["room_peak_time"]),
            run_end=float(handle.attrs["run_end"]),
            frame_interval=float(handle.attrs["frame_interval"]),
            capped=bool(handle.attrs["capped"]),
            segments=tuple(float(s) for s in handle["segments"][()]),
        )


@dataclass
class Workspace:
    """Where a batch's files are: the working directory and its parts.

    Parameters
    ----------
    root : Path
        The working directory (the Linux file system under WSL2).
    """

    root: Path

    @property
    def records(self) -> Path:
        """One record file per finished spot."""
        return self.root / "records"

    @property
    def runs(self) -> Path:
        """The run in progress, and the scenario files."""
        return self.root / "runs"

    @property
    def kept(self) -> Path:
        """The run files kept: the extra spots'."""
        return self.root / "kept"

    @property
    def log(self) -> Path:
        """One line of JSON per spot run: its wall time, segments and attempts."""
        return self.root / "spots.jsonl"

    def record(self, name: str) -> Path:
        """A spot's record file."""
        return self.records / f"{name}.h5"

    def make(self) -> None:
        """Create the directories."""
        for directory in (self.records, self.runs, self.kept):
            directory.mkdir(parents=True, exist_ok=True)


def run_spot(
    done: BatchSetup,
    index: int,
    flows_from: Path,
    space: Workspace,
    runner: Runner = script_runner,
) -> SpotRecord:
    """Run one spot's release in segments and read its record.

    The first run goes to ``first_end`` on the stored flow state; while the
    room has not held below the class limit over the largest size for the
    hold, the run is continued (``--restart``) to the next segment's end,
    until the cap. A device's error 719 (exit 3) starts the spot afresh, at
    most ``device_retries`` times.

    Raises
    ------
    BatchError
        On any other exit status.
    """
    spec = done.spec
    name = done.spots.names[index]
    scenario_path = space.runs / f"{name}.yaml"
    run_path = space.runs / f"{name}.h5"
    log = space.runs / f"{name}.log"
    clean_level = done.class_limit / spec.size_range[1]
    started = time.perf_counter()
    for attempt in range(spec.device_retries + 1):
        _remove_run(run_path)
        log.write_text(f"{name}, attempt {attempt + 1}\n", encoding="utf-8")
        segments: list[float] = []
        status = EXIT_DONE
        series = None
        for t_end in segment_ends(spec):
            scenario_path.write_text(
                yaml.safe_dump(
                    spot_scenario(spec, done.spots, index, t_end), sort_keys=False
                ),
                encoding="utf-8",
            )
            arguments = [str(scenario_path), "--quiet"]
            if segments:
                arguments += ["--restart", str(run_path)]
            else:
                arguments += ["--out", str(run_path), "--flows-from", str(flows_from)]
            status = runner(arguments, log)
            if status != EXIT_DONE:
                break
            segments.append(t_end)
            series = frame_series(
                run_path,
                done.points,
                done.live,
                done.classes,
                done.onset,
                spec.release_size,
            )
            if held_clean(series, clean_level, spec.hold):
                break
        if status == EXIT_DEVICE_LOST and attempt < spec.device_retries:
            continue
        if status != EXIT_DONE:
            raise BatchError(f"spot {name}: scripts/run_scenario.py exited {status}")
        assert series is not None
        capped = not held_clean(series, clean_level, spec.hold)
        record = spot_record(
            series,
            done.levels,
            done.class_limit / done.clean_sizes,
            capped,
            tuple(segments),
        )
        _log(
            space,
            {
                "name": name,
                "wall_seconds": time.perf_counter() - started,
                "segments": segments,
                "attempts": attempt + 1,
                "capped": capped,
                "run_end": record.run_end,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        )
        return record
    raise AssertionError("unreachable: the last attempt returns or raises")


def _remove_run(run_path: Path) -> None:
    """Remove a run file and the files beside it that its run wrote (its checkpoint)."""
    for path in run_path.parent.glob(run_path.stem + "*"):
        if path.suffix not in (".yaml", ".log"):
            path.unlink()


def _log(space: Workspace, row: Mapping[str, object]) -> None:
    with space.log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def run_batch(
    done: BatchSetup,
    flows_from: Path,
    space: Workspace,
    runner: Runner = script_runner,
    after_record: Callable[[str], None] | None = None,
    only: Sequence[str] | None = None,
) -> list[str]:
    """Run every spot that has no record yet, writing each record whole.

    Parameters
    ----------
    done : BatchSetup
    flows_from : Path
        The run file holding the normal operation flow state.
    space : Workspace
    runner : Runner
        Runs ``scripts/run_scenario.py``.
    after_record : Callable[[str], None] or None
        Called with a spot's name once its record is in place (a test's kill).
    only : Sequence[str] or None
        The spots to run, by name; all when None.

    Returns
    -------
    list[str]
        The spots run by this call, in order.
    """
    space.make()
    for stale in space.records.glob("*" + PARTIAL_SUFFIX):
        stale.unlink()
    ran = []
    for index, name in enumerate(done.spots.names):
        if only is not None and name not in only:
            continue
        if space.record(name).exists():
            read_spot(space.record(name), done.key)
            continue
        record = run_spot(done, index, flows_from, space, runner)
        write_spot(space.record(name), record, name, done.key)
        run_path = space.runs / f"{name}.h5"
        if done.spots.extra[index]:
            for path in run_path.parent.glob(run_path.stem + "*"):
                shutil.move(str(path), space.kept / path.name)
        else:
            for path in run_path.parent.glob(run_path.stem + "*"):
                path.unlink()
        ran.append(name)
        if after_record is not None:
            after_record(name)
    return ran


@dataclass(frozen=True)
class FlowProvenance:
    """The flow state the batch's runs read, as the batch file records it (prompt 120).

    Parameters
    ----------
    stop_reason : str
        What stopped its solve.
    outer : int
        Its outer iterations.
    rule_version : int
        The stopping rule's version its convergence record holds; 0 for a
        rule without versions or a state with no record.
    sha256 : str
        The flow file's bytes' SHA-256.
    """

    stop_reason: str
    outer: int
    rule_version: int
    sha256: str


def flow_provenance(flows_from: Path, fingerprint: str) -> FlowProvenance:
    """Read the flow state the batch's runs read from ``flows_from`` (AUD-14).

    Raises
    ------
    KeyError
        If the file holds no flow state of that fingerprint.
    """
    record = RunFile(flows_from).read_flow_state(fingerprint)
    version = None if record.convergence is None else record.convergence.rule_version
    digest = hashlib.sha256()
    with flows_from.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return FlowProvenance(
        stop_reason=str(record.state.stop_reason),
        outer=int(record.state.outer),
        rule_version=0 if version is None else int(version),
        sha256=digest.hexdigest(),
    )


# The batch file's record of the flow state its runs read (prompt 120, AUD-14).
FLOW_PROVENANCE = ("flow_stop_reason", "flow_outer", "flow_rule_version", "flow_sha256")


def check_flow_provenance(attrs: Mapping[str, object], config: SimConfig) -> None:
    """Refuse a batch file whose flow state is not shown stopped by the room's rule.

    The file names the flow state its runs read by its stop, outer count,
    rule version (0 for a rule without versions) and file hash
    (``write_batch``); the stop must be the configured rule's, at the version
    its solver applies now (``io_manager.required_stop``).

    Raises
    ------
    ValueError
        Naming the attributes missing, or the stop and version found and
        required.
    """
    missing = [key for key in FLOW_PROVENANCE if key not in attrs]
    if missing:
        raise ValueError(
            f"the records carry no {', '.join(missing)}: they do not show that the "
            "flow state their runs read was converged (prompt 120); make them again"
        )
    required = required_stop(config.stopping_rule, config.turbulence is not None)
    version = required.rule_version or 0
    if (
        attrs["flow_stop_reason"] != required.stop_reason
        or attrs["flow_rule_version"] != version
    ):
        raise ValueError(
            f"the records' flow state stopped by {attrs['flow_stop_reason']} under rule "
            f"version {attrs['flow_rule_version']}, and the room's rule stops by "
            f"{required.stop_reason} under version {version}"
        )


def write_batch(
    done: BatchSetup, space: Workspace, out: Path, commit: str, flows_from: Path
) -> None:
    """Assemble every spot's record into the batch file, written whole, and copy it out.

    The batch file is ``CFD_Interfaces::ReleaseRecord`` (``RECORDS.json``),
    with the flow state its runs read named by its stop, its outer count,
    its rule's version and its file's SHA-256 (prompt 120, AUD-14).

    Raises
    ------
    BatchError
        If a spot has no record yet.
    KeyError
        If ``flows_from`` holds no flow state of the batch's fingerprint.
    """
    spots, points, spec = done.spots, done.points, done.spec
    flow = flow_provenance(flows_from, done.fingerprint)
    missing = [n for n in spots.names if not space.record(n).exists()]
    if missing:
        raise BatchError(f"{len(missing)} spots have no record yet, first {missing[0]}")
    records = [read_spot(space.record(n), done.key) for n in spots.names]
    text = h5py.string_dtype("utf-8")

    def write(handle: h5py.File) -> None:
        attrs = handle.attrs
        attrs["format"] = BATCH_FORMAT
        attrs["channel"] = done.channel
        attrs["channel_diameter"] = spec.channel_diameter
        attrs["channel_classes"] = np.array(done.classes, dtype=np.int64)
        attrs["counting"] = "cumulative"
        attrs["class_limit"] = done.class_limit
        attrs["release_onset"] = done.onset
        attrs["release_duration"] = done.duration
        attrs["release_emission"] = np.array(done.emission, dtype=np.float64)
        attrs["lowest_floor"] = spec.lowest_floor
        attrs["size_range"] = np.array(spec.size_range, dtype=np.float64)
        attrs["levels_per_decade"] = spec.levels_per_decade
        attrs["default_floor"] = spec.default_floor
        attrs["counter_flow_rate"] = spec.counter[0]
        attrs["counter_sample_time"] = spec.counter[1]
        attrs["counter_count"] = spec.counter[2]
        attrs["tolerance"] = spec.tolerance
        attrs["hold"] = spec.hold
        attrs["cap"] = spec.cap
        attrs["spacing"] = spec.spacing
        attrs["output_interval"] = spec.output_interval
        attrs["grid"] = np.array(
            [done.mesh.cell_type.shape[1], done.mesh.cell_type.shape[0]], dtype=np.int64
        )
        attrs["batch_sha256"] = spec.sha256
        attrs["base_sha256"] = file_sha256(spec.base)
        attrs["scenario_sha256"] = file_sha256(spec.scenario)
        attrs["flow_fingerprint"] = done.fingerprint
        attrs["flow_stop_reason"] = flow.stop_reason
        attrs["flow_outer"] = flow.outer
        attrs["flow_rule_version"] = flow.rule_version
        attrs["flow_sha256"] = flow.sha256
        attrs["commit"] = commit
        handle["levels"] = done.levels
        handle["spot_box"] = spots.boxes
        handle["spot_centre"] = spots.centres
        handle.create_dataset("spot_name", data=list(spots.names), dtype=text)
        handle["spot_extra"] = spots.extra
        handle["spot_run_end"] = np.array([r.run_end for r in records])
        handle["spot_capped"] = np.array([r.capped for r in records], dtype=bool)
        handle["spot_frame_interval"] = np.array([r.frame_interval for r in records])
        handle["point_cell"] = points.cells
        handle["point_centre"] = points.centres
        handle.create_dataset("point_name", data=list(points.names), dtype=text)
        handle["point_configured"] = points.configured
        handle.create_dataset(
            "first_reach",
            data=np.stack([r.first_reach for r in records]).astype(np.float32),
            chunks=(1, len(points.names), done.levels.size),
            compression="gzip",
            shuffle=True,
        )
        handle["peak"] = np.stack([r.peak for r in records])
        handle["peak_time"] = np.stack([r.peak_time for r in records]).astype(
            np.float32
        )
        handle["room_last_above"] = np.stack([r.room_last_above for r in records])
        handle["clean_sizes"] = done.clean_sizes
        handle["room_clean_since"] = np.stack([r.room_clean_since for r in records])
        handle["room_peak"] = np.array([r.room_peak for r in records])
        handle["room_peak_time"] = np.array([r.room_peak_time for r in records])
        for name, unit in UNITS.items():
            handle[name].attrs["unit"] = unit

    assembled = space.root / out.name
    _write_whole(assembled, write)
    if assembled.resolve() != out.resolve():
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_name(out.name + PARTIAL_SUFFIX)
        shutil.copyfile(assembled, partial)
        os.replace(partial, out)

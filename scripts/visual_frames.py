"""The data side of the Phase 7 renderer: what each frame of a scenario shows.

Reads a scenario's run file and derives, apart from any drawing, what
``scripts/visualize.py`` draws: one counter channel over its limit, each
sensor's state on each stored frame for the configured layout and the
searched one, the layouts' first alarms from the step-resolved arrival maps,
the uniform playback clock, the flow state in force at a time, the tracers
that the stored face velocities carry, where each event enters the room, and
the share of each class deposited. A later interactive viewer reads the same
derived frames.

Nothing here draws, and nothing here writes a run file. The settings
(``configs/display/visualize.yaml``) are loaded and validated by
``load_settings``; the channel's classes and limit come from the run's own
configuration (``SimConfig.channel_classes`` and ``class_thresholds``), so
neither the sum nor a limit is written here.
"""

from __future__ import annotations

import copy
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402 -- follows sys.path.insert
    EventSpec,
    Initial,
    Replace,
    Set,
    SimConfig,
    Source,
)
from src.io_manager import CUMULATIVE, RunFile  # noqa: E402 -- follows sys.path.insert
from src.mesh import SOLID, Mesh  # noqa: E402 -- follows sys.path.insert
from src.monitor import (  # noqa: E402 -- follows sys.path.insert
    carries_contamination,
    channel_sum,
    contaminating_events,
    sensor_cells,
)
from src.placement import latency  # noqa: E402 -- follows sys.path.insert
from src.scenarios import ScenarioManager  # noqa: E402 -- follows sys.path.insert
from src.solver_transport import MassBudget  # noqa: E402 -- follows sys.path.insert

SETTINGS_PATH = REPO_ROOT / "configs" / "display" / "visualize.yaml"
# The layouts' keys (REQ-V03), and their names on every frame (prompt 123).
CONFIGURED = "configured"
SEARCHED = "searched"
LAYOUT_LABELS = {CONFIGURED: "Original four", SEARCHED: "Best four"}
# A playback instant within this many seconds after a stored frame's time
# shows that frame: the clock's sums of a step land on a stored time only to
# rounding, and a frame shown one video frame late by rounding is a frame the
# solver did produce, but needlessly late.
CLOCK_ATOL = 1.0e-9
# Two diameters are one class when they agree to this relative tolerance, the
# configuration's own rule for matching a threshold key to a class.
DIAMETER_RTOL = 1.0e-9
# libx264's largest constant rate factor.
MAX_CRF = 51
# The frame size scripts/visualize.py's layout is drawn for: its panels are
# placed in pixels of this frame, so another size would put them in a corner.
FRAME_SIZE = (1280, 720)
# A tracer's trail is drawn as this many segments, its points evenly spaced
# along the stored path: enough for the fade along it to read as smooth, few
# enough that a frame of a few hundred tracers draws a few thousand segments.
TRAIL_SEGMENTS = 6
# The weight of a trail's oldest segment; its newest is 1. Not zero, so the
# tail stays faintly visible rather than ending in a gap.
TAIL_WEIGHT = 0.05
_SCENARIO_KEYS = ("file", "title", "speed", "still", "tracers", "trail")
_MOTION_KEYS = ("life", "fade", "max_step", "seed", "white_above")
_SETTINGS_KEYS = (
    "runs",
    "grid",
    "channel",
    "colour",
    "video",
    "motion",
    "searched_layout",
    "labels",
    "deposition_sizes",
    "scenarios",
)


@dataclass(frozen=True)
class SensorPosition:
    """A sensor of the searched layout, as the settings state it.

    Parameters
    ----------
    name : str
        The sensor's name.
    x, y : float
        Its position, metres, origin at the room's bottom-left corner.
    """

    name: str
    x: float
    y: float


@dataclass(frozen=True)
class ScenarioSettings:
    """One scenario's display settings.

    Parameters
    ----------
    name : str
        The scenario's key (door, dust, breach, seal, clean).
    file : str
        The run file's stem before the grid suffix.
    title : str
        The frame's title.
    speed : float
        Playback speed, times real time, positive.
    still : float
        The simulated time of the scenario's still, seconds, non-negative.
    tracers : int
        How many tracers move with the air, positive.
    trail : float
        A tracer's trail, seconds of simulated time, positive.
    end : float or None
        The playback's last simulated time, seconds; None for the run's end.
    """

    name: str
    file: str
    title: str
    speed: float
    still: float
    tracers: int
    trail: float
    end: float | None


@dataclass(frozen=True)
class MotionSettings:
    """How the tracers that show the moving air live and are drawn.

    Parameters
    ----------
    life : float
        A tracer's life, seconds of video, after which it is reseeded.
    fade : float
        Its fade in after seeding and out before its end, seconds of video,
        at most half the life.
    max_step : float
        The longest midpoint step, seconds of simulated time.
    seed : int
        The random generator's seed, non-negative, so a video is reproducible.
    white_above : float
        A tracer is drawn white where the channel is at or above this many
        times the limit (inside the plume) and dark grey elsewhere.
    """

    life: float
    fade: float
    max_step: float
    seed: int
    white_above: float


@dataclass(frozen=True)
class Settings:
    """The renderer's settings, validated (``load_settings``).

    Parameters
    ----------
    runs : Path
        The directory of the run files, absolute.
    grid : str
        The run files' grid suffix, as ``320x120``.
    channel : float
        The shown channel's lower size edge, metres: a configured diameter.
    colour_map : str
        A matplotlib colour map's name.
    colour_low, colour_high : float
        The colour scale's range in multiples of the limit, 0 < low < 1 < high.
    width, height : int
        The video's size in pixels, even.
    fps : int
        Video frames per second.
    crf : int
        libx264's constant rate factor, 1 to 51: lower is larger and
        closer to the frames drawn.
    lead : float
        Seconds of simulated time shown before the first onset, non-negative.
    motion : MotionSettings
        The tracers' life, fade, step, seed and colour rule.
    searched : tuple[SensorPosition, ...]
        The searched layout.
    searched_source : str
        Where the searched layout comes from.
    labels : Mapping[str, str]
        What a frame calls each obstacle and event, by its configured name.
    deposition_sizes : tuple[float, ...]
        The diameters compared by deposited share, metres.
    scenarios : tuple[ScenarioSettings, ...]
        In the settings file's order.
    """

    runs: Path
    grid: str
    channel: float
    colour_map: str
    colour_low: float
    colour_high: float
    width: int
    height: int
    fps: int
    crf: int
    lead: float
    motion: MotionSettings
    searched: tuple[SensorPosition, ...]
    searched_source: str
    labels: Mapping[str, str]
    deposition_sizes: tuple[float, ...]
    scenarios: tuple[ScenarioSettings, ...]

    def scenario(self, name: str) -> ScenarioSettings:
        """The settings of one scenario.

        Parameters
        ----------
        name : str
            The scenario's key.

        Returns
        -------
        ScenarioSettings

        Raises
        ------
        KeyError
            If the settings hold no scenario of that name.
        """
        for entry in self.scenarios:
            if entry.name == name:
                return entry
        known = ", ".join(entry.name for entry in self.scenarios)
        raise KeyError(f"no scenario {name!r} in the settings; they hold {known}")

    def run_path(self, name: str) -> Path:
        """The run file of one scenario.

        Parameters
        ----------
        name : str
            The scenario's key.

        Returns
        -------
        Path
            ``<runs>/<file>_<grid>.h5``; whether it exists is not checked.
        """
        return self.runs / f"{self.scenario(name).file}_{self.grid}.h5"


def _mapping(value: object, where: str) -> Mapping[str, object]:
    """VALUE as a mapping, or a TypeError naming WHERE."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _keys(section: Mapping[str, object], keys: Sequence[str], where: str) -> None:
    """Raise unless SECTION holds exactly KEYS (``end`` optional in a scenario)."""
    missing = [key for key in keys if key not in section]
    if missing:
        raise KeyError(f"{where} is missing {', '.join(missing)}")
    extra = [key for key in section if key not in keys and key != "end"]
    if extra or ("end" in section and where.split(".")[0] != "scenarios"):
        raise KeyError(f"{where} has unknown keys {', '.join(extra or ['end'])}")


def _number(value: object, where: str) -> float:
    """VALUE as a finite float; a bool is refused."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{where} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{where} must be finite, got {out}")
    return out


def _positive(value: object, where: str) -> float:
    """VALUE as a positive finite float."""
    out = _number(value, where)
    if out <= 0.0:
        raise ValueError(f"{where} must be positive, got {out}")
    return out


def _count(value: object, where: str) -> int:
    """VALUE as a positive int; a bool is refused."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{where} must be positive, got {value}")
    return value


def _text(value: object, where: str) -> str:
    """VALUE as a non-empty str."""
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{where} must be a non-empty string, got {value!r}")
    return value


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    """Load and validate the renderer's settings file.

    Parameters
    ----------
    path : Path
        The YAML file, ``configs/display/visualize.yaml`` by default.

    Returns
    -------
    Settings
        The settings, the runs directory resolved against the repository.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    KeyError
        If a section or key is missing or unknown.
    TypeError
        If a value has the wrong type (a bool is not a number).
    ValueError
        If a value is out of range: a non-positive speed, size, count, step
        or trail, a colour range not around the limit, an odd video size or
        one other than ``FRAME_SIZE``, a negative still, lead or seed, a crf
        above 51, an end not after the still, a fade longer than half the
        life, a white threshold outside the colour range, a grid not of the
        form NxM, a repeated sensor name, or a colour map matplotlib does
        not know. A repeated scenario key is not refused: YAML keeps the last.
    """
    if not path.exists():
        raise FileNotFoundError(f"no settings file at {path}")
    raw = _mapping(yaml.safe_load(path.read_text(encoding="utf-8")), str(path))
    _keys(raw, _SETTINGS_KEYS, "the settings")

    grid = _text(raw["grid"], "grid")
    parts = grid.split("x")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"grid must be of the form 320x120, got {grid!r}")

    colour = _mapping(raw["colour"], "colour")
    _keys(colour, ("map", "low", "high"), "colour")
    low = _positive(colour["low"], "colour.low")
    high = _positive(colour["high"], "colour.high")
    if not low < 1.0 < high:
        raise ValueError(
            f"colour.low {low} and colour.high {high} must bracket the limit, 1"
        )
    colour_map = _text(colour["map"], "colour.map")
    import matplotlib  # the one matplotlib read here: whether the map exists

    if colour_map not in matplotlib.colormaps:
        raise ValueError(f"colour.map {colour_map!r} is not a matplotlib colour map")

    video = _mapping(raw["video"], "video")
    _keys(video, ("width", "height", "fps", "crf", "lead"), "video")
    width = _count(video["width"], "video.width")
    height = _count(video["height"], "video.height")
    if width % 2 or height % 2:
        raise ValueError(
            f"video.width and video.height must be even for yuv420p, got "
            f"{width}x{height}"
        )
    if (width, height) != FRAME_SIZE:
        raise ValueError(
            f"video.width and video.height must be {FRAME_SIZE[0]}x{FRAME_SIZE[1]}, "
            f"the size scripts/visualize.py's layout is drawn for; got {width}x{height}"
        )
    fps = _count(video["fps"], "video.fps")
    crf = _count(video["crf"], "video.crf")
    if crf > MAX_CRF:
        raise ValueError(f"video.crf must be at most {MAX_CRF}, got {crf}")
    lead = _number(video["lead"], "video.lead")
    if lead < 0.0:
        raise ValueError(f"video.lead must be non-negative, got {lead}")

    motion_raw = _mapping(raw["motion"], "motion")
    _keys(motion_raw, _MOTION_KEYS, "motion")
    life = _positive(motion_raw["life"], "motion.life")
    fade = _positive(motion_raw["fade"], "motion.fade")
    if 2.0 * fade > life:
        raise ValueError(
            f"motion.fade {fade} must be at most half of motion.life {life}, "
            "so a tracer can fade in and out"
        )
    seed = motion_raw["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"motion.seed must be an int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"motion.seed must be non-negative, got {seed}")
    white_above = _positive(motion_raw["white_above"], "motion.white_above")
    if not low < white_above < high:
        raise ValueError(
            f"motion.white_above {white_above} must lie inside the colour range "
            f"{low} to {high}"
        )
    motion = MotionSettings(
        life=life,
        fade=fade,
        max_step=_positive(motion_raw["max_step"], "motion.max_step"),
        seed=seed,
        white_above=white_above,
    )

    layout = _mapping(raw["searched_layout"], "searched_layout")
    _keys(layout, ("source", "sensors"), "searched_layout")
    sensors_raw = layout["sensors"]
    if not isinstance(sensors_raw, list) or not sensors_raw:
        raise ValueError("searched_layout.sensors must be a non-empty list")
    sensors = []
    for n, entry in enumerate(sensors_raw):
        where = f"searched_layout.sensors[{n}]"
        entry = _mapping(entry, where)
        _keys(entry, ("name", "x", "y"), where)
        sensors.append(
            SensorPosition(
                _text(entry["name"], f"{where}.name"),
                _number(entry["x"], f"{where}.x"),
                _number(entry["y"], f"{where}.y"),
            )
        )
    if len({sensor.name for sensor in sensors}) != len(sensors):
        raise ValueError("searched_layout.sensors repeats a name")

    labels = {
        _text(name, "a label's configured name"): _text(label, f"labels.{name}")
        for name, label in _mapping(raw["labels"], "labels").items()
    }

    sizes_raw = raw["deposition_sizes"]
    if not isinstance(sizes_raw, list) or len(sizes_raw) != 2:
        raise ValueError("deposition_sizes must list two diameters")
    sizes = tuple(
        _positive(value, f"deposition_sizes[{n}]") for n, value in enumerate(sizes_raw)
    )

    scenarios_raw = _mapping(raw["scenarios"], "scenarios")
    if not scenarios_raw:
        raise ValueError("scenarios must name at least one scenario")
    scenarios = []
    for name, entry in scenarios_raw.items():
        where = f"scenarios.{name}"
        entry = _mapping(entry, where)
        _keys(entry, _SCENARIO_KEYS, where)
        still = _number(entry["still"], f"{where}.still")
        if still < 0.0:
            raise ValueError(f"{where}.still must be non-negative, got {still}")
        end = None
        if "end" in entry:
            end = _number(entry["end"], f"{where}.end")
            if end <= still:
                raise ValueError(f"{where}.end {end} must be after the still {still}")
        scenarios.append(
            ScenarioSettings(
                name=_text(name, "a scenario's key"),
                file=_text(entry["file"], f"{where}.file"),
                title=_text(entry["title"], f"{where}.title"),
                speed=_positive(entry["speed"], f"{where}.speed"),
                still=still,
                tracers=_count(entry["tracers"], f"{where}.tracers"),
                trail=_positive(entry["trail"], f"{where}.trail"),
                end=end,
            )
        )

    runs = Path(_text(raw["runs"], "runs"))
    return Settings(
        runs=runs if runs.is_absolute() else REPO_ROOT / runs,
        grid=grid,
        channel=_positive(raw["channel"], "channel"),
        colour_map=colour_map,
        colour_low=low,
        colour_high=high,
        width=width,
        height=height,
        fps=fps,
        crf=crf,
        lead=lead,
        motion=motion,
        searched=tuple(sensors),
        searched_source=_text(layout["source"], "searched_layout.source"),
        labels=labels,
        deposition_sizes=sizes,
        scenarios=tuple(scenarios),
    )


def class_of(config: SimConfig, diameter: float) -> int:
    """The index of the configured class of DIAMETER, metres.

    Raises
    ------
    ValueError
        If no configured class has that diameter.
    """
    for k, size in enumerate(config.particle_sizes):
        if math.isclose(size, diameter, rel_tol=DIAMETER_RTOL):
            return k
    raise ValueError(
        f"no particle class of diameter {diameter} m; the run's are "
        f"{list(config.particle_sizes)}"
    )


@dataclass(frozen=True)
class Layout:
    """A sensor layout as a frame shows it.

    Parameters
    ----------
    name : str
        ``CONFIGURED`` or ``SEARCHED``.
    sensors : tuple[str, ...]
        The sensors' names.
    positions : np.ndarray
        [sensors, 2], the stated (x, y), metres.
    cells : tuple[tuple[int, int], ...]
        The (j, i) each sensor reads (``monitor.sensor_cells``).
    """

    name: str
    sensors: tuple[str, ...]
    positions: np.ndarray
    cells: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class EventMark:
    """Where and when a contaminating event enters the room.

    Parameters
    ----------
    name : str
        The event's name.
    start, end : float
        The span it is active over, seconds.
    kind : str
        ``"edge"`` for a boundary segment carrying a concentration, drawn as
        a line from (x0, y0) to (x1, y1); ``"box"`` for a source's box.
    x0, x1, y0, y1 : float
        The extent, metres.
    """

    name: str
    start: float
    end: float
    kind: str
    x0: float
    x1: float
    y0: float
    y1: float


@dataclass(frozen=True)
class ScenarioFrames:
    """A scenario's derived frames: everything a frame of it shows.

    Parameters
    ----------
    name : str
        The scenario's key.
    config : SimConfig
        The run's configuration, from its file.
    x_faces, y_faces : np.ndarray
        The mesh's face coordinates, metres, [nx + 1] and [ny + 1].
    live : np.ndarray
        [ny, nx] bool, True at non-SOLID cells.
    times : np.ndarray
        [n] the stored frames' times, seconds, increasing.
    channel : int
        The channel shown: its lower size edge's class index.
    members : tuple[int, ...]
        The classes the channel sums, in the order they are added.
    limit : float
        The channel's limit, particles per cubic metre.
    ratio : np.ndarray
        [n, ny, nx] float64, the channel over its limit; NaN at SOLID cells.
    layouts : tuple[Layout, Layout]
        The configured and the searched layouts.
    states : dict[str, np.ndarray]
        Layout name to [n, sensors] bool: the channel at the sensor's cell
        on the frame at or above the limit.
    onsets : tuple[tuple[str, float], ...]
        The contaminating events and their onsets.
    starts_dirty : bool
        True when the contamination is there at t = 0 (an initial
        condition): no latency is printed.
    latencies : dict[str, np.ndarray]
        Layout name to [events, sensors] seconds, from ``/arrival/`` at the
        sensor's cell on the shown channel, less the onset; inf where never
        reached.
    first_alarms : dict[str, np.ndarray]
        Layout name to [events, channels] seconds: each channel's first
        alarm, the least of its sensors' latencies; inf when none alarms.
    t_final : float
        The run's last time, seconds.
    events : tuple[EventMark, ...]
        Where each contaminating event that is not an initial condition
        enters the room.
    spans : tuple[tuple[float, float, str], ...]
        The scenario's intervals: (t_start, t_end, flow fingerprint).
    faces : dict[str, FaceVelocity]
        Fingerprint to the state's stored face velocities, the ones that
        carried the particles.
    share_above : np.ndarray
        [n], the share of the room's air (non-SOLID area) at or above the
        limit on each frame.
    deposited : np.ndarray
        [classes], each class's share of its supplied particles deposited
        by the last frame (``deposited_share``).
    """

    name: str
    config: SimConfig
    x_faces: np.ndarray
    y_faces: np.ndarray
    live: np.ndarray
    times: np.ndarray
    channel: int
    members: tuple[int, ...]
    limit: float
    ratio: np.ndarray
    layouts: tuple[Layout, Layout]
    states: dict[str, np.ndarray]
    onsets: tuple[tuple[str, float], ...]
    starts_dirty: bool
    latencies: dict[str, np.ndarray]
    first_alarms: dict[str, np.ndarray]
    t_final: float
    events: tuple[EventMark, ...]
    spans: tuple[tuple[float, float, str], ...]
    faces: dict[str, FaceVelocity]
    share_above: np.ndarray
    deposited: np.ndarray

    def layout(self, name: str) -> Layout:
        """The layout NAME (``CONFIGURED`` or ``SEARCHED``)."""
        for layout in self.layouts:
            if layout.name == name:
                return layout
        raise KeyError(f"no layout {name!r}")

    def first_alarm(self, name: str, event: int = 0) -> float:
        """The layout's first alarm after the event's onset, seconds; inf for none."""
        return float(np.min(self.latencies[name][event]))


def channel_field(
    fields: Mapping[int, np.ndarray], members: Sequence[int]
) -> np.ndarray:
    """The channel's concentration: zero, then each member class added in turn.

    ``monitor.channel_sum``, so the field drawn and the sensor's reading
    are the monitor's sum bit for bit.

    Parameters
    ----------
    fields : Mapping[int, np.ndarray]
        Class to its frames, [n, ny, nx] or [ny, nx], particles per cubic
        metre.
    members : Sequence[int]
        The channel's classes (``SimConfig.channel_classes()[k]``).

    Returns
    -------
    np.ndarray
        A new float64 array of the fields' shape.
    """
    return channel_sum(fields, members)


def sensor_states(
    channel: np.ndarray, cells: Sequence[tuple[int, int]], limit: float
) -> np.ndarray:
    """Each sensor's state on each frame: on when its cell is at or above LIMIT.

    Parameters
    ----------
    channel : np.ndarray
        [n, ny, nx], the channel's concentration, particles per cubic metre.
    cells : Sequence[tuple[int, int]]
        The (j, i) each sensor reads.
    limit : float
        The channel's limit, particles per cubic metre.

    Returns
    -------
    np.ndarray
        [n, sensors] bool. A reading equal to the limit is on, as the
        monitor opens an alert (ADR-015 C).
    """
    readings = np.stack([channel[:, j, i] for j, i in cells], axis=1)
    return readings >= limit


def frame_index(times: np.ndarray, t: float) -> int:
    """The latest stored frame at or before T: the frame a uniform clock shows.

    Parameters
    ----------
    times : np.ndarray
        [n] the stored frames' times, seconds, increasing.
    t : float
        The playback instant, seconds.

    Returns
    -------
    int
        The index of the last frame whose time is at most T (within
        ``CLOCK_ATOL``). Never a later frame: a frame after T would show a
        field the solver had not yet reached.

    Raises
    ------
    ValueError
        If T is before the first stored frame.
    """
    index = int(np.searchsorted(times, t + CLOCK_ATOL, side="right")) - 1
    if index < 0:
        raise ValueError(f"t = {t} s is before the first stored frame, {times[0]} s")
    return index


def playback_times(start: float, end: float, speed: float, fps: int) -> np.ndarray:
    """The simulated time of each video frame on a uniform clock.

    Parameters
    ----------
    start, end : float
        The simulated span played, seconds, end after start.
    speed : float
        Simulated seconds per second of video.
    fps : int
        Video frames per second.

    Returns
    -------
    np.ndarray
        start + k speed / fps for k = 0, 1, ... up to the last at or before
        end, with end itself as the last frame when it falls between two.
    """
    if not end > start:
        raise ValueError(f"the end {end} must be after the start {start}")
    step = speed / fps
    count = math.floor((end - start) / step + 1.0e-9) + 1
    out = start + step * np.arange(count)
    if end - out[-1] > CLOCK_ATOL:
        out = np.append(out, end)
    return out


def flow_at(spans: Sequence[tuple[float, float, str]], t: float) -> str:
    """The flow state in force at T: the fingerprint of the interval holding it.

    An interval is [t_start, t_end), the scenario's rule (ADR-014 B), so at
    an event's edge the state of the interval it opens is the one drawn;
    the run's end belongs to the last interval.

    Parameters
    ----------
    spans : Sequence[tuple[float, float, str]]
        (t_start, t_end, fingerprint) per interval, in time order, covering
        the run without gaps.
    t : float
        Seconds.

    Returns
    -------
    str
        The fingerprint.

    Raises
    ------
    ValueError
        If T lies outside the run.
    """
    for t_start, t_end, fingerprint in spans:
        if t_start <= t < t_end:
            return fingerprint
    if spans and t == spans[-1][1]:
        return spans[-1][2]
    raise ValueError(f"t = {t} s lies outside the scenario's intervals")


@dataclass(frozen=True)
class FaceVelocity:
    """A flow state's stored face velocities (REQ-S13), the ones that carried the particles.

    Parameters
    ----------
    u : np.ndarray
        [ny, nx + 1], m/s, normal to the faces of constant x.
    v : np.ndarray
        [ny + 1, nx], m/s, normal to the faces of constant y.

    Raises
    ------
    ValueError
        If the shapes do not belong to one grid, or a face is not finite.
    """

    u: np.ndarray
    v: np.ndarray

    def __post_init__(self) -> None:
        """Refuse shapes of two grids and non-finite faces."""
        if self.u.ndim != 2 or self.v.shape != (
            self.u.shape[0] + 1,
            self.u.shape[1] - 1,
        ):
            raise ValueError(
                f"u {self.u.shape} and v {self.v.shape} are not the faces of one grid"
            )
        if not (np.isfinite(self.u).all() and np.isfinite(self.v).all()):
            raise ValueError("a stored face velocity is not finite")


def _locate(faces: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cell along one axis holding each X, and X's fraction across it.

    A coordinate outside the axis is clipped to its end cell and fraction,
    so the midpoint of a step that leaves the room still reads a velocity.
    """
    i = np.clip(np.searchsorted(faces, x, side="right") - 1, 0, faces.size - 2)
    a = np.clip((x - faces[i]) / (faces[i + 1] - faces[i]), 0.0, 1.0)
    return i, a


def velocity_at(
    flow: FaceVelocity, x_faces: np.ndarray, y_faces: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """The air's velocity at POINTS, linear between a cell's two faces.

    Each component is interpolated along its own direction between the two
    faces of the cell holding the point, the stored values the transport
    step read, so the velocity through an equipment face is that face's
    stored zero.

    Parameters
    ----------
    flow : FaceVelocity
        The flow state in force.
    x_faces, y_faces : np.ndarray
        The mesh's face coordinates, metres, [nx + 1] and [ny + 1].
    points : np.ndarray
        [n, 2], (x, y) in metres.

    Returns
    -------
    np.ndarray
        [n, 2], (u, v) in m/s.
    """
    i, a = _locate(x_faces, points[:, 0])
    j, b = _locate(y_faces, points[:, 1])
    u = flow.u[j, i] * (1.0 - a) + flow.u[j, i + 1] * a
    v = flow.v[j, i] * (1.0 - b) + flow.v[j + 1, i] * b
    return np.stack([u, v], axis=1)


@dataclass(frozen=True)
class Trails:
    """The tracers' trails as segments to draw, with their weights.

    Parameters
    ----------
    segments : np.ndarray
        [m * n, 2, 2], each segment's two (x, y) points, metres, the
        oldest segment of every tracer first.
    weight : np.ndarray
        [m * n], 0 to 1: the fade toward the trail's tail times the fade in
        and out of the tracer's life.
    tracer : np.ndarray
        [m * n] int, the tracer each segment belongs to.
    """

    segments: np.ndarray
    weight: np.ndarray
    tracer: np.ndarray


class Tracers:
    """Tracers carried by the stored flow, which show the air moving.

    Each moves at the local air velocity in the flow state in force at its
    simulated time (``flow_at``), by midpoint steps of at most
    ``motion.max_step`` simulated seconds, so on the playback clock it moves
    at the air's speed times the playback speed, as the plume does. Seeded
    uniformly by area over the room's air, each lives ``motion.life``
    seconds of video and is then reseeded, as is one that leaves the room
    or meets a SOLID cell. The generator's seed is ``motion.seed``.

    Parameters
    ----------
    scenario : ScenarioFrames
        Supplies the mesh, the air (``live``), the flow states and the
        intervals.
    speed : float
        Playback speed, simulated seconds per second of video.
    fps : int
        Video frames per second: a frame is ``speed / fps`` simulated seconds.
    count : int
        How many tracers.
    trail : float
        The trail's length, seconds of simulated time.
    motion : MotionSettings
        Life, fade, step and seed.
    start : float
        The simulated time to start at, seconds. The tracers are seeded one
        life earlier and carried to it, so their trails and ages are already
        spread at the first frame; a time before the run's start takes the
        first interval's state.

    Attributes
    ----------
    time : float
        The simulated time the tracers are at, seconds.
    positions : np.ndarray
        [count, 2], (x, y) in metres.
    ages : np.ndarray
        [count], seconds of video since each was seeded.
    reseeded : np.ndarray
        [count] bool, True for a tracer reseeded during the last ``advance``.
    """

    def __init__(
        self,
        scenario: ScenarioFrames,
        *,
        speed: float,
        fps: int,
        count: int,
        trail: float,
        motion: MotionSettings,
        start: float,
    ) -> None:
        self._x_faces: np.ndarray = scenario.x_faces
        self._y_faces: np.ndarray = scenario.y_faces
        self._live: np.ndarray = scenario.live
        self._faces: dict[str, FaceVelocity] = scenario.faces
        self._spans: tuple[tuple[float, float, str], ...] = scenario.spans
        self._speed: float = speed
        self._motion: MotionSettings = motion
        frame = speed / fps
        substeps = math.ceil(frame / motion.max_step * (1.0 - 1.0e-9))
        self._step: float = frame / substeps
        keep = max(round(trail / self._step), 1) + 1
        self._points: np.ndarray = np.unique(
            np.round(np.linspace(0, keep - 1, TRAIL_SEGMENTS + 1)).astype(int)
        )
        self._rng: np.random.Generator = np.random.default_rng(motion.seed)
        jj, ii = np.nonzero(scenario.live)
        area = np.diff(scenario.y_faces)[jj] * np.diff(scenario.x_faces)[ii]
        self._cells: tuple[np.ndarray, np.ndarray] = (jj, ii)
        self._weights: np.ndarray = area / area.sum()
        self.time: float = start - motion.life * speed
        self.positions: np.ndarray = self._seed(count)
        self.ages: np.ndarray = self._rng.uniform(0.0, motion.life, count)
        self._history: np.ndarray = np.repeat(self.positions[None], keep, axis=0)
        self.reseeded: np.ndarray = np.zeros(count, dtype=bool)
        self.advance(start)

    def _seed(self, count: int) -> np.ndarray:
        """COUNT points uniform by area over the room's air, [count, 2]."""
        pick = self._rng.choice(self._weights.size, size=count, p=self._weights)
        j, i = self._cells[0][pick], self._cells[1][pick]
        x = self._x_faces[i] + self._rng.random(count) * np.diff(self._x_faces)[i]
        y = self._y_faces[j] + self._rng.random(count) * np.diff(self._y_faces)[j]
        return np.stack([x, y], axis=1)

    def _in_air(self, points: np.ndarray) -> np.ndarray:
        """Whether each point is inside the room and in a non-SOLID cell."""
        x, y = points[:, 0], points[:, 1]
        inside = (
            (x >= self._x_faces[0])
            & (x < self._x_faces[-1])
            & (y >= self._y_faces[0])
            & (y < self._y_faces[-1])
        )
        i, _ = _locate(self._x_faces, x)
        j, _ = _locate(self._y_faces, y)
        return inside & self._live[j, i]

    def _substep(self, flow: FaceVelocity, h: float) -> None:
        """One midpoint step of H simulated seconds in FLOW, then the reseeding."""
        k1 = velocity_at(flow, self._x_faces, self._y_faces, self.positions)
        middle = self.positions + 0.5 * h * k1
        k2 = velocity_at(flow, self._x_faces, self._y_faces, middle)
        moved = self.positions + h * k2
        dead = ~self._in_air(moved)
        self.positions = np.where(dead[:, None], self.positions, moved)
        self.ages = self.ages + h / self._speed
        self._history = np.roll(self._history, -1, axis=0)
        self._history[-1] = self.positions
        renew = dead | (self.ages >= self._motion.life)
        if renew.any():
            self.positions[renew] = self._seed(int(renew.sum()))
            self._history[:, renew] = self.positions[renew]
            self.ages[renew] = 0.0
            self.reseeded |= renew

    def advance(self, t: float) -> None:
        """Carry the tracers to the simulated time T.

        Parameters
        ----------
        t : float
            Seconds, not before ``time`` (within ``CLOCK_ATOL``).

        Raises
        ------
        ValueError
            If T is before ``time``: the tracers do not run backward.
        """
        if t < self.time - CLOCK_ATOL:
            raise ValueError(
                f"the tracers are at {self.time} s and cannot go back to {t} s"
            )
        self.reseeded = np.zeros(self.ages.size, dtype=bool)
        span = t - self.time
        count = math.ceil(span / self._step * (1.0 - 1.0e-9)) if span > 0.0 else 0
        first, last = self._spans[0][0], self._spans[-1][1]
        for s in range(count):
            when = min(max(self.time + s * span / count, first), last)
            self._substep(self._faces[flow_at(self._spans, when)], span / count)
        self.time = max(self.time, t)

    def head_cells(self) -> tuple[np.ndarray, np.ndarray]:
        """The (j, i) of the cell holding each tracer, [count] each."""
        i, _ = _locate(self._x_faces, self.positions[:, 0])
        j, _ = _locate(self._y_faces, self.positions[:, 1])
        return j, i

    def trails(self) -> Trails:
        """The trails as segments, each weighted by its fades.

        Returns
        -------
        Trails
            ``TRAIL_SEGMENTS`` segments per tracer at most, along its last
            ``trail`` simulated seconds; a tracer just reseeded has segments
            of zero length until it moves.
        """
        points = self._history[self._points]
        segments = np.stack([points[:-1], points[1:]], axis=2)
        m, n = segments.shape[:2]
        life = self._motion.life
        fades = np.minimum(self.ages, life - self.ages) / self._motion.fade
        tail = np.linspace(TAIL_WEIGHT, 1.0, m)
        weight = tail[:, None] * np.clip(fades, 0.0, 1.0)[None, :]
        return Trails(
            segments=segments.reshape(m * n, 2, 2),
            weight=weight.reshape(m * n),
            tracer=np.tile(np.arange(n), m),
        )


def deposited_share(budget: MassBudget) -> float:
    """The share of a class's supplied particles deposited on every surface.

    Parameters
    ----------
    budget : MassBudget
        The class's budget, cumulative from the run's start (the last
        frame's for the run's share).

    Returns
    -------
    float
        Deposited on every surface over initial plus inflow plus source; NaN
        when nothing was supplied.
    """
    supplied = (budget.initial or 0.0) + budget.inflow + budget.source
    if supplied == 0.0:
        return math.nan
    return sum(budget.deposited.values()) / supplied


def _layout_config(
    mapping: Mapping[str, object], sensors: Sequence[SensorPosition]
) -> SimConfig:
    """The run's configuration with its sensors replaced by SENSORS."""
    changed = copy.deepcopy(dict(mapping))
    changed["sensors"] = [{"name": s.name, "x": s.x, "y": s.y} for s in sensors]
    return SimConfig.from_dict(changed)


def event_marks(config: SimConfig, manager: ScenarioManager) -> tuple[EventMark, ...]:
    """Where each contaminating event, other than an initial condition, enters.

    A source's box; a replaced or changed segment that carries a
    concentration, as the interval it is active over resolves it.

    Parameters
    ----------
    config : SimConfig
        The run's configuration, with its scenario.
    manager : ScenarioManager
        The scenario's intervals.

    Returns
    -------
    tuple[EventMark, ...]
        In the file's event order.
    """
    spec = config.scenario
    assert spec is not None
    intervals = manager.intervals()
    x_lo, x_hi = 0.0, float(config.room_width)
    y_lo, y_hi = 0.0, float(config.room_height)
    out = []
    for event in spec.events:
        change = event.change
        if not carries_contamination(event) or isinstance(change, Initial):
            continue
        assert event.end is not None
        if isinstance(change, Source):
            out.append(
                EventMark(
                    event.name,
                    event.start,
                    event.end,
                    "box",
                    change.x_start,
                    change.x_end,
                    change.y_start,
                    change.y_end,
                )
            )
            continue
        active = next(iv for iv in intervals if event.name in iv.events)
        if isinstance(change, Replace):
            names = [name for name, _ in change.segments]
        else:
            assert isinstance(change, Set)
            names = [change.segment]
        for name in names:
            seg = active.config.boundaries[name]
            if seg.concentration is None:
                continue
            if seg.location in ("left", "right"):
                x = x_lo if seg.location == "left" else x_hi
                y0 = y_lo if seg.y_start is None else seg.y_start
                y1 = y_hi if seg.y_end is None else seg.y_end
                out.append(
                    EventMark(event.name, event.start, event.end, "edge", x, x, y0, y1)
                )
            else:
                y = y_lo if seg.location == "bottom" else y_hi
                x0 = x_lo if seg.x_start is None else seg.x_start
                x1 = x_hi if seg.x_end is None else seg.x_end
                out.append(
                    EventMark(event.name, event.start, event.end, "edge", x0, x1, y, y)
                )
    return tuple(out)


def load_scenario(settings: Settings, name: str) -> ScenarioFrames:
    """Read a scenario's run file and derive its frames.

    Parameters
    ----------
    settings : Settings
        The renderer's settings.
    name : str
        The scenario's key.

    Returns
    -------
    ScenarioFrames

    Raises
    ------
    FileNotFoundError
        If the run file does not exist, naming its path.
    ValueError
        If the file's ``/arrival/`` is not of the cumulative counting, the
        shown channel is not a configured class, a sensor's cell is SOLID, or
        a stored frame lights a sensor before its ``/arrival/`` does.
    KeyError
        If the file has no frames, no ``/arrival/`` or no flow state of an
        interval, or the settings give an obstacle or event no label.
    """
    path = settings.run_path(name)
    if not path.exists():
        raise FileNotFoundError(f"no run file at {path}")
    run = RunFile(path)
    mapping = run.read_config().mapping
    config = SimConfig.from_dict(mapping)
    if config.scenario is None:
        raise ValueError(f"{path} records no scenario section")
    unlabelled = [
        named.name
        for named in (*config.obstacles, *contaminating(config))
        if named.name not in settings.labels
    ]
    if unlabelled:
        raise KeyError(f"labels gives {', '.join(unlabelled)} of {path} no words")
    mesh = Mesh(config)
    live = mesh.cell_type != SOLID

    k = class_of(config, settings.channel)
    members = config.channel_classes()[k]
    limit = float(config.class_thresholds("the shown channel")[k])

    frames = run.read_frames()
    times = np.asarray(frames.times, dtype=np.float64)
    deposited = np.array([deposited_share(b) for b in frames.budgets[-1]])
    channel = channel_field(frames.fields, members)
    del frames
    ratio = channel / limit
    ratio[:, ~live] = np.nan

    searched_config = _layout_config(mapping, settings.searched)
    layouts = (
        Layout(
            CONFIGURED,
            tuple(s.name for s in config.sensors),
            np.array([[s.x, s.y] for s in config.sensors]),
            sensor_cells(config, mesh),
        ),
        Layout(
            SEARCHED,
            tuple(s.name for s in settings.searched),
            np.array([[s.x, s.y] for s in settings.searched]),
            sensor_cells(searched_config, mesh),
        ),
    )
    states = {lay.name: sensor_states(channel, lay.cells, limit) for lay in layouts}

    arrival = run.read_arrival()
    if arrival.counting != CUMULATIVE:
        raise ValueError(
            f"{path}'s /arrival/ is {arrival.counting}; the channel shown is the "
            "cumulative one"
        )
    every = latency(arrival.first_above, arrival.onsets)
    # [layout][events, channels, sensors]: each sensor's latency on every channel.
    at_cells = {
        lay.name: np.stack([every[:, :, j, i] for j, i in lay.cells], axis=2)
        for lay in layouts
    }
    latencies = {name: lat[:, k] for name, lat in at_cells.items()}
    first_alarms = {name: lat.min(axis=2) for name, lat in at_cells.items()}
    check_first_lights(times, states, layouts, arrival.first_above[:, k])
    onsets = contaminating_events(config.scenario)
    by_name = {event.name: event for event in config.scenario.events}
    starts_dirty = any(
        isinstance(by_name[event].change, Initial)
        for event, _ in onsets
        if event in by_name
    )

    manager = ScenarioManager(config, mesh)
    spans = tuple((iv.t_start, iv.t_end, iv.fingerprint) for iv in manager.intervals())
    missing = {fp for _, _, fp in spans} - set(run.flow_fingerprints())
    if missing:
        raise KeyError(f"{path} holds no flow state {sorted(missing)[0]}")
    faces = {}
    for _, _, fingerprint in spans:
        if fingerprint not in faces:
            state = run.read_flow_state(fingerprint).state
            faces[fingerprint] = FaceVelocity(
                u=np.asarray(state.u, dtype=np.float64),
                v=np.asarray(state.v, dtype=np.float64),
            )

    area = np.outer(mesh.dy_cell, mesh.dx_cell)
    above = (channel >= limit) & live
    share = (above * area).sum(axis=(1, 2)) / area[live].sum()

    return ScenarioFrames(
        name=name,
        config=config,
        x_faces=np.asarray(mesh.x, dtype=np.float64),
        y_faces=np.asarray(mesh.y, dtype=np.float64),
        live=live,
        times=times,
        channel=k,
        members=tuple(members),
        limit=limit,
        ratio=ratio,
        layouts=layouts,
        states=states,
        onsets=onsets,
        starts_dirty=starts_dirty,
        latencies=latencies,
        first_alarms=first_alarms,
        t_final=float(arrival.t_final),
        events=event_marks(config, manager),
        spans=spans,
        faces=faces,
        share_above=share,
        deposited=deposited,
    )


def contaminating(config: SimConfig) -> tuple[EventSpec, ...]:
    """The run's events that bring contamination in after its start."""
    assert config.scenario is not None
    return tuple(
        event
        for event in config.scenario.events
        if carries_contamination(event) and not isinstance(event.change, Initial)
    )


def check_first_lights(
    times: np.ndarray,
    states: Mapping[str, np.ndarray],
    layouts: Sequence[Layout],
    first_above: np.ndarray,
) -> None:
    """Refuse a stored frame that lights a sensor the arrival map has not lit yet.

    The two are written apart: the map at every step of the march, the frames
    at the output interval. The converse is allowed: a crossing shorter than
    the interval between frames is in the map alone.

    Parameters
    ----------
    times : np.ndarray
        The stored frames' times, seconds, [frames].
    states : Mapping[str, np.ndarray]
        Each layout's sensors' states, [frames, sensors] bool.
    layouts : Sequence[Layout]
        The layouts, with their sensors' cells.
    first_above : np.ndarray
        [events, ny, nx]: when each cell first reached the limit on the shown
        channel at or after each event's onset, seconds; inf where never.

    Raises
    ------
    ValueError
        Naming the first sensor and frame that disagree.
    """
    for layout in layouts:
        for s, (j, i) in enumerate(layout.cells):
            lit = np.nonzero(states[layout.name][:, s])[0]
            earliest = float(first_above[:, j, i].min())
            if lit.size and times[lit[0]] < earliest:
                raise ValueError(
                    f"the {layout.name} layout's sensor {layout.sensors[s]} is on in "
                    f"the frame at {times[lit[0]]:.3f} s, before its first arrival "
                    f"at {earliest:.3f} s"
                )


def _scientific(value: float) -> str:
    """VALUE to four significant figures as 1.234e-5 (no padded exponent)."""
    mantissa, exponent = f"{value:.3e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _first(scenario: ScenarioFrames, layout: str) -> str:
    """When a layout's first sensor lights and which, as the table prints it."""
    if scenario.starts_dirty:
        return "lit at the start"
    first = scenario.first_alarm(layout)
    if math.isinf(first):
        return "never"
    sensor = int(np.argmin(scenario.latencies[layout][0]))
    x, _ = scenario.layout(layout).positions[sensor]
    return f"{first:.2f} s after onset, the sensor at x = {x:.2f} m"


def _last(scenario: ScenarioFrames, layout: str) -> str:
    """The last stored frame with a sensor of the layout lit, as the table prints it."""
    lit = np.nonzero(scenario.states[layout].any(axis=1))[0]
    return f"{scenario.times[lit[-1]]:.2f}" if lit.size else "none"


def table_text(scenarios: Sequence[ScenarioFrames], settings: Settings) -> str:
    """What each layout does in each scenario, generated from the derived frames.

    Parameters
    ----------
    scenarios : Sequence[ScenarioFrames]
        The scenarios, in the table's order.
    settings : Settings
        Supplies the frames' names and the deposition sizes.

    Returns
    -------
    str
        Two Markdown tables: per scenario and layout, the first alarm on the
        shown channel (from ``/arrival/``), the stored frames on which each
        sensor is lit and the last of them; and per scenario, the two
        classes' deposited shares (REQ-V02).
    """
    first = scenarios[0]
    small, large = (
        first.config.particle_sizes[class_of(first.config, d)] * 1.0e6
        for d in settings.deposition_sizes
    )
    lines = [
        "| Scenario | Layout | First sensor lit | Stored frames each sensor is lit "
        "| Of | Last lit frame (s) |",
        "|---|---|---|---|---|---|",
    ]
    for scenario in scenarios:
        for layout in scenario.layouts:
            on = scenario.states[layout.name].sum(axis=0)
            lines.append(
                f"| {scenario.name} | {LAYOUT_LABELS[layout.name]} | "
                f"{_first(scenario, layout.name)} | {', '.join(str(n) for n in on)} | "
                f"{scenario.times.size} | {_last(scenario, layout.name)} |"
            )
    lines += [
        "",
        f"| Scenario | Deposited share, {small:g} um | Deposited share, {large:g} um |",
        "|---|---|---|",
    ]
    for scenario in scenarios:
        shares = [
            _scientific(scenario.deposited[class_of(scenario.config, d)])
            for d in settings.deposition_sizes
        ]
        lines.append(f"| {scenario.name} | {shares[0]} | {shares[1]} |")
    return "\n".join(lines) + "\n"

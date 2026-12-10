"""The data side of the Phase 7 renderer: what each frame of a scenario shows.

Reads a scenario's run file and derives, apart from any drawing, what
``scripts/visualize.py`` draws: one counter channel over its limit, each
sensor's state on each stored frame for the configured layout and the
searched one, the layouts' first alarms from the step-resolved arrival maps,
the uniform playback clock, the flow state in force at a time, where each
event enters the room, and the share of each class deposited. A later
interactive viewer reads the same derived frames.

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
# The layouts' names on every frame (prompt 109).
CONFIGURED = "configured"
SEARCHED = "searched"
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
_SCENARIO_KEYS = ("file", "title", "speed", "still")
_SETTINGS_KEYS = (
    "runs",
    "grid",
    "channel",
    "colour",
    "video",
    "searched_layout",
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
    end : float or None
        The playback's last simulated time, seconds; None for the run's end.
    """

    name: str
    file: str
    title: str
    speed: float
    still: float
    end: float | None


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
        libx264's constant rate factor, 0 to 51: lower is larger and
        closer to the frames drawn.
    lead : float
        Seconds of simulated time shown before the first onset, non-negative.
    searched : tuple[SensorPosition, ...]
        The searched layout.
    searched_source : str
        Where the searched layout comes from.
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
    searched: tuple[SensorPosition, ...]
    searched_source: str
    deposition_sizes: tuple[float, ...]
    scenarios: tuple[ScenarioSettings, ...]

    def scenario(self, name: str) -> ScenarioSettings:
        """The settings of the scenario NAME; KeyError if there is none."""
        for entry in self.scenarios:
            if entry.name == name:
                return entry
        known = ", ".join(entry.name for entry in self.scenarios)
        raise KeyError(f"no scenario {name!r} in the settings; they hold {known}")

    def run_path(self, name: str) -> Path:
        """The run file of the scenario NAME."""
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
        If a value is out of range: a non-positive speed or size, a colour
        range not around the limit, an odd video size, a negative still or
        lead, a crf above 51, an end not after the still, a grid not of the form NxM, a
        repeated scenario or sensor name, or a colour map matplotlib does
        not know.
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
    fps = _count(video["fps"], "video.fps")
    crf = _count(video["crf"], "video.crf")
    if crf > MAX_CRF:
        raise ValueError(f"video.crf must be at most {MAX_CRF}, got {crf}")
    lead = _number(video["lead"], "video.lead")
    if lead < 0.0:
        raise ValueError(f"video.lead must be non-negative, got {lead}")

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
        searched=tuple(sensors),
        searched_source=_text(layout["source"], "searched_layout.source"),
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
    flows : dict[str, np.ndarray]
        Fingerprint to the state's [2, ny, nx] cell-centre velocities, m/s,
        NaN at SOLID cells (``cell_velocities``).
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
    flows: dict[str, np.ndarray]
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


def cell_velocities(u: np.ndarray, v: np.ndarray, live: np.ndarray) -> np.ndarray:
    """The face velocities averaged to the cell centres, NaN at SOLID cells.

    Parameters
    ----------
    u : np.ndarray
        [ny, nx + 1], m/s.
    v : np.ndarray
        [ny + 1, nx], m/s.
    live : np.ndarray
        [ny, nx] bool.

    Returns
    -------
    np.ndarray
        [2, ny, nx]: u and v at the centres.
    """
    uc = 0.5 * (u[:, :-1] + u[:, 1:])
    vc = 0.5 * (v[:-1, :] + v[1:, :])
    out = np.stack([uc, vc])
    out[:, ~live] = np.nan
    return out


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
        shown channel is not a configured class, or a sensor's cell is SOLID.
    KeyError
        If the file has no frames, no ``/arrival/`` or no flow state of an
        interval.
    """
    path = settings.run_path(name)
    if not path.exists():
        raise FileNotFoundError(f"no run file at {path}")
    run = RunFile(path)
    mapping = run.read_config().mapping
    config = SimConfig.from_dict(mapping)
    if config.scenario is None:
        raise ValueError(f"{path} records no scenario section")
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
    flows = {}
    for _, _, fingerprint in spans:
        if fingerprint not in flows:
            state = run.read_flow_state(fingerprint).state
            flows[fingerprint] = cell_velocities(state.u, state.v, live)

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
        flows=flows,
        share_above=share,
        deposited=deposited,
    )


def _scientific(value: float) -> str:
    """VALUE to four significant figures as 1.234e-5 (no padded exponent)."""
    mantissa, exponent = f"{value:.3e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _alarm(scenario: ScenarioFrames, layout: str) -> str:
    """A layout's first alarm on the shown channel as the table prints it."""
    if scenario.starts_dirty:
        return "none printed"
    first = scenario.first_alarm(layout)
    return "never" if math.isinf(first) else f"{first:.3f}"


def table_text(scenarios: Sequence[ScenarioFrames], settings: Settings) -> str:
    """The pass's control table, generated from the derived frames.

    Parameters
    ----------
    scenarios : Sequence[ScenarioFrames]
        The scenarios, in the table's order.
    settings : Settings
        Supplies the deposition sizes.

    Returns
    -------
    str
        A Markdown table: per scenario, each layout's first alarm on the
        shown channel (from ``/arrival/``), the stored frames on which each
        searched sensor is on and the two classes' deposited shares; then
        the frames each configured sensor is on where the room starts dirty,
        and the searched layout's worst first alarm over every channel and
        every release event.
    """
    first = scenarios[0]
    channel_um = first.config.particle_sizes[first.channel] * 1.0e6
    small, large = (
        first.config.particle_sizes[class_of(first.config, d)] * 1.0e6
        for d in settings.deposition_sizes
    )
    lines = [
        f"| Scenario | First alarm, configured | First alarm, searched, {channel_um:g} um "
        f"channel (s) | Frames each searched sensor is on | Deposited share, "
        f"{small:g} um | Deposited share, {large:g} um |",
        "|---|---|---|---|---|---|",
    ]
    notes = []
    worst = -math.inf
    units = 0
    for scenario in scenarios:
        on = scenario.states[SEARCHED].sum(axis=0)
        shares = [
            _scientific(scenario.deposited[class_of(scenario.config, d)])
            for d in settings.deposition_sizes
        ]
        lines.append(
            f"| {scenario.name} | {_alarm(scenario, CONFIGURED)} | "
            f"{_alarm(scenario, SEARCHED)} | {', '.join(str(n) for n in on)} | "
            f"{shares[0]} | {shares[1]} |"
        )
        if scenario.starts_dirty:
            counts = scenario.states[CONFIGURED].sum(axis=0)
            listed = ", ".join(str(n) for n in counts[:-1])
            notes.append(
                f"The {scenario.name} scenario's configured sensors are on for "
                f"{listed} and {counts[-1]} frames."
            )
        else:
            alarms = scenario.first_alarms[SEARCHED]
            worst = max(worst, float(alarms.max()))
            units += alarms.size
    notes.append(
        f"Over all {units} units (release event and channel), the searched "
        f"layout's worst first alarm is {worst:.4f} s."
    )
    return "\n".join(lines) + "\n\n" + "\n".join(notes) + "\n"

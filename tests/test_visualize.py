"""Tests of the Phase 7 renderer's data side and drawing (prompts 109 and 109b).

Small run files on 80x30 are written in ``tmp_path`` with the product room
as their base, so each test controls the fields, the arrival map and the
flow states it reads. Each test names the planted defect it was shown to
catch (``results/builder109/plants/``). A test that a picture shows the
right thing reads its pixels or the artists the axes hold, not a flag
(prompt 109b: the arrowheads of both flow states were drawn on every frame
while the flags said one).
"""

from __future__ import annotations

import itertools
import re
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import visual_frames as vf  # noqa: E402 -- scripts/ is not a package; path set above
import visualize  # noqa: E402 -- scripts/ is not a package; path set above

from src.config import SimConfig  # noqa: E402 -- follows the scripts path
from src.io_manager import CUMULATIVE, PER_CLASS, ArrivalRecord, RunFile  # noqa: E402
from src.mesh import SOLID, Mesh  # noqa: E402 -- follows the scripts path
from src.monitor import contaminating_events  # noqa: E402 -- follows the scripts path
from src.scenarios import ScenarioManager  # noqa: E402 -- follows the scripts path
from src.solver_staggered import FlowState  # noqa: E402 -- follows the scripts path
from src.solver_transport import MassBudget  # noqa: E402 -- follows the scripts path

CONFIGS = ROOT / "configs"
GRID = (80, 30)
PROVENANCE = {
    "commit": "test",
    "started": "2026-12-10T00:00:00",
    "machine": "test-machine",
    "concurrent": 0,
}
# The 0.5 um channel's limit in the product file, particles per cubic metre.
LIMIT = 3520.0
DUST = {
    "name": "dust",
    "start": 1.0,
    "duration": 1.0,
    "source": {
        "x_start": 3.8,
        "x_end": 3.9,
        "y_start": 2.0,
        "y_end": 2.1,
        "emission": [1.0e4] * 5,
    },
}
DOOR = {
    "name": "door_open",
    "start": 1.0,
    "duration": 1.0,
    "replace": {
        "segment": "door",
        "with": [
            {
                "name": "door_in",
                "type": "velocity_inlet",
                "location": "left",
                "y_start": 0.0,
                "y_end": 1.0,
                "velocity": 0.25,
                "turbulence_intensity": 0.05,
                "dissipation_length": 0.1,
                "concentration": [1.0e7, 1.0e6, 3.5e5, 8.0e4, 3.0e3],
            },
            {
                "name": "door_out",
                "type": "fixed_flow_outlet",
                "location": "left",
                "y_start": 1.0,
                "y_end": 2.1,
                "velocity": 0.25,
            },
        ],
    },
}
DIRTY = {"name": "dirty", "start": 0.0, "initial": {"threshold_factor": 100.0}}
# A supply panel that carries particles for a second: an event of the kind Set.
LEAK = {
    "name": "panel_leak",
    "start": 1.0,
    "duration": 1.0,
    "set": {
        "segment": "hepa_supply",
        "keys": {"hepa_filtered": False, "concentration": [1.0e3] * 5},
    },
}
# The k-th distinct flow state of a test run is uniform at k times this, m/s.
BASE_FLOW = (0.1, -0.05)
# The budget every frame of a test run carries: a source and two surfaces, so
# a share that drops the source or reads one surface is wrong.
SUPPLIED = 1.0 + 3.0 + 4.0
DEPOSITED = 0.25 + 0.5
FieldsAt = Callable[[float, np.ndarray], dict[int, np.ndarray]]


def zero_fields(t: float, live: np.ndarray) -> dict[int, np.ndarray]:
    """Every class zero at every frame."""
    return {k: np.zeros(live.shape) for k in range(5)}


def write_run(
    tmp_path: Path,
    name: str,
    events: list,
    frame_times: tuple[float, ...],
    fields_at: FieldsAt = zero_fields,
    first_above: float | np.ndarray | None = None,
    counting: str = CUMULATIVE,
    t_end: float = 3.0,
) -> Path:
    """A run file of EVENTS on 80x30 at FRAME_TIMES with its flow states and maps.

    Each flow state is uniform, through the equipment too: the k-th
    distinct state, in the intervals' order, is k times ``BASE_FLOW``, so
    the states differ. The arrival map holds FIRST_ABOVE (a value, or an
    [ny, nx] array) at every event and channel (inf when None), NaN at
    SOLID cells. Every frame's budget supplies ``SUPPLIED`` and deposits
    ``DEPOSITED`` on two surfaces.
    """
    mapping = {
        "scenario": {
            "base": str(CONFIGS / "clean_room_default.yaml"),
            "events": events,
        },
        "domain": {"nx": GRID[0], "ny": GRID[1]},
        "solver": {"t_end": t_end, "output_interval": 100},
        "transport": {"cfl_number": 0.4},
    }
    config = SimConfig.from_dict(mapping)
    mesh = Mesh(config)
    live = mesh.cell_type != SOLID
    ny, nx = live.shape
    path = tmp_path / f"{name}_{GRID[0]}x{GRID[1]}.h5"
    run = RunFile(path)
    run.write_config(mapping, **PROVENANCE)
    seen: list[str] = []
    for interval in ScenarioManager(config, mesh).intervals():
        if interval.fingerprint in seen:
            continue
        seen.append(interval.fingerprint)
        state = FlowState(
            u=np.full((ny, nx + 1), BASE_FLOW[0] * len(seen)),
            v=np.full((ny + 1, nx), BASE_FLOW[1] * len(seen)),
            p=np.zeros((ny, nx)),
            stop_reason=None,
            outer=0,
        )
        run.write_flow_state(
            interval.fingerprint,
            state,
            wall_seconds=0.0,
            stage_seconds={},
            rule_readings={},
            convergence=None,
        )
    budget = MassBudget(initial=1.0, inflow=3.0, source=4.0)
    budget.deposited["floor"] = 0.25
    budget.deposited["obstacle"] = 0.5
    for step, t in enumerate(frame_times):
        run.write_frame(step, t, fields_at(t, live), [budget] * 5)
    events_on = contaminating_events(config.scenario)
    maps = np.full((len(events_on), 5, ny, nx), np.inf)
    if first_above is not None:
        maps[:] = first_above
    maps[:, :, ~live] = np.nan
    run.write_arrival(
        ArrivalRecord(
            thresholds=np.array(config.class_thresholds()),
            event_names=tuple(e for e, _ in events_on),
            onsets=np.array([t for _, t in events_on]),
            first_above=maps,
            t_final=float(frame_times[-1]),
            counting=counting,
        )
    )
    return path


def settings_mapping(tmp_path: Path, names: tuple[str, ...]) -> dict:
    """A valid settings mapping reading the run files in TMP_PATH."""
    return {
        "runs": str(tmp_path),
        "grid": f"{GRID[0]}x{GRID[1]}",
        "channel": 0.5e-6,
        "colour": {"map": "magma_r", "low": 0.01, "high": 1000.0},
        "video": {"width": 1280, "height": 720, "fps": 30, "crf": 23, "lead": 0.5},
        "motion": {
            "life": 1.2,
            "fade": 0.13,
            "max_step": 0.02,
            "seed": 7,
            "white_above": 0.7,
        },
        "searched_layout": {
            "source": "test",
            "sensors": [
                {"name": "door_low", "x": 0.138, "y": 0.113},
                {"name": "door_high", "x": 0.062, "y": 0.562},
                {"name": "litho_west", "x": 3.188, "y": 2.038},
                {"name": "litho_east", "x": 3.738, "y": 2.038},
            ],
        },
        "labels": {
            "server_rack": "Server rack",
            "litho_tool": "Lithography tool",
            "etch_chamber": "Etch chamber",
            "hood_bench": "Hood bench",
            "dust": "Dust release",
            "door_open": "Open door",
            "panel_leak": "Leaking filter panel",
        },
        "deposition_sizes": [0.1e-6, 5.0e-6],
        "scenarios": {
            name: {
                "file": name,
                "title": f"The {name} test",
                "speed": 2.0,
                "still": 1.5,
                "tracers": 300,
                "trail": 0.3,
            }
            for name in names
        },
    }


def write_settings(tmp_path: Path, mapping: dict) -> Path:
    """MAPPING as a settings file in TMP_PATH."""
    path = tmp_path / "visualize.yaml"
    path.write_text(yaml.safe_dump(mapping), encoding="utf-8")
    return path


def load(tmp_path: Path, name: str) -> vf.ScenarioFrames:
    """The scenario NAME's derived frames under the test settings."""
    path = write_settings(tmp_path, settings_mapping(tmp_path, (name,)))
    return vf.load_scenario(vf.load_settings(path), name)


MOTION = vf.MotionSettings(life=1.2, fade=0.13, max_step=0.02, seed=7, white_above=0.7)


def tracers(
    sc: vf.ScenarioFrames, start: float, speed: float = 1.0, fps: int = 30
) -> vf.Tracers:
    """300 tracers on SC from START under the test motion settings."""
    return vf.Tracers(
        sc, speed=speed, fps=fps, count=300, trail=0.3, motion=MOTION, start=start
    )


def in_air(sc: vf.ScenarioFrames, points: np.ndarray) -> np.ndarray:
    """Whether each point is inside the room and in a non-SOLID cell.

    Written apart from ``Tracers``, which the tests check against it.
    """
    x, y = points[:, 0], points[:, 1]
    i = np.searchsorted(sc.x_faces, x, side="right") - 1
    j = np.searchsorted(sc.y_faces, y, side="right") - 1
    inside = (i >= 0) & (i < sc.live.shape[1]) & (j >= 0) & (j < sc.live.shape[0])
    out = np.zeros(len(points), dtype=bool)
    out[inside] = sc.live[j[inside], i[inside]]
    return out


@pytest.mark.unit
class TestChannel:
    def test_field_and_state_read_the_channel_not_the_class(
        self, tmp_path: Path
    ) -> None:
        """Classes 0.5 and 1 um at half the limit each: the channel is at it.

        Neither class alone reaches the 0.5 um channel's limit; their sum
        does, so every live cell's ratio is 1 and every sensor is on. Defect
        caught: the channel's own class alone read for the field and the
        state (ratio 0.5, every sensor off).
        """

        def halves(t: float, live: np.ndarray) -> dict[int, np.ndarray]:
            fields = zero_fields(t, live)
            fields[2] = np.where(live, 0.5 * LIMIT, 0.0)
            fields[3] = np.where(live, 0.5 * LIMIT, 0.0)
            return fields

        write_run(tmp_path, "sum", [DUST], (1.0, 2.0, 3.0), halves, 1.0)
        sc = load(tmp_path, "sum")
        assert sc.members == (4, 3, 2)
        assert sc.limit == LIMIT
        assert np.all(sc.ratio[:, sc.live] == 1.0)
        assert np.all(np.isnan(sc.ratio[:, ~sc.live]))
        for name in (vf.CONFIGURED, vf.SEARCHED):
            assert sc.states[name].all()

    def test_a_reading_exactly_at_the_limit_is_on(self, tmp_path: Path) -> None:
        """The 0.5 um class at exactly the limit from 2 s on: on from that frame.

        Defect caught: on only above the limit (every sensor off at every
        frame).
        """

        def at_limit(t: float, live: np.ndarray) -> dict[int, np.ndarray]:
            fields = zero_fields(t, live)
            if t >= 2.0:
                fields[2] = np.where(live, LIMIT, 0.0)
            return fields

        write_run(tmp_path, "edge", [DUST], (0.0, 1.0, 2.0, 3.0), at_limit, 2.0)
        sc = load(tmp_path, "edge")
        for name in (vf.CONFIGURED, vf.SEARCHED):
            assert sc.states[name].tolist() == [[False] * 4] * 2 + [[True] * 4] * 2
        assert sc.share_above == pytest.approx([0.0, 0.0, 1.0, 1.0], rel=1e-12)

    def test_each_layout_reads_its_own_cells_in_order(self, tmp_path: Path) -> None:
        """A different value at each of the eight sensors' cells, in each layout's.

        Over eight frames the configured sensors are on for 1, 2, 3 and 4
        frames and the searched for 5, 6, 7 and 0; the arrival map crosses
        at a different time at each cell. Defect caught: the configured
        cells read for both layouts (the searched counts 1, 2, 3, 4), and
        any reordering of a layout's sensors.
        """
        write_run(tmp_path, "probe", [DUST], (0.0, 3.0))
        probe = load(tmp_path, "probe")
        configured = probe.layout(vf.CONFIGURED).cells
        searched = probe.layout(vf.SEARCHED).cells
        assert len(set(configured) | set(searched)) == 8
        on_for = dict(zip(configured + searched, (1, 2, 3, 4, 5, 6, 7, 0), strict=True))
        crossing = np.full(probe.live.shape, np.inf)
        for n, (j, i) in enumerate(configured + searched):
            crossing[j, i] = 1.0 + 0.1 * (n + 1)

        def per_cell(t: float, live: np.ndarray) -> dict[int, np.ndarray]:
            fields = zero_fields(t, live)
            for (j, i), count in on_for.items():
                fields[2][j, i] = 2 * LIMIT if t < 2 + count else 0.5 * LIMIT
            return fields

        # Every frame after the map's last crossing, as a march's would be.
        frames = tuple(float(2 + n) for n in range(8))
        write_run(tmp_path, "cells", [DUST], frames, per_cell, first_above=crossing)
        sc = load(tmp_path, "cells")
        assert sc.states[vf.CONFIGURED].sum(axis=0).tolist() == [1, 2, 3, 4]
        assert sc.states[vf.SEARCHED].sum(axis=0).tolist() == [5, 6, 7, 0]
        assert sc.latencies[vf.CONFIGURED][0] == pytest.approx([0.1, 0.2, 0.3, 0.4])
        assert sc.latencies[vf.SEARCHED][0] == pytest.approx([0.5, 0.6, 0.7, 0.8])
        settings = vf.load_settings(tmp_path / "visualize.yaml")
        text = vf.table_text([sc], settings)
        x = [float(lay.positions[0, 0]) for lay in sc.layouts]
        for label, first, at, on, last in (
            ("Original four", "0.10", x[0], "1, 2, 3, 4", "5.00"),
            ("Best four", "0.50", x[1], "5, 6, 7, 0", "8.00"),
        ):
            assert (
                f"| cells | {label} | {first} s after onset, the sensor at "
                f"x = {at:.2f} m | {on} | 8 | {last} |"
            ) in text

    def test_sensor_states_on_a_planted_reading(self) -> None:
        """One cell just below, at and above the limit; another cell never read."""
        channel = np.zeros((3, 2, 2))
        channel[:, 0, 1] = [LIMIT * (1 - 1e-12), LIMIT, LIMIT * 2]
        channel[:, 1, 0] = 10 * LIMIT
        states = vf.sensor_states(channel, [(0, 1)], LIMIT)
        assert states.tolist() == [[False], [True], [True]]

    def test_a_per_class_arrival_map_is_refused(self, tmp_path: Path) -> None:
        """An /arrival/ of the per-class counting is not the channel shown."""
        write_run(tmp_path, "old", [DUST], (0.0, 3.0), counting=PER_CLASS)
        with pytest.raises(ValueError, match="per_class"):
            load(tmp_path, "old")

    def test_a_missing_run_file_is_named(self, tmp_path: Path) -> None:
        """No run file: a FileNotFoundError naming the path it looked for."""
        path = write_settings(tmp_path, settings_mapping(tmp_path, ("absent",)))
        with pytest.raises(FileNotFoundError, match=r"absent_80x30.h5"):
            vf.load_scenario(vf.load_settings(path), "absent")


@pytest.mark.unit
class TestClock:
    TIMES = np.array([0.0, 0.3, 0.37, 1.0, 1.07])

    def test_the_latest_stored_frame_at_or_before_each_instant(self) -> None:
        """Unevenly spaced frames: never the next frame, even when it is nearer.

        Defect caught: the nearest frame (0.35 s shows 0.37, 0.9 s shows 1.0,
        both in the future).
        """
        instants = [0.0, 0.29, 0.3, 0.35, 0.37, 0.9, 1.0, 1.06, 2.0]
        shown = [vf.frame_index(self.TIMES, t) for t in instants]
        assert shown == [0, 0, 1, 1, 2, 2, 3, 3, 4]
        for t, index in zip(instants, shown, strict=True):
            assert self.TIMES[index] <= t

    def test_an_instant_before_the_first_frame_is_refused(self) -> None:
        """Nothing was stored before the first frame."""
        with pytest.raises(ValueError, match="before the first stored frame"):
            vf.frame_index(self.TIMES + 1.0, 0.5)

    def test_the_playback_clock_is_uniform_and_ends_at_the_end(self) -> None:
        """2 s at 4 times real time and 10 fps: steps of 0.4 s, the end kept."""
        times = vf.playback_times(8.0, 10.0, 4.0, 10)
        assert times == pytest.approx([8.0, 8.4, 8.8, 9.2, 9.6, 10.0])
        odd = vf.playback_times(8.0, 9.9, 4.0, 10)
        assert odd[-1] == 9.9
        assert np.diff(odd[:-1]) == pytest.approx([0.4] * 4)
        with pytest.raises(ValueError, match="after the start"):
            vf.playback_times(2.0, 2.0, 1.0, 30)

    def test_a_run_files_uneven_frames_play_on_the_clock(self, tmp_path: Path) -> None:
        """The frames of a run file, unevenly spaced, shown by the uniform clock."""
        times = (0.0, 0.36, 0.43, 1.0, 1.07, 1.43, 2.0, 3.0)
        write_run(tmp_path, "uneven", [DUST], times)
        sc = load(tmp_path, "uneven")
        clock = vf.playback_times(0.0, 3.0, 1.0, 10)
        shown = np.array([vf.frame_index(sc.times, t) for t in clock])
        assert np.all(sc.times[shown] <= clock + vf.CLOCK_ATOL)
        assert np.all(np.diff(shown) >= 0)
        assert shown[4] == 1  # 0.4 s shows 0.36 s's frame, never 0.43 s's


@pytest.mark.unit
class TestFlow:
    def test_the_flow_state_drawn_changes_at_the_events_edges(
        self, tmp_path: Path
    ) -> None:
        """The door open from 1 to 2 s: its state over [1, 2), the base around it.

        Defect caught: always the first state (the base state drawn while the
        door is open).
        """
        write_run(tmp_path, "door", [DOOR], (0.0, 1.0, 1.5, 2.0, 3.0))
        sc = load(tmp_path, "door")
        base, door = sc.spans[0][2], sc.spans[1][2]
        assert base != door
        drawn = [vf.flow_at(sc.spans, t) for t in (0.0, 0.99, 1.0, 1.5, 2.0, 3.0)]
        assert drawn == [base, base, door, door, base, base]
        with pytest.raises(ValueError, match="outside"):
            vf.flow_at(sc.spans, 3.5)

    def test_the_stored_faces_are_kept(self, tmp_path: Path) -> None:
        """The flow states are the stored faces, [ny, nx + 1] and [ny + 1, nx]."""
        write_run(tmp_path, "door", [DOOR], (0.0, 1.0, 3.0))
        sc = load(tmp_path, "door")
        ny, nx = sc.live.shape
        base, door = sc.faces[sc.spans[0][2]], sc.faces[sc.spans[1][2]]
        assert base.u.shape == (ny, nx + 1) and base.v.shape == (ny + 1, nx)
        assert np.all(base.u == BASE_FLOW[0]) and np.all(base.v == BASE_FLOW[1])
        assert np.all(door.u == 2 * BASE_FLOW[0]) and np.all(door.v == 2 * BASE_FLOW[1])

    def test_faces_of_two_grids_or_not_finite_are_refused(self) -> None:
        """A FaceVelocity is the faces of one grid, every value finite."""
        with pytest.raises(ValueError, match="one grid"):
            vf.FaceVelocity(u=np.zeros((3, 5)), v=np.zeros((3, 4)))
        u = np.zeros((3, 5))
        u[1, 2] = np.nan
        with pytest.raises(ValueError, match="not finite"):
            vf.FaceVelocity(u=u, v=np.zeros((4, 4)))

    def test_where_each_kind_of_event_enters(self, tmp_path: Path) -> None:
        """A replaced segment, a source's box and a set segment, each placed.

        The door's inflowing piece on the left wall from 0 to 1 m; the
        dust's box; the supply panel along the ceiling from 0.5 to 7.5 m.
        """
        cases = (
            ("door", DOOR, ("edge", 0.0, 0.0, 0.0, 1.0)),
            ("dust", DUST, ("box", 3.8, 3.9, 2.0, 2.1)),
            ("leak", LEAK, ("edge", 0.5, 7.5, 3.0, 3.0)),
        )
        for name, event, (kind, x0, x1, y0, y1) in cases:
            write_run(tmp_path, name, [event], (0.0, 1.0, 3.0))
            (mark,) = load(tmp_path, name).events
            assert mark.name == event["name"]
            assert (mark.start, mark.end, mark.kind) == (1.0, 2.0, kind)
            assert (mark.x0, mark.x1, mark.y0, mark.y1) == pytest.approx(
                (x0, x1, y0, y1)
            )


@pytest.mark.unit
class TestLatency:
    def test_the_latency_comes_from_the_arrival_map(self, tmp_path: Path) -> None:
        """The map's crossing at 1.32 s, the first lit frame at 1.49 s: 0.32 s.

        Defect caught: the first lit frame's time less the onset (0.49 s).
        """

        def from_149(t: float, live: np.ndarray) -> dict[int, np.ndarray]:
            fields = zero_fields(t, live)
            if t >= 1.49:
                fields[4] = np.where(live, 2 * LIMIT, 0.0)
            return fields

        frames = (0.0, 1.0, 1.49, 2.0, 3.0)
        write_run(tmp_path, "lat", [DUST], frames, from_149, first_above=1.32)
        sc = load(tmp_path, "lat")
        assert sc.onsets == (("dust", 1.0),)
        assert not sc.starts_dirty
        expected = 1.32 - 1.0
        for name in (vf.CONFIGURED, vf.SEARCHED):
            assert sc.latencies[name].tolist() == [[expected] * 4]
            assert sc.first_alarm(name) == expected
            assert sc.first_alarms[name].tolist() == [[expected] * 5]

    def test_a_layout_never_reached_has_no_alarm(self, tmp_path: Path) -> None:
        """An arrival map of inf at every cell: no alarm, printed as never, and no last frame."""
        write_run(tmp_path, "none", [DUST], (0.0, 3.0))
        sc = load(tmp_path, "none")
        assert np.isinf(sc.first_alarm(vf.SEARCHED))
        text = vf.table_text([sc], vf.load_settings(tmp_path / "visualize.yaml"))
        for label in vf.LAYOUT_LABELS.values():
            assert f"| none | {label} | never | 0, 0, 0, 0 | 2 | none |" in text

    def test_a_room_that_starts_dirty_prints_no_latency(self, tmp_path: Path) -> None:
        """An initial condition: contamination at t = 0, so no first alarm."""

        def dirty(t: float, live: np.ndarray) -> dict[int, np.ndarray]:
            fields = zero_fields(t, live)
            if t < 2.0:
                fields[4] = np.where(live, 2 * LIMIT, 0.0)
            return fields

        write_run(tmp_path, "clean", [DIRTY], (0.0, 1.0, 2.0, 3.0), dirty, 0.0)
        sc = load(tmp_path, "clean")
        assert sc.starts_dirty
        assert sc.events == ()
        settings = vf.load_settings(tmp_path / "visualize.yaml")
        text = vf.table_text([sc], settings)
        for label in vf.LAYOUT_LABELS.values():
            row = f"| clean | {label} | lit at the start | 2, 2, 2, 2 | 4 | 1.00 |"
            assert row in text

    def test_a_frame_lit_before_its_arrival_is_refused(self, tmp_path: Path) -> None:
        """Prompt 123, done 4: the first lights against the arrival map.

        One searched sensor's cell above the limit in the frame at 2.0 s,
        which its map reaches at 2.3 s, or never; at 2.0 s or before, the two
        agree. Defect caught: the frames' limit or cells not the map's.
        """
        write_run(tmp_path, "dust", [DUST], (0.0, 3.0))
        j, i = load(tmp_path, "dust").layout(vf.SEARCHED).cells[2]

        def one_cell(t: float, live: np.ndarray) -> dict[int, np.ndarray]:
            fields = zero_fields(t, live)
            if t >= 2.0:
                fields[4][j, i] = 2 * LIMIT
            return fields

        frames = (0.0, 1.0, 2.0, 3.0)
        for name, arrives in (("before", 1.7), ("at", 2.0)):
            write_run(tmp_path, name, [DUST], frames, one_cell, arrives)
            sc = load(tmp_path, name)
            assert sc.first_alarm(vf.SEARCHED) == pytest.approx(arrives - 1.0)
        for name, arrives in (("after", 2.3), ("never", None)):
            write_run(tmp_path, name, [DUST], frames, one_cell, arrives)
            with pytest.raises(
                ValueError, match=r"litho_west is on in the frame at 2\.0"
            ):
                load(tmp_path, name)

    @pytest.mark.parametrize("name", ["dust", "etch_chamber"])
    def test_a_name_with_no_words_is_refused(self, tmp_path: Path, name: str) -> None:
        """An event or an obstacle the settings give no label: no identifier reaches a frame."""
        write_run(tmp_path, "dust", [DUST], (0.0, 3.0))
        mapping = settings_mapping(tmp_path, ("dust",))
        del mapping["labels"][name]
        settings = vf.load_settings(write_settings(tmp_path, mapping))
        with pytest.raises(KeyError, match=f"labels gives {name} "):
            vf.load_scenario(settings, "dust")


@pytest.mark.unit
class TestMotion:
    def test_a_tracer_moves_at_the_air_speed_times_the_playback_speed(
        self, tmp_path: Path
    ) -> None:
        """Uniform air, the playback clock: each tracer moves u speed / fps a frame.

        Carried along a video's clock at 2 times real time and 30 frames per
        second, the speed the renderer hands the tracers. Defect caught: the
        speed left out (the air moving at real time on the screen while the
        plume runs at twice it).
        """
        write_run(tmp_path, "dust", [DUST], (0.0, 1.0, 2.0, 3.0))
        sc = load(tmp_path, "dust")
        speed, fps = 2.0, 30
        clock = vf.playback_times(0.5, 3.0, speed, fps)
        moving = tracers(sc, float(clock[0]), speed=speed, fps=fps)
        expected = np.array(BASE_FLOW) * speed / fps
        for t in clock[1:10]:
            before = moving.positions.copy()
            moving.advance(float(t))
            kept = ~moving.reseeded
            assert kept.sum() > 200
            moved = moving.positions[kept] - before[kept]
            assert np.abs(moved - expected).max() < 1e-12

    def test_the_state_in_force_drives_the_tracers(self, tmp_path: Path) -> None:
        """The door open from 1 to 2 s moves the air twice as fast, then not.

        Read from the tracers' motion over half a second before, inside and
        after the door's interval, and across its opening edge, where the
        state changes at once (to within one step). Defect caught: always
        the first state (the base state's motion while the door is open).
        """
        write_run(tmp_path, "door", [DOOR], (0.0, 1.0, 2.0, 3.0))
        sc = load(tmp_path, "door")
        base = np.array(BASE_FLOW)
        windows = (
            (0.3, 0.8, 0.5 * base),
            (0.8, 1.2, 0.2 * base + 0.2 * 2 * base),
            (1.3, 1.8, 0.5 * 2 * base),
            (2.2, 2.7, 0.5 * base),
        )
        for t0, t1, expected in windows:
            moving = tracers(sc, t0)
            before = moving.positions.copy()
            moving.advance(t1)
            kept = ~moving.reseeded
            assert kept.sum() > 50
            moved = moving.positions[kept] - before[kept]
            step_error = 2 * np.abs(base) * MOTION.max_step
            assert np.all(np.abs(moved - expected) <= step_error + 1e-12)

    def test_no_tracer_in_a_solid_or_outside_the_room(self, tmp_path: Path) -> None:
        """300 frames of air blowing through the equipment and out of the room.

        The test flow crosses the equipment's faces, as the room's stored
        flow never does, so tracers reach solids and walls on every frame.
        After each frame every tracer is in the room's air, and each either
        moved with the air or was reseeded. Defects caught: the reseeding
        left out (tracers enter the equipment and leave the room), and a
        tracer that meets a solid held there instead of reseeded (it piles
        up at the face).
        """
        write_run(tmp_path, "far", [DUST], (0.0, 20.0), t_end=20.0)
        sc = load(tmp_path, "far")
        speed, fps = 2.0, 30
        moving = tracers(sc, 0.0, speed=speed, fps=fps)
        expected = np.array(BASE_FLOW) * speed / fps
        renewed = 0
        for t in vf.playback_times(0.0, 20.0, speed, fps)[1:]:
            before = moving.positions.copy()
            moving.advance(float(t))
            assert in_air(sc, moving.positions).all()
            kept = ~moving.reseeded
            assert np.abs(moving.positions[kept] - before[kept] - expected).max() < 1e-9
            renewed += int(moving.reseeded.sum())
        assert renewed > 1000

    def test_the_trails_fade_and_follow_the_path(self, tmp_path: Path) -> None:
        """A trail's segments run along the path, weighted toward the head."""
        write_run(tmp_path, "dust", [DUST], (0.0, 1.0, 2.0, 3.0))
        sc = load(tmp_path, "dust")
        moving = tracers(sc, 1.0)
        trails = moving.trails()
        n = moving.positions.shape[0]
        m = trails.segments.shape[0] // n
        assert m == vf.TRAIL_SEGMENTS
        assert trails.weight.min() >= 0.0 and trails.weight.max() <= 1.0
        newest = trails.segments[(m - 1) * n :]
        assert np.array_equal(newest[:, 1], moving.positions)
        settled = ~moving.reseeded & (moving.ages > MOTION.fade)
        weight = trails.weight.reshape(m, n)[:, settled]
        assert np.all(np.diff(weight, axis=0) > 0.0)

    def test_the_tracers_do_not_run_backward(self, tmp_path: Path) -> None:
        """An instant before the tracers' time is refused."""
        write_run(tmp_path, "dust", [DUST], (0.0, 3.0))
        moving = tracers(load(tmp_path, "dust"), 2.0)
        with pytest.raises(ValueError, match="cannot go back"):
            moving.advance(1.0)


@pytest.mark.unit
class TestTable:
    def test_the_table_rows(self, tmp_path: Path) -> None:
        """The dust test run's rows and its deposited share.

        Both surfaces over initial, inflow and source: 0.75 / 8. Defects
        caught: the source left out of the supply (0.75 / 4), and one
        surface summed (0.25 / 8).
        """
        write_run(tmp_path, "dust", [DUST], (0.0, 1.0, 3.0), first_above=1.5)
        settings_path = write_settings(tmp_path, settings_mapping(tmp_path, ("dust",)))
        settings = vf.load_settings(settings_path)
        sc = vf.load_scenario(settings, "dust")
        assert sc.deposited.tolist() == [DEPOSITED / SUPPLIED] * 5
        text = vf.table_text([sc], settings)
        near_door = float(sc.layouts[0].positions[0, 0])
        for label, x in (("Original four", near_door), ("Best four", 0.138)):
            row = (
                f"| dust | {label} | 0.50 s after onset, the sensor at x = {x:.2f} m | "
                "0, 0, 0, 0 | 3 | none |"
            )
            assert row in text
        assert "| dust | 9.375e-2 | 9.375e-2 |" in text

    def test_the_first_sensor_is_the_earliest(self, tmp_path: Path) -> None:
        """The third searched sensor reached first: the table names its position."""
        write_run(tmp_path, "dust", [DUST], (0.0, 3.0))
        sc = load(tmp_path, "dust")
        first_above = np.full(sc.live.shape, 1.9)
        first_above[sc.layout(vf.SEARCHED).cells[2]] = 1.25
        write_run(tmp_path, "third", [DUST], (0.0, 3.0), first_above=first_above)
        sc = load(tmp_path, "third")
        text = vf.table_text([sc], vf.load_settings(tmp_path / "visualize.yaml"))
        assert "| Best four | 0.25 s after onset, the sensor at x = 3.19 m |" in text

    def test_a_share_with_nothing_supplied_is_nan(self) -> None:
        """No particles supplied: no share."""
        assert np.isnan(vf.deposited_share(MassBudget(initial=0.0)))


def _drop(mapping: dict, *path: str) -> None:
    """Remove the key at PATH."""
    for key in path[:-1]:
        mapping = mapping[key]
    del mapping[path[-1]]


def _put(mapping: dict, value: object, *path: str) -> None:
    """Set the key at PATH to VALUE."""
    for key in path[:-1]:
        mapping = mapping[key]
    mapping[path[-1]] = value


REFUSALS = [
    ("missing section", lambda m: _drop(m, "colour"), KeyError, "missing colour"),
    ("unknown key", lambda m: _put(m, 1, "speed"), KeyError, "unknown keys speed"),
    (
        "end outside a scenario",
        lambda m: _put(m, 5.0, "video", "end"),
        KeyError,
        "unknown keys end",
    ),
    (
        "bool speed",
        lambda m: _put(m, True, "scenarios", "s", "speed"),
        TypeError,
        "number",
    ),
    (
        "zero speed",
        lambda m: _put(m, 0.0, "scenarios", "s", "speed"),
        ValueError,
        "positive",
    ),
    ("text channel", lambda m: _put(m, "0.5 um", "channel"), TypeError, "number"),
    ("odd width", lambda m: _put(m, 1281, "video", "width"), ValueError, "even"),
    (
        "another frame size",
        lambda m: _put(m, 1920, "video", "width"),
        ValueError,
        "1280x720",
    ),
    ("crf zero", lambda m: _put(m, 0, "video", "crf"), ValueError, "positive"),
    ("missing motion", lambda m: _drop(m, "motion"), KeyError, "missing motion"),
    (
        "fade over half the life",
        lambda m: _put(m, 0.7, "motion", "fade"),
        ValueError,
        "half",
    ),
    ("zero step", lambda m: _put(m, 0.0, "motion", "max_step"), ValueError, "max_step"),
    ("bool seed", lambda m: _put(m, True, "motion", "seed"), TypeError, "seed"),
    ("negative seed", lambda m: _put(m, -1, "motion", "seed"), ValueError, "seed"),
    (
        "white outside the range",
        lambda m: _put(m, 5000.0, "motion", "white_above"),
        ValueError,
        "colour range",
    ),
    (
        "no tracers",
        lambda m: _put(m, 0, "scenarios", "s", "tracers"),
        ValueError,
        "tracers",
    ),
    (
        "bool tracers",
        lambda m: _put(m, True, "scenarios", "s", "tracers"),
        TypeError,
        "tracers",
    ),
    (
        "zero trail",
        lambda m: _put(m, 0.0, "scenarios", "s", "trail"),
        ValueError,
        "trail",
    ),
    ("bool fps", lambda m: _put(m, True, "video", "fps"), TypeError, "int"),
    ("crf above 51", lambda m: _put(m, 52, "video", "crf"), ValueError, "crf"),
    ("negative lead", lambda m: _put(m, -1.0, "video", "lead"), ValueError, "lead"),
    ("range above 1", lambda m: _put(m, 2.0, "colour", "low"), ValueError, "bracket"),
    (
        "unknown map",
        lambda m: _put(m, "rainbowish", "colour", "map"),
        ValueError,
        "map",
    ),
    ("bad grid", lambda m: _put(m, "320 by 120", "grid"), ValueError, "320x120"),
    (
        "repeated sensor",
        lambda m: _put(
            m,
            m["searched_layout"]["sensors"][0]["name"],
            "searched_layout",
            "sensors",
            1,
            "name",
        ),
        ValueError,
        "repeats",
    ),
    (
        "no sensors",
        lambda m: _put(m, [], "searched_layout", "sensors"),
        ValueError,
        "non-empty",
    ),
    ("one size", lambda m: _put(m, [0.1e-6], "deposition_sizes"), ValueError, "two"),
    (
        "end before the still",
        lambda m: _put(m, 1.0, "scenarios", "s", "end"),
        ValueError,
        "after the still",
    ),
    (
        "negative still",
        lambda m: _put(m, -1.0, "scenarios", "s", "still"),
        ValueError,
        "still",
    ),
    (
        "empty title",
        lambda m: _put(m, " ", "scenarios", "s", "title"),
        TypeError,
        "title",
    ),
    ("no scenarios", lambda m: _put(m, {}, "scenarios"), ValueError, "at least one"),
    ("not a mapping", lambda m: _put(m, [1], "video"), TypeError, "video"),
]


@pytest.mark.unit
class TestSettings:
    def test_the_projects_settings_file_loads(self) -> None:
        """configs/display/visualize.yaml: the five scenarios and round 3's best four."""
        settings = vf.load_settings()
        assert [s.name for s in settings.scenarios] == [
            "door",
            "dust",
            "breach",
            "seal",
            "clean",
        ]
        assert [(s.x, s.y) for s in settings.searched] == [
            (1.4875, 0.5125),
            (3.1875, 0.5125),
            (5.6875, 0.5125),
            (6.3875, 0.5125),
        ]
        # As the table the settings name prints them, to its three decimals.
        tables = vf.REPO_ROOT / settings.searched_source.split(",")[0]
        row = next(
            line
            for line in tables.read_text(encoding="utf-8").splitlines()
            if line.startswith("| this round's records | 2068 of")
        )
        points = [
            (float(x), float(y))
            for x, y in re.findall(r"\((\d\.\d+), (\d\.\d+)\)", row)
        ]
        assert len(points) == 4
        for (x, y), sensor in zip(points, settings.searched, strict=True):
            assert max(abs(x - sensor.x), abs(y - sensor.y)) <= 0.00051
        assert settings.runs == vf.REPO_ROOT / "results" / "builder121" / "runs"
        assert settings.run_path("door").name == "door_320x120.h5"
        assert settings.scenario("clean").end is None
        # Three quarters of prompt 109's speeds, at 60 frames per second.
        assert [s.speed for s in settings.scenarios] == [3.0, 6.0, 6.0, 6.0, 12.0]
        assert (settings.fps, settings.crf) == (60, 28)
        with pytest.raises(KeyError, match="no scenario"):
            settings.scenario("fire")

    def test_the_projects_labels_are_plain_words(self) -> None:
        """Every label of configs/display/visualize.yaml reads as words (test 123, S-T1).

        A capital, then lower-case words apart by single spaces, and never the
        configured name again. Each piece of equipment and each contaminating
        event of the five scenarios has one. Defect caught: ``litho_tool:
        litho_tool``.
        """
        labels = vf.load_settings().labels
        for name, label in labels.items():
            assert re.fullmatch(r"[A-Z][a-z]+( [a-z]+)*", label), (name, label)
            assert label != name
        named = set()
        for path in CONFIGS.glob("scenario_*.yaml"):
            if path.name == "scenario_equipment_dust_downjets.yaml":
                continue  # the parked room's, drawn in no video
            config = SimConfig(path)
            named |= {o.name for o in config.obstacles}
            named |= {event.name for event in vf.contaminating(config)}
        assert named == set(labels)
        assert len(named) == 8

    def test_a_valid_mapping_loads(self, tmp_path: Path) -> None:
        """The test mapping with an end: it loads, the end kept."""
        mapping = settings_mapping(tmp_path, ("s",))
        mapping["scenarios"]["s"]["end"] = 2.5
        settings = vf.load_settings(write_settings(tmp_path, mapping))
        assert settings.scenario("s").end == 2.5
        assert settings.runs == tmp_path

    @pytest.mark.parametrize(
        ("change", "error", "match"),
        [refusal[1:] for refusal in REFUSALS],
        ids=[refusal[0] for refusal in REFUSALS],
    )
    def test_the_settings_refusals(
        self,
        tmp_path: Path,
        change: Callable[[dict], None],
        error: type[Exception],
        match: str,
    ) -> None:
        """Each malformed settings file is refused at load, naming what is wrong."""
        mapping = settings_mapping(tmp_path, ("s",))
        change(mapping)
        with pytest.raises(error, match=match):
            vf.load_settings(write_settings(tmp_path, mapping))

    def test_a_missing_file_and_a_class_not_configured(self, tmp_path: Path) -> None:
        """No settings file; a channel of a diameter the run has no class of."""
        with pytest.raises(FileNotFoundError, match="no settings file"):
            vf.load_settings(tmp_path / "absent.yaml")
        config = SimConfig(CONFIGS / "clean_room_default.yaml")
        assert vf.class_of(config, 0.5e-6) == 2
        with pytest.raises(ValueError, match="no particle class"):
            vf.class_of(config, 0.7e-6)


@pytest.mark.unit
class TestDrawing:
    def test_the_room_holds_trails_and_no_streamline(self, tmp_path: Path) -> None:
        """The room's axes hold the trails and no arrowhead or streamline.

        Read from the artists the figure holds, not a visibility flag: a
        streamplot's arrowheads are patches of their own, which hiding its
        arrows collection does not reach (prompt 109b, the defect). The event
        mark shows while the door is open. Defect caught: the static
        streamlines of every flow state put back.
        """
        write_run(tmp_path, "door", [DOOR], (0.0, 1.0, 1.5, 2.0, 3.0))
        sc = load(tmp_path, "door")
        settings = vf.load_settings(tmp_path / "visualize.yaml")
        renderer = visualize.FrameRenderer(sc, settings)
        try:
            for t, open_door in ((0.5, False), (1.6, True), (2.5, False)):
                assert renderer.draw(t) == vf.frame_index(sc.times, t)
                assert renderer.fig.findobj(FancyArrowPatch) == []
                lines = [
                    c
                    for c in renderer.room.collections
                    if isinstance(c, LineCollection)
                ]
                assert lines == [renderer.trails]
                assert len(renderer.trails.get_segments()) > 0
                _, artist, label = renderer.event_artists[0]
                assert artist.get_visible() == open_door == label.get_visible()
            renderer.save(tmp_path / "still.png")
        finally:
            renderer.close()
        assert (tmp_path / "still.png").stat().st_size > 0

    def test_the_picture_differs_between_two_flow_states(self, tmp_path: Path) -> None:
        """One instant, one seed, two flow states in force: two pictures.

        The door's state at 1.5 s against the same run with the base state
        in force throughout; only the air's motion differs, so the trails
        and so the pixels do.
        """
        write_run(tmp_path, "door", [DOOR], (0.0, 1.0, 1.5, 2.0, 3.0))
        sc = load(tmp_path, "door")
        base_only = replace(sc, spans=((0.0, 3.0, sc.spans[0][2]),))
        settings = vf.load_settings(tmp_path / "visualize.yaml")
        pictures = []
        for scenario in (sc, base_only):
            renderer = visualize.FrameRenderer(scenario, settings)
            try:
                renderer.draw(1.6)
                pictures.append(renderer.rgb())
            finally:
                renderer.close()
        differ = np.any(pictures[0] != pictures[1], axis=2)
        assert differ.sum() > 100

    def test_the_scale_and_its_label_follow_the_settings(self, tmp_path: Path) -> None:
        """Another colour range and channel: the ticks and the label follow.

        Defect caught: the ticks or the channel's label written as literals.
        """
        write_run(tmp_path, "dust", [DUST], (0.0, 3.0))
        mapping = settings_mapping(tmp_path, ("dust",))
        mapping["colour"].update(low=0.001, high=100.0)
        mapping["channel"] = 1.0e-6
        settings = vf.load_settings(write_settings(tmp_path, mapping))
        renderer = visualize.FrameRenderer(vf.load_scenario(settings, "dust"), settings)
        try:
            bar = renderer.image.colorbar
            labels = [tick.get_text() for tick in bar.ax.get_yticklabels()]
            texts = [text.get_text() for text in renderer.fig.texts]
        finally:
            renderer.close()
        assert labels == ["0.001", "0.01", "0.1", "limit", "10", "100"]
        assert "1 micrometres\nand larger,\ntimes the limit" in texts
        # What lights a sensor, with the run's own limit on that channel.
        limit = vf.load_scenario(settings, "dust").limit
        assert (
            f"A sensor lights at the limit: {limit:,.0f} particles of 1 micrometres "
            "and larger per cubic metre."
        ) in texts

    def test_the_words_round_the_room_do_not_overlap(self, tmp_path: Path) -> None:
        """The title, the rule, the clock, the share, the note and the axis's label apart.

        At the widest each gets: every cell above the limit and the fastest
        scenario's speed.
        """

        def full(t: float, live: np.ndarray) -> dict[int, np.ndarray]:
            fields = zero_fields(t, live)
            fields[2] = np.where(live, 2 * LIMIT, 0.0)
            return fields

        write_run(tmp_path, "s", [DIRTY], (0.0, 3.0), full, 0.0)
        mapping = settings_mapping(tmp_path, ("s",))
        mapping["scenarios"]["s"].update(
            speed=12.0, title=vf.load_settings().scenario("clean").title
        )
        settings = vf.load_settings(write_settings(tmp_path, mapping))
        renderer = visualize.FrameRenderer(vf.load_scenario(settings, "s"), settings)
        try:
            renderer.draw(1.0)
            # An axis places its label when the figure is drawn.
            renderer.fig.canvas.draw()
            canvas = renderer.fig.canvas.get_renderer()
            drawn = [*renderer.fig.texts, renderer.strip.xaxis.label]
            boxes = {t.get_text(): t.get_window_extent(canvas) for t in drawn}
        finally:
            renderer.close()
        assert "air above the limit: 100.0%" in boxes
        for (a, one), (b, other) in itertools.combinations(boxes.items(), 2):
            assert not one.overlaps(other), (a, b)
        assert all(box.x0 >= 0 and box.x1 <= 1280 for box in boxes.values())

    @pytest.mark.parametrize("event", [DUST, DOOR, LEAK, DIRTY])
    def test_every_word_on_a_frame_is_a_visitors(
        self, tmp_path: Path, event: dict
    ) -> None:
        """Prompt 123: every text drawn, at the event and after it, holds no identifier."""
        first = None if "initial" not in event else 0.0
        write_run(tmp_path, "s", [event], (0.0, 1.0, 1.5, 3.0), first_above=first)
        sc = load(tmp_path, "s")
        settings = vf.load_settings(tmp_path / "visualize.yaml")
        renderer = visualize.FrameRenderer(sc, settings)
        words = []
        try:
            for t in (0.5, 1.5, 2.9):
                renderer.draw(t)
                words += [text.get_text() for text in renderer.fig.findobj(match=Text)]
        finally:
            renderer.close()
        assert {"Original four", "Best four", "Etch chamber"} <= set(words)
        named = [o.name for o in sc.config.obstacles] + [event["name"]]
        for text in words:
            assert not re.search(r"\w_\w|\bum\b|\bsearched\b|\bconfigured\b", text), (
                text
            )
            assert text not in named
            assert text.isascii() or text.replace("\N{MINUS SIGN}", "-").isascii()

    def test_the_note_about_the_best_four_is_on_every_frame(
        self, tmp_path: Path
    ) -> None:
        """What the best four were placed for, whole and shown before, at and after the event.

        The only words that say the best four were not chosen for the event
        drawn (test 123, S-T2). Defect caught: the note empty.
        """
        write_run(tmp_path, "s", [DUST], (0.0, 1.0, 1.5, 3.0))
        sc = load(tmp_path, "s")
        renderer = visualize.FrameRenderer(
            sc, vf.load_settings(tmp_path / "visualize.yaml")
        )
        try:
            for t in (0.5, 1.5, 2.9):
                renderer.draw(t)
                notes = [
                    text
                    for text in renderer.fig.texts
                    if text.get_text().startswith("Best four: ")
                ]
                assert len(notes) == 1
                assert len(notes[0].get_text().split()) > 4
                assert notes[0].get_visible()
                canvas = renderer.fig.canvas.get_renderer()
                box = notes[0].get_window_extent(canvas)
                assert box.width > 0 and box.x0 >= 0 and box.y0 >= 0
        finally:
            renderer.close()

    def test_two_renders_with_one_seed_are_equal(self, tmp_path: Path) -> None:
        """The same still twice is equal to the pixel; another seed is not.

        Defect caught: the generator left unseeded.
        """
        write_run(tmp_path, "door", [DOOR], (0.0, 1.0, 1.5, 2.0, 3.0))
        sc = load(tmp_path, "door")
        settings = vf.load_settings(tmp_path / "visualize.yaml")
        reseeded = replace(settings, motion=replace(settings.motion, seed=8))
        pictures = []
        for each in (settings, settings, reseeded):
            renderer = visualize.FrameRenderer(sc, each)
            try:
                renderer.draw(1.6)
                pictures.append(renderer.rgb())
            finally:
                renderer.close()
        assert np.array_equal(pictures[0], pictures[1])
        assert not np.array_equal(pictures[0], pictures[2])

    def test_the_status_texts(self, tmp_path: Path) -> None:
        """None ever, none yet, the first, and a dirty room's sensors and all-dark time."""

        def from_149(t: float, live: np.ndarray) -> dict[int, np.ndarray]:
            fields = zero_fields(t, live)
            if t >= 1.49:
                fields[4] = np.where(live, 2 * LIMIT, 0.0)
            return fields

        def dirty(t: float, live: np.ndarray) -> dict[int, np.ndarray]:
            fields = zero_fields(t, live)
            if t < 2.0:
                fields[4] = np.where(live, 2 * LIMIT, 0.0)
            return fields

        frames = (0.0, 1.0, 1.49, 2.0, 3.0)
        write_run(tmp_path, "lat", [DUST], frames, from_149, first_above=1.32)
        write_run(tmp_path, "none", [DUST], (0.0, 3.0))
        write_run(tmp_path, "clean", [DIRTY], (0.0, 1.0, 2.0, 3.0), dirty, 0.0)
        path = write_settings(
            tmp_path, settings_mapping(tmp_path, ("lat", "none", "clean"))
        )
        settings = vf.load_settings(path)
        cases = (
            ("lat", 1.2, vf.SEARCHED, "none lit yet"),
            ("lat", 1.5, vf.SEARCHED, "first lit 0.32 s after it began"),
            ("none", 2.0, vf.SEARCHED, "no sensor lights"),
            ("clean", 1.0, vf.CONFIGURED, "4 of 4 sensors lit"),
            ("clean", 2.5, vf.CONFIGURED, "all dark from 2 s"),
        )
        for name, t, layout, text in cases:
            renderer = visualize.FrameRenderer(
                vf.load_scenario(settings, name), settings
            )
            try:
                renderer.draw(t)
                assert renderer.status[layout].get_text() == text
            finally:
                renderer.close()

    def test_the_report_check(self, tmp_path: Path) -> None:
        """The table's block in a report: matched, differing, and absent."""
        text = "| a | b |\n"
        report = tmp_path / "report.md"
        report.write_text(f"before\n{visualize.table_block(text)}\nafter\n")
        assert visualize.check_table(text, report)
        assert not visualize.check_table("| a | c |\n", report)
        report.write_text("no markers\n")
        with pytest.raises(ValueError, match="holds no"):
            visualize.check_table(text, report)

    def test_the_command_line_draws_a_still(self, tmp_path: Path) -> None:
        """``stills --scenario NAME --at T`` writes NAME.png into the out folder."""
        write_run(tmp_path, "dust", [DUST], (0.0, 1.0, 2.0, 3.0))
        path = write_settings(tmp_path, settings_mapping(tmp_path, ("dust",)))
        out = tmp_path / "stills"
        argv = ["--settings", str(path), "stills", "--scenario", "dust"]
        assert visualize.main([*argv, "--at", "1.5", "--out", str(out)]) == 0
        assert (out / "dust.png").stat().st_size > 0


@pytest.mark.unit
class TestVideo:
    def test_a_two_frame_video_encodes_and_reads_back(self, tmp_path: Path) -> None:
        """Two 64x48 frames: H.264, yuv420p, 64x48, two frames, index first.

        Read back with the same pinned ffmpeg. Defects caught: one frame
        dropped (a count of 1), the size swapped (48x64), and the index left
        at the end (a page cannot start playing before the whole file loads).
        """
        imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
        frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(2)]
        frames[1][:, :32] = 255
        path = tmp_path / "two.mp4"
        assert visualize.encode(iter(frames), path, (64, 48), 30, 23) == 2
        reader = imageio_ffmpeg.read_frames(str(path))
        meta = next(reader)
        read = list(reader)
        assert meta["size"] == (64, 48)
        assert meta["codec"].startswith("h264")
        assert meta["pix_fmt"].startswith("yuv420p")
        assert len(read) == 2
        assert all(len(frame) == 64 * 48 * 3 for frame in read)
        first = np.frombuffer(read[1], dtype=np.uint8).reshape(48, 64, 3)
        assert first[:, :28].mean() > 200 and first[:, 36:].mean() < 50
        data = path.read_bytes()
        assert data.index(b"moov") < data.index(b"mdat")

    def test_the_encoder_refuses_odd_sizes_and_wrong_frames(
        self, tmp_path: Path
    ) -> None:
        """yuv420p needs even sizes; every frame must be the video's size."""
        pytest.importorskip("imageio_ffmpeg")
        with pytest.raises(ValueError, match="even"):
            visualize.encode(iter([]), tmp_path / "odd.mp4", (63, 48), 30, 23)
        wrong = [np.zeros((48, 64, 3), dtype=np.uint8), np.zeros((40, 64, 3), np.uint8)]
        with pytest.raises(ValueError, match="frame 1"):
            visualize.encode(iter(wrong), tmp_path / "wrong.mp4", (64, 48), 30, 23)

    def test_the_command_line_writes_a_video(self, tmp_path: Path) -> None:
        """``videos`` on a 3 s run at 2x and 30 fps from 0 s (1 s of lead): 46 frames."""
        imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
        write_run(tmp_path, "dust", [DUST], (0.0, 1.0, 2.0, 3.0), first_above=1.5)
        mapping = settings_mapping(tmp_path, ("dust",))
        mapping["video"]["lead"] = 1.0
        path = write_settings(tmp_path, mapping)
        out = tmp_path / "videos"
        argv = ["--settings", str(path), "videos", "--out", str(out)]
        assert visualize.main(argv) == 0
        reader = imageio_ffmpeg.read_frames(str(out / "dust.mp4"))
        meta = next(reader)
        assert meta["size"] == (1280, 720)
        assert sum(1 for _ in reader) == 46


@pytest.mark.unit
class TestDeposition:
    def test_the_command_line_draws_the_figure(self, tmp_path: Path) -> None:
        """``deposition`` writes the figure from the runs' last budgets."""
        write_run(tmp_path, "dust", [DUST], (0.0, 1.0, 3.0), first_above=1.5)
        write_run(tmp_path, "door", [DOOR], (0.0, 1.0, 3.0), first_above=1.5)
        path = write_settings(tmp_path, settings_mapping(tmp_path, ("dust", "door")))
        figure = tmp_path / "deposition.png"
        argv = ["--settings", str(path), "deposition", "--out", str(figure)]
        assert visualize.main(argv) == 0
        assert figure.stat().st_size > 0

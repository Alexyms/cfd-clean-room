"""The release batch on 80x30 (REQ-D01, prompt 112).

What is tested, each against a computation of its own and each shown failing
on a plant:

- The steady background is zero for the room's normal operation, and a supply
  carrying a concentration is refused.
- The lattice leaves out every spot whose box meets a SOLID cell or an
  opening's exclusion, and keeps prompt 110's positions.
- Linearity: one spot run at two release sizes gives readings in their ratio
  and the same record per unit release.
- A spot's record equals the record of a direct ``scripts/run_scenario.py``
  run of the same release, made here from the scenario file by hand.
- A batch killed between spots, and during one, resumes to the records of an
  unbroken batch.
- The batch file holds what the model's release record states
  (``System-model/generated/RECORDS.json``): every dataset, its shape, dtype
  and unit, and every constraint, each checked by code of its own here.
- The reference (``src/decision_reference.py``) reads the batch file and answers
  from it as a scan of the kept run's raw frames does: its reader, its reach,
  detection and clean times, and its coverage over the batch's spots, each
  compared with a scan or a count made here from the raw HDF5 file.

The release is the equipment dust scenario's source, rescheduled to start at
1 s and last 2 s so the runs are seconds long; the room is
``configs/clean_room_default.yaml`` on 80x30 under the reference backend.
"""

import json
import math
import re
import shutil
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml

from src import decision_reference as dr
from src import release_batch as rb
from src.config import SimConfig
from src.mesh import SOLID, Mesh
from src.monitor import sensor_cells
from src.placement import candidates

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
RECORDS_JSON = ROOT / "System-model" / "generated" / "RECORDS.json"
COARSE = {"nx": 80, "ny": 30}
# ADR-011 G's imbalance tolerance on 80x30 at the base's t_end, as the other
# 80x30 scenario tests state it.
COARSE_MASS_IMBALANCE_TOL = 1.0e-4 * 1.2 * (0.1 * 0.1) / 60.0
ONSET, DURATION = 1.0, 2.0
COMMIT = "test"


def write_spec(folder: Path, **run: object) -> Path:
    """A batch configuration for 80x30: two lattice spots and prompt 110's 3.8 m one."""
    scenario = yaml.safe_load(
        (CONFIGS / "scenario_equipment_dust.yaml").read_text(encoding="utf-8")
    )
    scenario["scenario"]["base"] = str(CONFIGS / "clean_room_default.yaml")
    (event,) = scenario["scenario"]["events"]
    event["start"], event["duration"] = ONSET, DURATION
    (folder / "scenario.yaml").write_text(yaml.safe_dump(scenario), encoding="utf-8")
    document = yaml.safe_load(
        (CONFIGS / "decision" / "release_batch.yaml").read_text(encoding="utf-8")
    )
    batch = document["batch"]
    batch["base"] = str(CONFIGS / "clean_room_default.yaml")
    batch["scenario"] = str(folder / "scenario.yaml")
    batch["backend"] = "reference"
    batch["spacing"] = 4.0
    batch["extra_spots"] = [[3.8, 2.0]]
    batch["run"].update(
        {
            "first_end": 6.0,
            "extension": 4.0,
            "cap": 14.0,
            "hold": 3.0,
            "output_interval": 5,
        }
    )
    batch["run"].update(run)
    batch["overrides"] = {
        "domain": dict(COARSE),
        "solver": {"mass_imbalance_tol": COARSE_MASS_IMBALANCE_TOL},
    }
    path = folder / "spec.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def coarse(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The 80x30 batch's set-up, its flow file and one unbroken batch's file."""
    folder = tmp_path_factory.mktemp("coarse")
    spec = rb.load_spec(write_spec(folder))
    done = rb.setup(spec)
    flow_yaml = folder / "flow.yaml"
    flow_yaml.write_text(
        yaml.safe_dump(rb.spot_scenario(spec, done.spots, 0, spec.first_end)),
        encoding="utf-8",
    )
    flow = folder / "flow.h5"
    log = folder / "flow.log"
    assert rb.script_runner([str(flow_yaml), "--out", str(flow), "--quiet"], log) == 0
    space = rb.Workspace(folder / "unbroken")
    rb.run_batch(done, flow, space)
    rb.write_batch(done, space, folder / "unbroken.h5", COMMIT, flow)
    return {
        "folder": folder,
        "spec": spec,
        "done": done,
        "flow": flow,
        "space": space,
        "batch": folder / "unbroken.h5",
    }


def datasets(path: Path) -> dict:
    """Every dataset and attribute of an HDF5 file."""
    out = {}
    with h5py.File(path, "r") as handle:
        for name, value in handle.attrs.items():
            out[f"@{name}"] = np.asarray(value)
        for name in handle:
            out[name] = handle[name][()]
    return out


def same_files(a: Path, b: Path) -> None:
    left, right = datasets(a), datasets(b)
    assert sorted(left) == sorted(right)
    for name in left:
        assert np.array_equal(left[name], right[name], equal_nan=False) or (
            left[name].dtype.kind == "f"
            and np.array_equal(left[name], right[name], equal_nan=True)
        ), name


# ---------------------------------------------------------------------------
# The background, the lattice, the points and the ladder
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTheRoom:
    """What the batch works out before any run."""

    def test_the_normal_operation_background_is_zero(self) -> None:
        """The control: the product room's supply is HEPA filtered and carries nothing."""
        rb.check_background(SimConfig(CONFIGS / "clean_room_default.yaml"))

    def test_a_supply_carrying_a_concentration_is_refused(self) -> None:
        """The plant: the supply given a concentration of its own."""
        raw = yaml.safe_load(
            (CONFIGS / "clean_room_default.yaml").read_text(encoding="utf-8")
        )
        supply = raw["boundaries"]["hepa_supply"]
        supply.pop("hepa_filtered")
        supply["concentration"] = [1.0, 0.0, 0.0, 0.0, 0.0]
        with pytest.raises(rb.BackgroundError, match="hepa_supply"):
            rb.check_background(SimConfig.from_dict(raw))

    def test_a_run_not_at_zero_before_the_release_is_refused(
        self, tmp_path: Path
    ) -> None:
        """Every record checks its run's frames before the release."""
        path = tmp_path / "run.h5"
        live = np.ones((2, 3), dtype=bool)
        with h5py.File(path, "w") as handle:
            group = handle.create_group("transport")
            group["times"] = np.array([0.0, 0.5, 1.5])
            group["C_0"] = np.zeros((3, 2, 3))
            group["C_0"][1, 1, 1] = 1.0e-300
        points = rb.Points(
            np.array([[0, 0]]), ("",), np.zeros(1, bool), np.zeros((1, 2))
        )
        with pytest.raises(rb.BackgroundError):
            rb.frame_series(path, points, live, (0,), 1.0, 1.0)

    def test_the_ladder_spans_the_floor_over_the_largest_size_to_the_limit_over_the_smallest(
        self,
    ) -> None:
        spec = rb.load_spec(CONFIGS / "decision" / "release_batch.yaml")
        levels = rb.ladder(spec, 3520.0)
        assert levels[0] == pytest.approx(1.0 / 100.0)
        assert levels[-1] >= 3520.0 / 0.01 > levels[-2]
        assert np.allclose(np.diff(np.log10(levels)), 1.0 / 8.0)

    def test_no_spot_meets_a_solid_cell_or_an_opening(self) -> None:
        """Each spot's cells, found here by their centres, are air and none excluded."""
        spec = rb.load_spec(CONFIGS / "decision" / "release_batch.yaml")
        config = rb.room_config(spec)
        mesh = Mesh(config)
        spots = rb.release_spots(spec, config, mesh)
        free = candidates(mesh, config, ["free"], config.placement.standoff)
        allowed = {(int(j), int(i)) for j, i in free}
        for x0, x1, y0, y1 in spots.boxes:
            cells = [
                (j, i)
                for j, y in enumerate(mesh.yc)
                for i, x in enumerate(mesh.xc)
                if x0 <= x <= x1 and y0 <= y <= y1
            ]
            assert cells and all(c in allowed for c in cells), (x0, y0)
        for x, y in spec.extra_spots:
            assert rb.spot_name(x, y) in spots.names
        assert int(spots.extra.sum()) == len(spec.extra_spots)

    @pytest.mark.parametrize("room", ["vents", "vents_failed"])
    def test_a_venting_rooms_batch_is_the_defaults_in_its_own_room(
        self, room: str
    ) -> None:
        """Prompt 124: read side by side, the rooms' records may differ in the room alone.

        The two extra spots left out are the ones the rack's fan discharge
        covers: put back, the batch refuses them.
        """
        folder = CONFIGS / "decision"

        def read(name: str) -> dict:
            text = (folder / f"{name}.yaml").read_text(encoding="utf-8")
            return yaml.safe_load(text)["batch"]

        default, venting = read("release_batch"), read(f"release_batch_{room}")
        assert venting.pop("base") == f"../clean_room_{room}.yaml"
        default.pop("base")
        every, kept = default.pop("extra_spots"), venting.pop("extra_spots")
        assert venting == default
        left_out = [spot for spot in every if spot not in kept]
        assert left_out == [[1.6, 2.0], [2.1, 2.0]]
        assert kept == [spot for spot in every if spot not in left_out]
        spec = rb.load_spec(folder / f"release_batch_{room}.yaml")
        config = rb.room_config(spec)
        mesh = Mesh(config)
        assert int(rb.release_spots(spec, config, mesh).extra.sum()) == len(kept)
        for spot in left_out:
            with pytest.raises(ValueError, match="SOLID cell or an opening"):
                rb.release_spots(
                    replace(spec, extra_spots=(tuple(spot),)), config, mesh
                )

    def test_an_extra_spot_inside_a_tool_is_refused(self, tmp_path: Path) -> None:
        """The plant: an extra spot inside the litho tool."""
        document = yaml.safe_load(
            (CONFIGS / "decision" / "release_batch.yaml").read_text(encoding="utf-8")
        )
        document["batch"]["base"] = str(CONFIGS / "clean_room_default.yaml")
        document["batch"]["scenario"] = str(CONFIGS / "scenario_equipment_dust.yaml")
        document["batch"]["extra_spots"] = [[3.5, 1.0]]
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(document), encoding="utf-8")
        spec = rb.load_spec(path)
        config = rb.room_config(spec)
        with pytest.raises(ValueError, match="SOLID cell or an opening"):
            rb.release_spots(spec, config, Mesh(config))

    def test_the_points_are_the_candidates_then_the_sensors(self) -> None:
        config = SimConfig(CONFIGS / "clean_room_default.yaml")
        mesh = Mesh(config)
        points = rb.record_points(config, mesh)
        p = config.placement
        found = candidates(
            mesh, config, p.mount, p.standoff, stand_height=p.stand_height
        )
        sensors = sensor_cells(config, mesh)
        assert np.array_equal(points.cells[: len(found)], found)
        assert [tuple(c) for c in points.cells[len(found) :]] == list(sensors)
        assert points.names[len(found) :] == tuple(s.name for s in config.sensors)


@pytest.mark.unit
class TestTheConfigurationRefused:
    """A batch's file that says something else is refused by name (prompt 127)."""

    @pytest.mark.parametrize(
        ("keys", "value", "kind", "named"),
        [
            ((), None, ValueError, "no batch section"),
            (("base",), "", TypeError, "batch.base must be a non-empty string"),
            (("spacing",), "wide", TypeError, "batch.spacing must be a number"),
            (("spacing",), True, TypeError, "batch.spacing must be a number"),
            (("spacing",), 0.0, ValueError, "batch.spacing must be positive"),
            (("extra_spots",), "none", TypeError, "extra_spots must be a list"),
            (("extra_spots",), [[3.8]], TypeError, "extra_spots[0] must be [x, y]"),
            (("ladder",), 3, TypeError, "batch.ladder must be a mapping"),
            (("ladder", "sizes"), [1.0], TypeError, "sizes must be [smallest"),
            (("ladder", "sizes"), [2.0, 1.0], ValueError, "smallest first"),
            (("ladder", "levels_per_decade"), 8.0, TypeError, "must be an int"),
            (("ladder", "levels_per_decade"), 7, ValueError, "must be at least 8"),
            (("run", "cap"), 5.0, ValueError, "cap must be at least"),
            (("scenario",), "absent.yaml", ValueError, "is not a file"),
        ],
    )
    def test_each_by_name(
        self,
        tmp_path: Path,
        keys: tuple[str, ...],
        value: object,
        kind: type[Exception],
        named: str,
    ) -> None:
        path = write_spec(tmp_path)
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        section = document
        if keys:
            for key in ("batch", *keys[:-1]):
                section = section[key]
            section[keys[-1]] = value
        else:
            document = {"page": {}}
        path.write_text(yaml.safe_dump(document), encoding="utf-8")
        with pytest.raises(kind, match=re.escape(named)):
            rb.load_spec(path)

    def test_another_spacing_changes_the_spacing_alone(self, tmp_path: Path) -> None:
        spec = rb.load_spec(write_spec(tmp_path))
        assert rb.with_spacing(spec, 0.4) == replace(spec, spacing=0.4)

    def test_a_release_scenario_with_two_events_is_refused(
        self, tmp_path: Path
    ) -> None:
        spec = rb.load_spec(write_spec(tmp_path))
        scenario = yaml.safe_load(spec.scenario.read_text(encoding="utf-8"))
        scenario["scenario"]["events"] *= 2
        spec.scenario.write_text(yaml.safe_dump(scenario), encoding="utf-8")
        with pytest.raises(ValueError, match="holds one source event"):
            rb.source_box(spec)

    def test_two_spots_of_one_name_are_refused(self, tmp_path: Path) -> None:
        spec = rb.load_spec(write_spec(tmp_path))
        near = replace(spec, extra_spots=((3.8, 2.0), (3.802, 2.0)))
        config = rb.room_config(near)
        with pytest.raises(ValueError, match="two spots share a name"):
            rb.release_spots(near, config, Mesh(config))

    def test_a_channel_of_no_class_is_refused(self, tmp_path: Path) -> None:
        config = rb.room_config(rb.load_spec(write_spec(tmp_path)))
        with pytest.raises(ValueError, match="no class of diameter 7e-07 m"):
            rb.channel_of(config, 7.0e-7)

    def test_no_stands_where_the_room_mounts_none(self, tmp_path: Path) -> None:
        config = rb.room_config(rb.load_spec(write_spec(tmp_path)))
        mesh = Mesh(config)
        cells = rb.record_points(config, mesh).cells
        assert rb.stand_only(config, mesh, cells).any()
        walls = [m for m in config.placement.mount if m != "stand"]
        config.placement = replace(config.placement, mount=walls)
        assert not rb.stand_only(config, mesh, cells).any()


@pytest.mark.unit
class TestTheCandidateRules:
    """Prompt 120, AUD-09: the rules that read the room's geometry, on the product room.

    Each mask against a computation of its own here, from the configuration
    file's numbers and the mesh's cell centres: a stand over a floor
    return's span, a point within the standoff of the door's leaf, and a
    point in a run of air narrower than the bound along its row or column,
    found by walking the cells. What makes each bite is asserted, and the
    plant of each is in TestTheCandidateRulesPlants.
    """

    WIDTH = 0.5
    CLEARANCE = 1.0

    def room(self) -> tuple[SimConfig, Mesh, np.ndarray, dict]:
        config = SimConfig(CONFIGS / "clean_room_default.yaml")
        mesh = Mesh(config)
        cells = rb.record_points(config, mesh).cells
        found = rb.candidate_exclusions(
            config, mesh, cells, ["door"], self.WIDTH, self.CLEARANCE
        )
        return config, mesh, cells, found

    def test_stands_over_a_floor_return(self) -> None:
        config, mesh, cells, found = self.room()
        raw = yaml.safe_load((CONFIGS / "clean_room_default.yaml").read_text("utf-8"))
        spans = [
            (b["x_start"], b["x_end"])
            for b in raw["boundaries"].values()
            if b.get("location") == "bottom" and b["type"] != "wall"
        ]
        assert len(spans) == 4
        stands = rb.stand_only(config, mesh, cells)
        x = mesh.xc[cells[:, 1]]
        want = np.array(
            [
                stands[n] and any(a <= x[n] <= b for a, b in spans)
                for n in range(len(cells))
            ]
        )
        assert np.array_equal(found[dr.ON_FLOOR_RETURNS], want)
        assert want.any() and (stands & ~want).any()

    def test_points_on_the_doors_leaf(self) -> None:
        _, mesh, cells, found = self.room()
        raw = yaml.safe_load((CONFIGS / "clean_room_default.yaml").read_text("utf-8"))
        door = raw["boundaries"]["door"]
        assert door["location"] == "left"
        standoff = raw["placement"]["standoff"]
        x, y = mesh.xc[cells[:, 1]], mesh.yc[cells[:, 0]]
        want = (x <= standoff) & (door["y_start"] <= y) & (y <= door["y_end"])
        assert np.array_equal(found[dr.ON_DOOR_LEAVES], want)
        # What makes it bite: points on the left wall above the door stay.
        assert want.any() and ((x <= standoff) & ~want).any()

    def test_points_in_a_narrow_gap(self) -> None:
        config, mesh, cells, found = self.room()
        solid = mesh.cell_type == SOLID
        ny, nx = solid.shape
        narrow = np.zeros_like(solid)
        for j in range(ny):
            runs = np.split(
                np.arange(nx), np.nonzero(np.diff(solid[j].astype(int)))[0] + 1
            )
            for run in runs:
                if (
                    not solid[j, run[0]]
                    and mesh.x[run[-1] + 1] - mesh.x[run[0]] < self.WIDTH - 1e-9
                ):
                    narrow[j, run] = True
        for i in range(nx):
            runs = np.split(
                np.arange(ny), np.nonzero(np.diff(solid[:, i].astype(int)))[0] + 1
            )
            for run in runs:
                if (
                    not solid[run[0], i]
                    and mesh.y[run[-1] + 1] - mesh.y[run[0]] < self.WIDTH - 1e-9
                ):
                    narrow[run, i] = True
        # A stand stands on the floor: one whose column holds a gap cell below
        # it stands in the gap.
        stands = rb.stand_only(config, mesh, cells)
        footed = np.array([narrow[: j + 1, i].any() for j, i in cells], dtype=bool)
        want = narrow[cells[:, 0], cells[:, 1]] | (stands & footed)
        assert np.array_equal(found[dr.IN_NARROW_GAPS], want)
        # What makes the stand's part bite: a stand above the hood's slot.
        assert (stands & footed & ~narrow[cells[:, 0], cells[:, 1]]).any()
        x, y = mesh.xc[cells[:, 1]], mesh.yc[cells[:, 0]]
        # The 0.4 m slot behind the hood bench is out; the 0.5 m gap between
        # the litho tool and the etch chamber, exactly at the bound, stays.
        assert want[(x > 7.6) & (y < 0.9)].all() and want.any()
        assert not want[(x > 4.5) & (x < 5.0) & (y < 2.0)].any()

    def test_stands_near_the_door(self) -> None:
        """Prompt 121 (Alex, 2026-12-19): no stand within 1.0 m of the door.

        The want is a brute-force distance of its own: the stand sampled every
        centimetre from the floor to the point, the door's leaf every
        centimetre along its span, the least of the distances between them.
        """
        config, mesh, cells, found = self.room()
        raw = yaml.safe_load((CONFIGS / "clean_room_default.yaml").read_text("utf-8"))
        door = raw["boundaries"]["door"]
        assert door["location"] == "left"
        leaf = np.arange(door["y_start"], door["y_end"] + 1e-9, 0.01)
        stands = rb.stand_only(config, mesh, cells)
        x, y = mesh.xc[cells[:, 1]], mesh.yc[cells[:, 0]]
        want = np.zeros(len(cells), dtype=bool)
        for n in np.nonzero(stands)[0]:
            stand = np.append(np.arange(0.0, y[n], 0.01), y[n])
            gap = np.hypot(x[n], stand[:, None] - leaf[None, :]).min()
            want[n] = gap <= self.CLEARANCE + 1e-9
        assert np.array_equal(found[dr.STANDS_NEAR_DOORS], want)
        # What makes it bite: stands just inside and just beyond the clearance,
        # and points on the left wall, within it, that are no stands.
        assert want.any() and (stands & ~want & (x < self.CLEARANCE + 0.2)).any()
        assert (~stands & (x < self.CLEARANCE) & ~want).any()

    def test_the_stand_reaches_from_the_floor_to_the_point(self) -> None:
        """The distance is the stand's, not its top's, and each edge's own, by hand."""
        # The function reads a segment's location and span alone.
        raised = SimpleNamespace(location="left", y_start=1.5, y_end=2.1)
        x, y = np.array([0.6, 0.6, 0.6]), np.array([1.0, 1.8, 2.5])
        got = rb._stand_to_door(x, y, raised, 8.0, 3.0, 0.0)
        # Below the leaf: 0.6 across and 0.5 up; beside it: 0.6; above it: the
        # stand passes the leaf, 0.6 (the point alone would be 0.72 away).
        assert np.allclose(got, [math.hypot(0.6, 0.5), 0.6, 0.6])
        for location, width, expected in (("right", 8.0, 7.4), ("left", 8.0, 0.6)):
            raised.location = location
            assert math.isclose(
                rb._stand_to_door(x[:1], y[1:2], raised, width, 3.0, 0.0)[0],
                expected,
            )
        floor_door = SimpleNamespace(location="bottom", x_start=1.0, x_end=2.0)
        got = rb._stand_to_door(
            np.array([0.5, 1.5, 2.8]),
            np.array([1.0, 1.0, 1.0]),
            floor_door,
            8.0,
            3.0,
            0.0,
        )
        assert np.allclose(got, [0.5, 0.0, 0.8])
        floor_door.location = "top"
        got = rb._stand_to_door(
            np.array([1.5, 2.8]), np.array([1.0, 2.0]), floor_door, 8.0, 3.0, 0.0
        )
        assert np.allclose(got, [2.0, math.hypot(0.8, 1.0)])

    def test_points_on_a_machines_vent(self) -> None:
        """Prompt 124: the default room's points, under the room whose machines vent.

        The vents from the file's own numbers: the rack's intake on its left
        face, its discharge on its top, the etch chamber's exhaust on its right
        face. The default room has no vent, so there the rule finds nothing.
        """
        _, mesh, cells, default = self.room()
        assert not default[dr.ON_MACHINE_VENTS].any()
        config = SimConfig(CONFIGS / "clean_room_vents.yaml")
        raw = yaml.safe_load((CONFIGS / "clean_room_vents.yaml").read_text("utf-8"))
        boxes = {o["name"]: o for o in raw["obstacles"]}
        lines = []
        for b in raw["boundaries"].values():
            if b["location"] != "obstacle":
                continue
            box, face = boxes[b["obstacle"]], b["face"]
            if face in ("left", "right"):
                at = box["x_start" if face == "left" else "x_end"]
                lines.append((at, at, b["y_start"], b["y_end"]))
            else:
                at = box["y_start" if face == "bottom" else "y_end"]
                lines.append((b["x_start"], b["x_end"], at, at))
        assert sorted(lines) == [
            (1.5, 1.5, 0.2, 1.4),
            (1.6, 2.2, 2.0, 2.0),
            (5.6, 5.6, 1.0, 1.4),
        ]
        standoff = raw["placement"]["standoff"]
        want = np.zeros((len(lines), len(cells)), dtype=bool)
        for m, (x0, x1, y0, y1) in enumerate(lines):
            for n, (j, i) in enumerate(cells):
                x, y = float(mesh.xc[i]), float(mesh.yc[j])
                near = (min(max(x, x0), x1), min(max(y, y0), y1))
                want[m, n] = math.dist((x, y), near) <= standoff + 1e-9
        found = rb.candidate_exclusions(
            config, mesh, cells, ["door"], self.WIDTH, self.CLEARANCE
        )
        assert np.array_equal(found[dr.ON_MACHINE_VENTS], want.any(axis=0))
        # What makes it bite: every vent has points, and its machine's other
        # faces and the rest of its own face keep theirs.
        assert want.any(axis=1).all()
        x, y = mesh.xc[cells[:, 1]], mesh.yc[cells[:, 0]]
        above = (np.abs(x - 1.475) < 0.03) & (y > 1.5) & (y < 2.0)
        assert above.any() and not found[dr.ON_MACHINE_VENTS][above].any()

    def test_a_cell_one_standoff_from_a_vent_is_on_it(self) -> None:
        """On 80x30 the centres sit exactly at the standoff, 0.05 m, from a face."""
        raw = yaml.safe_load((CONFIGS / "clean_room_vents.yaml").read_text("utf-8"))
        raw["domain"].update(nx=80, ny=30)
        config = SimConfig.from_dict(raw)
        mesh = Mesh(config)
        cells = np.argwhere(mesh.cell_type != SOLID)
        found = rb.candidate_exclusions(
            config, mesh, cells, ["door"], self.WIDTH, self.CLEARANCE
        )[dr.ON_MACHINE_VENTS]
        on = {(int(j), int(i)) for j, i in cells[found]}
        intake = {(j, 14) for j in range(2, 14)}
        discharge = {(20, i) for i in range(16, 22)}
        exhaust = {(j, 56) for j in range(10, 14)}
        assert on == intake | discharge | exhaust

    def test_a_door_that_is_not_a_boundary_is_refused(self) -> None:
        config, mesh, cells, _ = self.room()
        with pytest.raises(ValueError, match="'gate' is not a boundary"):
            rb.candidate_exclusions(
                config, mesh, cells, ["gate"], self.WIDTH, self.CLEARANCE
            )


@pytest.mark.unit
class TestTheCandidateRulesPlants:
    """Each geometric rule's plant, in a copy of the module, fails its test above."""

    PLANTS = (
        (
            "            returns |= stands & (segment.x_start <= x) & (x <= segment.x_end)",
            "            returns |= (segment.x_start <= x) & (x <= segment.x_end)",
            "test_stands_over_a_floor_return",
        ),
        (
            "        doors |= (across <= placement.standoff) & (low <= along) & (along <= high)",
            "        doors |= across <= placement.standoff",
            "test_points_on_the_doors_leaf",
        ),
        (
            "                if faces[cell] - faces[start] < narrowest - 1e-9:",
            "                if faces[cell] - faces[start] <= narrowest:",
            "test_points_in_a_narrow_gap",
        ),
        (
            "        IN_NARROW_GAPS: gaps[j, i] | (stands & footed[j, i]),",
            "        IN_NARROW_GAPS: gaps[j, i],",
            "test_points_in_a_narrow_gap",
        ),
        (
            "        near_doors |= stands & (reach <= door_clearance)",
            "        near_doors |= reach <= door_clearance",
            "test_stands_near_the_door",
        ),
        (
            "        near_doors |= stands & (reach <= door_clearance)",
            "        near_doors |= stands & (reach < door_clearance - 0.03)",
            "test_stands_near_the_door",
        ),
        (
            "        along = np.maximum(0.0, np.maximum(door.y_start - y, floor - door.y_end))",
            "        along = np.maximum(0.0, np.maximum(door.y_start - y, y - door.y_end))",
            "test_the_stand_reaches_from_the_floor_to_the_point",
        ),
        (
            '        across = x if door.location == "left" else width - x',
            "        across = x",
            "test_the_stand_reaches_from_the_floor_to_the_point",
        ),
        (
            "        ON_MACHINE_VENTS: _on_vents(config, x, y, placement.standoff),",
            "        ON_MACHINE_VENTS: np.zeros(len(cells), dtype=bool),",
            "test_points_on_a_machines_vent",
        ),
        (
            '        if segment.location != "obstacle":',
            '        if segment.location != "obstacle" or segment.type != "velocity_inlet":',
            "test_points_on_a_machines_vent",
        ),
        (
            '            face = box.x_start if segment.face == "left" else box.x_end',
            "            face = box.x_start",
            "test_points_on_a_machines_vent",
        ),
        (
            "        beyond = np.maximum(0.0, np.maximum(low - along, along - high))",
            "        beyond = np.zeros_like(along)",
            "test_points_on_a_machines_vent",
        ),
        (
            "        on |= np.hypot(across, beyond) <= standoff * (1.0 + STANDOFF_RTOL)",
            "        on |= np.hypot(across, beyond) < standoff",
            "test_a_cell_one_standoff_from_a_vent_is_on_it",
        ),
    )

    @pytest.mark.parametrize(("old", "new", "test"), PLANTS)
    def test_each_plant_fails(
        self, monkeypatch: pytest.MonkeyPatch, old: str, new: str, test: str
    ) -> None:
        source = Path(rb.__file__).read_text(encoding="utf-8")
        assert source.count(old) == 1, old
        namespace: dict = {"__name__": "planted_batch"}
        exec(compile(source.replace(old, new), "planted_batch", "exec"), namespace)
        monkeypatch.setattr(
            rb, "candidate_exclusions", namespace["candidate_exclusions"]
        )
        monkeypatch.setattr(rb, "_stand_to_door", namespace["_stand_to_door"])
        with pytest.raises(AssertionError):
            getattr(TestTheCandidateRules(), test)()


@pytest.mark.unit
class TestTheStop:
    """``held_clean`` and the segments."""

    def test_the_room_must_stay_below_for_the_hold(self) -> None:
        times = np.arange(0.0, 20.0, 1.0)
        room = np.where(times < 9.5, 10.0, 0.5)
        series = rb.FrameSeries(times, np.zeros((times.size, 1)), room)
        assert rb.held_clean(series, 1.0, 9.0) is True  # clean since 10, run to 19
        assert rb.held_clean(series, 1.0, 9.5) is False
        assert rb.held_clean(series, 0.1, 0.0) is False  # still above at the end

    def test_the_segments_end_at_the_cap(self) -> None:
        spec = rb.load_spec(CONFIGS / "decision" / "release_batch.yaml")
        assert rb.segment_ends(spec) == (120.0, 240.0, 360.0, 480.0, 600.0)


# ---------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestTheRuns:
    """Linearity, the direct run and the resume, on 80x30."""

    def test_linearity_two_sizes_give_one_record(
        self, coarse: dict, tmp_path: Path
    ) -> None:
        """REQ-D01's test: readings in the ratio of the sizes, the record per unit the same."""
        spec = rb.load_spec(write_spec(tmp_path, release_size=2.0))
        done = rb.setup(spec)
        done0 = coarse["done"]
        name = done0.spots.names[int(np.nonzero(done0.spots.extra)[0][0])]
        space = rb.Workspace(tmp_path / "doubled")
        rb.run_batch(done, coarse["flow"], space, only=[name])
        doubled = rb.read_spot(space.record(name), done.key)
        unit = rb.read_spot(coarse["space"].record(name), coarse["done"].key)
        assert doubled.segments == unit.segments
        np.testing.assert_allclose(doubled.peak, unit.peak, rtol=1e-12, atol=0.0)
        assert doubled.room_peak == pytest.approx(unit.room_peak, rel=1e-12)
        assert np.array_equal(doubled.first_reach, unit.first_reach)
        assert np.array_equal(doubled.room_last_above, unit.room_last_above)
        with (
            h5py.File(space.kept / f"{name}.h5") as two,
            h5py.File(coarse["space"].kept / f"{name}.h5") as one,
        ):
            r2 = two["transport/sensors/readings"][()]
            r1 = one["transport/sensors/readings"][()]
        np.testing.assert_allclose(r2, 2.0 * r1, rtol=1e-12, atol=1e-300)

    def test_a_spot_equals_a_direct_run_of_the_same_release(
        self, coarse: dict, tmp_path: Path
    ) -> None:
        """The extra spot's kept run file against one made here from the scenario by hand."""
        done, spec = coarse["done"], coarse["spec"]
        index = int(np.nonzero(done.spots.extra)[0][0])
        name = done.spots.names[index]
        record = rb.read_spot(coarse["space"].record(name), done.key)
        scenario = yaml.safe_load(spec.scenario.read_text(encoding="utf-8"))
        (event,) = scenario["scenario"]["events"]
        event["name"] = name
        event["source"].update(x_start=3.8, x_end=3.9, y_start=2.0, y_end=2.1)
        scenario["domain"] = dict(COARSE)
        scenario["solver"].update(
            mass_imbalance_tol=COARSE_MASS_IMBALANCE_TOL,
            output_interval=5,
            checkpoint_interval=10**12,
            backend="reference",
        )
        run = tmp_path / "direct.h5"
        path = tmp_path / "direct.yaml"
        for n, t_end in enumerate(record.segments):
            scenario["solver"]["t_end"] = t_end
            path.write_text(yaml.safe_dump(scenario), encoding="utf-8")
            target = (
                ["--restart", str(run)]
                if n
                else ["--out", str(run), "--flows-from", str(coarse["flow"])]
            )
            log = tmp_path / "direct.log"
            assert rb.script_runner([str(path), "--quiet", *target], log) == 0, (
                log.read_text()
            )
        kept = coarse["space"].kept / f"{name}.h5"
        with h5py.File(kept) as a, h5py.File(run) as b:
            for key in (
                "transport/times",
                "transport/C_2",
                "transport/C_4",
                "transport/sensors/readings",
            ):
                assert np.array_equal(a[key][()], b[key][()]), key
        series = rb.frame_series(run, done.points, done.live, done.classes, ONSET, 1.0)
        direct = rb.spot_record(
            series,
            done.levels,
            done.class_limit / done.clean_sizes,
            record.capped,
            record.segments,
        )
        assert np.array_equal(direct.first_reach, record.first_reach)
        assert np.array_equal(direct.room_last_above, record.room_last_above)
        assert np.array_equal(direct.room_clean_since, record.room_clean_since)

    def test_a_batch_killed_between_spots_resumes_to_the_unbroken_records(
        self, coarse: dict, tmp_path: Path
    ) -> None:
        done = coarse["done"]
        space = rb.Workspace(tmp_path / "killed")

        class KilledError(Exception):
            pass

        def kill(name: str) -> None:
            raise KilledError(name)

        with pytest.raises(KilledError):
            rb.run_batch(done, coarse["flow"], space, after_record=kill)
        assert len(list(space.records.glob("*.h5"))) == 1
        rb.run_batch(done, coarse["flow"], space)
        rb.write_batch(done, space, tmp_path / "resumed.h5", COMMIT, coarse["flow"])
        same_files(tmp_path / "resumed.h5", coarse["batch"])

    def test_a_batch_killed_during_a_spot_resumes_to_the_unbroken_records(
        self, coarse: dict, tmp_path: Path
    ) -> None:
        """The kill lands after a spot's first segment, leaving its run file part made."""
        done = coarse["done"]
        space = rb.Workspace(tmp_path / "killed")
        calls = []

        def runner(arguments: list[str], log: Path) -> int:
            calls.append(arguments)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return rb.script_runner(arguments, log)

        with pytest.raises(KeyboardInterrupt):
            rb.run_batch(done, coarse["flow"], space, runner=runner)
        assert list(space.runs.glob("*.h5"))  # the part-made run is there
        (space.records / f"stale.h5{rb.PARTIAL_SUFFIX}").write_bytes(b"half")
        rb.run_batch(done, coarse["flow"], space)
        rb.write_batch(done, space, tmp_path / "resumed.h5", COMMIT, coarse["flow"])
        same_files(tmp_path / "resumed.h5", coarse["batch"])

    def test_the_resume_comparison_can_fail(self, coarse: dict, tmp_path: Path) -> None:
        """The control of the comparison: one record changed by one ulp."""
        copy = tmp_path / "changed.h5"
        shutil.copyfile(coarse["batch"], copy)
        with h5py.File(copy, "r+") as handle:
            values = handle["room_peak"][()]
            values[0] = np.nextafter(values[0], np.inf)
            handle["room_peak"][...] = values
        with pytest.raises(AssertionError):
            same_files(copy, coarse["batch"])

    def test_a_record_made_under_another_configuration_is_refused(
        self, coarse: dict
    ) -> None:
        name = coarse["done"].spots.names[0]
        with pytest.raises(ValueError, match="another configuration"):
            rb.read_spot(coarse["space"].record(name), "0" * 64)

    def test_a_file_that_is_no_record_is_refused(
        self, coarse: dict, tmp_path: Path
    ) -> None:
        path = tmp_path / "other.h5"
        with h5py.File(path, "w") as handle:
            handle.attrs["key"] = coarse["done"].key
        with pytest.raises(ValueError, match="is not a spot record"):
            rb.read_spot(path, coarse["done"].key)

    def test_a_batch_with_a_spot_missing_is_not_written(
        self, coarse: dict, tmp_path: Path
    ) -> None:
        done, space = coarse["done"], rb.Workspace(tmp_path / "short")
        space.make()
        *kept, missing = done.spots.names
        for name in kept:
            shutil.copyfile(coarse["space"].record(name), space.record(name))
        with pytest.raises(rb.BatchError, match=f"1 spots have no record.*{missing}"):
            rb.write_batch(done, space, tmp_path / "b.h5", COMMIT, coarse["flow"])
        assert not (tmp_path / "b.h5").exists()

    def test_a_batch_written_into_its_own_directory_is_the_batch(
        self, coarse: dict, tmp_path: Path
    ) -> None:
        done, space = coarse["done"], rb.Workspace(tmp_path / "own")
        shutil.copytree(coarse["space"].records, space.records)
        rb.write_batch(done, space, space.root / "b.h5", COMMIT, coarse["flow"])
        same_files(space.root / "b.h5", coarse["batch"])

    def test_a_lost_device_starts_the_spot_afresh(
        self, coarse: dict, tmp_path: Path
    ) -> None:
        """Lost in the spot's second segment: the second attempt is the unbroken record."""
        done, space = coarse["done"], rb.Workspace(tmp_path / "lost")
        done = replace(done, spec=replace(done.spec, device_retries=1))
        space.make()
        calls: list[list[str]] = []

        def runner(arguments: list[str], log: Path) -> int:
            calls.append(arguments)
            if len(calls) == 2:
                return rb.EXIT_DEVICE_LOST
            return rb.script_runner(arguments, log)

        got = rb.run_spot(done, 0, coarse["flow"], space, runner)
        assert "--restart" in calls[1] and "--out" in calls[2]
        want = rb.read_spot(coarse["space"].record(done.spots.names[0]), done.key)
        for field in fields(want):
            assert np.array_equal(getattr(got, field.name), getattr(want, field.name))
        (line,) = space.log.read_text(encoding="utf-8").splitlines()
        assert json.loads(line)["attempts"] == 2

    @pytest.mark.parametrize(("status", "attempts"), [(rb.EXIT_DEVICE_LOST, 3), (1, 1)])
    def test_a_run_that_fails_ends_the_spot(
        self, coarse: dict, tmp_path: Path, status: int, attempts: int
    ) -> None:
        """A device lost every time is tried again twice; another failure is not."""
        done, space = coarse["done"], rb.Workspace(tmp_path / "failed")
        done = replace(done, spec=replace(done.spec, device_retries=2))
        space.make()
        calls: list[list[str]] = []

        def runner(arguments: list[str], log: Path) -> int:
            calls.append(arguments)
            return status

        with pytest.raises(rb.BatchError, match=f"exited {status}"):
            rb.run_spot(done, 0, coarse["flow"], space, runner)
        assert len(calls) == attempts

    def test_a_spot_given_no_attempt_has_no_record(
        self, coarse: dict, tmp_path: Path
    ) -> None:
        """A specification made by hand; the file's own refuses fewer than no retries."""
        done, space = coarse["done"], rb.Workspace(tmp_path / "none")
        done = replace(done, spec=replace(done.spec, device_retries=-1))
        space.make()
        with pytest.raises(AssertionError, match="unreachable"):
            rb.run_spot(done, 0, coarse["flow"], space, lambda a, b: 0)

    def test_a_room_held_clean_is_run_no_further(
        self, coarse: dict, tmp_path: Path
    ) -> None:
        """A limit no reading meets: the first segment holds it, and the spot is not capped."""
        done, space = coarse["done"], rb.Workspace(tmp_path / "clean")
        space.make()
        record = rb.run_spot(
            replace(done, class_limit=1.0e30), 0, coarse["flow"], space
        )
        assert record.segments == (done.spec.first_end,) and not record.capped


# ---------------------------------------------------------------------------
# The record against the model's contract
# ---------------------------------------------------------------------------

DTYPES = {"float64": "f8", "float32": "f4", "int64": "i8", "bool8": "b1", "utf8": "O"}


def contract() -> dict:
    """The model's release record, as the generated view states it."""
    return json.loads(RECORDS_JSON.read_text(encoding="utf-8"))["ReleaseRecord"]


def check_levels(batch: dict, done: rb.BatchSetup) -> None:
    levels = batch["levels"]
    spec = done.spec
    assert (np.diff(levels) > 0.0).all()
    assert levels[0] == pytest.approx(spec.lowest_floor / spec.size_range[1])
    assert levels[-1] >= done.class_limit / spec.size_range[0]
    steps = np.diff(np.log10(levels)) * spec.levels_per_decade
    assert np.allclose(steps, 1.0)


def opening_segments(base: Path) -> list[tuple[float, float, float, float]]:
    """Every inlet and outlet face of the room, (x0, y0, x1, y1), read from its YAML here.

    An opening is a boundary segment whose type is not a wall, on the edge its
    ``location`` names, over its stated span.
    """
    raw = yaml.safe_load(base.read_text(encoding="utf-8"))
    width, height = float(raw["domain"]["width"]), float(raw["domain"]["height"])
    found = []
    for segment in raw["boundaries"].values():
        if segment["type"] == "wall":
            continue
        edge = segment["location"]
        if edge in ("top", "bottom"):
            y = height if edge == "top" else 0.0
            found.append((segment["x_start"], y, segment["x_end"], y))
        else:
            x = width if edge == "right" else 0.0
            found.append((x, segment["y_start"], x, segment["y_end"]))
    return found


def distance_to_segment(
    x: float, y: float, segment: tuple[float, float, float, float]
) -> float:
    """The distance from (x, y) to the nearest point of an axis-aligned segment."""
    x0, y0, x1, y1 = segment
    dx = max(min(x0, x1) - x, 0.0, x - max(x0, x1))
    dy = max(min(y0, y1) - y, 0.0, y - max(y0, y1))
    return float(np.hypot(dx, dy))


def check_spots(batch: dict, done: rb.BatchSetup) -> None:
    mesh = done.mesh
    standoff = done.config.placement.standoff
    openings = opening_segments(done.spec.base)
    assert openings, "the room has inlets and outlets"
    for (x0, x1, y0, y1), (cx, cy) in zip(
        batch["spot_box"], batch["spot_centre"], strict=True
    ):
        inside = np.outer(
            (y0 <= mesh.yc) & (mesh.yc <= y1), (x0 <= mesh.xc) & (mesh.xc <= x1)
        )
        assert inside.any() and not (mesh.cell_type[inside] == SOLID).any()
        for j, i in np.argwhere(inside):
            nearest = min(
                distance_to_segment(mesh.xc[i], mesh.yc[j], s) for s in openings
            )
            # The placement's own margin on the standoff (STANDOFF_RTOL, 1e-9).
            assert nearest > standoff * (1.0 + 1e-9), (x0, y0, nearest)
        assert (cx, cy) == ((x0 + x1) / 2.0, (y0 + y1) / 2.0)


def check_points(batch: dict, done: rb.BatchSetup) -> None:
    config = done.config
    p = config.placement
    found = candidates(
        done.mesh, config, p.mount, p.standoff, stand_height=p.stand_height
    )
    sensors = np.array(sensor_cells(config, done.mesh))
    assert np.array_equal(batch["point_cell"], np.concatenate([found, sensors]))
    assert batch["point_configured"].sum() == len(sensors)
    assert not batch["point_configured"][: len(found)].any()


def check_reach(batch: dict, done: rb.BatchSetup) -> None:
    reach = batch["first_reach"].astype(np.float64)
    end = batch["spot_run_end"][:, None, None]
    finite = np.isfinite(reach)
    assert (np.isposinf(reach) | finite).all()
    assert ((reach >= 0.0) & (reach <= end + 1e-3) | ~finite).all()
    filled = np.where(finite, reach, np.inf)
    assert (filled == np.maximum.accumulate(filled, axis=2)).all()


def check_peak(batch: dict, done: rb.BatchSetup) -> None:
    reach, levels = batch["first_reach"], batch["levels"]
    peak, peak_time = batch["peak"], batch["peak_time"]
    assert np.array_equal(np.isfinite(reach), levels[None, None, :] <= peak[..., None])
    assert np.array_equal(np.isposinf(peak_time), peak == 0.0)
    latest = np.where(np.isfinite(reach), reach, -np.inf).max(axis=2)
    assert (peak_time >= latest).all()


def check_room(batch: dict, done: rb.BatchSetup) -> None:
    last, levels = batch["room_last_above"], batch["levels"]
    finite = np.isfinite(last)
    assert (np.isneginf(last) | finite).all()
    assert np.array_equal(finite, levels[None, :] <= batch["room_peak"][:, None])
    filled = np.where(finite, last, -np.inf)
    assert (filled == np.minimum.accumulate(filled, axis=1)).all()
    assert (
        last[finite]
        <= np.repeat(batch["spot_run_end"], levels.size).reshape(last.shape)[finite]
    ).all()
    assert (batch["room_peak_time"] <= batch["spot_run_end"]).all()


def check_capped(batch: dict, done: rb.BatchSetup) -> None:
    spec = done.spec
    cap = spec.cap - done.onset
    capped = batch["spot_capped"]
    interval = batch["spot_frame_interval"]
    assert (batch["spot_run_end"][capped] >= cap - interval[capped] - 1e-9).all()
    level = done.class_limit / spec.size_range[1]
    k = int(np.searchsorted(batch["levels"], level, side="right")) - 1
    clean_since = batch["room_last_above"][~capped, k]
    assert (batch["spot_run_end"][~capped] - clean_since >= spec.hold).all()


CHECKERS = {
    "levelsSpanTheLadder": check_levels,
    "spotsAreInTheAir": check_spots,
    "pointsAreTheCandidatesThenTheSensors": check_points,
    "reachIsNeverOrWithinTheRun": check_reach,
    "reachedExactlyUpToThePeak": check_peak,
    "roomIsNeverOrWithinTheRun": check_room,
    "cappedRunsReachTheCap": check_capped,
}


# The datasets the batch writes that the model's ReleaseRecord does not hold yet:
# prompt 121's clean time per release size (preamble c). The record's drawing is at
# the renderer's limit, so one more member leaves a view incomplete; the strategy
# chat decides how the record is drawn or split (prompt 121's model feedback).
# Each is checked here as the model would state it, and the test fails once the
# model holds it, so the entry is removed then.
AWAITING_MODEL: dict[str, tuple[tuple[str, ...], str, str]] = {
    "clean_sizes": (("sizes",), "float64", "one"),
    "room_clean_since": (("spots", "sizes"), "float64", "s"),
}


@pytest.mark.integration
class TestTheRecordContract:
    """The batch file against ``CFD_Interfaces::ReleaseRecord`` (DoD item 3)."""

    def test_every_dataset_and_attribute_is_the_models(self, coarse: dict) -> None:
        stated = contract()
        with h5py.File(coarse["batch"], "r") as handle:
            modelled = {d["name"] for d in stated["datasets"]}
            assert not modelled & set(AWAITING_MODEL), "the model holds it now"
            assert sorted(handle) == sorted(modelled | set(AWAITING_MODEL))
            clean = handle["clean_sizes"].shape[0]
            for name, (dims, dtype, unit) in AWAITING_MODEL.items():
                shape = tuple(
                    clean if d == "sizes" else handle["spot_name"].shape[0]
                    for d in dims
                )
                assert handle[name].shape == shape, name
                assert handle[name].dtype == np.dtype(dtype), name
                assert str(handle[name].attrs["unit"]) == unit, name
            assert sorted(handle.attrs) == sorted(
                a["name"] for a in stated["attributes"]
            )
            sizes = {
                "spots": handle["spot_name"].shape[0],
                "points": handle["point_name"].shape[0],
                "levels": handle["levels"].shape[0],
            }
            for dataset in stated["datasets"]:
                data = handle[dataset["name"]]
                shape = tuple(
                    sizes[d] if d in sizes else int(d) for d in dataset["dims"]
                )
                assert data.shape == shape, dataset["name"]
                kind = DTYPES[dataset["dtype"]]
                if kind == "O":
                    assert h5py.check_string_dtype(data.dtype) is not None
                else:
                    assert data.dtype == np.dtype(kind), dataset["name"]
                assert data.attrs["unit"] == dataset["unit"], dataset["name"]

    def test_every_constraint_holds_and_each_has_its_check(self, coarse: dict) -> None:
        stated = {c["name"] for c in contract()["constraints"]}
        assert stated == set(CHECKERS)
        batch = datasets(coarse["batch"])
        for name in sorted(stated):
            CHECKERS[name](batch, coarse["done"])

    @pytest.mark.parametrize(
        ("dataset", "change", "constraint"),
        [
            ("levels", lambda v: v[::-1], "levelsSpanTheLadder"),
            (
                "first_reach",
                lambda v: np.where(np.isinf(v), -1.0, v),
                "reachIsNeverOrWithinTheRun",
            ),
            ("peak", lambda v: v * 0.5, "reachedExactlyUpToThePeak"),
            (
                "spot_box",
                lambda v: np.vstack([[3.5, 3.6, 1.0, 1.1], v[1:]]),
                "spotsAreInTheAir",
            ),
            (
                "spot_box",
                lambda v: np.vstack([[3.0, 3.1, 2.9, 3.0], v[1:]]),
                "spotsAreInTheAir",
            ),
            ("spot_capped", lambda v: ~v, "cappedRunsReachTheCap"),
            (
                "room_last_above",
                lambda v: v + 1000.0,
                "roomIsNeverOrWithinTheRun",
            ),
            ("point_cell", lambda v: v[::-1], "pointsAreTheCandidatesThenTheSensors"),
        ],
        ids=[
            "levels_reversed",
            "never_as_minus_one",
            "peak_halved",
            "spot_in_a_tool",
            "spot_under_the_supply",
            "capped_flags_flipped",
            "room_past_the_run",
            "points_reversed",
        ],
    )
    def test_each_check_fails_on_its_plant(
        self, coarse: dict, dataset: str, change, constraint: str
    ) -> None:
        batch = datasets(coarse["batch"])
        batch[dataset] = change(batch[dataset])
        with pytest.raises(AssertionError):
            CHECKERS[constraint](batch, coarse["done"])

    def test_a_spot_within_the_standoff_fails_on_the_standoff_alone(
        self, coarse: dict
    ) -> None:
        """Prompt 114, preamble f: the standoff clause, with every other clause met.

        A spot moved under the supply with its centre moved too: its cells are
        air and its centre is its box's, so only the clause that no cell lies
        within the standoff of an opening can refuse it (test 113, T3: the
        plant that moved the box alone was refused by the centre's clause).
        """
        batch = datasets(coarse["batch"])
        box = np.array([3.0, 3.1, 2.9, 3.0])
        batch["spot_box"] = np.vstack([box, batch["spot_box"][1:]])
        batch["spot_centre"] = np.vstack(
            [
                [(box[0] + box[1]) / 2.0, (box[2] + box[3]) / 2.0],
                batch["spot_centre"][1:],
            ]
        )
        mesh = coarse["done"].mesh
        inside = np.outer(
            (box[2] <= mesh.yc) & (mesh.yc <= box[3]),
            (box[0] <= mesh.xc) & (mesh.xc <= box[1]),
        )
        # What makes it bite: the box holds air cells only.
        assert inside.any() and not (mesh.cell_type[inside] == SOLID).any()
        with pytest.raises(AssertionError) as raised:
            check_spots(batch, coarse["done"])
        # The standoff's own assertion, which names the spot's corner and the
        # distance; the other clauses' assertions carry no such message.
        corner = re.match(
            r"\((?:np\.float64\()?3\.0\)?, (?:np\.float64\()?2\.9\)?, ",
            str(raised.value),
        )
        assert corner, str(raised.value)


# ---------------------------------------------------------------------------
# The reference on the batch file (REQ-D03, prompt 112b)
# ---------------------------------------------------------------------------

# The reference's fields whose dataset in the batch file has another name, and
# the ones that are the file's attributes: written out here, not derived from
# the reader, so a renamed or mis-mapped field fails.
READ_FROM = {"run_end": "spot_run_end", "frame_interval": "spot_frame_interval"}
ATTRIBUTES = ("class_limit", "hold", "default_floor", "tolerance")


@dataclass(frozen=True)
class Scan:
    """A kept run's frames from the release's start, read from its raw HDF5 file by this test.

    Parameters
    ----------
    times : np.ndarray
        [frames] seconds from the release's start.
    readings : np.ndarray
        [frames, points] the channel at the batch's points, per unit release.
    room : np.ndarray
        [frames] the channel's highest value over the air cells.
    """

    times: np.ndarray
    readings: np.ndarray
    room: np.ndarray


def release_start(spec: rb.BatchSpec) -> float:
    """The release's start, read from the scenario file's one event."""
    document = yaml.safe_load(spec.scenario.read_text(encoding="utf-8"))
    (event,) = document["scenario"]["events"]
    return float(event["start"])


def channel_members(spec: rb.BatchSpec) -> tuple[int, ...]:
    """The classes the cumulative channel sums, largest diameter first.

    Read from the base configuration's sizes and the batch's channel diameter,
    not from the set-up: the classes at or above the diameter (ISO 14644-1).
    """
    document = yaml.safe_load(spec.base.read_text(encoding="utf-8"))
    sizes = document["particles"]["sizes"]
    members = [
        k for k, d in enumerate(sizes) if d >= spec.channel_diameter * (1.0 - 1e-9)
    ]
    return tuple(sorted(members, key=lambda k: (-sizes[k], -k)))


def scan_run(coarse: dict, name: str) -> Scan:
    """The kept run of a spot, scanned from its HDF5 file.

    Uses none of ``rb.frame_series``, ``rb.spot_record``, ``rb.channel_sum`` or
    the reference: the classes are summed here, largest first from zero, and
    the frames before the release's start are dropped.
    """
    spec = coarse["spec"]
    start = release_start(spec)
    with h5py.File(coarse["space"].kept / f"{name}.h5", "r") as run:
        times = run["transport/times"][()]
        channel = 0.0
        for k in channel_members(spec):
            channel = channel + run[f"transport/C_{k}"][()]
    with h5py.File(coarse["batch"], "r") as batch:
        cells = batch["point_cell"][()]
    air = coarse["done"].mesh.cell_type != SOLID
    after = times >= start
    field = channel[after] / spec.release_size
    return Scan(
        times[after] - start,
        field[:, cells[:, 0], cells[:, 1]],
        field[:, air].max(axis=1),
    )


def stored(values: np.ndarray) -> np.ndarray:
    """Times as the batch file stores a first-reach or peak time: float32, read back as float64."""
    return np.asarray(values, dtype=np.float64).astype(np.float32).astype(np.float64)


def scan_first(scan: Scan, level: float) -> np.ndarray:
    """[points] the first frame time the reading is at or above ``level``; inf where never."""
    hit = scan.readings >= level
    return np.where(hit.any(axis=0), scan.times[hit.argmax(axis=0)], np.inf)


def scan_peak(scan: Scan) -> tuple[np.ndarray, np.ndarray]:
    """[points] each reading's highest value and the first frame time it stood there."""
    peak = scan.readings.max(axis=0)
    first = np.where(peak > 0.0, scan.times[scan.readings.argmax(axis=0)], np.inf)
    return peak, first


def scan_last(scan: Scan, level: float) -> float:
    """The last frame time the room's highest value is at or above ``level``; -inf if never."""
    above = np.nonzero(scan.room >= level)[0]
    return float(scan.times[above[-1]]) if above.size else -np.inf


def scan_reach(scan: Scan, levels: np.ndarray, level: float) -> np.ndarray:
    """[points] the time the reference states for ``level``, from the frames alone.

    On the ladder it is the scan, as the file stores it (float32). Between two
    ladder levels it is ``np.interp`` straight in ln(level) on the two levels'
    scanned times, the point's peak and its time closing the bracket where the
    upper level was never reached, inf where the peak is below the level.
    """
    if level in levels:
        return stored(scan_first(scan, level))
    k = int(np.searchsorted(levels, level, side="right")) - 1
    low = stored(scan_first(scan, levels[k]))
    high = stored(scan_first(scan, levels[k + 1]))
    peak, peak_time = scan_peak(scan)
    peak_time = stored(peak_time)
    out = np.full(peak.shape, np.inf)
    for p in np.nonzero(peak >= level)[0]:
        if np.isfinite(high[p]):
            xs, ys = [np.log(levels[k]), np.log(levels[k + 1])], [low[p], high[p]]
        else:
            xs, ys = [np.log(levels[k]), np.log(peak[p])], [low[p], peak_time[p]]
        out[p] = np.interp(np.log(level), xs, ys)
    return out


def scan_clean(scan: Scan, levels: np.ndarray, level: float, hold: float) -> float:
    """The room's clean time at ``level`` from the frames alone (REQ-D06).

    The first frame after the last one at or above the level (prompt 120,
    AUD-02); off the ladder, the last frame at or above by ``np.interp``
    straight in ln(level) on the two ladder levels' last times (the room's
    peak and the last time it stood there closing the bracket) plus the
    frames' spacing; 0 where the room never reached it; kept when the run
    goes on for ``hold`` after it and inf if not.
    """
    peak = float(scan.room.max())
    spacing = float(np.median(np.diff(scan.times)))
    if peak < level:
        clean = 0.0
    elif level in levels:
        dirty = np.nonzero(scan.room >= level)[0]
        last = dirty[-1]
        clean = np.inf if last + 1 == scan.times.size else float(scan.times[last + 1])
    else:
        k = int(np.searchsorted(levels, level, side="right")) - 1
        high = scan_last(scan, levels[k + 1])
        if np.isfinite(high):
            xs, ys = (
                [np.log(levels[k]), np.log(levels[k + 1])],
                [
                    scan_last(scan, levels[k]),
                    high,
                ],
            )
        else:
            at_peak = np.nonzero(scan.room == peak)[0]
            xs, ys = (
                [np.log(levels[k]), np.log(peak)],
                [
                    scan_last(scan, levels[k]),
                    float(scan.times[at_peak[-1]]),
                ],
            )
        clean = float(np.interp(np.log(level), xs, ys)) + spacing
    return clean if scan.times[-1] - clean >= hold else np.inf


def extra_spot(coarse: dict) -> tuple[str, int]:
    """The extra spot's name and its row in the batch file (the kept run is its)."""
    done = coarse["done"]
    index = int(np.nonzero(done.spots.extra)[0][0])
    return done.spots.names[index], index


@pytest.mark.integration
class TestTheReferenceOnTheBatch:
    """``read_records`` and the reference's answers on the 80x30 batch file (REQ-D03).

    The expected values come from the file's own datasets read with h5py, or
    from a scan of the extra spot's kept run file (``scan_run``); nothing is
    taken from ``rb.frame_series``, ``rb.spot_record`` or the reference.
    """

    def test_every_field_read_is_the_files_own(self, coarse: dict) -> None:
        """Each field against the dataset or attribute of its name, dtype and file order."""
        records = dr.read_records(coarse["batch"])
        names = {f.name for f in fields(dr.ReleaseRecords)}
        # The candidate rule is applied to the records, not read from the file
        # (prompt 115: with_candidate_rule), so the file leaves it unset.
        assert records.point_usable is None
        arrays = names - set(ATTRIBUTES) - {"size_range", "point_usable"}
        spec = yaml.safe_load((coarse["folder"] / "spec.yaml").read_text("utf-8"))
        with h5py.File(coarse["batch"], "r") as handle:
            for name in sorted(arrays):
                data = handle[READ_FROM.get(name, name)][()]
                got = getattr(records, name)
                assert got.shape == data.shape, name
                want = np.bool_ if name == "point_configured" else np.float64
                assert got.dtype == want, name
                assert np.array_equal(got, data), name
            for name in ATTRIBUTES:
                value = getattr(records, name)
                assert isinstance(value, float), name
                assert value == float(handle.attrs[name]), name
            low, high = (float(x) for x in handle.attrs["size_range"])
            assert records.size_range == (low, high)
            assert list(handle["spot_name"].asstr()[()]) == list(
                coarse["done"].spots.names
            )
        # The ladder's two ends are the configuration's: the batch's own sizes, in order.
        assert records.size_range == tuple(spec["batch"]["ladder"]["sizes"])

    def test_reach_times_are_the_scan_of_the_run(self, coarse: dict) -> None:
        """At ladder levels exactly, and between two of them by the stated interpolation."""
        name, row = extra_spot(coarse)
        scan = scan_run(coarse, name)
        records = dr.read_records(coarse["batch"])
        with h5py.File(coarse["batch"], "r") as handle:
            levels = handle["levels"][()]
        never = reached = 0
        for k in (0, 8, 16, 24, 32, 40, 48):
            got = dr.reach_times(records, float(levels[k]))[row]
            want = scan_reach(scan, levels, float(levels[k]))
            assert np.array_equal(got, want), k
            never += int(np.isinf(want).sum())
            reached += int(np.isfinite(want).sum())
        assert never > 0 and reached > 0
        # Off the ladder: halfway (in ln) between two levels, one where the
        # upper level closes the bracket at some points and the peak at others.
        for k in (16, 40):
            level = float(np.sqrt(levels[k] * levels[k + 1]))
            got = dr.reach_times(records, level)[row]
            want = scan_reach(scan, levels, level)
            assert np.array_equal(np.isinf(got), np.isinf(want)), k
            np.testing.assert_allclose(
                got[np.isfinite(got)], want[np.isfinite(want)], rtol=1e-12
            )
            assert np.isfinite(want).any()

    def test_detection_times_are_the_scan_at_a_floor_and_size(
        self, coarse: dict
    ) -> None:
        """A floor over a size that is a ladder level, for two sizes (8 divides exactly)."""
        name, row = extra_spot(coarse)
        scan = scan_run(coarse, name)
        records = dr.read_records(coarse["batch"])
        with h5py.File(coarse["batch"], "r") as handle:
            levels = handle["levels"][()]
        sensors = np.nonzero(records.point_configured)[0]
        everything = np.arange(records.peak.shape[1])
        for k, size in ((12, 1.0), (28, 8.0), (44, 8.0)):
            floor = float(levels[k]) * size
            assert floor / size == levels[k]
            for chosen in (sensors, everything):
                got = dr.detection_times(records, chosen, floor, size)[row]
                want = scan_reach(scan, levels, float(levels[k]))[chosen]
                assert np.array_equal(got, want), (k, size)
        assert np.isfinite(want).any() and np.isinf(want).any()

    def test_clean_times_are_the_scan_of_the_room(self, coarse: dict) -> None:
        """The room's last time at a level, with the hold kept or not, and 0 above its peak."""
        name, row = extra_spot(coarse)
        scan = scan_run(coarse, name)
        records = dr.read_records(coarse["batch"])
        with h5py.File(coarse["batch"], "r") as handle:
            levels = handle["levels"][()]
        gaps = np.diff(scan.times)
        spread = float(np.abs(gaps - np.median(gaps)).max())
        # The frames are evenly spaced within an interval but not across two
        # (each divides its own length into steps), and a run's last frame is
        # its last step's, sooner: the spread is under one frame.
        assert spread < float(np.median(gaps))
        config_hold = float(
            yaml.safe_load((coarse["folder"] / "spec.yaml").read_text("utf-8"))[
                "batch"
            ]["run"]["hold"]
        )
        seen = set()
        # A limit and a size of 8 that divide to a ladder level exactly; the
        # holds keep some of the clean times and refuse others.
        for k in (0, 30, 59, 60, 61):
            for hold in (0.0, 0.5, 1.5, config_hold):
                limit = float(levels[k]) * 8.0
                got = dr.clean_times(records, 8.0, limit, hold)[row]
                want = scan_clean(scan, levels, float(levels[k]), hold)
                # The next frame read, against the last one plus the median
                # spacing the record holds: equal where the frames are evenly
                # spaced, within the spacings' spread where an interval's own
                # step makes them differ (prompt 120).
                assert got == pytest.approx(want, rel=1e-12, abs=spread), (k, hold)
                seen.add("inf" if np.isinf(want) else "zero" if want == 0.0 else "time")
        # Off the ladder: halfway in ln between levels 60 and 61, and the
        # product's class limit; then a limit above the room's peak.
        for level in (float(np.sqrt(levels[60] * levels[61])), records.class_limit):
            for hold in (0.0, 0.5, 1.5, config_hold):
                got = dr.clean_times(records, 1.0, level, hold)[row]
                want = scan_clean(scan, levels, level, hold)
                assert got == pytest.approx(want, rel=1e-12), (level, hold)
                seen.add("inf" if np.isinf(want) else "time")
        above = 2.0 * float(scan.room.max())
        assert dr.clean_times(records, 1.0, above, config_hold)[row] == 0.0
        assert scan_clean(scan, levels, above, config_hold) == 0.0
        assert seen == {"inf", "time"}, seen

    def test_each_recorded_size_reads_its_clean_time_from_the_frames(
        self, coarse: dict
    ) -> None:
        """Prompt 121: at every recorded size the clean time is the frames', exactly.

        The room's series is scanned here: the first frame after the last one
        at or above the class limit over the size, 0 where none was, inf where
        the last frame was. ``clean_times`` at a recorded size returns that
        time with no frame spacing added and nothing interpolated, and at the
        largest size, with the batch's hold, it is inf exactly where the batch
        flagged the run capped. Between two recorded sizes it lies between
        their clean times. Defects caught: the size ladder off by one, the
        clean time read at the ladder's level (version 120's), the record
        read at the neighbouring size, the hold dropped.
        """
        name, row = extra_spot(coarse)
        scan = scan_run(coarse, name)
        records = dr.read_records(coarse["batch"])
        sizes = records.clean_sizes
        assert sizes is not None and records.room_clean_since is not None
        low, high = records.size_range
        assert sizes[0] == low and sizes[-1] == high
        assert np.allclose(np.diff(np.log10(sizes)), 1.0 / 8.0)
        assert 1.0 in sizes.tolist()
        seen = set()
        for k, size in enumerate(sizes):
            level = records.class_limit / float(size)
            above = np.nonzero(scan.room >= level)[0]
            if not above.size:
                want = 0.0
            elif above[-1] == scan.times.size - 1:
                want = np.inf
            else:
                want = float(scan.times[above[-1] + 1])
            assert records.room_clean_since[row, k] == want, k
            got = dr.clean_times(records, float(size), hold=0.0)[row]
            assert got == (want if scan.times[-1] - want >= 0.0 else np.inf), k
            seen.add("inf" if np.isinf(want) else "zero" if want == 0.0 else "time")
        assert "time" in seen
        with h5py.File(coarse["batch"], "r") as handle:
            capped = handle["spot_capped"][()].astype(bool)
        at_high = dr.clean_times(records, high)
        assert np.array_equal(np.isinf(at_high), capped)
        for k in range(sizes.size - 1):
            middle = float(np.sqrt(sizes[k] * sizes[k + 1]))
            between = dr.clean_times(records, middle, hold=0.0)[row]
            lo, hi = (
                records.room_clean_since[row, k],
                records.room_clean_since[row, k + 1],
            )
            assert lo <= between <= hi or (np.isinf(hi) and np.isinf(between)), k

    def test_the_batch_and_the_reference_hold_one_clean_boundary(
        self, coarse: dict
    ) -> None:
        """Prompt 120, AUD-02: the batch's stop and the reference's clean time agree.

        One definition: the room is clean from the first frame after the last
        one at or above the level. For each ladder level the room reached and
        left before its last frame, the reference's clean time at the level is
        that frame's time, and with a hold between the run's end less that
        frame and the run's end less the last frame above, the batch's
        ``held_clean`` and the reference (a finite clean time or not) give the
        same verdict.
        """
        name, row = extra_spot(coarse)
        scan = scan_run(coarse, name)
        records = dr.read_records(coarse["batch"])
        series = rb.FrameSeries(scan.times, scan.readings, scan.room)
        # The record holds the median spacing, not each frame: the frames of
        # an interval are spaced by its own step (test_clean_times_are_...).
        gaps = np.diff(scan.times)
        spread = float(np.abs(gaps - np.median(gaps)).max())
        checked = 0
        for level in records.levels:
            above = np.nonzero(scan.room >= level)[0]
            if not above.size or above[-1] + 1 >= scan.times.size:
                continue
            last, after = scan.times[above[-1]], scan.times[above[-1] + 1]
            limit = float(level) * 8.0
            assert dr.clean_times(records, 8.0, limit, 0.0)[row] == pytest.approx(
                after, rel=1e-12, abs=spread
            )
            hold = float(scan.times[-1] - (last + after) / 2.0)
            held = rb.held_clean(series, float(level), hold)
            clean = dr.clean_times(records, 8.0, limit, hold)[row]
            assert held == bool(np.isfinite(clean)), (level, hold)
            checked += 1
        assert checked > 0

    def test_coverage_is_a_count_over_the_batch_files_spots(self, coarse: dict) -> None:
        """All the batch's spots, one layout of one sensor and one of several, a weight and a budget.

        The independent count reads ``first_reach`` from the file with h5py
        and finds each spot's earliest detection over the layout by a loop of
        its own. The budget is the earliest time any spot is detected at, so
        the spot that time belongs to sits exactly on it.
        """
        records = dr.read_records(coarse["batch"])
        with h5py.File(coarse["batch"], "r") as handle:
            reach = handle["first_reach"][()].astype(np.float64)
            levels = handle["levels"][()]
        spots = reach.shape[0]
        k = 16
        reaching = [np.nonzero(np.isfinite(reach[s, :, k]))[0] for s in range(spots)]
        assert all(r.size > 1 for r in reaching)
        layouts = {
            "one": [int(reaching[0][0])],
            "several": [int(r[0]) for r in reaching] + [int(reaching[-1][-1])],
        }
        weights = 1.0 + 2.0 * np.arange(spots)

        def counted(layout: list[int], budget: float | None) -> tuple:
            earliest = np.full(spots, np.inf)
            share = 0.0
            detected = np.zeros(spots, dtype=bool)
            for s in range(spots):
                for p in layout:
                    earliest[s] = min(earliest[s], reach[s, p, k])
                detected[s] = np.isfinite(earliest[s]) and (
                    budget is None or earliest[s] <= budget
                )
                share += weights[s] if detected[s] else 0.0
            return share / weights.sum(), earliest, detected

        _, times, _ = counted(layouts["several"], None)
        budget = float(times[np.isfinite(times)].min())
        shares = {}
        for name, layout in layouts.items():
            for limit in (None, budget):
                # Two sizes that divide to the same ladder level exactly.
                for size in (1.0, 8.0):
                    floor = float(levels[k]) * size
                    got = dr.coverage(records, layout, floor, size, weights, limit)
                    share, earliest, detected = counted(layout, limit)
                    assert got.share == pytest.approx(share, rel=1e-12)
                    assert np.array_equal(got.time, earliest)
                    assert np.array_equal(got.detected, detected)
                    assert got.detected.dtype == np.bool_
                shares[name, limit is None] = share
        # The count is not all or nothing: one sensor sees fewer spots than
        # several, and the budget cuts the several-sensor layout's share.
        assert 0.0 < shares["one", True] < shares["several", True]
        assert 0.0 < shares["several", False] < shares["several", True]


@pytest.mark.integration
class TestTheRecordsTimeOrigin:
    """The records' times are seconds from the release's start, against the raw run file.

    ``test_a_spot_equals_a_direct_run_of_the_same_release`` builds its expected
    record with the batch's own ``frame_series``, so a lost origin shifts both
    sides together. Here the expected times are the raw file's ``transport/times``
    less the start read from the scenario file's event, and the batch file is
    read with h5py.
    """

    def test_the_batch_files_times_are_the_raw_files_less_the_start(
        self, coarse: dict
    ) -> None:
        """First reach, peak time, the room's last time and its peak time, against a scan."""
        name, row = extra_spot(coarse)
        start = release_start(coarse["spec"])
        assert start == ONSET
        with h5py.File(coarse["space"].kept / f"{name}.h5", "r") as run:
            raw = run["transport/times"][()]
        assert raw[0] == 0.0 and (raw < start).any()  # frames before the start exist
        scan = scan_run(coarse, name)
        assert np.array_equal(scan.times, raw[raw >= start] - start)
        with h5py.File(coarse["batch"], "r") as handle:
            levels = handle["levels"][()]
            reach = handle["first_reach"][row].astype(np.float64)
            peak_time = handle["peak_time"][row].astype(np.float64)
            last = handle["room_last_above"][row]
            room_peak = handle["room_peak"][row]
            room_peak_time = handle["room_peak_time"][row]
            run_end = handle["spot_run_end"][row]
        for k in range(0, levels.size, 6):
            assert np.array_equal(reach[:, k], stored(scan_first(scan, levels[k]))), k
        assert np.array_equal(peak_time, stored(scan_peak(scan)[1]))
        for k in range(levels.size):
            assert last[k] == scan_last(scan, levels[k]), k
        assert room_peak == scan.room.max()
        assert room_peak_time == scan.times[np.nonzero(scan.room == room_peak)[0][-1]]
        assert run_end == raw[-1] - start
        # The origin is not a shift of zero: the first stored frame is after the start.
        assert 0.0 < scan.times[0] < raw[1]

    def test_first_arrival_is_the_first_non_zero_frame_less_the_start(
        self, coarse: dict
    ) -> None:
        """A time that does not depend on how the classes are summed.

        At a point whose first non-zero frame already reads at least the
        ladder's lowest level, the record's first reach at that level is that
        frame's time less the release's start. "Non-zero" is read class by
        class from the raw file.
        """
        name, row = extra_spot(coarse)
        spec = coarse["spec"]
        start = release_start(spec)
        scan = scan_run(coarse, name)
        with h5py.File(coarse["batch"], "r") as handle:
            levels = handle["levels"][()]
            cells = handle["point_cell"][()]
            reach = handle["first_reach"][row, :, 0].astype(np.float64)
        with h5py.File(coarse["space"].kept / f"{name}.h5", "r") as run:
            raw = run["transport/times"][()]
            after = raw >= start
            rising = np.zeros((int(after.sum()), cells.shape[0]), dtype=bool)
            for k in channel_members(spec):
                field = run[f"transport/C_{k}"][()][after]
                rising |= field[:, cells[:, 0], cells[:, 1]] != 0.0
        compared = 0
        for p in np.nonzero(rising.any(axis=0))[0]:
            frame = int(rising[:, p].argmax())
            if scan.readings[frame, p] < levels[0]:
                continue  # the first non-zero reading is below the lowest level
            assert reach[p] == stored(raw[after][frame] - start), p
            compared += 1
        assert compared > 0

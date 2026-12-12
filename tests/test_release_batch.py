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

The release is the equipment dust scenario's source, rescheduled to start at
1 s and last 2 s so the runs are seconds long; the room is
``configs/clean_room_default.yaml`` on 80x30 under the reference backend.
"""

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from src import release_batch as rb
from src.config import SimConfig
from src.mesh import Mesh
from src.monitor import sensor_cells
from src.placement import candidates

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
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
    rb.write_batch(done, space, folder / "unbroken.h5", COMMIT)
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
        direct = rb.spot_record(series, done.levels, record.capped, record.segments)
        assert np.array_equal(direct.first_reach, record.first_reach)
        assert np.array_equal(direct.room_last_above, record.room_last_above)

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
        rb.write_batch(done, space, tmp_path / "resumed.h5", COMMIT)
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
        rb.write_batch(done, space, tmp_path / "resumed.h5", COMMIT)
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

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

The release is the equipment dust scenario's source, rescheduled to start at
1 s and last 2 s so the runs are seconds long; the room is
``configs/clean_room_default.yaml`` on 80x30 under the reference backend.
"""

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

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


def check_spots(batch: dict, done: rb.BatchSetup) -> None:
    mesh = done.mesh
    for (x0, x1, y0, y1), (cx, cy) in zip(
        batch["spot_box"], batch["spot_centre"], strict=True
    ):
        inside = np.outer(
            (y0 <= mesh.yc) & (mesh.yc <= y1), (x0 <= mesh.xc) & (mesh.xc <= x1)
        )
        assert inside.any() and not (mesh.cell_type[inside] == SOLID).any()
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


@pytest.mark.integration
class TestTheRecordContract:
    """The batch file against ``CFD_Interfaces::ReleaseRecord`` (DoD item 3)."""

    def test_every_dataset_and_attribute_is_the_models(self, coarse: dict) -> None:
        stated = contract()
        with h5py.File(coarse["batch"], "r") as handle:
            assert sorted(handle) == sorted(d["name"] for d in stated["datasets"])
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

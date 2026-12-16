"""The decision page's data and its arithmetic against the reference (prompt 113; REQ-D07).

What is tested, each against a computation of its own and each shown failing
on a plant:

- The converter (``scripts/page_data.py``) writes the record's own values for
  the points it keeps, bit for bit: the sparse reach times read back here into
  the record's dense form equal the batch file's, and "never" stays +inf and
  -inf. Its output is the same bytes from the same records, and a record made
  under another configuration is refused. Thinning keeps every configured
  sensor and, of the candidates, exactly those on the spacing's lattice along
  a surface they belong to, found here from the placement's own surfaces.

- The page's arithmetic (``site/decision_tools/decision.js``) gives the
  reference's every answer (``tests/js/parity.mjs``), time budgets included.
- What the page shows (prompt 113b): the page runs unchanged in a stand-in
  for the browser's document (``tests/js/page.mjs``), driven as a reader
  drives it, and its sentences, detail lines, defaults and maps are compared
  with text made here from the batch file and the configuration files: the
  numbers from ``src/decision_reference.py``, the words and their number
  formats written here. An input no answer can use shows no answer and says
  why; a size outside the records' range is refused in words.

The batch is made here on 80x30 under the reference backend, from the product
batch's configuration with prompt 110's release positions as its extra spots,
a coarse lattice and short runs, so it runs in seconds.
"""

import base64
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from src import decision_reference as dr
from src import release_batch as rb
from src.config import MOUNT_SURFACES
from src.mesh import Mesh
from src.placement import candidates

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import page_data  # noqa: E402 -- scripts/ is not a package; path set above

# The product batch's file; CFD_DECISION_RECORDS names another copy (a
# planted tree outside the checkout reads the checkout's).
PRODUCT = Path(
    os.environ.get(
        "CFD_DECISION_RECORDS", ROOT / "results" / "decision" / "release_records.h5"
    )
)
COARSE = {"nx": 80, "ny": 30}
# ADR-011 G's imbalance tolerance on 80x30 at the base's t_end, as the other
# 80x30 scenario tests state it.
COARSE_MASS_IMBALANCE_TOL = 1.0e-4 * 1.2 * (0.1 * 0.1) / 60.0
ONSET, DURATION = 1.0, 2.0
EXTRA = [[3.8, 2.0], [5.1, 2.0], [6.5, 0.9], [7.4, 0.9]]


# Each room's trial (prompt 114): its scenario, its base, its batch, the
# files the trial writes and its run's length, by the room's name in
# page.yaml. The purpose-built room's trial takes four of prompt 110's
# positions as its extra spots; the adapted room's keeps its batch's own two,
# the gate's. The adapted room's air is slower: in 6 s no layout of the
# parity's cases detects two of its spots, so its runs go to 15 s, where some
# do and two of its eight spots are still not shown clean at one unit.
TRIAL_ROOMS = {
    "purpose_built": (
        "scenario_equipment_dust.yaml",
        "clean_room_default.yaml",
        "release_batch.yaml",
        EXTRA,
        "",
        6.0,
    ),
    "adapted": (
        "scenario_equipment_dust_adapted.yaml",
        "clean_room_adapted.yaml",
        "release_batch_adapted.yaml",
        None,
        "_adapted",
        15.0,
    ),
}


def write_room_spec(folder: Path, room: str) -> Path:
    """One room's 80x30 trial batch configuration: the room's batch, coarse and short."""
    scenario_name, base_name, batch_name, extra, suffix, end = TRIAL_ROOMS[room]
    scenario = yaml.safe_load((CONFIGS / scenario_name).read_text(encoding="utf-8"))
    scenario["scenario"]["base"] = str(CONFIGS / base_name)
    (event,) = scenario["scenario"]["events"]
    event["start"], event["duration"] = ONSET, DURATION
    scenario_path = folder / f"scenario{suffix}.yaml"
    scenario_path.write_text(yaml.safe_dump(scenario), encoding="utf-8")
    document = yaml.safe_load(
        (CONFIGS / "decision" / batch_name).read_text(encoding="utf-8")
    )
    batch = document["batch"]
    batch["base"] = str(CONFIGS / base_name)
    batch["scenario"] = str(scenario_path)
    batch["backend"] = "reference"
    batch["spacing"] = 2.0
    if extra is not None:
        batch["extra_spots"] = extra
    batch["run"].update(
        {
            "first_end": end,
            "extension": 4.0,
            # One segment a spot: every spot is capped, which the page must say.
            "cap": end,
            # Short enough that at the smallest size some spots are clean
            # within the run and the median spot is, while others are not:
            # the page's clean sentence then has both of its forms to show.
            "hold": 1.5,
            "output_interval": 5,
        }
    )
    batch["overrides"] = {
        "domain": dict(COARSE),
        "solver": {"mass_imbalance_tol": COARSE_MASS_IMBALANCE_TOL},
    }
    spec_path = folder / f"batch{suffix}.yaml"
    spec_path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return spec_path


def write_page(folder: Path, batches: dict[str, Path], name: str = "page.yaml") -> Path:
    """The page's configuration with each room's batch replaced, written into ``folder``."""
    page = yaml.safe_load(
        (CONFIGS / "decision" / "page.yaml").read_text(encoding="utf-8")
    )
    for room in page["page"]["rooms"]:
        room["batch"] = str(batches[room["name"]])
    page_path = folder / name
    page_path.write_text(yaml.safe_dump(page), encoding="utf-8")
    return page_path


def run_trial(folder: Path, spec_path: Path, room: str) -> dict:
    """One room's trial batch: its flow, its spots and its batch file."""
    spec = rb.load_spec(spec_path)
    done = rb.setup(spec)
    flow_yaml = folder / f"flow_{room}.yaml"
    flow_yaml.write_text(
        yaml.safe_dump(rb.spot_scenario(spec, done.spots, 0, spec.first_end)),
        encoding="utf-8",
    )
    flow = folder / f"flow_{room}.h5"
    assert (
        rb.script_runner(
            [str(flow_yaml), "--out", str(flow), "--quiet"], folder / f"flow_{room}.log"
        )
        == 0
    )
    space = rb.Workspace(folder / f"batch_{room}")
    rb.run_batch(done, flow, space)
    records = folder / f"records_{room}.h5"
    rb.write_batch(done, space, records, "test")
    return {"records": records, "done": done, "batch": spec_path}


@pytest.fixture(scope="module")
def trial(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Both rooms' 80x30 trial batch files and the page's configuration for them.

    ``records``, ``done`` and the page's default room are the purpose-built
    room's; ``rooms`` holds each room's.
    """
    folder = tmp_path_factory.mktemp("trial")
    rooms = {
        room: run_trial(folder, write_room_spec(folder, room), room)
        for room in TRIAL_ROOMS
    }
    page_path = write_page(folder, {r: v["batch"] for r, v in rooms.items()})
    return {
        "folder": folder,
        "records": rooms["purpose_built"]["records"],
        "page": page_data.load_page_spec(page_path),
        "done": rooms["purpose_built"]["done"],
        "rooms": rooms,
    }


def dense(meta: dict, arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The page data's sparse reach times laid out as the record's [spots, points, levels].

    Read here from the section table alone: a point a spot does not list holds
    +inf at every level and a zero peak, as no level was reached.
    """
    spots, points, levels = (meta["counts"][k] for k in ("spots", "points", "levels"))
    first = np.full((spots, points, levels), np.inf, dtype=np.float32)
    peak = np.zeros((spots, points))
    peak_time = np.full((spots, points), np.inf, dtype=np.float32)
    start = arrays["pair_start"]
    cursor = 0
    for s in range(spots):
        for n in range(int(start[s]), int(start[s + 1])):
            p = int(arrays["pair_point"][n])
            m = int(arrays["pair_count"][n])
            first[s, p, :m] = arrays["times"][cursor : cursor + m]
            cursor += m
            peak[s, p] = arrays["pair_peak"][n]
            peak_time[s, p] = arrays["pair_peak_time"][n]
    assert cursor == arrays["times"].size
    return {"first_reach": first, "peak": peak, "peak_time": peak_time}


def low_stands(records_path: Path, batch_path: Path, page_path: Path) -> np.ndarray:
    """[points] bool: the points left out as stands below the lowest (prompt 114, preamble e).

    Found here from the placement's own surfaces: a point among the stand
    candidates and no other surface's, whose cell centre is below page.yaml's
    lowest stand, and no configured sensor.
    """
    config = rb.room_config(rb.load_spec(batch_path))
    mesh = Mesh(config)
    placement = config.placement
    lowest = yaml.safe_load(page_path.read_text(encoding="utf-8"))["page"][
        "candidates"
    ]["lowest_stand"]
    surfaces = {
        name: {
            (int(j), int(i))
            for j, i in candidates(
                mesh,
                config,
                [name],
                placement.standoff,
                stand_height=placement.stand_height,
            )
        }
        for name in placement.mount
    }
    with h5py.File(records_path, "r") as handle:
        cells = handle["point_cell"][()]
        configured = handle["point_configured"][()].astype(bool)
    out = np.zeros(len(cells), dtype=bool)
    for n, (j, i) in enumerate(cells):
        key = (int(j), int(i))
        on = {name for name, cells_ in surfaces.items() if key in cells_}
        out[n] = on == {"stand"} and mesh.yc[j] < lowest and not configured[n]
    return out


def converted(
    records: Path, spec: page_data.PageSpec, out: Path, room: str = "purpose_built"
) -> Path:
    """Run the converter for ``room`` into ``out``; the room's data file."""
    meta, blob = page_data.build(records, spec, room)
    page_data.write(out, page_data.render(meta, blob), room)
    return out / page_data.data_file(room)


@pytest.mark.integration
class TestTheConverter:
    """``scripts/page_data.py`` against the batch file read here."""

    def test_the_data_is_the_records_own_values(self, trial: dict) -> None:
        """Every array the page reads equals the batch file's, bit for bit, at the kept points."""
        path = converted(trial["records"], trial["page"], trial["folder"] / "data")
        meta, arrays = page_data.read(path)
        keep = arrays["point_record_index"].astype(np.int64)
        low = low_stands(
            trial["records"],
            trial["folder"] / "batch.yaml",
            trial["folder"] / "page.yaml",
        )
        with h5py.File(trial["records"], "r") as handle:
            assert np.array_equal(keep, np.nonzero(~low)[0])
            for name in (
                "levels",
                "spot_centre",
                "spot_box",
                "spot_run_end",
                "room_peak",
                "room_peak_time",
            ):
                want = handle[name][()].ravel()
                assert np.array_equal(arrays[name], want), name
            want = handle["room_last_above"][()].ravel()
            assert np.array_equal(arrays["room_last_above"], want)
            assert np.isneginf(want).any(), "the control: some level the room never met"
            assert np.array_equal(
                arrays["spot_capped"].astype(bool), handle["spot_capped"][()]
            )
            assert np.array_equal(
                arrays["point_configured"].astype(bool),
                handle["point_configured"][()][keep],
            )
            assert np.array_equal(
                arrays["point_centre"], handle["point_centre"][()][keep].ravel()
            )
            got = dense(meta, arrays)
            first = handle["first_reach"][()][:, keep, :]
            assert first.dtype == np.float32
            assert np.array_equal(got["first_reach"], first)
            assert np.isposinf(first).any() and np.isfinite(first).any()
            peak = handle["peak"][()][:, keep]
            listed = np.isfinite(got["first_reach"][..., 0])
            assert np.array_equal(got["peak"][listed], peak[listed])
            assert (peak[~listed] < handle["levels"][0]).all()
            peak_time = handle["peak_time"][()][:, keep]
            assert np.array_equal(got["peak_time"][listed], peak_time[listed])
        assert meta["format"] == page_data.FORMAT
        assert meta["thinning"]["spacing"] is None

    def test_the_output_is_the_same_bytes_from_the_same_records(
        self, trial: dict
    ) -> None:
        """Deterministic, and its hash written beside it; one time changed changes it."""
        first = converted(trial["records"], trial["page"], trial["folder"] / "a")
        second = converted(trial["records"], trial["page"], trial["folder"] / "b")
        assert first.read_bytes() == second.read_bytes()
        digest = hashlib.sha256(first.read_bytes()).hexdigest()
        stated = (first.parent / page_data.hash_file("purpose_built")).read_text(
            encoding="utf-8"
        )
        assert stated.split()[0] == digest
        changed = trial["folder"] / "changed.h5"
        shutil.copyfile(trial["records"], changed)
        with h5py.File(changed, "r+") as handle:
            data = handle["first_reach"][()]
            spot, point, level = np.argwhere(np.isfinite(data))[0]
            data[spot, point, level] += 1.0
            handle["first_reach"][...] = data
        third = converted(changed, trial["page"], trial["folder"] / "c")
        assert third.read_bytes() != first.read_bytes()

    def test_the_gzip_stream_carries_no_time(self, trial: dict) -> None:
        """The header's modification time is zero, so the bytes do not depend on the clock."""
        meta, blob = page_data.build(trial["records"], trial["page"], "purpose_built")
        text = page_data.render(meta, blob).decode("utf-8")
        encoded = text[text.index('"blob": "') + 9 : text.rindex('"\n});')]
        packed = base64.b64decode(encoded)
        assert packed[:2] == b"\x1f\x8b" and packed[4:8] == b"\0\0\0\0"
        assert gzip.decompress(packed) == blob

    def test_records_of_another_batch_are_refused(self, trial: dict) -> None:
        """The plant: the record's base configuration's hash changed."""
        other = trial["folder"] / "other.h5"
        shutil.copyfile(trial["records"], other)
        with h5py.File(other, "r+") as handle:
            handle.attrs["base_sha256"] = "0" * 64
        with pytest.raises(page_data.PageDataError, match="base_sha256"):
            page_data.build(other, trial["page"], "purpose_built")

    def test_thinning_keeps_the_sensors_and_the_lattice(self, trial: dict) -> None:
        """At 0.2 m: the configured sensors, and the candidates on the lattice of a surface of theirs."""
        spec = replace(trial["page"], spacing=0.2)
        meta, arrays = page_data.read(
            converted(trial["records"], spec, trial["folder"] / "thin")
        )
        keep = set(arrays["point_record_index"].tolist())
        config = trial["done"].config
        mesh = Mesh(config)
        placement = config.placement
        with h5py.File(trial["records"], "r") as handle:
            cells = handle["point_cell"][()]
            configured = handle["point_configured"][()]
        along = {
            "walls": (0,),
            "obstacle_sides": (0,),
            "ceiling": (1,),
            "obstacle_tops": (1,),
            "stand": (0, 1),
        }
        step = round(0.2 / float(mesh.x[1] - mesh.x[0]))
        assert step == 2
        on_lattice = np.zeros(len(cells), dtype=bool)
        for name in placement.mount:
            assert name in MOUNT_SURFACES
            surface = {
                (int(j), int(i))
                for j, i in candidates(
                    mesh,
                    config,
                    [name],
                    placement.standoff,
                    stand_height=placement.stand_height,
                )
            }
            for n, (j, i) in enumerate(cells):
                if (int(j), int(i)) in surface and all(
                    (j, i)[axis] % step == 0 for axis in along[name]
                ):
                    on_lattice[n] = True
        low = low_stands(
            trial["records"],
            trial["folder"] / "batch.yaml",
            trial["folder"] / "page.yaml",
        )
        want = set(np.nonzero((configured | on_lattice) & ~low)[0].tolist())
        assert keep == want
        assert configured.sum() < len(keep) < len(cells), "the control: some thinned"
        assert meta["thinning"]["kept"] == len(keep)

    def test_a_spacing_off_the_grid_is_refused(self, trial: dict) -> None:
        with pytest.raises(page_data.PageDataError, match="whole number of cells"):
            page_data.build(
                trial["records"], replace(trial["page"], spacing=0.15), "purpose_built"
            )


@pytest.mark.integration
@pytest.mark.skipif(not PRODUCT.is_file(), reason="the product records are local")
def test_the_product_data_fits_the_page(tmp_path: Path) -> None:
    """The product record whole, within the page's 20 MB (prompt 113, section 1)."""
    spec = page_data.load_page_spec(CONFIGS / "decision" / "page.yaml")
    path = converted(PRODUCT, spec, tmp_path)
    assert path.stat().st_size <= 20.0e6
    meta, _ = page_data.read(path)
    low = low_stands(
        PRODUCT,
        CONFIGS / "decision" / "release_batch.yaml",
        CONFIGS / "decision" / "page.yaml",
    )
    assert (
        meta["thinning"]["candidates_kept"]
        == meta["thinning"]["candidates"] - low.sum()
    )


@pytest.mark.integration
class TestTheLowestStand:
    """Prompt 114, preamble e: no stand below 0.5 m among the candidates, in the page and the reference."""

    def test_the_page_and_the_reference_leave_out_the_same_points(
        self, trial: dict
    ) -> None:
        batch, page = trial["folder"] / "batch.yaml", trial["folder"] / "page.yaml"
        low = low_stands(trial["records"], batch, page)
        records = dr.read_records(trial["records"])
        config = trial["done"].config
        with h5py.File(trial["records"], "r") as handle:
            cells = handle["point_cell"][()]
        usable = dr.usable_candidates(
            records, rb.stand_only(config, Mesh(config), cells), dr.lowest_stand(page)
        )
        assert (
            usable.tolist() == np.nonzero(~low & ~records.point_configured)[0].tolist()
        )
        meta, arrays = page_data.read(
            converted(trial["records"], trial["page"], trial["folder"] / "low")
        )
        kept = arrays["point_record_index"].astype(np.int64)
        assert (
            kept[~arrays["point_configured"].astype(bool)].tolist() == usable.tolist()
        )
        assert meta["thinning"]["low_stands"] == int(low.sum())
        # What makes it bite: some stand points are left out, and points
        # below the bound on a surface stay, as do stands above it.
        heights = records.point_centre[:, 1]
        assert low.any()
        assert ((heights < 0.5) & ~low & ~records.point_configured).any()
        assert ((heights >= 0.5) & np.isin(np.arange(len(low)), usable)).any()

    def test_the_bound_is_read_from_the_one_configuration(self, tmp_path: Path) -> None:
        text = (CONFIGS / "decision" / "page.yaml").read_text(encoding="utf-8")
        assert dr.lowest_stand(CONFIGS / "decision" / "page.yaml") == 0.5
        assert text.count("lowest_stand") == 1
        for bad in ("0", "-0.5", "true", "'high'"):
            planted = tmp_path / "page.yaml"
            planted.write_text(
                text.replace("lowest_stand: 0.5", f"lowest_stand: {bad}"),
                encoding="utf-8",
            )
            with pytest.raises(ValueError, match="lowest_stand"):
                dr.lowest_stand(planted)
        planted.write_text(
            text.replace("lowest_stand: 0.5", "highest: 1"), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="missing"):
            dr.lowest_stand(planted)


# ---------------------------------------------------------------------------
# Parity: decision.js against the reference (REQ-D07)
# ---------------------------------------------------------------------------

PARITY = ROOT / "tests" / "js" / "parity.mjs"
DECISION_JS = ROOT / "site" / "decision_tools" / "decision.js"
NODE = shutil.which("node")
REGION_WEIGHTS = (3.0, 0.0, 2.0, 1.0, 5.0)


def node_or_skip() -> str:
    """Node, or a skip; under ``CFD_REQUIRE_NODE=1`` (CI) its absence fails."""
    if NODE is None:
        if os.environ.get("CFD_REQUIRE_NODE") == "1":
            pytest.fail("CFD_REQUIRE_NODE=1 and no node on PATH")
        pytest.skip("node is not installed")
    return NODE


def cut(records: dr.ReleaseRecords, keep: np.ndarray) -> dr.ReleaseRecords:
    """The records with only the kept points: the page's own thinning, made here by index."""
    return replace(
        records,
        first_reach=records.first_reach[:, keep, :],
        peak=records.peak[:, keep],
        peak_time=records.peak_time[:, keep],
        point_configured=records.point_configured[keep],
        point_centre=records.point_centre[keep],
    )


class Expected:
    """The reference's answers, laid end to end as float64 for parity.mjs."""

    def __init__(self) -> None:
        self.parts: list[np.ndarray] = []
        self.offset = 0

    def slot(self, values: object) -> dict:
        array = np.asarray(values, dtype=np.float64).ravel()
        self.parts.append(array)
        slot = {"offset": self.offset, "length": int(array.size)}
        self.offset += array.size
        return slot

    def write(self, path: Path) -> None:
        np.concatenate(self.parts or [np.zeros(0)]).astype("<f8").tofile(path)


def budget_between(times: np.ndarray) -> float | None:
    """A budget strictly between the two earliest distinct finite times, or None."""
    found = np.unique(times[np.isfinite(times)])
    return None if found.size < 2 else float((found[0] + found[1]) / 2.0)


def parity_cases(
    records: dr.ReleaseRecords, meta: dict, every_point: bool = True
) -> tuple[list[dict], Expected]:
    """A fixed set of states and the reference's every answer for each.

    Layouts, sizes, floors, budgets, region weights, detection sets and release
    spots, chosen from the records themselves so the same rule serves the
    80x30 trial and the product: a capped spot among the release spots, and a
    level below the ladder, which the reference refuses.
    """
    expected = Expected()
    cases: list[dict] = []
    spots, points = records.peak.shape
    floor0 = records.default_floor
    configured = np.nonzero(records.point_configured)[0].tolist()
    reach = np.isfinite(records.first_reach[:, :, 0]).sum(axis=0)
    candidates_ = np.nonzero(~records.point_configured & (reach > 0))[0]
    busiest = candidates_[np.argsort(-reach[candidates_], kind="stable")].tolist()
    mix = sorted(set(busiest[:3] + configured[:2] + candidates_[-1:].tolist()))
    layouts = [configured, [], busiest[:3], mix]
    regions = [
        [*region["box"], weight]
        for region, weight in zip(meta["regions"], REGION_WEIGHTS, strict=False)
    ]
    weightings = [None, regions]
    pairs = [(floor0, 1.0), (50.0, 0.3), (5000.0, 40.0)]
    lowest = float(records.levels[0])

    def weights_of(given: list | None) -> np.ndarray | None:
        return None if given is None else dr.region_weights(records, given)

    cases.append(
        {
            "kind": "weights",
            "regions": regions,
            "expected": {"weights": expected.slot(dr.region_weights(records, regions))},
        }
    )
    sensors_all = list(range(points)) if every_point else busiest[:50] + configured
    for floor, size in [(floor0, 1.0), (1.5 * lowest, 1.0), (floor0, 7.3)]:
        times = dr.detection_times(records, sensors_all, floor, size)
        cases.append(
            {
                "kind": "detection",
                "sensors": sensors_all,
                "floor": floor,
                "size": size,
                "expected": {"time": expected.slot(times)},
            }
        )
    for layout in layouts:
        for floor, size in pairs:
            for budget in (None, 30.0):
                for given in weightings:
                    got = dr.coverage(
                        records, layout, floor, size, weights_of(given), budget
                    )
                    cases.append(
                        {
                            "kind": "coverage",
                            "sensors": layout,
                            "floor": floor,
                            "size": size,
                            "budget": budget,
                            "regions": given,
                            "expected": {
                                "share": expected.slot([got.share]),
                                "time": expected.slot(got.time),
                                "detected": expected.slot(got.detected),
                            },
                        }
                    )
    # Budgets taken from the records (prompt 113b): strictly between the two
    # earliest detection times a layout shows, so each removes a detection
    # and keeps one. Asserted here on the reference's answers, so a change of
    # data that stops a budget biting fails instead of passing.
    biting = 0
    for layout in layouts:
        for floor, size in pairs:
            budget = budget_between(dr.coverage(records, layout, floor, size).time)
            if budget is None:
                continue
            for given in weightings:
                free = dr.coverage(records, layout, floor, size, weights_of(given))
                got = dr.coverage(
                    records, layout, floor, size, weights_of(given), budget
                )
                assert 1 <= got.detected.sum() < free.detected.sum(), budget
                biting += 1
                cases.append(
                    {
                        "kind": "coverage",
                        "sensors": layout,
                        "floor": floor,
                        "size": size,
                        "budget": budget,
                        "regions": given,
                        "expected": {
                            "share": expected.slot([got.share]),
                            "time": expected.slot(got.time),
                            "detected": expected.slot(got.detected),
                        },
                    }
                )
    assert biting > 0, "no layout of the cases shows two detection times"
    count = min(8, int((~records.point_configured).sum()))
    budgets: list[float | None] = [None, 30.0]
    free = dr.greedy(records, count, pairs[0][0], pairs[0][1])
    seen = dr.coverage(records, free.sensors, *pairs[0]).time
    found = np.unique(seen[np.isfinite(seen)])
    # The first budget between two of the free layout's detection times that
    # changes greedy's sensors or shares.
    for low, high in itertools.pairwise(found):
        budget = float((low + high) / 2.0)
        held = dr.greedy(records, count, pairs[0][0], pairs[0][1], None, budget)
        if held.sensors != free.sensors or held.shares != free.shares:
            budgets.append(budget)
            break
    assert len(budgets) == 3, "no budget from the records changes greedy's answer"
    for floor, size in pairs[:2]:
        for budget in budgets:
            for given in weightings:
                got = dr.greedy(records, count, floor, size, weights_of(given), budget)
                cases.append(
                    {
                        "kind": "greedy",
                        "count": count,
                        "floor": floor,
                        "size": size,
                        "budget": budget,
                        "regions": given,
                        "expected": {
                            "sensors": expected.slot(got.sensors),
                            "shares": expected.slot(got.shares),
                        },
                    }
                )
    capped = np.nonzero(np.isinf(dr.clean_times(records, 1.0)))[0]
    capped_spot = int(capped[0]) if capped.size else None
    releases = ([capped_spot] if capped_spot is not None else []) + [
        0,
        spots // 2,
        spots - 1,
    ]
    ranges = [records.size_range, (0.3, 3.0)]
    k = min(
        dr.ladder_sizes(records, floor0, records.size_range),
        key=lambda pair: abs(math.log(pair[1])),
    )[0]
    plays = []
    silent_bites = 0
    for layout in (configured, mix, busiest[:6]):
        # The spot that sets off the most of the layout's sensors, beside the
        # fixed ones, so a silent sensor can rule a spot out.
        fired = np.isfinite(records.first_reach[:, layout, k]).sum(axis=1)
        plays += [(spot, layout) for spot in [*releases, int(np.argmax(fired))]]
    for spot, layout in plays:
        seen = {
            int(p): float(records.first_reach[spot, p, k])
            for p in layout
            if math.isfinite(records.first_reach[spot, p, k])
        }
        if not seen:
            continue
        nudged = dict(seen)
        nudged[min(nudged)] += 7.0
        sets = [seen, nudged]
        if len(seen) >= 2:
            # The earliest sensor to fire declared silent: it would have
            # detected by the last detection, so the true spot is ruled out.
            earliest = min(seen, key=lambda p: (seen[p], p))
            sets.append({p: t for p, t in seen.items() if p != earliest})
        for detections in sets:
            for size_range in ranges:
                # A tolerance of zero too (prompt 114): on a short trial's
                # runs every time lies within 5 s, and only a tolerance below
                # that lets a silent sensor rule a spot out.
                for tolerance in (records.tolerance, 5.0, 0.0):
                    got = dr.backtrack(
                        records, layout, detections, floor0, size_range, tolerance
                    )
                    heard = dr.backtrack(
                        records,
                        sorted(detections),
                        detections,
                        floor0,
                        size_range,
                        tolerance,
                    )
                    silent_bites += int((heard.consistent & ~got.consistent).any())
                    cases.append(
                        {
                            "kind": "backtrack",
                            "layout": layout,
                            "detections": sorted(detections.items()),
                            "floor": floor0,
                            "size_range": list(size_range),
                            "tolerance": tolerance,
                            "expected": {
                                "consistent": expected.slot(got.consistent),
                                "size": expected.slot(got.size),
                                "release_time": expected.slot(got.release_time),
                                "spread": expected.slot(got.spread),
                            },
                        }
                    )
    # What makes the silent sensors' plant bite: some case where a silent
    # sensor rules out a spot the detections alone would fit.
    assert silent_bites > 0, "no case of the records lets a silent sensor rule out"
    for size in (1.0, 0.3, 40.0, 100.0):
        for limit in (None, records.class_limit * 7.0):
            for hold in (None, 0.0, 1.0):
                got = dr.clean_times(records, size, limit, hold)
                case = {
                    "kind": "clean",
                    "size": size,
                    "limit": limit,
                    "hold": hold,
                    "expected": {"time": expected.slot(got)},
                }
                if (
                    capped_spot is not None
                    and size == 1.0
                    and limit is None
                    and hold is None
                ):
                    case["capped_spot"] = capped_spot
                cases.append(case)
    # The comparison of rooms (REQ-D08, prompt 114): each room's measures, at
    # the page's counts and times, at two floors and sizes.
    counts = min(meta["page"]["compare_counts"], int((~records.point_configured).sum()))
    within = meta["page"]["compare_within"]
    for floor, size in [(floor0, 1.0), (floor0 * 10.0, 3.0)]:
        got = dr.room_measures(records, floor, size, counts, within)
        cases.append(
            {
                "kind": "measures",
                "floor": floor,
                "size": size,
                "counts": counts,
                "within": within,
                "expected": {
                    "shares": expected.slot(got.shares),
                    "clean": expected.slot(got.clean),
                    "never": expected.slot(got.never),
                    "never_share": expected.slot([got.never_share]),
                    "not_shown_share": expected.slot([got.not_shown_share]),
                    "not_shown_bound": expected.slot([got.not_shown_bound]),
                    "median": expected.slot([got.median]),
                    "within": expected.slot(got.within),
                },
            }
        )
    # What makes the comparison's plant bite: the hold changes some spot's
    # clean time at one unit.
    assert not np.array_equal(
        dr.clean_times(records, 1.0), dr.clean_times(records, 1.0, None, 0.0)
    )
    # A level below the ladder: the reference refuses it, and so must the page.
    # The size is one unit, inside the records' range, and the floor half the
    # ladder's lowest level: a size outside the range is refused first.
    floor, size = 0.5 * lowest, 1.0
    assert records.size_range[0] <= size <= records.size_range[1]
    # A layout with a sensor: an empty one reads no level (the adapted room
    # has no configured sensor).
    refused_layout = configured or busiest[:1]
    with pytest.raises(ValueError, match="below the ladder"):
        dr.coverage(records, refused_layout, floor, size)
    cases.append(
        {
            "kind": "coverage",
            "sensors": refused_layout,
            "floor": floor,
            "size": size,
            "budget": None,
            "regions": None,
            "refused": True,
            "expected": {},
        }
    )
    return cases, expected


def run_parity(
    data: Path,
    records_path: Path,
    folder: Path,
    decision: Path = DECISION_JS,
    every_point: bool = True,
) -> dict:
    """Write the reference's answers from the batch file and run parity.mjs on the data."""
    node = node_or_skip()
    meta, arrays = page_data.read(data)
    keep = arrays["point_record_index"].astype(np.int64)
    records = cut(dr.read_records(records_path), keep)
    cases, expected = parity_cases(records, meta, every_point)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    expected.write(folder / "expected.bin")
    done = subprocess.run(
        [
            node,
            str(PARITY),
            str(data),
            str(folder / "cases.json"),
            str(folder / "expected.bin"),
            str(decision),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.stdout.strip(), done.stderr
    summary = json.loads(done.stdout.strip().splitlines()[-1])
    summary["exit"] = done.returncode
    return summary


def planted_copy(source: Path, folder: Path, old: str, new: str) -> Path:
    """A copy of a file with one text replaced, which must occur exactly once."""
    text = source.read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / source.name
    target.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    return target


# One per computation of the page (prompt 113, section 3).
JS_PLANTS = {
    "weight_dropped": (
        "function coverage(R, sensors, floor, size, weights = null, budget = null) {\n"
        "    const w = checkedWeights(R, weights);",
        "function coverage(R, sensors, floor, size, weights = null, budget = null) {\n"
        "    const w = checkedWeights(R, null);",
    ),
    "silent_ignored": ("if (fits && silent.length) {", "if (false) {"),
    "hold_ignored": (
        "out[s] = R.runEnd[s] - clean >= h ? clean : Infinity;",
        "out[s] = clean;",
    ),
    "level_one_off": (
        "    return lo - 1;\n  }",
        "    return Math.min(lo, levels.length - 1);\n  }",
    ),
    # Prompt 113b: the time budget ignored, in coverage and in greedy.
    "coverage_budget_ignored": (
        "detected[s] = Number.isFinite(time[s]) && (budget == null || time[s] <= budget) ? 1 : 0;",
        "detected[s] = Number.isFinite(time[s]) ? 1 : 0;",
    ),
    "greedy_budget_ignored": (
        "if (Number.isFinite(t) && (budget == null || t <= budget)) hitList.push(R.pairSpot[n]);",
        "if (Number.isFinite(t)) hitList.push(R.pairSpot[n]);",
    ),
    # Prompt 114: the comparison's clean times with no hold.
    "comparison_hold_ignored": (
        "    const clean = cleanTimes(R, size);\n    const level = R.classLimit / size;",
        "    const clean = cleanTimes(R, size, null, 0);\n    const level = R.classLimit / size;",
    ),
}
# The converter: one candidate's times shifted by one level's row.
CONVERTER_PLANT = (
    "            times.append(first[some][reached[some]].astype(np.float32))",
    "            block = first[some].copy()\n"
    "            moved = (count[some] >= 2) & (block[:, 0] != block[:, 1])\n"
    "            if moved.any() and not globals().get('_SHIFTED'):\n"
    "                globals()['_SHIFTED'] = True\n"
    "                n = int(np.argmax(moved))\n"
    "                m = int(count[some][n])\n"
    "                block[n, : m - 1] = block[n, 1:m]\n"
    "            times.append(block[reached[some]].astype(np.float32))",
)


@pytest.mark.integration
class TestParity:
    """decision.js's every answer equals the reference's on each room's 80x30 trial data."""

    @pytest.fixture(scope="class", params=sorted(TRIAL_ROOMS))
    def room(self, request: pytest.FixtureRequest) -> str:
        return request.param

    @pytest.fixture(scope="class")
    def data(self, trial: dict, room: str) -> Path:
        return converted(
            trial["rooms"][room]["records"],
            trial["page"],
            trial["folder"] / f"parity_{room}",
            room,
        )

    def test_every_answer_is_the_references(
        self, trial: dict, data: Path, room: str
    ) -> None:
        summary = run_parity(
            data, trial["rooms"][room]["records"], trial["folder"] / f"clean_run_{room}"
        )
        assert summary["differences"] == 0, summary["first"]
        assert summary["exit"] == 0
        assert summary["compared"] > 10_000
        kinds = {w["check"] for w in summary["words"]}
        assert kinds == {"capped", "outside"}, summary["words"]

    @pytest.mark.parametrize("plant", sorted(JS_PLANTS))
    def test_each_plant_in_decision_js_fails(
        self, trial: dict, data: Path, room: str, plant: str
    ) -> None:
        old, new = JS_PLANTS[plant]
        copy = planted_copy(
            DECISION_JS, trial["folder"] / f"plant_{room}_{plant}", old, new
        )
        summary = run_parity(
            data,
            trial["rooms"][room]["records"],
            trial["folder"] / f"run_{room}_{plant}",
            copy,
        )
        assert summary["exit"] == 1
        assert summary["differences"] > 0

    def test_the_converter_plant_fails(self, trial: dict, room: str) -> None:
        """A candidate's times shifted by one level: the data no longer matches the record."""
        folder = trial["folder"] / f"plant_converter_{room}"
        copy = planted_copy(ROOT / "scripts" / "page_data.py", folder, *CONVERTER_PLANT)
        spec = importlib.util.spec_from_file_location("planted_page_data", copy)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        records = trial["rooms"][room]["records"]
        meta, blob = module.build(records, trial["page"], room)
        module.write(folder / "data", module.render(meta, blob), room)
        summary = run_parity(
            folder / "data" / page_data.data_file(room), records, folder / "run"
        )
        assert summary["exit"] == 1
        assert summary["differences"] > 0


@pytest.mark.integration
@pytest.mark.skipif(not PRODUCT.is_file(), reason="the product records are local")
def test_the_product_data_is_the_references(tmp_path: Path) -> None:
    """The product records whole (prompt 113, section 3): every answer of the same states."""
    spec = page_data.load_page_spec(CONFIGS / "decision" / "page.yaml")
    data = converted(PRODUCT, spec, tmp_path / "data")
    summary = run_parity(data, PRODUCT, tmp_path / "run")
    assert summary["differences"] == 0, summary["first"]


@pytest.mark.unit
def test_without_node_the_parity_fails_where_node_is_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under CFD_REQUIRE_NODE=1 (CI) a missing node fails; elsewhere it skips."""
    monkeypatch.setattr(sys.modules[__name__], "NODE", None)
    monkeypatch.setenv("CFD_REQUIRE_NODE", "1")
    with pytest.raises(pytest.fail.Exception, match="CFD_REQUIRE_NODE"):
        node_or_skip()
    monkeypatch.delenv("CFD_REQUIRE_NODE")
    with pytest.raises(pytest.skip.Exception):
        node_or_skip()


# ---------------------------------------------------------------------------
# The page fetches nothing (REQ-D07, REQ-U04; prompt 113 DoD 6)
# ---------------------------------------------------------------------------

PAGE = ROOT / "site" / "decision_tools"
# A scheme that fetches, or a protocol-relative address: "//" then a host name
# with a dot, after a quote, a bracket, an equals sign or a space.
NETWORK = re.compile(
    r"\b(?:https?|ftp|wss?):|[\"'(=\s]//[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+",
    re.IGNORECASE,
)


def network_references(text: str) -> list[str]:
    """Every network address a page file names."""
    return [m.group(0) for m in NETWORK.finditer(text)]


def page_texts() -> dict[str, str]:
    """Every file of the page's own folder, and the data's description without its blob."""
    texts = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(PAGE.iterdir())
        if path.is_file()
    }
    for data in sorted((PAGE / "data").glob("room_*.js")):
        text = data.read_text(encoding="utf-8")
        texts[f"data/{data.name}"] = text[: text.index('"blob": "')]
    return texts


@pytest.mark.unit
class TestNoNetwork:
    """No page file names an address on the network."""

    def test_the_page_names_no_network_address(self) -> None:
        texts = page_texts()
        assert {"index.html", "decision.js", "page.js", "style.css"} <= set(texts)
        found = {name: network_references(text) for name, text in texts.items()}
        assert all(not refs for refs in found.values()), found

    @pytest.mark.parametrize(
        "planted",
        [
            '<script src="https://cdn.example.com/lib.js"></script>',
            '<link rel="stylesheet" href="//fonts.example.com/css">',
            "@import url(http://fonts.example.com/a.css);",
            'fetch("wss://example.com/x")',
        ],
        ids=["https_script", "protocol_relative", "css_import", "socket"],
    )
    def test_the_check_finds_a_planted_address(self, planted: str) -> None:
        text = PAGE.joinpath("index.html").read_text(encoding="utf-8")
        assert network_references(text.replace("</head>", planted + "\n</head>"))

    def test_comments_and_paths_are_not_addresses(self) -> None:
        """The control: a line comment and a relative path are not fetched."""
        assert (
            network_references(
                '// GENERATED by scripts/page_data.py\n<script src="data/room_adapted.js">'
            )
            == []
        )


# ---------------------------------------------------------------------------
# What the page shows (prompt 113b; REQ-U01 to REQ-U03)
# ---------------------------------------------------------------------------
#
# The expected texts are made here: the numbers from the reference on the
# batch file, the defaults from the configuration files, and the words and
# their number formats written again below. Nothing expected comes from
# decision.js, page.js or scripts/page_data.py, which only make the page
# under test and its data.

PAGE_JS = ROOT / "tests" / "js" / "page.mjs"
# The maps' colours, as the page's legends name them.
INK, BLUE, ACCENT, RULED_OUT, WHITE = (
    "#1A1A18",
    "#0072B2",
    "#2B5C3A",
    "#D8D6CF",
    "#FFFFFF",
)
# Each input's message when no answer can use it.
MESSAGES = {
    "size": "Release size (units) must be a positive number.",
    "floor": "Noise floor (particles per m3) must be a positive number.",
    "floor_low": (
        "Noise floor (particles per m3) must be at least {lowest}, the lowest the "
        "records cover."
    ),
    "tolerance": "Timing tolerance (s) must be zero or a positive number.",
    "range": (
        "Release sizes traced (units) must be two positive numbers, "
        "the second at least the first."
    ),
    "count": "Best layout's sensors must be a whole number from 1 to {n}.",
    "budget": "Time budget (s) must be a positive number when it is ticked.",
}
ANSWERS = ("placement", "coverage", "backtrack", "clean")
DETAILS = ("placement-detail", "backtrack-detail", "clean-detail")
OUTSIDE = "outside the range the runs cover"
LADDER = "For a release of this size at this noise floor"
NO_SEARCH = (
    "No release size from {low} to {high} units is held by the records at this "
    "noise floor, so these detections cannot be traced."
)
UNTIMED = (
    "{n} sensor{s} marked as fired {verb} no time; give each a time it fired to "
    "trace the release."
)


# The page's number formats, written again from JavaScript's rules.


def js_fixed(value: float, digits: int) -> str:
    """``Number.prototype.toFixed``: the exact binary value rounded, a tie to the larger."""
    step = Decimal(1).scaleb(-digits)
    return f"{Decimal(value).quantize(step, rounding=ROUND_HALF_UP):f}"


def js_number(value: float) -> str:
    """``String(number)`` for a finite number: the shortest digits that read back."""
    if value == int(value) and abs(value) < 1e21:
        return str(int(value))
    shortest = Decimal(repr(float(value)))
    exponent = shortest.adjusted()
    if -7 < exponent < 21:
        text = f"{shortest:f}"
        return text.rstrip("0").rstrip(".") if "." in text else text
    digits = "".join(map(str, shortest.as_tuple().digits)).rstrip("0")
    mantissa = digits[0] + ("." + digits[1:] if digits[1:] else "")
    return f"{mantissa}e{'+' if exponent > 0 else '-'}{abs(exponent)}"


def js_round(value: float) -> int:
    """``Math.round``: a half rounds up."""
    return math.floor(value + 0.5)


def percent(share: float) -> str:
    return f"{js_fixed(100.0 * share, 1)}%"


def trimmed(value: float, digits: int) -> str:
    return js_number(float(js_fixed(value, digits)))


def three_figures(value: float) -> str:
    """``Number(value.toPrecision(3)).toString()``."""
    exact = Decimal(value)
    step = Decimal(1).scaleb(exact.adjusted() - 2)
    return js_number(float(exact.quantize(step, rounding=ROUND_HALF_UP)))


@dataclass
class Shown:
    """A data set the page is run on: its data file, records and configuration.

    Every default is read from the configuration files the records were
    made under: the batch configuration, its base and scenario, and the
    page's configuration.
    """

    name: str
    data: Path
    folder: Path
    records: dr.ReleaseRecords
    spot_names: list[str]
    extra: np.ndarray
    capped: np.ndarray
    floor: float
    tolerance: float
    size_range: tuple[float, float]
    cap: float
    hold: float
    onset: float
    sensor_names: list[str]
    regions: list[tuple[str, list[float], float]]
    counter: tuple[float, float, float]
    fingerprint: str
    room: tuple[float, float, int, int]
    channel_diameter: float
    class_limit: float
    emission: list[float]
    release_duration: float
    lowest_floor: float
    max_count: int
    lowest_stand: float
    low_stands: int
    # The room (prompt 114): its name and words in page.yaml, its files, its
    # ISO class, its placement count, and the steps that show it on the page.
    room_name: str
    title: str
    flow: str
    decided: str
    base_file: str
    batch_file: str
    iso_class: int
    count_default: int
    before: list[dict]
    # Both rooms in the page's order, this one among them, for the comparison.
    pair: list["Shown"] | None = None

    @property
    def lowest_floor_text(self) -> str:
        return js_number(self.lowest_floor)

    @property
    def spots(self) -> int:
        return len(self.spot_names)

    @property
    def configured(self) -> list[int]:
        return np.nonzero(self.records.point_configured)[0].tolist()

    @property
    def layout(self) -> list[int]:
        """The layout the room starts with: its configured sensors, or the best of its count.

        A room with no sensor installed starts with the best layout of its
        placement count at the default floor and one unit (prompt 114).
        """
        if self.configured:
            return self.configured
        return list(
            dr.greedy(self.records, self.count_default, self.floor, 1.0).sensors
        )

    @property
    def layout_names(self) -> list[str]:
        """How the detections' table names the starting layout's sensors."""
        if self.configured:
            return list(self.sensor_names)
        return [f"point {p}" for p in self.layout]

    @property
    def candidates(self) -> int:
        return int((~self.records.point_configured).sum())

    @property
    def count_limit(self) -> int:
        """The most sensors the best layout takes: page.yaml's cap, or every candidate if fewer."""
        return min(self.max_count, self.candidates)

    def at_least(self, seconds: float) -> str:
        """A lower bound, never rounded up: whole seconds, or tenths of a minute from two."""
        if seconds < 120.0:
            return f"{math.floor(seconds)} s"
        return f"{js_number(math.floor(seconds / 6.0) / 10.0)} minutes"

    def not_shown(self, seconds: float) -> str:
        return f"not shown clean within the run, at least {self.at_least(seconds)}"

    def confirmed(self, s: int) -> float:
        """What spot s's run confirms: its last reading, from the record, less the hold."""
        return float(self.records.run_end[s]) - self.hold

    def clean_words(self, s: int, seconds: float) -> str:
        if math.isfinite(seconds):
            return f"clean after {self.duration(seconds)}"
        return self.not_shown(self.confirmed(s))

    def duration(self, seconds: float) -> str:
        assert math.isfinite(seconds), seconds
        if seconds < 120.0:
            return f"{js_round(seconds)} s"
        return f"{trimmed(seconds / 60.0, 1)} minutes"

    def spot_words(self, s: int) -> str:
        x, y = self.records.spot_centre[s]
        return f"{js_fixed(x, 2)} m along, {js_fixed(y, 2)} m up"

    def outside_sizes(self) -> str:
        low, high = self.size_range
        return f"{OUTSIDE}, {js_number(low)} to {js_number(high)} units"


def iso_class_of(thresholds: dict, diameter: float) -> tuple[int, float]:
    """The room's ISO 14644-1 class and its limit at ``diameter``, from its thresholds.

    The class a room states, or the one whose formula, rounded to three
    significant figures, gives the stated limit; worked here from the
    standard's formula.
    """

    def limit_of(n: int) -> float:
        value = 10.0**n * (0.1e-6 / diameter) ** 2.08
        return round(value, 2 - math.floor(math.log10(value)))

    if "iso_class" in thresholds:
        n = int(thresholds["iso_class"])
        return n, limit_of(n)
    (limit,) = [float(v) for k, v in thresholds.items() if float(k) == diameter]
    (n,) = [n for n in range(1, 10) if math.isclose(limit_of(n), limit, rel_tol=1e-12)]
    return n, limit


def read_shown(
    name: str,
    data: Path,
    records_path: Path,
    batch_path: Path,
    page_path: Path,
    room: str = "purpose_built",
    before: list[dict] | None = None,
) -> Shown:
    """The data set's records and the defaults its configuration files give."""
    # The page's points: every point but the stands below the lowest
    # (prompt 114, preamble e), found here, so a point's index is the page's.
    low = low_stands(records_path, batch_path, page_path)
    records = cut(dr.read_records(records_path), np.nonzero(~low)[0])
    with h5py.File(records_path, "r") as handle:
        spot_names = [
            n.decode() if isinstance(n, bytes) else str(n)
            for n in handle["spot_name"][()]
        ]
        extra = handle["spot_extra"][()].astype(bool)
        capped = handle["spot_capped"][()].astype(bool)
        fingerprint = handle.attrs["flow_fingerprint"]
        if isinstance(fingerprint, bytes):
            fingerprint = fingerprint.decode()
    batch = yaml.safe_load(batch_path.read_text(encoding="utf-8"))["batch"]
    base = yaml.safe_load(
        (batch_path.parent / batch["base"]).read_text(encoding="utf-8")
    )
    scenario = yaml.safe_load(
        (batch_path.parent / batch["scenario"]).read_text(encoding="utf-8")
    )["scenario"]
    page_section = yaml.safe_load(page_path.read_text(encoding="utf-8"))["page"]
    page = page_section["regions"]
    (room_section,) = [r for r in page_section["rooms"] if r["name"] == room]
    counter = batch["counter"]
    flow, sample, count = (
        float(counter["flow_rate"]),
        float(counter["sample_time"]),
        float(counter["count"]),
    )
    regions = [
        (
            f"{o['name'].replace('_', ' ')} top",
            [
                o["x_start"],
                o["x_end"],
                o["y_end"],
                o["y_end"] + page["above_obstacles"],
            ],
            float(page["default_weight"]),
        )
        for o in base["obstacles"]
    ]
    regions.append(
        (
            "floor-level air",
            [0.0, base["domain"]["width"], 0.0, page["floor_air"]],
            float(page["default_weight"]),
        )
    )
    (event,) = scenario["events"]
    # The room the records were made in: the base's domain with the batch's
    # overrides (the trial's 80x30 grid).
    domain = {**base["domain"], **(batch.get("overrides") or {}).get("domain", {})}
    diameter = float(batch["channel_diameter"])
    iso, limit = iso_class_of(base["thresholds"], diameter)
    return Shown(
        name=name,
        data=data,
        folder=data.parent,
        records=records,
        spot_names=spot_names,
        extra=extra,
        capped=capped,
        floor=count / (flow * sample),
        tolerance=float(batch["backtracking"]["tolerance"]),
        size_range=tuple(float(s) for s in batch["ladder"]["sizes"]),
        cap=float(batch["run"]["cap"]),
        hold=float(batch["run"]["hold"]),
        onset=float(event["start"]),
        sensor_names=[s["name"] for s in base["sensors"]],
        regions=regions,
        counter=(flow, sample, count),
        fingerprint=str(fingerprint),
        room=(
            float(domain["width"]),
            float(domain["height"]),
            int(domain["nx"]),
            int(domain["ny"]),
        ),
        channel_diameter=diameter,
        class_limit=limit,
        emission=[float(e) for e in event["source"]["emission"]],
        release_duration=float(event["duration"]),
        lowest_floor=float(batch["ladder"]["lowest_floor"]),
        max_count=int(page_section["max_count"]),
        lowest_stand=float(page_section["candidates"]["lowest_stand"]),
        low_stands=int(low.sum()),
        room_name=room,
        title=room_section["title"],
        flow=room_section["flow"],
        decided=room_section["decided"],
        base_file=f"configs/{Path(batch['base']).name}",
        batch_file=f"configs/decision/{batch_path.name}",
        iso_class=iso,
        count_default=int(base["placement"]["count"]),
        before=list(before or []),
    )


def both_rooms(
    trial: dict, folder: Path, purpose_built: Path | None = None
) -> tuple[Path, Path]:
    """Both rooms' data in ``folder``, and the page configuration it was made under.

    The adapted room's is its 80x30 trial's; the purpose-built room's is its
    trial's, or the product's records when given.
    """
    rooms = trial["rooms"]
    batches = {room: v["batch"] for room, v in rooms.items()}
    records = {room: v["records"] for room, v in rooms.items()}
    if purpose_built is not None:
        batches["purpose_built"] = CONFIGS / "decision" / "release_batch.yaml"
        records["purpose_built"] = purpose_built
    folder.mkdir(parents=True, exist_ok=True)
    page_path = write_page(folder, batches, "page_shown.yaml")
    spec = page_data.load_page_spec(page_path)
    for room, path in records.items():
        converted(path, spec, folder, room)
    return folder, page_path


@pytest.fixture(scope="module", params=["trial", "product", "adapted"])
def shown(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Shown:
    """The page's data and what the configuration says, for the room the page shows.

    "trial" and "product": the purpose-built room's 80x30 trial and its
    product records, the page's first room; "adapted": the adapted room's
    80x30 trial, shown by switching to it. The other room's data is always
    loaded, so the page has two rooms and their comparison.
    """
    trial = request.getfixturevalue("trial")
    folder = tmp_path_factory.mktemp(f"shown_{request.param}")
    if request.param == "product" and not PRODUCT.is_file():
        pytest.skip("the product records are local")
    product = PRODUCT if request.param == "product" else None
    data, page_path = both_rooms(trial, folder, product)
    rooms = trial["rooms"]
    pair = [
        read_shown(
            request.param,
            data,
            product or rooms["purpose_built"]["records"],
            CONFIGS / "decision" / "release_batch.yaml"
            if product
            else rooms["purpose_built"]["batch"],
            page_path,
        ),
        read_shown(
            request.param,
            data,
            rooms["adapted"]["records"],
            rooms["adapted"]["batch"],
            page_path,
            "adapted",
            [{"do": "click", "id": "room-adapted"}],
        ),
    ]
    for one in pair:
        one.pair = pair
    return pair[1] if request.param == "adapted" else pair[0]


def page_command(data: Path, folder: Path, steps: list[dict]) -> list[str]:
    """The command that runs the page in tests/js/page.mjs on ``data`` through ``steps``.

    The steps are written to a file in ``folder``, named by their hash.
    """
    node = node_or_skip()
    path = (
        folder
        / f"steps_{hashlib.sha256(json.dumps(steps).encode()).hexdigest()[:16]}.json"
    )
    path.write_text(json.dumps(steps), encoding="utf-8")
    return [node, str(PAGE_JS), str(PAGE), str(data), str(path)]


def drive(shown: Shown, steps: list[dict]) -> dict:
    """Run the page in tests/js/page.mjs through ``steps``; what it showed, with no error."""
    done = subprocess.run(
        page_command(shown.data, shown.folder, [*shown.before, *steps]),
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    assert done.returncode == 0 and done.stdout.strip(), done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["errors"] == [], out["errors"]
    assert len(out["snapshots"]) == sum(s["do"] == "snapshot" for s in steps)
    return out


def snap(name: str) -> dict:
    return {"do": "snapshot", "name": name}


# Linux's pipe capacity: the bytes a first write to a pipe can take at once.
PIPE_BUFFER = 65536
# Eight snapshots of the default state write about three pipe buffers on the
# 80x30 trial (one is about 25 KB), so the output passes the buffer by a
# clear margin.
PIPE_SNAPSHOTS = 8


@pytest.mark.integration
def test_the_page_output_above_a_pipe_buffer_arrives_whole(trial: dict) -> None:
    """The page harness's output, longer than a pipe buffer, reaches a pipe whole (prompt 113d).

    On Linux a write to a pipe is asynchronous in Node, and a harness that
    ended with ``process.exit`` lost everything after the first 65536 bytes.
    The length the harness writes is read from a run into a file, where its
    write is synchronous on every platform, so a change that shrinks the
    output fails here instead of passing without testing the pipe. The run
    that is checked reads its output through a pipe, as ``drive`` does.
    """
    folder = trial["folder"] / "pipe"
    folder.mkdir(exist_ok=True)
    data, _ = both_rooms(trial, folder / "data")
    command = page_command(
        data, folder, [snap(f"default {n}") for n in range(PIPE_SNAPSHOTS)]
    )
    written = folder / "written.json"
    with written.open("wb") as sink:
        subprocess.run(command, stdout=sink, check=True, timeout=900)
    assert written.stat().st_size > PIPE_BUFFER, written.stat().st_size

    done = subprocess.run(command, capture_output=True, check=False, timeout=900)
    out = json.loads(done.stdout.decode("utf-8").strip().splitlines()[-1])
    assert [s["name"] for s in out["snapshots"]] == [
        f"default {n}" for n in range(PIPE_SNAPSHOTS)
    ]
    assert out["errors"] == [], out["errors"]
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-3000:]


def set_box(box: str, value: str) -> dict:
    return {"do": "set", "id": box, "value": value}


# The state the page holds, in the reference's terms, and what it should show.


def demonstration_size(
    shown: Shown, floor: float, size: float, size_range: tuple[float, float]
) -> tuple[int, float] | None:
    """The ladder size within the range nearest ``size`` in its logarithm, the smaller on a tie."""
    sizes = dr.ladder_sizes(shown.records, floor, size_range)
    if not sizes:
        return None
    return min(
        sizes, key=lambda pair: (abs(math.log(pair[1]) - math.log(size)), pair[1])
    )


def demonstration_spot(shown: Shown) -> int:
    """The tracing demonstration's release: the first extra spot setting off most of the starting layout.

    At the ladder size nearest one unit at the default floor; the first spot
    when none is extra.
    """
    pick = demonstration_size(shown, shown.floor, 1.0, shown.size_range)
    fired = {
        int(s): 0
        if pick is None
        else int(np.isfinite(shown.records.first_reach[s, shown.layout, pick[0]]).sum())
        for s in np.nonzero(shown.extra)[0]
    }
    return max(fired, key=lambda s: (fired[s], -s)) if fired else 0


def default_state(shown: Shown) -> dict:
    """The page's state before the reader changes anything."""
    spot = demonstration_spot(shown)
    return {
        "sensors": shown.layout,
        "count": shown.count_default,
        "floor": shown.floor,
        "size": 1.0,
        "budget": None,
        "weights": [weight for _, _, weight in shown.regions],
        "tolerance": shown.tolerance,
        "size_range": shown.size_range,
        "mode": "spot",
        "release_spot": spot,
        "detections": {},
        "clean_spot": spot,
    }


def weights_of_state(shown: Shown, state: dict) -> np.ndarray:
    return dr.region_weights(
        shown.records,
        [
            (*box, w)
            for (_, box, _), w in zip(shown.regions, state["weights"], strict=True)
        ],
    )


def expect(shown: Shown, state: dict) -> tuple[dict[str, str], dict[str, int]]:
    """What the page shows in ``state``: each sentence and detail by id, and its maps' results."""
    r = shown.records
    every = shown.spots
    size, floor, sensors = state["size"], state["floor"], state["sensors"]
    low, high = state["size_range"]
    lo, hi = shown.size_range
    sized = lo <= size <= hi
    level = floor / size
    weights = weights_of_state(shown, state)
    budget = state["budget"]
    n = len(sensors)
    release = f"For a release of {js_number(size)} units"
    texts = dict.fromkeys(DETAILS, "")
    drawn = dict.fromkeys(
        (
            "detected",
            "missed",
            "best",
            "consistent",
            "ruled_out",
            "fired",
            "quiet",
            "clean",
            "capped",
        ),
        0,
    )
    if not sized:
        texts["placement"] = (
            f"{release}, where sensors should go is {shown.outside_sizes()}."
        )
        texts["coverage"] = (
            f"{release}, what a layout detects is {shown.outside_sizes()}."
        )
    elif level < r.levels[0]:
        texts["placement"] = f"{LADDER}, where sensors should go is {OUTSIDE}."
        texts["coverage"] = f"{LADDER}, what a layout detects is {OUTSIDE}."
    else:
        cov = dr.coverage(r, sensors, floor, size, weights, budget)
        best = dr.greedy(r, state["count"], floor, size, weights, budget)
        within = "" if budget is None else f" within {js_round(budget)} s"
        missed = int((~cov.detected).sum())
        texts["placement"] = (
            f"The best {state['count']} places for sensors, marked on the map, detect "
            f"{percent(best.shares[-1])} of likely releases{within}."
        )
        texts["coverage"] = (
            f"These {n} sensor{'' if n == 1 else 's'} detect {percent(cov.share)} "
            f"of likely releases{within}; {missed} of {every} release spots go unseen."
        )
        texts["placement-detail"] = (
            f"Your layout: {n} sensor{'' if n == 1 else 's'}. The best {state['count']} "
            f"detect, as each is added: {', '.join(percent(s) for s in best.shares)}."
        )
        drawn.update(detected=every - missed, missed=missed, best=state["count"])
    demonstration = state["mode"] == "spot"
    traced_inside = lo <= low <= hi and lo <= high <= hi
    # Prompt 113c's two rules: a size the records cover whose level is below
    # the ladder refuses the tracing in both modes; entered detections with no
    # ladder size in the traced range are refused, never counted.
    if demonstration and not sized:
        texts["backtrack"] = (
            f"{release}, where it came from is {shown.outside_sizes()}."
        )
    elif not traced_inside:
        texts["backtrack"] = (
            f"Release sizes traced from {js_number(low)} to {js_number(high)} units "
            f"reach {shown.outside_sizes()}."
        )
    elif sized and level < r.levels[0]:
        texts["backtrack"] = f"{LADDER}, where it came from is {OUTSIDE}."
    elif not demonstration and not dr.ladder_sizes(r, floor, (low, high)):
        texts["backtrack"] = NO_SEARCH.format(low=js_number(low), high=js_number(high))
    elif not demonstration and (
        untimed := sum(not math.isfinite(t) for t in state["detections"].values())
    ):
        # Prompt 114, preamble b: no time is assumed for a sensor marked as fired.
        texts["backtrack"] = UNTIMED.format(
            n=untimed,
            s="" if untimed == 1 else "s",
            verb="has" if untimed == 1 else "have",
        )
    else:
        texts["backtrack"], fired, fits = tracing(shown, state, texts)
        drawn.update(fired=fired, quiet=n - fired)
        if fits is not None:
            drawn.update(consistent=fits, ruled_out=every - fits)
    if not sized:
        texts["clean"] = (
            f"{release}, how long the room takes to clean is {shown.outside_sizes()}."
        )
    else:
        clean = dr.clean_times(r, size)
        s = state["clean_spot"]
        never = np.isinf(clean)
        capped = int(never.sum())
        least = (
            min(shown.confirmed(int(q)) for q in np.nonzero(never)[0])
            if capped
            else math.inf
        )
        middle = float(np.sort(clean)[(every - 1) // 2])
        half = (
            f"clear within {shown.duration(middle)}"
            if math.isfinite(middle)
            else f"are {shown.not_shown(least)}"
        )
        tail = f", at least {shown.at_least(least)}." if capped else "."
        texts["clean"] = (
            f"After a release at {shown.spot_words(s)}, the whole room is "
            f"{shown.clean_words(s, clean[s])}; half of all release spots {half}, and "
            f"{capped} of {every} {'is' if capped == 1 else 'are'} not shown clean "
            f"within the run{tail}"
        )
        texts["clean-detail"] = (
            f"Selected spot: {shown.spot_names[s]}, {shown.clean_words(s, clean[s])}."
        )
        drawn.update(clean=every - capped, capped=capped)
    for key in ANSWERS:
        texts[f"answer-{key}"] = texts[f"lead-{key}"] = texts.pop(key)
    return texts, drawn


def tracing(shown: Shown, state: dict, texts: dict) -> tuple[str, int, int | None]:
    """The tracing sentence, the sensors that fired and the spots that fit (None untraced).

    Sets the tracing's detail line in ``texts``.
    """
    r = shown.records
    sensors = state["sensors"]
    low, high = state["size_range"]
    detections = dict(state["detections"])
    truth = None
    texts["backtrack-detail"] = (
        f"Release sizes considered: {js_number(low)} to {js_number(high)} units; "
        f"tolerance {js_number(state['tolerance'])} s."
    )
    if state["mode"] == "spot":
        pick = demonstration_size(shown, state["floor"], state["size"], (low, high))
        if pick is None:
            return (
                "No release size in the range sets off a sensor at this floor.",
                0,
                None,
            )
        k, size_k = pick
        truth = state["release_spot"]
        detections = {
            p: float(r.first_reach[truth, p, k])
            for p in sensors
            if math.isfinite(r.first_reach[truth, p, k])
        }
        texts["backtrack-detail"] = (
            f"The demonstration's release is {three_figures(size_k)} units, the size nearest "
            f"your choice whose detections the records hold exactly; {len(detections)} of "
            f"{len(sensors)} sensors fire."
        )
    if not detections:
        if truth is None:
            words = "Mark at least one sensor that fired to see where the release could have been."
            return words, 0, None
        words = (
            f"A release at {shown.spot_words(truth)} sets off none of these sensors, "
            "so it cannot be traced."
        )
        return words, 0, None
    got = dr.backtrack(
        r, sensors, detections, state["floor"], (low, high), state["tolerance"]
    )
    fits = int(got.consistent.sum())
    head = f"These detections fit {fits} of {shown.spots} release spots"
    if truth is None:
        return f"{head}.", len(detections), fits
    among = "is among them." if got.consistent[truth] else "is not among them."
    words = f"{head}; the true release, at {shown.spot_words(truth)}, {among}"
    return words, len(detections), fits


def en_gb(value: float) -> str:
    """``Number.prototype.toLocaleString("en-GB")``: thousands by commas, at most three decimals."""
    text = f"{Decimal(value).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP):,f}"
    return text.rstrip("0").rstrip(".")


def fixed_rows(shown: Shown) -> list[list[str]]:
    """The fixed assumptions' table: name, value and source of each row, from the configuration."""
    width, height, nx, ny = shown.room
    confirmed = shown.cap - shown.onset - shown.hold
    return [
        [
            "Flow state",
            shown.flow,
            f"the batch's stored flow, fingerprint {shown.fingerprint[:12]}",
        ],
        [
            "2D slice",
            f"a vertical section of the room, {js_number(width)} m by {js_number(height)} m, "
            f"per metre of depth, on {nx} by {ny} cells",
            shown.base_file,
        ],
        [
            "Cap",
            f"each run ends {js_number(shown.cap / 60.0)} minutes after its start "
            f"({js_number(shown.cap - shown.onset)} s after the release); a room must stay "
            f"clean for the {js_number(shown.hold)} s hold before the run ends, so a run "
            f"shows a room clean only up to {js_number(confirmed)} s after the release, "
            f'and beyond it the page says "{shown.not_shown(confirmed)}"',
            f"{shown.batch_file} ({shown.decided})",
        ],
        [
            "Sensor candidates",
            "every point the runs read on a wall, the ceiling or furniture, and on a stand "
            f"from {js_number(shown.lowest_stand)} m up: the {shown.low_stands} stand points "
            f"below {js_number(shown.lowest_stand)} m are left out, a counter at floor level "
            "being impractical",
            "configs/decision/page.yaml (Alex, 2026-12-15)",
        ],
        [
            "What is counted",
            f"particles of {js_number(shown.channel_diameter * 1e6)} um and larger, counted "
            f"cumulatively; the class limit is {en_gb(shown.class_limit)} per m3 "
            f"(ISO 14644-1 class {shown.iso_class})",
            f"ISO 14644-1; {shown.base_file}",
        ],
    ]


def drawn_results(snapshot: dict) -> dict[str, int]:
    """The results each map drew, counted from what was drawn on it."""
    maps = snapshot["maps"]

    def count(canvas: str, pattern: str) -> int:
        return sum(n for op, n in maps[canvas].items() if re.fullmatch(pattern, op))

    viridis = r"rect-fill:rgb\(.*"
    return {
        "detected": count("map-placement", viridis),
        # Less the room's own outline, drawn in ink on every map.
        "missed": count("map-placement", f"rect-stroke:{INK}") - 1,
        "best": count("map-placement", f"poly-stroke:{ACCENT}"),
        "consistent": count("map-backtrack", f"rect-fill:{BLUE}"),
        "ruled_out": count("map-backtrack", f"rect-stroke:{RULED_OUT}"),
        "fired": count("map-backtrack", f"arc-fill:{INK}"),
        "quiet": count("map-backtrack", f"arc-fill:{WHITE}"),
        "clean": count("map-clean", viridis),
        "capped": count("map-clean", f"rect-stroke:{INK}") - 1,
    }


def assert_shows(snapshot: dict, shown: Shown, state: dict) -> None:
    """The snapshot's sentences, details and maps are those of ``state``, with no message."""
    texts, drawn = expect(shown, state)
    got = {key: snapshot["texts"][key] for key in texts}
    assert got == texts, snapshot["name"]
    assert drawn_results(snapshot) == drawn, snapshot["name"]
    assert snapshot["hidden"]["status"], snapshot["texts"]["status"]
    for key in texts:
        assert not snapshot["hidden"][key], key


def assert_no_answer(snapshot: dict, message: str) -> None:
    """No answer: the message shown, every sentence saying so, no detail and no result drawn."""
    assert not snapshot["hidden"]["status"], snapshot["name"]
    assert snapshot["texts"]["status"] == message, snapshot["name"]
    for key in ANSWERS:
        for place in ("answer", "lead"):
            assert snapshot["texts"][f"{place}-{key}"] == f"No answer: {message}", key
            assert not snapshot["hidden"][f"{place}-{key}"]
    for key in DETAILS:
        assert snapshot["texts"][key] == "", key
    assert set(drawn_results(snapshot).values()) == {0}, drawn_results(snapshot)


@pytest.mark.integration
class TestWhatThePageShows:
    """The page's sentences, details and maps against the reference (REQ-U01, REQ-U03)."""

    @pytest.fixture(scope="class")
    def default(self, shown: Shown) -> dict:
        return drive(shown, [snap("default")])["snapshots"][0]

    def test_the_default_state(self, shown: Shown, default: dict) -> None:
        state = default_state(shown)
        _, drawn = expect(shown, state)
        # What makes the default bite: detected and missed spots, a tracing
        # with fired and quiet sensors, and capped and clean spots on the trial
        # at its smallest size (TestTheCleanTime) or here on the product.
        assert drawn["detected"] and drawn["missed"] and drawn["fired"]
        assert_shows(default, shown, state)

    def test_the_defaults_come_from_the_configuration(
        self, shown: Shown, default: dict
    ) -> None:
        """Every input's default and its stated source, read from the configuration files."""
        boxes = default["inputs"]
        assert boxes["size"]["value"] == "1"
        assert boxes["count"]["value"] == str(shown.count_default)
        assert boxes["budget-on"]["checked"] is False
        assert boxes["budget"] == {**boxes["budget"], "value": "60", "disabled": True}
        assert boxes["floor"]["value"] == js_fixed(shown.floor, 1)
        assert boxes["tolerance"]["value"] == js_number(shown.tolerance)
        low, high = shown.size_range
        assert (boxes["size-low"]["value"], boxes["size-high"]["value"]) == (
            js_number(low),
            js_number(high),
        )
        assert boxes["mode-spot"]["checked"] and not boxes["mode-detections"]["checked"]
        assert default["hidden"]["detections"]
        for n, (name, _, weight) in enumerate(shown.regions):
            assert default["labels"][f"weight-{n}"] == name
            assert boxes[f"weight-{n}"]["value"] == js_number(weight)
            assert default["texts"][f"weight-{n}-value"] == js_number(weight)
        assert f"weight-{len(shown.regions)}" not in boxes
        flow, sample, count = shown.counter
        texts = default["texts"]
        assert texts["floor-default"] == (
            f"{js_fixed(shown.floor, 1)} per m3: ISO 14644-1 Annex A.4.4, "
            f"{js_number(count)} particles in one sample of a counter drawing "
            f"{js_fixed(flow * 60000.0, 1)} L/min for {js_number(sample)} s"
        )
        assert (
            texts["tolerance-default"]
            == f"{js_number(shown.tolerance)} s: one counting window"
        )
        assert texts["range-default"] == (
            f"{js_number(low)} to {js_number(high)} units: the sizes the records cover"
        )
        # The release unit and the fixed assumptions, every cell in full
        # (prompt 113c, finding 2).
        (emission,) = set(shown.emission)
        assert texts["size-default"] == (
            f"1 unit: the equipment dust scenario's release: {emission:g} particles per "
            f"second per metre of depth in each of the {len(shown.emission)} sizes for "
            f"{shown.release_duration:g} s"
        )
        assert default["rows"]["fixed-body"] == fixed_rows(shown)
        # Each region's box and weight as the page hands them to the answers.
        assert default["regions"] == [
            [*box, weight] for _, box, weight in shown.regions
        ]
        # The starting layout: drawn, and named in the table.
        assert default["maps"]["map-placement"][f"arc-fill:{INK}"] == len(shown.layout)
        names = [row[0].split(" (")[0] for row in default["rows"]["detections-body"]]
        assert names == shown.layout_names
        # The room and its class beside the answers, and the count's default
        # (prompt 114).
        assert texts["answers-room"] == (
            f"Answers for the {shown.title}, judged against ISO 14644-1 class "
            f"{shown.iso_class}: {en_gb(shown.class_limit)} particles of "
            f"{js_number(shown.channel_diameter * 1e6)} um and larger per m3."
        )
        n = shown.count_default
        assert texts["count-default"] == (
            f"{n}: the room's configured layout has {len(shown.configured)}"
            if shown.configured
            else f"{n}: the room's placement count; no sensor is installed, so your "
            f"layout starts as the best {n}"
        )
        # The demonstration's release spot and the clean-time spot.
        spot = demonstration_spot(shown)
        assert texts["clean-detail"].startswith(
            f"Selected spot: {shown.spot_names[spot]},"
        )
        assert (
            f"the true release, at {shown.spot_words(spot)},"
            in texts["answer-backtrack"]
        )

    def test_weighted_regions(self, shown: Shown) -> None:
        """Each region weighted by REGION_WEIGHTS through its slider."""
        weights = [float(w) for w in REGION_WEIGHTS[: len(shown.regions)]]
        state = {**default_state(shown), "weights": weights}
        steps = [set_box(f"weight-{n}", js_number(w)) for n, w in enumerate(weights)]
        out = drive(shown, [*steps, snap("weighted")])
        r = shown.records
        # What makes it bite: the weights change both shares, and the
        # floor-air region holds some spot.
        assert (
            dr.coverage(
                r, shown.layout, shown.floor, 1.0, weights_of_state(shown, state)
            ).share
            != dr.coverage(r, shown.layout, shown.floor, 1.0).share
        )
        assert dr.greedy(
            r, 4, shown.floor, 1.0, weights_of_state(shown, state)
        ).shares != (dr.greedy(r, 4, shown.floor, 1.0).shares)
        x0, x1, y0, y1 = shown.regions[-1][1]
        centre = r.spot_centre
        inside = (centre[:, 0] >= x0) & (centre[:, 0] <= x1) & (centre[:, 1] >= y0)
        assert (inside & (centre[:, 1] <= y1)).any()
        assert_shows(out["snapshots"][0], shown, state)
        # The boxes stay as configured; only the weights moved.
        assert out["snapshots"][0]["regions"] == [
            [*box, weight]
            for (_, box, _), weight in zip(shown.regions, weights, strict=True)
        ]

    def test_a_budget_that_removes_a_detection(self, shown: Shown) -> None:
        """Ticked, the box's 60 s applies; then a budget between two of the layout's detection times."""
        r = shown.records
        times = dr.coverage(r, shown.layout, shown.floor, 1.0).time
        budget = budget_between(times)
        assert budget is not None
        held = dr.coverage(r, shown.layout, shown.floor, 1.0, None, budget)
        assert 1 <= held.detected.sum() < np.isfinite(times).sum()
        out = drive(
            shown,
            [
                {"do": "check", "id": "budget-on", "value": True},
                snap("ticked"),
                set_box("budget", repr(budget)),
                snap("budget"),
                {"do": "check", "id": "budget-on", "value": False},
                snap("unticked"),
            ],
        )
        ticked, held_view, unticked = out["snapshots"]
        assert_shows(ticked, shown, {**default_state(shown), "budget": 60.0})
        assert_shows(held_view, shown, {**default_state(shown), "budget": budget})
        assert held_view["inputs"]["budget"]["disabled"] is False
        assert_shows(unticked, shown, default_state(shown))
        assert unticked["inputs"]["budget"]["disabled"] is True

    def test_the_clean_time_of_a_capped_spot_and_of_a_clean_one(
        self, shown: Shown
    ) -> None:
        """At the smallest size that shows both: a spot the run never shows clean, and one it does.

        The smallest size of the records' range, one unit, then the largest:
        the first whose clean times hold both kinds, the median spot clean
        within the run and the last not.
        """

        def both(size: float) -> bool:
            clean = dr.clean_times(shown.records, size)
            return bool(
                np.isinf(clean).any()
                and (np.isfinite(clean) & (clean > 0.0)).any()
                and math.isfinite(np.sort(clean)[(clean.size - 1) // 2])
            )

        sizes = [s for s in (shown.size_range[0], 1.0, shown.size_range[1]) if both(s)]
        # What makes it bite: some size shows both kinds.
        assert sizes
        low = sizes[0]
        clean = dr.clean_times(shown.records, low)
        capped = np.nonzero(np.isinf(clean))[0]
        finite = np.nonzero(np.isfinite(clean) & (clean > 0.0))[0]
        state = {**default_state(shown), "size": low}
        out = drive(
            shown,
            [
                set_box("size", js_number(low)),
                {"do": "spot", "map": "map-clean", "spot": int(capped[0])},
                snap("capped"),
                {"do": "spot", "map": "map-clean", "spot": int(finite[0])},
                snap("clean"),
            ],
        )
        first, second = out["snapshots"]
        assert_shows(first, shown, {**state, "clean_spot": int(capped[0])})
        # Prompt 114, preamble a: the bound the run confirms, its last reading
        # less the hold, never "longer than" the cap.
        bound = shown.not_shown(shown.confirmed(int(capped[0])))
        assert f"the whole room is {bound};" in first["texts"]["answer-clean"]
        assert "longer than" not in first["texts"]["answer-clean"]
        assert_shows(second, shown, {**state, "clean_spot": int(finite[0])})

    def test_a_layout_the_reader_changes(self, shown: Shown) -> None:
        """A candidate added and a configured sensor removed on the map; the best layout; none."""
        r = shown.records
        reach = np.isfinite(r.first_reach[:, :, 0]).sum(axis=0)
        reach[r.point_configured] = -1
        added = int(np.argmax(reach))
        removed = shown.layout[0]
        changed = [*shown.layout[1:], added]
        best = list(dr.greedy(r, 4, shown.floor, 1.0).sensors)
        # What makes it bite: each layout detects a different share (in a room
        # with no sensor installed the starting layout is the best).
        shares = {
            tuple(layout): dr.coverage(r, layout, shown.floor, 1.0).share
            for layout in (shown.layout, changed, best)
        }
        assert len(set(shares.values())) == (3 if shown.configured else 2), shares
        out = drive(
            shown,
            [
                {"do": "point", "map": "map-placement", "point": added},
                {"do": "point", "map": "map-placement", "point": removed},
                snap("changed"),
                {"do": "click", "id": "use-best"},
                snap("best"),
                {"do": "click", "id": "clear-sensors"},
                snap("none"),
                {"do": "click", "id": "use-configured"},
                snap("configured"),
            ],
        )
        views = out["snapshots"]
        base = default_state(shown)
        assert_shows(views[0], shown, {**base, "sensors": changed})
        assert_shows(views[1], shown, {**base, "sensors": best})
        assert_shows(views[2], shown, {**base, "sensors": []})
        assert_shows(views[3], shown, base)

    def test_entered_detections(self, shown: Shown) -> None:
        """A layout of the reader's, its demonstration's detections carried over, then typed times.

        The layout: three candidates one release sets off, earliest, middle
        and latest, and the candidate it does not that most releases do,
        placed on the map.
        """
        r = shown.records
        base = default_state(shown)
        k, _ = demonstration_size(shown, shown.floor, 1.0, shown.size_range)
        reached = np.isfinite(r.first_reach[:, :, k]) & ~r.point_configured[None, :]
        source = int(np.argmax(reached.sum(axis=1)))
        hit = np.nonzero(reached[source])[0]
        order = hit[np.argsort(r.first_reach[source, hit, k], kind="stable")]
        picked = sorted({int(order[0]), int(order[len(order) // 2]), int(order[-1])})
        others = np.where(reached[source], -1, reached.sum(axis=0))
        quiet = [int(np.argmax(others))] if others.max() > 0 else []
        layout = picked + quiet[:1]
        typed = {p: float(f"{r.first_reach[source, p, k] + 100.0:.1f}") for p in picked}
        # What makes it bite: two or more detections and a silent sensor, and
        # they fit some spots and rule out others.
        assert len(typed) >= 2 and quiet
        got = dr.backtrack(
            r, layout, typed, shown.floor, shown.size_range, shown.tolerance
        )
        assert 0 < got.consistent.sum() < shown.spots
        steps: list[dict] = [{"do": "click", "id": "clear-sensors"}]
        steps += [{"do": "point", "map": "map-placement", "point": p} for p in layout]
        steps += [{"do": "click", "id": "mode-detections"}, snap("carried")]
        for p in layout:
            box = f'[data-point="{p}"]'
            if p in typed:
                steps.append(
                    {
                        "do": "set",
                        "selector": f"input.fired-time{box}",
                        "value": js_number(typed[p]),
                    }
                )
            steps.append(
                {"do": "check", "selector": f"input.fired{box}", "value": p in typed}
            )
        out = drive(shown, [*steps, snap("typed")])
        carried, entered = out["snapshots"]
        spot = base["release_spot"]
        simulated = {
            p: float(r.first_reach[spot, p, k])
            for p in layout
            if math.isfinite(r.first_reach[spot, p, k])
        }
        assert not carried["hidden"]["detections"]
        mine = {**base, "sensors": layout, "mode": "detections"}
        assert_shows(carried, shown, {**mine, "detections": simulated})
        assert_shows(entered, shown, {**mine, "detections": typed})

    def test_the_true_release_can_be_ruled_out(self, shown: Shown) -> None:
        """'Is not among them', which no input the page accepts reaches: a negative tolerance."""
        out = drive(shown, [{"do": "answer", "state": {"tolerance": -1.0}}])
        state = {**default_state(shown), "tolerance": -1.0}
        texts, _ = expect(shown, state)
        assert texts["answer-backtrack"].endswith("is not among them.")
        assert out["answers"][0]["backtrack"] == texts["answer-backtrack"]


# Each numeric control, the values no answer can use, and the default it
# returns to (prompt 113b, finding 1). "abc" is what a reader can type; a
# number box holds it as empty, as a browser's does.
BAD_INPUTS = {
    "size": ("size", ["", "abc", "0", "-2"], "1"),
    "floor": ("floor", ["", "abc", "0", "-5"], None),
    "tolerance": ("tolerance", ["", "abc", "-1"], None),
    "count": ("count", ["", "abc", "0", "-1", "2.5", "{over}"], "4"),
    "budget": ("budget", ["", "abc", "0", "-5"], "60"),
}


@pytest.mark.integration
class TestNoAnswerFromAnInputItCannotUse:
    """Finding 1: the answers of the boxes as they stand, or none and a message (REQ-U02)."""

    @pytest.mark.parametrize("control", sorted(BAD_INPUTS))
    def test_each_bad_value_shows_no_answer_until_corrected(
        self, shown: Shown, control: str
    ) -> None:
        box, values, good = BAD_INPUTS[control]
        if good is None:
            good = (
                js_fixed(shown.floor, 1)
                if box == "floor"
                else js_number(shown.tolerance)
            )
        state = default_state(shown)
        if box == "floor":
            state["floor"] = float(good)
        message = MESSAGES[control].format(n=shown.count_limit)
        steps: list[dict] = []
        if control == "budget":
            steps.append({"do": "check", "id": "budget-on", "value": True})
            state["budget"] = float(good)
        for value in values:
            value = value.format(over=shown.count_limit + 1)
            steps += [
                set_box(box, value),
                snap(f"bad {value!r}"),
                set_box(box, good),
                snap("good"),
            ]
        views = drive(shown, steps)["snapshots"]
        for bad, back in zip(views[::2], views[1::2], strict=True):
            assert_no_answer(bad, message)
            assert_shows(back, shown, state)

    def test_the_count_is_capped(self, shown: Shown) -> None:
        """Prompt 114, preamble d: the cap is answered, one more is refused."""
        limit = shown.count_limit
        # What makes it bite: the cap binds below the number of candidates.
        assert shown.max_count == 50 and limit == 50 < shown.candidates
        views = drive(
            shown,
            [
                set_box("count", str(limit + 1)),
                snap("over"),
                set_box("count", str(limit)),
                snap("cap"),
            ],
        )["snapshots"]
        assert_no_answer(views[0], MESSAGES["count"].format(n=limit))
        assert_shows(views[1], shown, {**default_state(shown), "count": limit})
        assert views[1]["inputs"]["count"]["value"] == str(limit)

    def test_a_floor_below_the_records_is_refused(self, shown: Shown) -> None:
        """Prompt 114, preamble c: below the records' lowest floor the box refuses; at it, answered."""
        lowest = shown.lowest_floor
        message = MESSAGES["floor_low"].format(lowest=shown.lowest_floor_text)
        below = [lowest * 0.999, 0.5 * lowest, 0.5 * float(shown.records.levels[0])]
        steps: list[dict] = []
        for value in below:
            steps += [set_box("floor", js_number(value)), snap(js_number(value))]
        steps += [set_box("floor", js_number(lowest)), snap("lowest")]
        views = drive(shown, steps)["snapshots"]
        for view in views[:-1]:
            assert_no_answer(view, message)
        assert_shows(views[-1], shown, {**default_state(shown), "floor": lowest})

    def test_a_tolerance_of_zero_is_used(self, shown: Shown) -> None:
        out = drive(shown, [set_box("tolerance", "0"), snap("zero")])
        assert_shows(
            out["snapshots"][0], shown, {**default_state(shown), "tolerance": 0.0}
        )

    @pytest.mark.parametrize(
        "ends",
        [("", None), (None, ""), ("0", None), (None, "-1"), ("5", "2")],
        ids=["low_empty", "high_empty", "low_zero", "high_negative", "high_below_low"],
    )
    def test_a_traced_range_no_answer_can_use(
        self, shown: Shown, ends: tuple[str | None, str | None]
    ) -> None:
        low, high = (js_number(v) for v in shown.size_range)
        steps: list[dict] = []
        for box, value in zip(("size-low", "size-high"), ends, strict=True):
            if value is not None:
                steps.append(set_box(box, value))
        steps += [
            snap("bad"),
            set_box("size-low", low),
            set_box("size-high", high),
            snap("good"),
        ]
        bad, good = drive(shown, steps)["snapshots"]
        assert_no_answer(bad, MESSAGES["range"])
        assert_shows(good, shown, default_state(shown))

    def test_two_bad_inputs_name_both_and_one_fixed_still_shows_none(
        self, shown: Shown
    ) -> None:
        views = drive(
            shown,
            [
                set_box("size", ""),
                set_box("count", "0"),
                snap("both"),
                set_box("size", "1"),
                snap("one"),
                set_box("count", "4"),
                snap("none"),
            ],
        )["snapshots"]
        count = MESSAGES["count"].format(n=shown.count_limit)
        assert_no_answer(views[0], f"{MESSAGES['size']} {count}")
        assert_no_answer(views[1], count)
        assert_shows(views[2], shown, default_state(shown))

    def test_no_control_brings_back_an_old_answer(self, shown: Shown) -> None:
        """While there is no answer: map clicks, buttons, radios and a resize draw no result and throw nothing."""
        r = shown.records
        reach = np.isfinite(r.first_reach[:, :, 0]).sum(axis=0)
        reach[r.point_configured] = -1
        added = int(np.argmax(reach))
        release, cleaned = 1 % shown.spots, (shown.spots - 1)
        message = MESSAGES["count"].format(n=shown.count_limit)
        actions = [
            {"do": "point", "map": "map-placement", "point": added},
            {"do": "click", "id": "use-best"},
            {"do": "click", "id": "clear-sensors"},
            {"do": "click", "id": "use-configured"},
            {"do": "click", "id": "mode-detections"},
            {"do": "click", "id": "mode-spot"},
            {"do": "spot", "map": "map-backtrack", "spot": release},
            {"do": "spot", "map": "map-clean", "spot": cleaned},
            {"do": "resize"},
        ]
        steps = [set_box("count", "")]
        for n, action in enumerate(actions):
            steps += [action, snap(f"after {n}")]
        views = drive(shown, [*steps, set_box("count", "4"), snap("back")])["snapshots"]
        for view in views[:-1]:
            assert_no_answer(view, message)
        assert_shows(
            views[-1],
            shown,
            {**default_state(shown), "release_spot": release, "clean_spot": cleaned},
        )


@pytest.mark.integration
class TestSizesOutsideTheRecords:
    """Finding 2: a size the records do not cover is refused in words (REQ-U03)."""

    def test_no_spot_is_called_longer_than_its_run(self, shown: Shown) -> None:
        """At both ends of the range and at one unit, each spot never clean is a capped run."""
        for size in (*shown.size_range, 1.0):
            clean = dr.clean_times(shown.records, size)
            assert not (np.isinf(clean) & ~shown.capped).any(), size

    def test_a_size_outside_is_refused(self, shown: Shown) -> None:
        low, high = shown.size_range
        sizes = [high * 5.0, high * 1.01, low * 0.99]
        steps: list[dict] = []
        for size in sizes:
            steps += [set_box("size", js_number(size)), snap(js_number(size))]
        views = drive(shown, steps)["snapshots"]
        for size, view in zip(sizes, views, strict=True):
            state = {**default_state(shown), "size": size}
            assert_shows(view, shown, state)
            for key in ("placement", "coverage", "backtrack", "clean"):
                text = view["texts"][f"answer-{key}"]
                assert text.endswith(f"{shown.outside_sizes()}."), text
                assert not re.search(r"\d%|\d s\b|minutes", text), text

    def test_the_ends_of_the_range_are_answered(self, shown: Shown) -> None:
        low, high = shown.size_range
        views = drive(
            shown,
            [
                set_box("size", js_number(low)),
                snap("low"),
                set_box("size", js_number(high)),
                snap("high"),
            ],
        )["snapshots"]
        for size, view in zip((low, high), views, strict=True):
            assert_shows(view, shown, {**default_state(shown), "size": size})
            assert OUTSIDE not in " ".join(
                view["texts"][f"answer-{k}"] for k in ANSWERS
            )

    def test_entered_detections_are_traced_at_any_size(self, shown: Shown) -> None:
        size = shown.size_range[1] * 5.0
        base = default_state(shown)
        k, _ = demonstration_size(shown, shown.floor, 1.0, shown.size_range)
        spot = base["release_spot"]
        r = shown.records
        simulated = {
            p: float(r.first_reach[spot, p, k])
            for p in shown.layout
            if math.isfinite(r.first_reach[spot, p, k])
        }
        view = drive(
            shown,
            [
                {"do": "click", "id": "mode-detections"},
                set_box("size", js_number(size)),
                snap("big"),
            ],
        )["snapshots"][0]
        state = {**base, "size": size, "mode": "detections", "detections": simulated}
        assert_shows(view, shown, state)
        assert view["texts"]["answer-backtrack"].startswith("These detections fit")

    @pytest.mark.parametrize("end", ["low", "high"])
    def test_a_traced_range_reaching_outside_is_refused(
        self, shown: Shown, end: str
    ) -> None:
        low, high = shown.size_range
        box, value = (
            ("size-low", low / 10.0) if end == "low" else ("size-high", high * 10.0)
        )
        traced = (value, high) if end == "low" else (low, value)
        views = drive(
            shown,
            [
                set_box(box, js_number(value)),
                snap("spot"),
                {"do": "click", "id": "mode-detections"},
                snap("detections"),
            ],
        )["snapshots"]
        base = {**default_state(shown), "size_range": traced}
        assert_shows(views[0], shown, base)
        assert_shows(views[1], shown, {**base, "mode": "detections"})
        for view in views:
            assert view["texts"]["answer-backtrack"].startswith(
                "Release sizes traced from"
            )

    def test_a_level_below_the_ladder_inside_the_range(self, shown: Shown) -> None:
        """One unit at half the ladder's lowest level: placement, coverage and tracing refused.

        No floor the page accepts reaches a level below the ladder at a size
        it covers (prompt 114, preamble c), so the answers are asked of the
        page's arithmetic directly, as ``answer`` would give them.
        """
        floor = 0.5 * float(shown.records.levels[0])
        assert floor < shown.lowest_floor
        state = {**default_state(shown), "floor": floor}
        got = assert_answers(shown, state)
        for key in ("placement", "coverage", "backtrack"):
            assert got[key].startswith(LADDER)
        assert got["clean"].startswith("After a release at")


def carried(shown: Shown) -> dict:
    """The default state in "Detections I enter", the demonstration's detections carried over."""
    base = default_state(shown)
    k, _ = demonstration_size(shown, shown.floor, 1.0, shown.size_range)
    spot = base["release_spot"]
    reach = shown.records.first_reach
    simulated = {
        p: float(reach[spot, p, k])
        for p in shown.layout
        if math.isfinite(reach[spot, p, k])
    }
    # What makes each state below bite: detections to count, so a page that
    # traced where it should refuse would state a number of spots.
    assert simulated
    return {**base, "mode": "detections", "detections": simulated}


ENTER = {"do": "click", "id": "mode-detections"}


def page_state(state: dict) -> dict:
    """A state in the page's own terms, for the stand-in's ``answer`` step."""
    return {
        "sensors": list(state["sensors"]),
        "count": state["count"],
        "floor": state["floor"],
        "size": state["size"],
        "budget": state["budget"],
        "tolerance": state["tolerance"],
        "sizeRange": list(state["size_range"]),
        "mode": state["mode"],
        "releaseSpot": state["release_spot"],
        "detections": [[p, t] for p, t in state["detections"].items()],
        "cleanSpot": state["clean_spot"],
    }


def assert_answers(shown: Shown, state: dict) -> dict[str, str]:
    """``Decision.answer``'s four sentences in ``state`` against ``expect``'s; the sentences.

    For a state no control reaches: the page's own arithmetic, run in the
    stand-in on its loaded records, with the default regions.
    """
    texts, _ = expect(shown, state)
    got = drive(shown, [{"do": "answer", "state": page_state(state)}])["answers"][0]
    for key in ANSWERS:
        assert got[key] == texts[f"answer-{key}"], key
    return got


@pytest.mark.integration
class TestTracingBelowTheRecords:
    """Prompt 113c: no count of spots where the records were not searched (REQ-U03).

    Each state is reached in "Detections I enter" with the demonstration's
    detections carried over, and its sentence, detail line and map compared
    with ``expect``, which states the two rules from the reference's
    ``ladder_sizes``. Each asserts the facts that make it separate a page
    obeying the rules from one that does not. A floor below the records'
    lowest is refused by the floor's box since prompt 114 (preamble c), so
    the states below it are asked of ``answer`` directly.
    """

    def test_a_level_below_the_ladder_some_size_searched(self, shown: Shown) -> None:
        """One unit at half the ladder's lowest level: refused, though a traced size is searched."""
        r = shown.records
        floor = 0.5 * float(r.levels[0])
        assert floor / 1.0 < r.levels[0]
        assert dr.ladder_sizes(r, floor, shown.size_range)
        got = assert_answers(shown, {**carried(shown), "floor": floor})
        assert got["backtrack"].startswith(LADDER)

    def test_a_level_below_the_ladder_no_size_searched(self, shown: Shown) -> None:
        """One unit at a floor so low that no traced size is on the ladder: refused."""
        r = shown.records
        floor = 0.5 * float(r.levels[0]) * shown.size_range[0]
        assert floor / 1.0 < r.levels[0]
        assert not dr.ladder_sizes(r, floor, shown.size_range)
        got = assert_answers(shown, {**carried(shown), "floor": floor})
        assert got["backtrack"].startswith(LADDER)

    def test_a_traced_range_between_two_ladder_sizes(self, shown: Shown) -> None:
        """At the default floor, a range strictly between the two ladder sizes nearest one unit."""
        r = shown.records
        sizes = [s for _, s in dr.ladder_sizes(r, shown.floor, shown.size_range)]
        n = min(range(len(sizes) - 1), key=lambda i: abs(math.log(sizes[i])))
        low = float(f"{sizes[n] * 1.05:.3g}")
        high = float(f"{sizes[n + 1] * 0.95:.3g}")
        # What makes it bite: the range is the records' own, the level is on
        # the ladder, and no ladder size lies in it.
        assert sizes[n] < low < high < sizes[n + 1]
        assert shown.floor / 1.0 >= r.levels[0]
        assert not dr.ladder_sizes(r, shown.floor, (low, high))
        view = drive(
            shown,
            [
                ENTER,
                set_box("size-low", js_number(low)),
                set_box("size-high", js_number(high)),
                snap("between"),
            ],
        )["snapshots"][0]
        assert_shows(view, shown, {**carried(shown), "size_range": (low, high)})
        assert view["texts"]["answer-backtrack"] == NO_SEARCH.format(
            low=js_number(low), high=js_number(high)
        )
        assert view["texts"]["backtrack-detail"] == ""

    def test_a_size_outside_the_range_below_the_ladder_is_answered(
        self, shown: Shown
    ) -> None:
        """Five times the largest size at a floor below the ladder for it: traced, and counted."""
        r = shown.records
        size = shown.size_range[1] * 5.0
        floor = 0.5 * float(r.levels[0])
        assert floor / size < r.levels[0]
        assert dr.ladder_sizes(r, floor, shown.size_range)
        got = assert_answers(shown, {**carried(shown), "size": size, "floor": floor})
        assert got["backtrack"].startswith("These detections fit")

    def test_a_size_outside_the_range_no_size_searched(self, shown: Shown) -> None:
        """Below the range at a level on the ladder, and above it below the ladder: refused."""
        r = shown.records
        low, high = shown.size_range
        floor = 0.5 * float(r.levels[0]) * low
        cases = [(low / 10.0, floor), (high * 5.0, floor)]
        # What makes it bite: no traced size is searched; the first size's
        # level is on the ladder, so only the rule of no search refuses it,
        # and the second's is below, which refuses only a size the records
        # cover.
        assert not dr.ladder_sizes(r, floor, shown.size_range)
        assert cases[0][1] / cases[0][0] >= r.levels[0]
        assert cases[1][1] / cases[1][0] < r.levels[0]
        words = NO_SEARCH.format(low=js_number(low), high=js_number(high))
        for size, floor_ in cases:
            got = assert_answers(
                shown, {**carried(shown), "size": size, "floor": floor_}
            )
            assert got["backtrack"] == words

    def test_a_usable_floor_after_a_refused_one(self, shown: Shown) -> None:
        """A floor below the records refused by its box; the count returns at the default."""
        floor = 0.5 * shown.lowest_floor
        typed = js_fixed(shown.floor, 1)
        views = drive(
            shown,
            [
                ENTER,
                set_box("floor", js_number(floor)),
                snap("refused"),
                set_box("floor", typed),
                snap("back"),
            ],
        )["snapshots"]
        state = carried(shown)
        assert_no_answer(
            views[0], MESSAGES["floor_low"].format(lowest=shown.lowest_floor_text)
        )
        assert_shows(views[1], shown, {**state, "floor": float(typed)})
        assert views[1]["texts"]["answer-backtrack"].startswith("These detections fit")


@pytest.mark.integration
class TestFiredSensorsNeedTimes:
    """Prompt 114, preamble b: a sensor marked as fired with no time refuses the tracing.

    Reached in "Detections I enter" with the demonstration's detections
    carried over. Once a box changes, every detection is read again from
    the table's boxes, which show each carried time to a tenth of a second.
    """

    def test_a_fired_time_emptied_then_given(self, shown: Shown) -> None:
        state = carried(shown)
        shown_times = {p: float(js_fixed(t, 1)) for p, t in state["detections"].items()}
        p = min(shown_times)
        box = f'input.fired-time[data-point="{p}"]'
        views = drive(
            shown,
            [
                ENTER,
                {"do": "set", "selector": box, "value": ""},
                snap("empty"),
                {"do": "set", "selector": box, "value": js_number(shown_times[p])},
                snap("given"),
            ],
        )["snapshots"]
        assert_shows(
            views[0], shown, {**state, "detections": {**shown_times, p: math.nan}}
        )
        assert views[0]["texts"]["answer-backtrack"] == UNTIMED.format(
            n=1, s="", verb="has"
        )
        assert views[0]["texts"]["backtrack-detail"] == ""
        assert_shows(views[1], shown, {**state, "detections": shown_times})
        assert views[1]["texts"]["answer-backtrack"].startswith("These detections fit")

    def test_a_quiet_sensor_ticked_with_no_time(self, shown: Shown) -> None:
        """Two sensors ticked without a time: refused, naming two; a time each: traced."""
        r = shown.records
        state = carried(shown)
        quiet = [p for p in state["sensors"] if p not in state["detections"]]
        layout = list(state["sensors"])
        if len(quiet) < 2:
            # Two candidates no release of the demonstration reaches, added.
            reach = np.isfinite(r.first_reach[state["release_spot"], :, 0])
            extra = [
                int(p)
                for p in np.nonzero(~reach & ~r.point_configured)[0]
                if int(p) not in layout
            ][: 2 - len(quiet)]
            layout += extra
            quiet += extra
        quiet = quiet[:2]
        # What makes it bite: two quiet sensors to tick, so a page that took
        # an empty box as 0 s would trace and count spots.
        assert len(quiet) == 2
        added = layout[len(state["sensors"]) :]
        steps: list[dict] = [
            {"do": "point", "map": "map-placement", "point": p} for p in added
        ]
        steps.append(ENTER)
        for q in quiet:
            steps.append(
                {
                    "do": "check",
                    "selector": f'input.fired[data-point="{q}"]',
                    "value": True,
                }
            )
        steps.append(snap("ticked"))
        for n, q in enumerate(quiet):
            steps.append(
                {
                    "do": "set",
                    "selector": f'input.fired-time[data-point="{q}"]',
                    "value": js_number(50.0 + n),
                }
            )
        steps.append(snap("timed"))
        ticked, timed = drive(shown, steps)["snapshots"]
        k, _ = demonstration_size(shown, shown.floor, 1.0, shown.size_range)
        spot = state["release_spot"]
        simulated = {
            p: float(js_fixed(float(r.first_reach[spot, p, k]), 1))
            for p in layout
            if math.isfinite(r.first_reach[spot, p, k])
        }
        mine = {**state, "sensors": layout}
        assert ticked["texts"]["answer-backtrack"] == UNTIMED.format(
            n=2, s="s", verb="have"
        )
        assert_shows(
            ticked,
            shown,
            {**mine, "detections": {**simulated, **{q: math.nan for q in quiet}}},
        )
        given = {**simulated, **{q: 50.0 + n for n, q in enumerate(quiet)}}
        assert_shows(timed, shown, {**mine, "detections": given})
        assert timed["texts"]["answer-backtrack"].startswith("These detections fit")


@pytest.mark.integration
class TestTheEdgesOfTheRules:
    """Prompt 114, preamble f: prompt 113's surviving plants, each with a state that kills it.

    Test 113c's S1 to S4: the level rule at equality, a traced range holding
    one ladder size, the no-search rule with no detection entered, and the
    level rule at a size other than one unit.
    """

    def test_a_level_equal_to_the_lowest_rung_is_answered(self, shown: Shown) -> None:
        """The records' lowest floor over the largest size: the ladder's lowest level, answered."""
        r = shown.records
        floor, size = shown.lowest_floor, shown.size_range[1]
        # What makes it bite: the level is the ladder's lowest exactly, so a
        # rule that refused at equality would refuse it.
        assert floor / size == r.levels[0]
        steps = [
            set_box("floor", js_number(floor)),
            set_box("size", js_number(size)),
            snap("spot"),
            ENTER,
            snap("entered"),
        ]
        spot_view, entered = drive(shown, steps)["snapshots"]
        state = {**default_state(shown), "floor": floor, "size": size}
        assert_shows(spot_view, shown, state)
        # Carried as the demonstration found them; no box was edited.
        detections = tracing_detections(shown, state)
        assert detections
        assert_shows(
            entered, shown, {**state, "mode": "detections", "detections": detections}
        )
        for view in (spot_view, entered):
            for key in ("placement", "coverage", "backtrack"):
                assert not view["texts"][f"answer-{key}"].startswith(LADDER), key

    def test_a_traced_range_holding_one_ladder_size(self, shown: Shown) -> None:
        """At the default floor, a range around the ladder size nearest one unit: traced, counted."""
        r = shown.records
        sizes = [s for _, s in dr.ladder_sizes(r, shown.floor, shown.size_range)]
        n = min(range(len(sizes)), key=lambda i: abs(math.log(sizes[i])))
        low = float(f"{sizes[n] * 0.98:.4g}")
        high = float(f"{sizes[n] * 1.02:.4g}")
        # What makes it bite: exactly one ladder size is searched.
        assert len(dr.ladder_sizes(r, shown.floor, (low, high))) == 1
        view = drive(
            shown,
            [
                ENTER,
                set_box("size-low", js_number(low)),
                set_box("size-high", js_number(high)),
                snap("one"),
            ],
        )["snapshots"][0]
        assert_shows(view, shown, {**carried(shown), "size_range": (low, high)})
        assert view["texts"]["answer-backtrack"].startswith("These detections fit")

    def test_no_detection_and_no_size_searched(self, shown: Shown) -> None:
        """Every fired box unticked, then a range holding no ladder size: the no-search words."""
        r = shown.records
        state = carried(shown)
        sizes = [s for _, s in dr.ladder_sizes(r, shown.floor, shown.size_range)]
        n = min(range(len(sizes) - 1), key=lambda i: abs(math.log(sizes[i])))
        low = float(f"{sizes[n] * 1.05:.3g}")
        high = float(f"{sizes[n + 1] * 0.95:.3g}")
        assert not dr.ladder_sizes(r, shown.floor, (low, high))
        steps: list[dict] = [ENTER]
        steps += [
            {
                "do": "check",
                "selector": f'input.fired[data-point="{p}"]',
                "value": False,
            }
            for p in state["detections"]
        ]
        steps += [snap("none"), set_box("size-low", js_number(low))]
        steps += [set_box("size-high", js_number(high)), snap("unsearched")]
        none, unsearched = drive(shown, steps)["snapshots"]
        assert_shows(none, shown, {**state, "detections": {}})
        assert none["texts"]["answer-backtrack"].startswith("Mark at least one sensor")
        # What makes it bite: no detection is held, so a rule that asked for
        # detections before the search would say "Mark at least one sensor".
        empty = {**state, "detections": {}, "size_range": (low, high)}
        assert_shows(unsearched, shown, empty)
        assert unsearched["texts"]["answer-backtrack"] == NO_SEARCH.format(
            low=js_number(low), high=js_number(high)
        )

    @pytest.mark.parametrize(
        ("floor_rung", "size"),
        [(0.5, 0.1), (2.0, 4.0)],
        ids=["floor_below_level_above", "floor_above_level_below"],
    )
    def test_the_level_rule_reads_floor_over_size(
        self, shown: Shown, floor_rung: float, size: float
    ) -> None:
        """The level rule at a size other than one unit, as ``answer`` gives it.

        A floor below the ladder's lowest level whose level at 0.1 units is
        above it is answered; a floor above it whose level at 4 units is
        below it is refused. No floor the box accepts reaches either (preamble
        c), so the page's arithmetic is asked directly.
        """
        r = shown.records
        floor = floor_rung * float(r.levels[0])
        level = floor / size
        assert shown.size_range[0] <= size <= shown.size_range[1]
        # What makes it bite: the floor and the level lie on opposite sides of
        # the ladder's lowest, so a rule that read the floor alone would err.
        assert (floor < r.levels[0]) != (level < r.levels[0])
        state = {**carried(shown), "floor": floor, "size": size}
        got = assert_answers(shown, state)
        refused = level < r.levels[0]
        assert got["backtrack"].startswith(LADDER) == refused
        assert got["placement"].startswith(LADDER) == refused


def tracing_detections(shown: Shown, state: dict) -> dict[int, float]:
    """The demonstration's detections in ``state``, carried into "Detections I enter"."""
    r = shown.records
    pick = demonstration_size(shown, state["floor"], state["size"], state["size_range"])
    assert pick is not None
    k, _ = pick
    spot = state["release_spot"]
    return {
        p: float(r.first_reach[spot, p, k])
        for p in state["sensors"]
        if math.isfinite(r.first_reach[spot, p, k])
    }


def comparison_expected(
    pair: list[Shown], size: float, floor: float
) -> tuple[dict[str, list[list[str]]], str, list[str]]:
    """The comparison's two tables, its sentence and its column heads, from the reference.

    Each room's measures from ``dr.room_measures`` on its own records, at the
    counts and times of page.yaml's comparison section, read here.
    """
    section = yaml.safe_load(
        (CONFIGS / "decision" / "page.yaml").read_text(encoding="utf-8")
    )["page"]["comparison"]
    counts, within = int(section["counts"]), [float(t) for t in section["within"]]
    a, b = (dr.room_measures(s.records, floor, size, counts, within) for s in pair)
    first, second = pair

    def half(m: dr.RoomMeasures, s: Shown) -> str:
        return (
            s.duration(m.median)
            if math.isfinite(m.median)
            else s.not_shown(m.not_shown_bound)
        )

    def not_shown(m: dr.RoomMeasures, s: Shown) -> str:
        if m.not_shown_share == 0:
            return percent(m.not_shown_share)
        return f"{percent(m.not_shown_share)}, at least {s.at_least(m.not_shown_bound)}"

    rows = {
        "compare-coverage-body": [
            [f"{i + 1} sensor{'' if i == 0 else 's'}", percent(x), percent(y)]
            for i, (x, y) in enumerate(zip(a.shares, b.shares, strict=True))
        ],
        "compare-clean-body": [
            [
                "Never above its class limit",
                percent(a.never_share),
                percent(b.never_share),
            ],
            *[
                [f"Clean within {first.duration(t)}", percent(x), percent(y)]
                for t, x, y in zip(within, a.within, b.within, strict=True)
            ],
            ["Half of the releases clean within", half(a, first), half(b, second)],
            [
                "Not shown clean within the run",
                not_shown(a, first),
                not_shown(b, second),
            ],
        ],
    }
    count = min(first.count_default, counts)
    words = (
        f"For a release of {js_number(size)} unit{'' if size == 1.0 else 's'} at a "
        f"noise floor of {js_number(floor)} per m3, the best {count} sensors detect "
        f"{percent(a.shares[count - 1])} of likely releases in the {first.title} and "
        f"{percent(b.shares[count - 1])} in the {second.title}; "
        f"{percent(a.never_share)} and {percent(b.never_share)} of releases never "
        f"exceed the room's own class limit, and half leave the room clean within "
        f"{half(a, first)} and {half(b, second)}."
    )
    heads = [f"The {s.title} (ISO 14644-1 class {s.iso_class})" for s in pair]
    return rows, words, heads


@pytest.mark.integration
class TestTheRooms:
    """Prompt 114: the room switcher and the comparison of two rooms (REQ-D08)."""

    def test_each_room_keeps_its_own_state(self, shown: Shown) -> None:
        """A size typed in the room shown stays there; the other room shows its own defaults."""
        (other,) = [s for s in shown.pair if s is not shown]
        views = drive(
            shown,
            [
                set_box("size", "2"),
                snap("typed"),
                {"do": "click", "id": f"room-{other.room_name}"},
                snap("other"),
                {"do": "click", "id": f"room-{shown.room_name}"},
                snap("back"),
            ],
        )["snapshots"]
        typed, away, back = views
        mine = {**default_state(shown), "size": 2.0}
        assert_shows(typed, shown, mine)
        assert_shows(away, other, default_state(other))
        assert away["inputs"]["size"]["value"] == "1"
        assert away["inputs"][f"room-{other.room_name}"]["checked"]
        assert not away["inputs"][f"room-{shown.room_name}"]["checked"]
        assert away["rows"]["fixed-body"] == fixed_rows(other)
        assert_shows(back, shown, mine)
        assert back["inputs"]["size"]["value"] == "2"
        # What makes it bite: the two rooms' answers differ.
        assert typed["texts"]["answers-room"] != away["texts"]["answers-room"]
        assert typed["texts"]["answer-clean"] != away["texts"]["answer-clean"]

    def test_the_comparison(self, shown: Shown) -> None:
        """The default comparison, another size and floor, and a size neither room covers."""
        pair = shown.pair
        floor0 = float(js_fixed(pair[0].floor, 1))
        floor1 = 10.0 * floor0
        views = drive(
            shown,
            [
                snap("default"),
                set_box("compare-size", "3"),
                set_box("compare-floor", js_number(floor1)),
                snap("changed"),
                set_box("compare-size", "500"),
                snap("refused"),
            ],
        )["snapshots"]
        for view, size, floor in zip(
            views[:2], (1.0, 3.0), (floor0, floor1), strict=False
        ):
            rows, words, heads = comparison_expected(pair, size, floor)
            assert not view["hidden"]["compare"]
            for key, want in rows.items():
                assert view["rows"][key] == want, (view["name"], key)
            assert view["texts"]["compare-words"] == words
            assert [view["texts"][f"compare-head-{n}"] for n in (0, 1)] == heads
            assert view["hidden"]["compare-status"]
            # What makes it bite: the rooms' columns differ.
            assert any(
                r[1] != r[2]
                for r in rows["compare-coverage-body"] + rows["compare-clean-body"]
            )
        refused = views[2]

        # A size at which the rooms' shares never above their limits differ,
        # so a row with its rooms swapped shows (plants114, rooms-never-swapped).
        def never(size: float) -> list[float]:
            return [
                float((s.records.room_peak < s.records.class_limit / size).mean())
                for s in pair
            ]

        split = [s for s in (0.01, 0.03, 0.1, 0.3, 3.0) if len(set(never(s))) == 2]
        assert split, "no size separates the rooms' shares never above their limits"
        size = split[0]
        view = drive(
            shown,
            [set_box("compare-size", js_number(size)), snap("split")],
        )["snapshots"][0]
        rows, _, _ = comparison_expected(pair, size, floor0)
        assert view["rows"]["compare-clean-body"] == rows["compare-clean-body"]
        low = max(s.size_range[0] for s in pair)
        high = min(s.size_range[1] for s in pair)
        message = (
            f"Release size (units) must be from {js_number(low)} to {js_number(high)}, "
            "the sizes both rooms' records cover."
        )
        assert not refused["hidden"]["compare-status"]
        assert refused["texts"]["compare-status"] == message
        assert refused["texts"]["compare-words"] == f"No comparison: {message}"
        assert refused["rows"]["compare-coverage-body"] == []
        assert refused["rows"]["compare-clean-body"] == []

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

The batch is made here on 80x30 under the reference backend, from the product
batch's configuration with prompt 110's release positions as its extra spots,
a coarse lattice and short runs, so it runs in seconds.
"""

import base64
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import replace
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

PRODUCT = ROOT / "results" / "decision" / "release_records.h5"
COARSE = {"nx": 80, "ny": 30}
# ADR-011 G's imbalance tolerance on 80x30 at the base's t_end, as the other
# 80x30 scenario tests state it.
COARSE_MASS_IMBALANCE_TOL = 1.0e-4 * 1.2 * (0.1 * 0.1) / 60.0
ONSET, DURATION = 1.0, 2.0
EXTRA = [[3.8, 2.0], [5.1, 2.0], [6.5, 0.9], [7.4, 0.9]]


def write_specs(folder: Path) -> tuple[Path, Path]:
    """The 80x30 trial's batch configuration and a page configuration reading it."""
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
    batch["spacing"] = 2.0
    batch["extra_spots"] = EXTRA
    batch["run"].update(
        {
            "first_end": 6.0,
            "extension": 4.0,
            # One segment a spot: every spot is capped, which the page must say.
            "cap": 6.0,
            "hold": 3.0,
            "output_interval": 5,
        }
    )
    batch["overrides"] = {
        "domain": dict(COARSE),
        "solver": {"mass_imbalance_tol": COARSE_MASS_IMBALANCE_TOL},
    }
    spec_path = folder / "batch.yaml"
    spec_path.write_text(yaml.safe_dump(document), encoding="utf-8")
    page = yaml.safe_load(
        (CONFIGS / "decision" / "page.yaml").read_text(encoding="utf-8")
    )
    page["page"]["batch"] = str(spec_path)
    page_path = folder / "page.yaml"
    page_path.write_text(yaml.safe_dump(page), encoding="utf-8")
    return spec_path, page_path


@pytest.fixture(scope="module")
def trial(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The 80x30 trial batch's file and the page's configuration for it."""
    folder = tmp_path_factory.mktemp("trial")
    spec_path, page_path = write_specs(folder)
    spec = rb.load_spec(spec_path)
    done = rb.setup(spec)
    flow_yaml = folder / "flow.yaml"
    flow_yaml.write_text(
        yaml.safe_dump(rb.spot_scenario(spec, done.spots, 0, spec.first_end)),
        encoding="utf-8",
    )
    flow = folder / "flow.h5"
    assert (
        rb.script_runner(
            [str(flow_yaml), "--out", str(flow), "--quiet"], folder / "flow.log"
        )
        == 0
    )
    space = rb.Workspace(folder / "batch")
    rb.run_batch(done, flow, space)
    records = folder / "records.h5"
    rb.write_batch(done, space, records, "test")
    return {
        "folder": folder,
        "records": records,
        "page": page_data.load_page_spec(page_path),
        "done": done,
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


def converted(records: Path, spec: page_data.PageSpec, out: Path) -> Path:
    """Run the converter into ``out``; the data file."""
    meta, blob = page_data.build(records, spec)
    page_data.write(out, page_data.render(meta, blob))
    return out / page_data.DATA_FILE


@pytest.mark.integration
class TestTheConverter:
    """``scripts/page_data.py`` against the batch file read here."""

    def test_the_data_is_the_records_own_values(self, trial: dict) -> None:
        """Every array the page reads equals the batch file's, bit for bit, at the kept points."""
        path = converted(trial["records"], trial["page"], trial["folder"] / "data")
        meta, arrays = page_data.read(path)
        keep = arrays["point_record_index"].astype(np.int64)
        with h5py.File(trial["records"], "r") as handle:
            assert np.array_equal(keep, np.arange(handle["point_cell"].shape[0]))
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
        stated = (first.parent / page_data.HASH_FILE).read_text(encoding="utf-8")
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
        meta, blob = page_data.build(trial["records"], trial["page"])
        text = page_data.render(meta, blob).decode("utf-8")
        encoded = text[text.index('"blob": "') + 9 : text.rindex('"\n};')]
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
            page_data.build(other, trial["page"])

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
        want = set(np.nonzero(configured | on_lattice)[0].tolist())
        assert keep == want
        assert configured.sum() < len(keep) < len(cells), "the control: some thinned"
        assert meta["thinning"]["kept"] == len(keep)

    def test_a_spacing_off_the_grid_is_refused(self, trial: dict) -> None:
        with pytest.raises(page_data.PageDataError, match="whole number of cells"):
            page_data.build(trial["records"], replace(trial["page"], spacing=0.15))


@pytest.mark.integration
@pytest.mark.skipif(not PRODUCT.is_file(), reason="the product records are local")
def test_the_product_data_fits_the_page(tmp_path: Path) -> None:
    """The product record whole, within the page's 20 MB (prompt 113, section 1)."""
    spec = page_data.load_page_spec(CONFIGS / "decision" / "page.yaml")
    path = converted(PRODUCT, spec, tmp_path)
    assert path.stat().st_size <= 20.0e6
    meta, _ = page_data.read(path)
    assert meta["thinning"]["candidates_kept"] == meta["thinning"]["candidates"]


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
    count = min(8, int((~records.point_configured).sum()))
    for floor, size in pairs[:2]:
        for budget in (None, 30.0):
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
                for tolerance in (records.tolerance, 5.0):
                    got = dr.backtrack(
                        records, layout, detections, floor0, size_range, tolerance
                    )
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
    # A level below the ladder: the reference refuses it, and so must the page.
    size = 2.0 * floor0 / lowest
    with pytest.raises(ValueError, match="below the ladder"):
        dr.coverage(records, configured, floor0, size)
    cases.append(
        {
            "kind": "coverage",
            "sensors": configured,
            "floor": floor0,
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
    """decision.js's every answer equals the reference's on the 80x30 trial's data."""

    @pytest.fixture(scope="class")
    def data(self, trial: dict) -> Path:
        return converted(trial["records"], trial["page"], trial["folder"] / "parity")

    def test_every_answer_is_the_references(self, trial: dict, data: Path) -> None:
        summary = run_parity(data, trial["records"], trial["folder"] / "clean_run")
        assert summary["differences"] == 0, summary["first"]
        assert summary["exit"] == 0
        assert summary["compared"] > 10_000
        kinds = {w["check"] for w in summary["words"]}
        assert kinds == {"capped", "outside"}, summary["words"]

    @pytest.mark.parametrize("plant", sorted(JS_PLANTS))
    def test_each_plant_in_decision_js_fails(
        self, trial: dict, data: Path, plant: str
    ) -> None:
        old, new = JS_PLANTS[plant]
        copy = planted_copy(DECISION_JS, trial["folder"] / f"plant_{plant}", old, new)
        summary = run_parity(
            data, trial["records"], trial["folder"] / f"run_{plant}", copy
        )
        assert summary["exit"] == 1
        assert summary["differences"] > 0

    def test_the_converter_plant_fails(self, trial: dict) -> None:
        """A candidate's times shifted by one level: the data no longer matches the record."""
        folder = trial["folder"] / "plant_converter"
        copy = planted_copy(ROOT / "scripts" / "page_data.py", folder, *CONVERTER_PLANT)
        spec = importlib.util.spec_from_file_location("planted_page_data", copy)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        meta, blob = module.build(trial["records"], trial["page"])
        module.write(folder / "data", module.render(meta, blob))
        summary = run_parity(
            folder / "data" / page_data.DATA_FILE, trial["records"], folder / "run"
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
    data = PAGE / "data" / page_data.DATA_FILE
    if data.is_file():
        text = data.read_text(encoding="utf-8")
        texts["data/records.js"] = text[: text.index('"blob": "')]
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
                '// GENERATED by scripts/page_data.py\n<script src="data/records.js">'
            )
            == []
        )

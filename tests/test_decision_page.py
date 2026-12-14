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
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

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

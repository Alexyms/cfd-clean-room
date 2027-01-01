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
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml

from src import decision_reference as dr
from src import release_batch as rb
from src.config import MOUNT_SURFACES, SimConfig
from src.mesh import SOLID, Mesh
from src.placement import candidates

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import page_data  # noqa: E402 -- scripts/ is not a package; path set above
import site_figures  # noqa: E402 -- as page_data

# The product batch's file, the one the page is built from (site_figures.py's
# default too); CFD_DECISION_RECORDS names another copy (a planted tree outside
# the checkout reads the checkout's).
PRODUCT = Path(os.environ.get("CFD_DECISION_RECORDS", site_figures.RECORDS))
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
    spec_path = folder / "batch.yaml"
    spec_path.write_text(yaml.safe_dump(document), encoding="utf-8")
    page = yaml.safe_load(
        (CONFIGS / "decision" / "page.yaml").read_text(encoding="utf-8")
    )
    page["page"]["batch"] = str(spec_path)
    page["page"]["labels"] = str(CONFIGS / "display" / "visualize.yaml")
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
    rb.write_batch(done, space, records, "test", flow)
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


RULE_ORDER = (
    "below_height",
    "on_floor_returns",
    "on_door_leaves",
    "in_narrow_gaps",
    "stands_near_doors",
    "on_machine_vents",
)


def rule_masks(
    records_path: Path, batch_path: Path, page_path: Path
) -> dict[str, np.ndarray]:
    """[points] bool per candidate rule (prompts 114, 120, 121), found here, in the page's order.

    From the configuration files' numbers and the placement's own surfaces,
    with loops of this test's own: a point below page.yaml's height; a point
    only a stand holds whose centre lies over a floor opening's span; a
    point within the standoff of a door segment's leaf; a point in a run of
    air cells, along its row or column, narrower than page.yaml's width; a
    point only a stand holds whose stand, from the floor up to it, comes
    within page.yaml's distance of a door's leaf (the product's door is on
    the left wall, so the gap across is x and the gap along is the leaf's
    distance from the stand's span of heights). The page's room has no
    machine's vent (prompt 124), so that rule's points are none; a room that
    has one is refused here rather than read wrongly. No configured sensor is
    in any.
    """
    config = rb.room_config(rb.load_spec(batch_path))
    mesh = Mesh(config)
    placement = config.placement
    rules = yaml.safe_load(page_path.read_text(encoding="utf-8"))["page"]["candidates"]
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
    solid = mesh.cell_type == SOLID
    narrow = np.zeros_like(solid)
    width = float(rules["in_narrow_gaps"]["width"])
    for lines, faces, flip in ((solid, mesh.x, False), (solid.T, mesh.y, True)):
        for line in range(lines.shape[0]):
            start = None
            for cell in range(lines.shape[1] + 1):
                air = cell < lines.shape[1] and not lines[line, cell]
                if air and start is None:
                    start = cell
                elif not air and start is not None:
                    if faces[cell] - faces[start] < width - 1e-9:
                        if flip:
                            narrow[start:cell, line] = True
                        else:
                            narrow[line, start:cell] = True
                    start = None
    opens = [
        (b.x_start, b.x_end)
        for b in config.boundaries.values()
        if b.location == "bottom" and b.type != "wall"
    ]
    assert not any(b.location == "obstacle" for b in config.boundaries.values())
    doors = [config.boundaries[name] for name in rules["on_door_leaves"]["segments"]]
    clearance = float(rules["stands_near_doors"]["distance"])
    floor = float(mesh.y[0])
    out = {name: np.zeros(len(cells), dtype=bool) for name in RULE_ORDER}
    for n, (j, i) in enumerate(cells):
        if configured[n]:
            continue
        x, y = float(mesh.xc[i]), float(mesh.yc[j])
        on = {name for name, found in surfaces.items() if (int(j), int(i)) in found}
        out["below_height"][n] = y < float(rules["below_height"]["height"])
        out["on_floor_returns"][n] = on == {"stand"} and any(
            a <= x <= b for a, b in opens
        )
        for door in doors:
            assert door.location == "left", "the product's door is on the left wall"
            out["on_door_leaves"][n] |= (
                x <= placement.standoff and door.y_start <= y <= door.y_end
            )
            if on == {"stand"}:
                along = max(0.0, door.y_start - y, floor - door.y_end)
                out["stands_near_doors"][n] |= math.hypot(x, along) <= clearance
        out["in_narrow_gaps"][n] = narrow[j, i] or (
            on == {"stand"} and bool(narrow[: j + 1, i].any())
        )
    return out


def left_out_points(
    records_path: Path, batch_path: Path, page_path: Path
) -> np.ndarray:
    """[points] bool: the points some candidate rule leaves out (``rule_masks``)."""
    out = np.zeros(0, dtype=bool)
    for mask in rule_masks(records_path, batch_path, page_path).values():
        out = mask if out.size == 0 else out | mask
    return out


# The product's records were made before prompt 120 and carry no record of the
# flow state's stop, so the command refuses them (TestTheFlowOnRecord); the
# page's arithmetic is still checked on them, converted without the check.
PRODUCT_FLOW = {"require_flow": False}


def converted(
    records: Path,
    spec: page_data.PageSpec,
    out: Path,
    *,
    require_flow: bool = True,
    held_out: Path = page_data.HELD_OUT,
) -> Path:
    """Run the converter into ``out``; the data file."""
    meta, blob = page_data.build(
        records, spec, require_flow=require_flow, held_out=held_out
    )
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
        low = left_out_points(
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
        low = left_out_points(
            trial["records"],
            trial["folder"] / "batch.yaml",
            trial["folder"] / "page.yaml",
        )
        want = set(np.nonzero((configured | on_lattice) & ~low)[0].tolist())
        assert keep == want
        assert configured.sum() < len(keep) < len(cells), "the control: some thinned"
        assert meta["thinning"]["kept"] == len(keep)

    @pytest.mark.parametrize("value", [None, "", 3, "../../clean-room", "javascript:x"])
    def test_a_link_back_that_is_no_page_is_refused(
        self, trial: dict, tmp_path: Path, value: object
    ) -> None:
        """Prompt 123: the link's address is one setting, and must name an .html page."""
        document = yaml.safe_load(
            (trial["folder"] / "page.yaml").read_text(encoding="utf-8")
        )
        document["page"]["back_link"] = value
        path = tmp_path / "page.yaml"
        path.write_text(yaml.safe_dump(document), encoding="utf-8")
        with pytest.raises(page_data.PageDataError, match="back_link"):
            page_data.load_page_spec(path)
        del document["page"]["back_link"]
        path.write_text(yaml.safe_dump(document), encoding="utf-8")
        with pytest.raises(page_data.PageDataError, match="back_link is missing"):
            page_data.load_page_spec(path)

    @pytest.mark.parametrize(
        ("labels", "named"),
        [
            (None, "no 'labels' section"),
            ({"server_rack": " "}, "labels.server_rack must be a text"),
            ({"server_rack": "Server rack"}, "gives litho_tool, etch_chamber"),
        ],
    )
    def test_equipment_with_no_words_is_refused(
        self, trial: dict, tmp_path: Path, labels: object, named: str
    ) -> None:
        """Prompt 124: a configured name never reaches the page for want of a label."""
        document = yaml.safe_load(
            (trial["folder"] / "page.yaml").read_text(encoding="utf-8")
        )
        document["page"]["labels"] = "words.yaml"
        path = tmp_path / "page.yaml"
        path.write_text(yaml.safe_dump(document), encoding="utf-8")
        with pytest.raises(page_data.PageDataError, match="names no file"):
            page_data.load_page_spec(path)
        (tmp_path / "words.yaml").write_text(
            yaml.safe_dump({"labels": labels}), encoding="utf-8"
        )
        with pytest.raises(page_data.PageDataError, match=named):
            page_data.build(trial["records"], page_data.load_page_spec(path))

    def test_a_spacing_off_the_grid_is_refused(self, trial: dict) -> None:
        with pytest.raises(page_data.PageDataError, match="whole number of cells"):
            page_data.build(trial["records"], replace(trial["page"], spacing=0.15))


@pytest.mark.integration
class TestTheFlowOnRecord:
    """Prompt 120, AUD-14 (2): the page's data only from records whose flow is on record.

    The batch file names the flow state its runs read by its stop, outer
    count, rule version and file hash, each read here from the flow file
    itself; records without them, or whose flow did not stop by the room's
    rule, are refused by the converter.
    """

    def test_the_batch_names_the_flow_its_runs_read(self, trial: dict) -> None:
        flow = trial["folder"] / "flow.h5"
        with h5py.File(trial["records"], "r") as handle:
            attrs = dict(handle.attrs)
            fingerprint = str(handle.attrs["flow_fingerprint"])
        with h5py.File(flow, "r") as handle:
            group = handle["flow"][fingerprint]
            stop = str(group.attrs["stop_reason"])
            outer = int(group.attrs["outer"])
            version = int(group["convergence"].attrs["rule_version"])
        assert attrs["flow_stop_reason"] == stop == "error_estimate_and_continuity"
        assert attrs["flow_outer"] == outer
        assert attrs["flow_rule_version"] == version == 6
        assert attrs["flow_sha256"] == hashlib.sha256(flow.read_bytes()).hexdigest()

    @pytest.mark.parametrize(
        ("change", "named"),
        [
            ({"flow_stop_reason": None}, "carry no flow_stop_reason"),
            ({"flow_sha256": None}, "carry no flow_sha256"),
            ({"flow_stop_reason": "max_simple_iter"}, "stopped by max_simple_iter"),
            ({"flow_rule_version": 4}, "under rule version 4"),
        ],
    )
    def test_records_without_a_converged_flow_are_refused(
        self, trial: dict, change: dict, named: str
    ) -> None:
        copy = trial["folder"] / f"flowless_{named.split()[-1]}.h5"
        shutil.copyfile(trial["records"], copy)
        with h5py.File(copy, "a") as handle:
            for key, value in change.items():
                if value is None:
                    del handle.attrs[key]
                else:
                    handle.attrs[key] = value
        with pytest.raises(page_data.PageDataError, match=named):
            page_data.build(copy, trial["page"])

    @pytest.mark.skipif(not PRODUCT.is_file(), reason="the product records are local")
    def test_the_command_reads_the_product_records_by_their_flow(
        self, tmp_path: Path
    ) -> None:
        """Records with no record of their flow are refused; prompt 122's are converted.

        The records of prompt 112 carry no flow provenance and the page is not
        regenerated from them; the batch of prompt 122 carries it (rule v6) and
        is. Which of the two the local product file is decides the outcome.
        """
        with h5py.File(PRODUCT, "r") as handle:
            carries = "flow_sha256" in handle.attrs
        status = page_data.main(
            [
                str(PRODUCT),
                "--config",
                str(CONFIGS / "decision" / "page.yaml"),
                "--out",
                str(tmp_path),
            ]
        )
        if carries:
            assert status == page_data.EXIT_DONE
            assert (tmp_path / page_data.DATA_FILE).is_file()
        else:
            assert status == page_data.EXIT_REFUSED
            assert not (tmp_path / page_data.DATA_FILE).exists()


@pytest.mark.integration
@pytest.mark.skipif(not PRODUCT.is_file(), reason="the product records are local")
def test_the_product_data_fits_the_page(tmp_path: Path) -> None:
    """The product record whole, within the page's 20 MB (prompt 113, section 1)."""
    spec = page_data.load_page_spec(CONFIGS / "decision" / "page.yaml")
    path = converted(PRODUCT, spec, tmp_path, **PRODUCT_FLOW)
    assert path.stat().st_size <= 20.0e6
    meta, _ = page_data.read(path)
    low = left_out_points(
        PRODUCT,
        CONFIGS / "decision" / "release_batch.yaml",
        CONFIGS / "decision" / "page.yaml",
    )
    assert (
        meta["thinning"]["candidates_kept"]
        == meta["thinning"]["candidates"] - low.sum()
    )


@pytest.mark.integration
class TestTheCandidateRules:
    """Prompts 114 and 120 (AUD-09): the page and the reference leave out the same points.

    Each rule's points found here (``rule_masks``), against the converter's
    data and the reference's usable candidates; the page's assumption row
    names each rule with its count.
    """

    def test_the_page_and_the_reference_leave_out_the_same_points(
        self, trial: dict
    ) -> None:
        batch, page = trial["folder"] / "batch.yaml", trial["folder"] / "page.yaml"
        masks = rule_masks(trial["records"], batch, page)
        out = left_out_points(trial["records"], batch, page)
        records = dr.read_records(trial["records"])
        config = trial["done"].config
        rules = dr.candidate_rules(page)
        with h5py.File(trial["records"], "r") as handle:
            cells = handle["point_cell"][()]
        excluded = rb.candidate_exclusions(
            config,
            Mesh(config),
            cells,
            rules.door_segments,
            rules.narrowest,
            rules.door_clearance,
        )
        usable = dr.usable_candidates(records, excluded, rules.lowest)
        assert (
            usable.tolist() == np.nonzero(~out & ~records.point_configured)[0].tolist()
        )
        meta, arrays = page_data.read(
            converted(trial["records"], trial["page"], trial["folder"] / "low")
        )
        kept = arrays["point_record_index"].astype(np.int64)
        assert (
            kept[~arrays["point_configured"].astype(bool)].tolist() == usable.tolist()
        )
        assert meta["thinning"]["left_out"] == int(out.sum())
        assert [(r["name"], r["count"]) for r in meta["thinning"]["rules"]] == [
            (name, int(masks[name].sum())) for name in RULE_ORDER
        ]
        # What makes it bite on the trial: the height, the door and the door's
        # clearance leave points out, and points above the height stay.
        assert masks["below_height"].any() and masks["on_door_leaves"].any()
        assert (masks["stands_near_doors"] & ~masks["on_door_leaves"]).any()
        heights = records.point_centre[:, 1]
        assert ((heights >= 0.5) & np.isin(np.arange(len(out)), usable)).any()

    def _raised(self, trial: dict, folder: Path) -> Path:
        """The trial's page configuration with the lowest height at 0.8 m, not 0.5."""
        text = (trial["folder"] / "page.yaml").read_text(encoding="utf-8")
        assert text.count("height: 0.5") == 1
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "page.yaml"
        path.write_text(text.replace("height: 0.5", "height: 0.8"), encoding="utf-8")
        return path

    def test_the_converter_reads_the_bound_from_its_configuration(
        self, trial: dict, tmp_path: Path
    ) -> None:
        """Prompt 115, preamble b: page.yaml's height moved to 0.8 m moves what the data leaves out."""
        path = self._raised(trial, tmp_path / "raised")
        spec = page_data.load_page_spec(path)
        assert spec.rules.lowest == 0.8
        meta, arrays = page_data.read(
            converted(trial["records"], spec, tmp_path / "raised" / "data")
        )
        batch = trial["folder"] / "batch.yaml"
        out = left_out_points(trial["records"], batch, path)
        assert meta["thinning"]["lowest"] == 0.8
        assert meta["thinning"]["left_out"] == int(out.sum())
        assert np.array_equal(
            arrays["point_record_index"].astype(np.int64), np.nonzero(~out)[0]
        )
        # What makes it bite: more points are left out at 0.8 m than at 0.5 m.
        assert (
            out.sum()
            > left_out_points(
                trial["records"], batch, trial["folder"] / "page.yaml"
            ).sum()
        )

    def test_the_page_states_the_rules_it_was_given(
        self, trial: dict, tmp_path: Path
    ) -> None:
        """The candidates' assumption row, on data made at 0.8 m, names 0.8 m and each count."""
        path = self._raised(trial, tmp_path / "raised")
        data = converted(
            trial["records"],
            page_data.load_page_spec(path),
            tmp_path / "raised" / "shown",
        )
        raised = read_shown(
            "raised", data, trial["records"], trial["folder"] / "batch.yaml", path
        )
        assert raised.lowest == 0.8
        rows = drive(raised, [snap("default")])["snapshots"][0]["rows"]["fixed-body"]
        (candidates_row,) = [row for row in rows if row[0] == "Where a sensor may go"]
        (expected,) = [
            row for row in fixed_rows(raised) if row[0] == "Where a sensor may go"
        ]
        assert candidates_row == expected and "below 0.8 m" in candidates_row[1]

    def test_the_rules_are_read_from_the_one_configuration(self) -> None:
        path = CONFIGS / "decision" / "page.yaml"
        assert page_data.load_page_spec(path).rules == dr.candidate_rules(path)
        assert path.read_text(encoding="utf-8").count("height: 0.5") == 1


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
    """The records with only the kept points: the page's own thinning, made here by index.

    The page's data converter has applied the candidate rule to the points
    it keeps (``TestTheLowestStand``), so every kept point that is no
    configured sensor is a candidate, and the reference's default
    candidates are the page's (prompt 115).
    """
    configured = records.point_configured[keep]
    return replace(
        records,
        first_reach=records.first_reach[:, keep, :],
        peak=records.peak[:, keep],
        peak_time=records.peak_time[:, keep],
        point_configured=configured,
        point_centre=records.point_centre[keep],
        point_usable=~configured,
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
            # Prompt 120 (AUD-01): the second sensor 100 s after the first, so
            # at the default tolerance a fit of the two follows the first
            # detection, which causality rules out.
            first_two = sorted(seen, key=lambda p: (seen[p], p))[:2]
            sets.append({first_two[0]: 0.0, first_two[1]: 100.0})
        if len(seen) >= 2:
            # The earliest sensor to fire declared silent: it would have
            # detected by the last detection, so the true spot is ruled out.
            earliest = min(seen, key=lambda p: (seen[p], p))
            sets.append({p: t for p, t in seen.items() if p != earliest})
        for detections in sets:
            span = max(detections.values()) - min(detections.values())
            for size_range in ranges:
                # A tolerance of zero too (prompt 114): on a short trial's
                # runs every time lies within 5 s, and only a tolerance below
                # that lets a silent sensor rule a spot out.
                for tolerance, window in itertools.product(
                    (records.tolerance, 5.0, 0.0), (None, span + 30.0, span + 300.0)
                ):
                    got = dr.backtrack(
                        records,
                        layout,
                        detections,
                        floor0,
                        size_range,
                        tolerance,
                        window,
                    )
                    heard = dr.backtrack(
                        records,
                        sorted(detections),
                        detections,
                        floor0,
                        size_range,
                        tolerance,
                        window,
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
                            "window": window,
                            "expected": {
                                "consistent": expected.slot(got.consistent),
                                "size": expected.slot(got.size),
                                "release_time": expected.slot(got.release_time),
                                "spread": expected.slot(got.spread),
                                "earliest": expected.slot(got.earliest),
                                "latest": expected.slot(got.latest),
                                # Prompt 122 (AUD-11).
                                "region_spread": expected.slot(
                                    [dr.region_spread(records, got.consistent)]
                                ),
                                "interval": expected.slot(dr.release_interval(got)),
                            },
                        }
                    )
    # What makes the silent sensors' plant bite: some case where a silent
    # sensor rules out a spot the detections alone would fit.
    assert silent_bites > 0, "no case of the records lets a silent sensor rule out"
    # The region's spread on sets chosen here (prompt 122): every spot, and
    # three spots whose widest pair leaves out the first of them in index
    # order, found from the widest pair down.
    centre = records.spot_centre

    def gap(m: int, n: int) -> float:
        return math.dist(centre[m], centre[n])

    def third(a: int, b: int) -> int | None:
        return next(
            (m for m in range(min(a, b)) if max(gap(m, a), gap(m, b)) < gap(a, b)),
            None,
        )

    triple = next(
        (m, a, b)
        for a, b in sorted(
            itertools.combinations(range(spots), 2), key=lambda ab: -gap(*ab)
        )
        if (m := third(a, b)) is not None
    )
    for chosen in (list(range(spots)), list(triple)):
        consistent = np.zeros(spots, dtype=bool)
        consistent[chosen] = True
        cases.append(
            {
                "kind": "spread",
                "consistent": consistent.astype(int).tolist(),
                "expected": {
                    "region_spread": expected.slot(
                        [dr.region_spread(records, consistent)]
                    )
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
    # The page's median of the clean times (prompt 120, AUD-02), and of values
    # set here: an even count, infinities among the middle ones, an odd count.
    medians = [dr.clean_times(records, size) for size in (1.0, 0.3, 40.0, 100.0)]
    medians += [
        np.array([4.0, 1.0, 3.0, 2.0]),
        np.array([1.0, 2.0, np.inf, np.inf]),
        np.array([1.0, 2.0, 5.0, np.inf]),
        np.array([3.0, 1.0, 2.0]),
    ]
    for values in medians:
        cases.append(
            {
                "kind": "median",
                "values": [float(v) if np.isfinite(v) else None for v in values],
                "expected": {"median": expected.slot([dr.median(values)])},
            }
        )
        # The clean time's tail by the nearest rank (prompt 122, AUD-12).
        for share in (1, 50, 90, 95, 100):
            cases.append(
                {
                    "kind": "percentile",
                    "values": [float(v) if np.isfinite(v) else None for v in values],
                    "percent": share,
                    "expected": {
                        "percentile": expected.slot([dr.percentile(values, share)])
                    },
                }
            )
    # A level below the ladder: the reference refuses it, and so must the page.
    # The size is one unit, inside the records' range, and the floor half the
    # ladder's lowest level: a size outside the range is refused first.
    floor, size = 0.5 * lowest, 1.0
    assert records.size_range[0] <= size <= records.size_range[1]
    with pytest.raises(ValueError, match="below the ladder"):
        dr.coverage(records, configured, floor, size)
    cases.append(
        {
            "kind": "coverage",
            "sensors": configured,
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
    "silent_ignored": ("for (const q of silent) {", "for (const q of []) {"),
    # Prompt 120 (AUD-01): causality, the window and the clamp.
    "causality_dropped": (
        "let fits = spread <= tolerance && lower <= first;",
        "let fits = spread <= tolerance;",
    ),
    "window_ignored": (
        "if (!(reachAt(R, s, q, k) - firstDelay >= watched - tolerance)) {",
        "if (!(reachAt(R, s, q, k) - firstDelay >= -tolerance)) {",
    ),
    "time_not_clamped": (
        "bestTime[s] = Math.min(Math.max(centre, lower), upper);",
        "bestTime[s] = centre;",
    ),
    "hold_ignored": (
        "out[s] = R.runEnd[s] - clean >= h ? clean : Infinity;",
        "out[s] = clean;",
    ),
    # Prompt 120 (AUD-02): the clean time from the last frame dirty, and the
    # lower of the two middle values.
    "clean_last_dirty": (
        "between(level, R.levels[k], aLow, high, aHigh) + R.frameInterval[s]",
        "between(level, R.levels[k], aLow, high, aHigh)",
    ),
    "median_lower": (
        "return (sorted[middle - 1] + sorted[middle]) / 2.0;",
        "return sorted[middle - 1];",
    ),
    # Prompt 122: the tail's rank one off, the spread from the first spot only,
    # the interval's latest end read from a spot's earliest.
    "percentile_rank_off": (
        "return sorted[rank - 1];\n  }\n\n  function spotWords",
        "return sorted[Math.min(rank, sorted.length - 1)];\n  }\n\n  function spotWords",
    ),
    "spread_first_only": (
        "for (let n = 0; n < kept.length; n++) {",
        "for (let n = 0; n < Math.min(1, kept.length); n++) {",
    ),
    "interval_latest_wrong": (
        "if (found.latest[s] > latest) latest = found.latest[s];",
        "if (found.latest[s] > latest) latest = found.earliest[s];",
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


@pytest.fixture(scope="class")
def data(trial: dict) -> Path:
    """The trial's data file, converted once for the parity tests."""
    return converted(trial["records"], trial["page"], trial["folder"] / "parity")


@pytest.mark.integration
class TestParity:
    """decision.js's every answer equals the reference's on the 80x30 trial's data."""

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
    data = converted(PRODUCT, spec, tmp_path / "data", **PRODUCT_FLOW)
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
# The room's air changes an hour (prompt 122, AUD-13)
# ---------------------------------------------------------------------------


def inlet(
    location: str, start: float, end: float, **speeds: float | None
) -> SimpleNamespace:
    """A boundary segment as ``page_data.air_changes`` reads it."""
    along_x = location in ("top", "bottom")
    return SimpleNamespace(
        type="velocity_inlet",
        location=location,
        x_start=start if along_x else None,
        x_end=end if along_x else None,
        y_start=None if along_x else start,
        y_end=None if along_x else end,
        velocity=speeds.get("velocity"),
        u_velocity=speeds.get("u_velocity"),
        v_velocity=speeds.get("v_velocity"),
        recirculate_from=None,
    )


def room(*segments: SimpleNamespace) -> SimpleNamespace:
    """A room of 8 m by 3 m holding ``segments``."""
    named = {f"segment_{n}": segment for n, segment in enumerate(segments)}
    return SimpleNamespace(boundaries=named, room_width=8.0, room_height=3.0)


@pytest.mark.unit
class TestTheAirChanges:
    """``page_data.air_changes``: each inlet's normal speed times its span, over the room.

    An hour of 3600 s over the room's 24 m2 makes 150 air changes an hour for
    each m2/s supplied. Each test names the plant that makes it fail.
    """

    def test_a_top_inlet_reads_its_v_component(self) -> None:
        """Fails if a top inlet's u component is read, or v is ignored for the magnitude."""
        config = room(
            inlet("top", 1.0, 3.0, velocity=9.0, u_velocity=5.0, v_velocity=-0.4)
        )
        assert page_data.air_changes(config) == pytest.approx(150.0 * 0.4 * 2.0)

    def test_a_side_inlet_reads_its_u_component_over_its_height(self) -> None:
        """Fails if a side inlet's v component or its x span is read."""
        config = room(
            inlet("left", 0.5, 2.0, velocity=9.0, u_velocity=0.3, v_velocity=7.0)
        )
        assert page_data.air_changes(config) == pytest.approx(150.0 * 0.3 * 1.5)

    def test_an_inflow_counts_whichever_its_sign(self) -> None:
        """Fails without the ``abs``: a top or right inlet's inflow is negative."""
        down = room(inlet("top", 0.0, 2.0, v_velocity=-0.45))
        left = room(inlet("right", 0.0, 1.0, u_velocity=-0.2))
        assert page_data.air_changes(down) == pytest.approx(150.0 * 0.45 * 2.0)
        assert page_data.air_changes(left) == pytest.approx(150.0 * 0.2 * 1.0)
        both = room(
            inlet("top", 0.0, 2.0, v_velocity=-0.45),
            inlet("bottom", 4.0, 5.0, v_velocity=0.45),
        )
        assert page_data.air_changes(both) == pytest.approx(150.0 * 0.45 * 3.0)

    def test_the_magnitude_stands_where_no_component_is_given(self) -> None:
        """Fails if the magnitude is not the fallback, or is read over a given component."""
        config = room(inlet("bottom", 2.0, 2.5, velocity=-1.0))
        assert page_data.air_changes(config) == pytest.approx(150.0 * 1.0 * 0.5)

    def test_an_outlet_or_a_wall_supplies_nothing(self) -> None:
        """Fails if a segment other than a velocity inlet is counted."""
        outlet = inlet("bottom", 0.0, 8.0, velocity=1.0)
        outlet.type = "pressure_outlet"
        floating = inlet("top", 0.0, 8.0, velocity=1.0)
        floating.location = None
        assert page_data.air_changes(room(outlet, floating)) == 0.0

    def test_returned_air_is_no_supply(self) -> None:
        """Prompt 124: a rack's fan moves the room's own air. Fails if it is counted."""
        config = SimConfig(CONFIGS / "clean_room_vents.yaml")
        assert config.boundaries["rack_discharge"].recirculate_from == "rack_intake"
        assert page_data.air_changes(config) == pytest.approx(472.5)

    def test_the_room_of_record_is_472_5_and_the_page_shows_473(self) -> None:
        """The product room's 0.45 m/s over 7 m: 472.5 an hour, shown 473 (``Math.round``).

        The page rounds a half up; the audit and the adapted-room report keep
        their own figures. Fails if the room's supply changes or the page rounds
        another way.
        """
        config = rb.room_config(
            rb.load_spec(CONFIGS / "decision" / "release_batch.yaml")
        )
        assert page_data.air_changes(config) == pytest.approx(472.5)
        assert js_round(page_data.air_changes(config)) == 473
        script = (ROOT / "site" / "decision_tools" / "page.js").read_text(
            encoding="utf-8"
        )
        assert (
            'setText("scope-ach", `${Math.round(room.air_changes_per_hour)}`);'
            in script
        )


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
# In the light setting, the default of the stand-in as of a browser.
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
    "floor": "Noise floor (particles per cubic metre) must be a positive number.",
    "floor_low": (
        "Noise floor (particles per cubic metre) must be at least {lowest}, the lowest "
        "the records cover."
    ),
    "tolerance": "Timing tolerance (seconds) must be zero or a positive number.",
    "window": (
        "Watched after the first detection (seconds) must be zero or a positive number."
    ),
    "range": (
        "Release sizes traced (units) must be two positive numbers, "
        "the second at least the first."
    ),
    "count": "Best layout's sensors must be a whole number from 1 to {n}.",
    "budget": "Time budget (seconds) must be a positive number when it is ticked.",
}
ANSWERS = ("placement", "coverage", "backtrack", "clean")
# The label of a share scored on the releases its layout was chosen on (REQ-U05).
IN_SAMPLE = "scored on the releases they were chosen on"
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
# Prompt 122 (AUD-11): the tracing's warning when one sensor alone fired.
ONE_SENSOR = (
    " Only one sensor fired: the spots are every release its one arrival and the quiet "
    "sensors allow, a region to search, not a located source."
)
WINDOW_SHORT = (
    "The sensors were watched {window} s after the first detection, less than the "
    "{span} s between the first and the last; give a time watched at least that "
    "long to trace the release."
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


HEADLINE_122 = ROOT / "docs" / "reports" / "probe122" / "records" / "headline_new.json"


def scope_words() -> dict[str, tuple[str, ...]]:
    """The words each scope item's limit rests on (prompt 122, AUD-13).

    The coverage item's two shares are the headline record's (its best four in
    sample and cross-validated), written as the tables write them.
    """
    headline = json.loads(HEADLINE_122.read_text(encoding="utf-8"))
    in_sample = headline["in_sample"]["best"]["coverage"]
    held_out = headline["cross_validation"]["best_mean"]
    return {
        "scope-flow": (
            "Steady mean airflow",
            "on a 2D slice",
            "no gusts, no wake shedding, no flow along the room's length",
        ),
        "scope-operation": (
            "Normal operation only",
            "the door closed, no fault, no person moving",
        ),
        "scope-turbulence": (
            "standard k-epsilon",
            "too much turbulence where a jet strikes a surface",
            "recirculation behind a step that ends too soon",
        ),
        "scope-validation": (
            "No particle concentration has been checked against a measured room",
            "because no measured case fits a 2D slice",
            "stand on the model, not on measurements",
        ),
        "scope-deposition": (
            "checked against its authors' curves to 3 centimetres a second",
            "used beyond that, to the room's 0.28 metres a second",
            "outside the model's assumption that particles follow the air",
        ),
        "scope-detection": (
            "reaches the noise floor at that instant",
            "counting particles of 0.5 micrometres and larger alone",
            "a counter's 60 second sample, which averages a passing plume, is not modelled",
        ),
        "scope-coverage": (
            # The share on releases kept out of the choice comes first (REQ-U05).
            f"layouts of four sensors detect {100.0 * held_out:.1f}% of releases kept "
            "out of their choice (5-fold cross-validation, 20 repeats), and the best "
            f"four detect {100.0 * in_sample:.1f}% of the releases they were chosen on",
            "does not carry to another",
        ),
    }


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
    window: float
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
    lowest: float
    narrowest: float
    clearance: float
    rules: list[tuple[str, int, str]]
    left_out: int
    back_link: str
    floor_returns: int
    held_out: dict[int, float]  # by count, on releases kept out of the choice
    held_out_at: tuple[float, float]  # the noise floor and release size of those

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


def read_shown(
    name: str,
    data: Path,
    records_path: Path,
    batch_path: Path,
    page_path: Path,
    held_out: Path = page_data.HELD_OUT,
) -> Shown:
    """The data set's records and the defaults its configuration files give."""
    held = json.loads(held_out.read_text(encoding="utf-8"))
    sha256 = hashlib.sha256(records_path.read_bytes()).hexdigest()
    if held["source"]["records_sha256"] != sha256:
        held["held_out"] = []  # another records file's shares
    # The page's points: every point but the stands below the lowest
    # (prompt 114, preamble e), found here, so a point's index is the page's.
    low = left_out_points(records_path, batch_path, page_path)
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
    labels = yaml.safe_load(
        (page_path.parent / page_section["labels"]).read_text(encoding="utf-8")
    )["labels"]
    counter = batch["counter"]
    flow, sample, count = (
        float(counter["flow_rate"]),
        float(counter["sample_time"]),
        float(counter["count"]),
    )
    regions = [
        (
            f"{labels[o['name']]} top",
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
    (limit,) = [
        float(value)
        for key, value in base["thresholds"].items()
        if float(key) == diameter
    ]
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
        window=float(page_section["window"]),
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
        lowest=float(page_section["candidates"]["below_height"]["height"]),
        narrowest=float(page_section["candidates"]["in_narrow_gaps"]["width"]),
        clearance=float(page_section["candidates"]["stands_near_doors"]["distance"]),
        rules=[
            (
                name,
                int(mask.sum()),
                str(page_section["candidates"][name]["reason"]),
            )
            for name, mask in rule_masks(records_path, batch_path, page_path).items()
        ],
        left_out=int(low.sum()),
        back_link=str(page_section["back_link"]),
        held_out={row["sensors"]: row["mean"] for row in held["held_out"]},
        held_out_at=(held["noise_floor_per_m3"], held["release_units"]),
        floor_returns=sum(
            b.get("location") == "bottom" and str(b["type"]).endswith("_outlet")
            for b in base["boundaries"].values()
        ),
    )


def write_held_out(path: Path, records: Path, floor: float) -> None:
    """Made-up shares on releases kept out of the choice, as the trial records' own."""
    document = {
        "source": {"records_sha256": hashlib.sha256(records.read_bytes()).hexdigest()},
        "noise_floor_per_m3": floor,
        "release_units": 1.0,
        "held_out": [
            {"sensors": 4, "mean": 0.1234, "in_training": 0.9},
            {"sensors": 8, "mean": 0.2345, "in_training": 0.9},
        ],
    }
    path.write_text(json.dumps(document), encoding="utf-8")


@pytest.fixture(scope="module", params=["trial", "product"])
def shown(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Shown:
    """The page's data and what the configuration says, on the 80x30 trial and the product."""
    if request.param == "trial":
        trial = request.getfixturevalue("trial")
        held_out = trial["folder"] / "held_out.json"
        write_held_out(held_out, trial["records"], trial["done"].spec.default_floor)
        data = converted(
            trial["records"],
            trial["page"],
            trial["folder"] / "shown",
            held_out=held_out,
        )
        return read_shown(
            "trial",
            data,
            trial["records"],
            trial["folder"] / "batch.yaml",
            trial["folder"] / "page.yaml",
            held_out,
        )
    if not PRODUCT.is_file():
        pytest.skip("the product records are local")
    page_path = CONFIGS / "decision" / "page.yaml"
    data = converted(
        PRODUCT,
        page_data.load_page_spec(page_path),
        tmp_path_factory.mktemp("shown"),
        **PRODUCT_FLOW,
    )
    return read_shown(
        "product",
        data,
        PRODUCT,
        CONFIGS / "decision" / "release_batch.yaml",
        page_path,
        page_data.HELD_OUT,
    )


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


# What no text outside the technical block may name (prompt 123, section 2):
# each kind, and an example its pattern must find.
IDENTIFIERS = {
    "a prompt": (r"\bprompts?\s+\d+", "changed in prompt 122"),
    "a requirement or a check": (r"\b[A-Z]{2,4}-[A-Z]?\d+\b", "VAL-021"),
    "a file": (
        r"\w\.(?:py|md|ya?ml|js|json|h5|html|sysml|css)\b|\b(?:configs|docs|scripts)/",
        "see page.yaml",
    ),
    "a configuration key": (r"\b[A-Za-z0-9]+_\w+", "near_door"),
    "a person": (r"\bAlex\b|\bNazaroff\b", "decided by Alex"),
    "a date": (r"\b20\d\d-\d\d-\d\d\b", "on 2026-12-11"),
    "a hash": (r"\b(?=[0-9a-f]*\d)(?=\d*[a-f])[0-9a-f]{7,}\b", "at 85b9024"),
    "a record's name": (r"\bcommit\b|\bsha-?256\b|\bfingerprint\b", "commit"),
    "a unit in code": (r"\bum\b|\bm[23]\b|\bL/min\b|\b[cm]?m/s\b", "0.5 um"),
}


def identifiers(shown: Shown, texts: list[str]) -> list[tuple[str, str]]:
    """Every identifier the texts name: its kind and the text."""
    names = {*shown.spot_names, *shown.sensor_names, shown.fingerprint[:12]}
    found = [
        (kind, text)
        for text in texts
        for kind, (pattern, _) in IDENTIFIERS.items()
        if re.search(pattern, text)
    ]
    return found + [
        ("a name in the records", t) for t in texts for n in names if n in t
    ]


def drive(shown: Shown, steps: list[dict]) -> dict:
    """Run the page in tests/js/page.mjs through ``steps``; what it showed, with no error."""
    done = subprocess.run(
        page_command(shown.data, shown.folder, steps),
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    assert done.returncode == 0 and done.stdout.strip(), done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["errors"] == [], out["errors"]
    assert len(out["snapshots"]) == sum(s["do"] == "snapshot" for s in steps)
    # In every state any test here drives the page to (prompt 123, section 2).
    for snapshot in out["snapshots"]:
        assert identifiers(shown, snapshot["readable"]) == [], snapshot["name"]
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
    data = converted(trial["records"], trial["page"], folder / "data")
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
    """The tracing demonstration's release: the first extra spot setting off most of the configured four.

    At the ladder size nearest one unit at the default floor; the first spot
    when none is extra.
    """
    pick = demonstration_size(shown, shown.floor, 1.0, shown.size_range)
    fired = {
        int(s): 0
        if pick is None
        else int(
            np.isfinite(shown.records.first_reach[s, shown.configured, pick[0]]).sum()
        )
        for s in np.nonzero(shown.extra)[0]
    }
    return max(fired, key=lambda s: (fired[s], -s)) if fired else 0


def default_state(shown: Shown) -> dict:
    """The page's state before the reader changes anything."""
    spot = demonstration_spot(shown)
    return {
        "sensors": shown.configured,
        "count": 4,
        "floor": shown.floor,
        "size": 1.0,
        "budget": None,
        "weights": [weight for _, _, weight in shown.regions],
        "tolerance": shown.tolerance,
        "window": shown.window,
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
        by = ", weighted by region" if len(set(weights.tolist())) > 1 else ""
        held = shown.held_out.get(state["count"])
        if (floor, size, within, by) != (*shown.held_out_at, "", "") or held is None:
            texts["placement"] = (
                f"The best {state['count']} places for sensors, marked on the map, detect "
                f"{percent(best.shares[-1])} of simulated releases{within}{by}, {IN_SAMPLE}."
            )
        else:
            texts["placement"] = (
                f"Layouts of {state['count']} sensors chosen this way detect "
                f"{percent(held)} of simulated releases kept out of the choice. "
                f"The best {state['count']} places, marked on the map, detect "
                f"{percent(best.shares[-1])} of the releases they were chosen on."
            )
        given = [set(best.sensors), set(state.get("chosen", ()))]
        own = f", {IN_SAMPLE}" if sensors and set(sensors) in given else ""
        texts["coverage"] = (
            f"These {n} sensor{'' if n == 1 else 's'} detect {percent(cov.share)} "
            f"of simulated releases{within}{by}{own}; {missed} of {every} release spots go unseen."
        )
        texts["placement-detail"] = (
            f"Your layout: {n} sensor{'' if n == 1 else 's'}. The best {state['count']} "
            f"detect, {IN_SAMPLE}, as each is added: {', '.join(percent(s) for s in best.shares)}."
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
    elif not demonstration and state["window"] < (
        span := max(state["detections"].values(), default=0.0)
        - min(state["detections"].values(), default=0.0)
    ):
        # Prompt 120: the sensors were watched at least until the last detection.
        texts["backtrack"] = WINDOW_SHORT.format(
            window=js_number(state["window"]), span=js_number(span)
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
        # The median by NumPy's rule, the two middle values meaned on an even
        # count (prompt 120, AUD-02); the ninetieth percentile by the nearest
        # rank, counted here (prompt 122, AUD-12).
        middle = float(np.median(clean))
        ninety = float(sorted(clean)[math.ceil(90 * every / 100) - 1])
        if not math.isfinite(middle):
            half = f"are {shown.not_shown(least)}"
        elif math.isfinite(ninety):
            half = (
                f"clear within {shown.duration(middle)} and nine in ten within "
                f"{shown.duration(ninety)}"
            )
        else:
            half = (
                f"clear within {shown.duration(middle)}, but fewer than nine in ten "
                "within the run"
            )
        tail = f", at least {shown.at_least(least)}." if capped else "."
        texts["clean"] = (
            f"After a release at {shown.spot_words(s)}, the whole room is "
            f"{shown.clean_words(s, clean[s])}; half of all release spots {half}; "
            f"{capped} of {every} {'is' if capped == 1 else 'are'} not shown clean "
            f"within the run{tail}"
        )
        texts["clean-detail"] = (
            f"Selected spot: {shown.spot_words(s)}, {shown.clean_words(s, clean[s])}."
        )
        drawn.update(clean=every - capped, capped=capped)
    for key in ANSWERS:
        texts[f"answer-{key}"] = texts.pop(key)
    texts.update(strip_texts(shown, state))
    return texts, drawn


def four_figures(value: float) -> str:
    """``Number(value.toPrecision(4)).toString()``."""
    exact = Decimal(value)
    if not exact:
        return "0"
    step = Decimal(1).scaleb(exact.adjusted() - 3)
    return js_number(float(exact.quantize(step, rounding=ROUND_HALF_UP)))


def strip_words(shown: Shown, state: dict) -> dict[str, str]:
    """Each changeable setting's value in ``state``, as the strip beside the map writes it."""
    low, high = state["size_range"]
    apart = [
        f"{name} {js_number(w)}"
        for (name, _, _), w in zip(shown.regions, state["weights"], strict=True)
        if w != 1.0
    ]
    budget, count = state["budget"], state["count"]
    return {
        "size": f"{four_figures(state['size'])} unit{'' if state['size'] == 1 else 's'}",
        "floor": f"{four_figures(state['floor'])} per cubic metre",
        "budget": "none" if budget is None else f"{four_figures(budget)} s",
        "weights": f"{', '.join(apart)}, the rest 1" if apart else "1 everywhere",
        "tolerance": f"{four_figures(state['tolerance'])} s",
        "window": f"{four_figures(state['window'])} s",
        "range": f"{four_figures(low)} to {four_figures(high)} units",
        "count": f"{count} sensor{'' if count == 1 else 's'}",
    }


def strip_texts(shown: Shown, state: dict) -> dict[str, str]:
    """The strip's lines by id: each setting's value now and its default (REQ-U02)."""
    now = strip_words(shown, state)
    usual = strip_words(shown, default_state(shown))
    width, height, _, _ = shown.room
    lines = {
        f"strip-{key}": (
            f"{words} (default)"
            if words == usual[key]
            else f"{words} (default {usual[key]})"
        )
        for key, words in now.items()
    }
    lines["strip-flow"] = "normal operation (fixed)"
    lines["strip-slice"] = (
        f"2D slice, {js_number(width)} m by {js_number(height)} m (fixed)"
    )
    lines["strip-cap"] = f"at most {js_number(shown.cap / 60.0)} minutes (fixed)"
    lines["count-value"] = js_number(state["count"])
    return lines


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
        f"tolerance {js_number(state['tolerance'])} s; watched "
        f"{js_number(state['window'])} s after the first detection."
    )
    window = state["window"]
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
        # Watched to its run's end, on the release's clock (prompt 120).
        if detections:
            window = float(r.run_end[truth]) - min(detections.values())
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
        r, sensors, detections, state["floor"], (low, high), state["tolerance"], window
    )
    fits = int(got.consistent.sum())
    head = f"These detections fit {fits} of {shown.spots} release spots"
    # Prompt 122 (AUD-11): the widest pair of the spots that fit, by a loop
    # over every pair; when the release came, before the first detection;
    # and a warning when one sensor alone fired.
    kept = [tuple(c) for c in r.spot_centre[got.consistent]]
    if fits > 1:
        apart = max(math.dist(a, b) for a in kept for b in kept)
        head += f", up to {trimmed(apart, 1)} m apart"
    if fits:
        first = min(detections.values())
        soonest = first - float(np.max(got.latest[got.consistent]))
        longest = first - float(np.min(got.earliest[got.consistent]))
        head += (
            f", released {shown.duration(soonest)} to {shown.duration(longest)} "
            "before the first detection"
        )
    warning = ONE_SENSOR if len(detections) == 1 else ""
    if truth is None:
        return f"{head}.{warning}", len(detections), fits
    among = "is among them." if got.consistent[truth] else "is not among them."
    words = f"{head}; the true release, at {shown.spot_words(truth)}, {among}{warning}"
    return words, len(detections), fits


def en_gb(value: float) -> str:
    """``Number.prototype.toLocaleString("en-GB")``: thousands by commas, at most three decimals."""
    text = f"{Decimal(value).quantize(Decimal('0.001'), rounding=ROUND_HALF_UP):,f}"
    return text.rstrip("0").rstrip(".")


# Where each candidate rule's points are, in the page's words (prompt 120).
RULE_WORDS = {
    "below_height": "below {lowest} m",
    "on_floor_returns": "on stands over a floor return",
    "on_door_leaves": "on a door's leaf",
    "in_narrow_gaps": "in a gap narrower than {narrowest} m",
    "stands_near_doors": "on stands within {clearance} m of a door",
    "on_machine_vents": "on a machine's vent",
}


def fixed_rows(shown: Shown) -> list[list[str]]:
    """The fixed assumptions' table: name, value and source of each row, from the configuration."""
    width, height, nx, ny = shown.room
    confirmed = shown.cap - shown.onset - shown.hold
    returns = "return" if shown.floor_returns == 1 else "returns"
    return [
        [
            "Airflow",
            "normal operation: the ceiling's HEPA supply, the "
            f"{shown.floor_returns} floor {returns} and the hood exhaust running",
            "fixed: the one airflow every release was simulated in",
        ],
        [
            "2D slice",
            f"a vertical section of the room, {js_number(width)} m by {js_number(height)} m, "
            f"per metre of depth, on {nx} by {ny} cells",
            "fixed: how the room was simulated",
        ],
        [
            "Length of each run",
            f"each run ends {js_number(shown.cap / 60.0)} minutes after its start "
            f"({js_number(shown.cap - shown.onset)} s after the release); a room must stay "
            f"clean for the {js_number(shown.hold)} s hold before the run ends, so a run "
            f"shows a room clean only up to {js_number(confirmed)} s after the release, "
            f'and beyond it the page says "{shown.not_shown(confirmed)}"',
            "fixed: chosen before the releases were simulated",
        ],
        [
            "Where a sensor may go",
            "every point the runs read on a wall, the ceiling, furniture or a stand, but "
            f"the {shown.left_out} a rule leaves out: "
            + "; ".join(
                f"{count} {RULE_WORDS[name].format(lowest=js_number(shown.lowest), narrowest=js_number(shown.narrowest), clearance=js_number(shown.clearance))} ({reason})"
                for name, count, reason in shown.rules
            ),
            "fixed: what is practical to install, to service and to walk past",
        ],
        [
            "What is counted",
            f"particles of {js_number(shown.channel_diameter * 1e6)} micrometres and larger, "
            f"counted together; the class limit is {en_gb(shown.class_limit)} per cubic "
            "metre (ISO 14644-1 class 5)",
            "fixed: ISO 14644-1, the clean room standard",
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
        assert snapshot["texts"][f"answer-{key}"] == f"No answer: {message}", key
        assert not snapshot["hidden"][f"answer-{key}"]
    for key in DETAILS:
        assert snapshot["texts"][key] == "", key
    assert set(drawn_results(snapshot).values()) == {0}, drawn_results(snapshot)


@pytest.fixture(scope="class")
def default(shown: Shown) -> dict:
    """The page as it opens, driven once for each class that reads it."""
    return drive(shown, [snap("default")])["snapshots"][0]


@pytest.mark.integration
class TestWhatThePageShows:
    """The page's sentences, details and maps against the reference (REQ-U01, REQ-U03)."""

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
        assert boxes["count"]["value"] == "4"
        assert boxes["budget-on"]["checked"] is False
        assert boxes["budget"] == {**boxes["budget"], "value": "60", "disabled": True}
        assert boxes["floor"]["value"] == js_fixed(shown.floor, 1)
        assert boxes["tolerance"]["value"] == js_number(shown.tolerance)
        assert boxes["window"]["value"] == js_number(shown.window)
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
            f"{js_fixed(shown.floor, 1)} per cubic metre: ISO 14644-1 Annex A.4.4, "
            f"{js_number(count)} particles in one sample of a counter drawing "
            f"{js_fixed(flow * 60000.0, 1)} litres a minute for {js_number(sample)} s"
        )
        assert (
            texts["tolerance-default"]
            == f"{js_number(shown.tolerance)} s: one counting window"
        )
        assert texts["window-default"] == (
            f"{js_number(shown.window)} s, for entered detections; a demonstration is "
            "watched to its run's end"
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
        assert shown.floor_returns == 4
        assert default["rows"]["fixed-body"] == fixed_rows(shown)
        # Each region's box and weight as the page hands them to the answers.
        assert default["regions"] == [
            [*box, weight] for _, box, weight in shown.regions
        ]
        # The configured sensors: the layout drawn, and placed in the table.
        assert default["maps"]["map-placement"][f"arc-fill:{INK}"] == len(
            shown.sensor_names
        )
        places = [row[0] for row in default["rows"]["detections-body"]]
        assert places == [
            f"Sensor at {js_fixed(x, 2)} m along, {js_fixed(y, 2)} m up"
            for x, y in shown.records.point_centre[shown.configured]
        ]
        # The demonstration's release spot and the clean-time spot.
        spot = demonstration_spot(shown)
        assert texts["clean-detail"].startswith(
            f"Selected spot: {shown.spot_words(spot)},"
        )
        assert (
            f"the true release, at {shown.spot_words(spot)},"
            in texts["answer-backtrack"]
        )

    @pytest.mark.parametrize("left", [3, 1])
    def test_the_floor_returns_are_the_rooms_own(
        self, trial: dict, tmp_path: Path, left: int
    ) -> None:
        """On data for a room with three returns, or one, the airflow row says so (prompt 126)."""
        meta, blob = page_data.build(trial["records"], trial["page"])
        returns = [b for b in meta["room"]["boundaries"] if b["edge"] == "bottom"]
        assert len(returns) == 4
        for blocked in returns[left:]:
            meta["room"]["boundaries"].remove(blocked)
        page_data.write(tmp_path, page_data.render(meta, blob))
        trial_shown = read_shown(
            "fewer",
            tmp_path / page_data.DATA_FILE,
            trial["records"],
            trial["folder"] / "batch.yaml",
            trial["folder"] / "page.yaml",
        )
        fewer = replace(trial_shown, floor_returns=left)
        rows = drive(fewer, [snap("fewer")])["snapshots"][0]["rows"]["fixed-body"]
        assert rows == fixed_rows(fewer)
        word = "1 floor return and" if left == 1 else "3 floor returns and"
        assert word in rows[0][1]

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
                r, shown.configured, shown.floor, 1.0, weights_of_state(shown, state)
            ).share
            != dr.coverage(r, shown.configured, shown.floor, 1.0).share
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
        times = dr.coverage(r, shown.configured, shown.floor, 1.0).time
        budget = budget_between(times)
        assert budget is not None
        held = dr.coverage(r, shown.configured, shown.floor, 1.0, None, budget)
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
        """At the smallest size with both: a spot the run never shows clean, and one it does.

        The smallest of the size range, the release's own size and the largest,
        in that order: prompt 122's records, with a frame every 100 steps, show
        every spot clean at the smallest size, and 16 not at one unit.
        """
        for low in (shown.size_range[0], 1.0, shown.size_range[1]):
            clean = dr.clean_times(shown.records, low)
            capped = np.nonzero(np.isinf(clean))[0]
            finite = np.nonzero(np.isfinite(clean) & (clean > 0.0))[0]
            if capped.size and finite.size:
                break
        # What makes it bite: both kinds exist, the median spot is clean
        # within the run and the last is not.
        assert capped.size and finite.size
        assert math.isfinite(np.median(clean))
        assert np.isinf(clean.max())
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
        removed = shown.configured[0]
        best = list(dr.greedy(r, 4, shown.floor, 1.0).sensors)
        # The candidate that reads the most spots and, added, makes the three
        # layouts detect three different shares: what makes it bite.
        for added in (int(p) for p in np.argsort(-reach, kind="stable")):
            if reach[added] < 0:
                continue
            changed = [*shown.configured[1:], added]
            shares = {
                tuple(layout): dr.coverage(r, layout, shown.floor, 1.0).share
                for layout in (shown.configured, changed, best)
            }
            if len(set(shares.values())) == 3:
                break
        assert len(set(shares.values())) == 3, shares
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

    def test_the_scope_and_limits_are_always_shown(
        self, shown: Shown, default: dict
    ) -> None:
        """Prompt 122 (AUD-13): the scope block, shown with an answer and with none.

        The room's air changes an hour are worked out here from the base
        configuration's velocity inlets, each one's normal speed times its
        span, over the room's width times its height. Each other item is held
        to the words that carry its limit (``scope_words``), so a limit turned
        round (steady to unsteady, closed to open, only to also) fails.
        """
        base = yaml.safe_load(
            (CONFIGS / "clean_room_default.yaml").read_text(encoding="utf-8")
        )
        supplied = sum(
            abs(b["velocity"]) * (b["x_end"] - b["x_start"])
            for b in base["boundaries"].values()
            if b["type"] == "velocity_inlet"
        )
        width, height = base["domain"]["width"], base["domain"]["height"]
        changes = js_round(3600.0 * supplied / (width * height))
        out = drive(shown, [set_box("size", ""), snap("no answer")])
        for view in (default, out["snapshots"][0]):
            texts, hidden = view["texts"], view["hidden"]
            assert texts["scope-room"] == (
                "One purpose-built room: a HEPA supply across most of the ceiling, "
                f"blowing down at {changes} air changes an hour to returns in the "
                "floor. The answers are for this room; a room ventilated another way "
                "needs its own runs."
            )
            for key, phrases in scope_words().items():
                for words in phrases:
                    assert words in texts[key], (key, words)
                assert not hidden[key], key
            assert not hidden["scope-room"] and not hidden["scope-title"]
        assert not out["snapshots"][0]["hidden"]["status"]

    def test_one_sensor_alone_is_warned(self, shown: Shown) -> None:
        """Prompt 122 (AUD-11): one sensor fired, the warning; two fired, none.

        Two candidates one release sets off, entered as detections: first the
        earlier alone, then both.
        """
        r = shown.records
        base = default_state(shown)
        k, _ = demonstration_size(shown, shown.floor, 1.0, shown.size_range)
        reached = np.isfinite(r.first_reach[:, :, k]) & ~r.point_configured[None, :]
        source = int(np.argmax(reached.sum(axis=1)))
        hit = np.nonzero(reached[source])[0]
        order = hit[np.argsort(r.first_reach[source, hit, k], kind="stable")]
        layout = sorted({int(order[0]), int(order[-1])})
        assert len(layout) == 2
        times = {p: float(f"{r.first_reach[source, p, k] + 100.0:.1f}") for p in layout}
        steps: list[dict] = [{"do": "click", "id": "clear-sensors"}]
        steps += [{"do": "point", "map": "map-placement", "point": p} for p in layout]
        steps += [{"do": "click", "id": "mode-detections"}]
        for count in (1, 2):
            for p in layout:
                box = f'[data-point="{p}"]'
                fired = p in layout[:count]
                steps.append(
                    {
                        "do": "set",
                        "selector": f"input.fired-time{box}",
                        "value": js_number(times[p]) if fired else "",
                    }
                )
                steps.append(
                    {"do": "check", "selector": f"input.fired{box}", "value": fired}
                )
            steps.append(snap(f"{count} fired"))
        one, two = drive(shown, steps)["snapshots"]
        mine = {**base, "sensors": layout, "mode": "detections"}
        assert_shows(one, shown, {**mine, "detections": {layout[0]: times[layout[0]]}})
        assert_shows(two, shown, {**mine, "detections": times})
        assert ONE_SENSOR in one["texts"]["answer-backtrack"]
        assert ONE_SENSOR not in two["texts"]["answer-backtrack"]

    def test_the_true_release_can_be_ruled_out(self, shown: Shown) -> None:
        """'Is not among them', which no input the page accepts reaches: a negative tolerance."""
        out = drive(shown, [{"do": "answer", "state": {"tolerance": -1.0}}])
        state = {**default_state(shown), "tolerance": -1.0}
        texts, _ = expect(shown, state)
        assert "is not among them." in texts["answer-backtrack"]
        assert out["answers"][0]["backtrack"] == texts["answer-backtrack"]


# The earlier wording, kept in the model's rationales with its date.
HISTORY = re.compile(r"Until 2026-12-28 .*?\(Alex, 2026-12-28\)")


def one_line(path: Path) -> str:
    """A text's words on one line, comment stars and line breaks dropped."""
    text = re.sub(r"\n\s*\*(?!/)", " ", path.read_text(encoding="utf-8"))
    return re.sub(r"\s+", " ", text)


def current_texts() -> list[Path]:
    """Every text that states what the tool answers today; past passes' reports are history."""
    folders = {
        "site/decision_tools": ("*.html", "*.js", "*.css"),
        "System-model": ("*.sysml", "generated/*.md"),
        "src": ("**/*.py",),
        "scripts": ("**/*.py",),
        "configs": ("**/*.yaml",),
        "docs/reports/probe122": ("tables122.*",),
        ".": ("README.md", "CLAUDE.md", "docs/CHARTER.md", "docs/PROJECT_PLAN.md"),
    }
    return [
        path
        for folder, patterns in folders.items()
        for pattern in patterns
        for path in sorted((ROOT / folder).glob(pattern))
    ]


@pytest.mark.integration
class TestTheShareOfAChosenLayout:
    """REQ-U05: the share on unseen releases first, any other labelled as what it is."""

    def test_the_share_on_unseen_releases_comes_first(
        self, shown: Shown, default: dict
    ) -> None:
        """At the settings it was measured at, before the best layout's own share."""
        words = default["texts"]["answer-placement"]
        held = (
            f"{percent(shown.held_out[4])} of simulated releases kept out of the choice"
        )
        own = "of the releases they were chosen on"
        assert held in words and own in words
        assert words.index(held) < words.index(own)
        scope = default["texts"]["scope-coverage"]
        assert scope.index("kept out of their choice") < scope.index(own)

    def test_every_other_share_is_labelled(self, shown: Shown) -> None:
        """Each setting the unseen share was not measured at, and the count it lacks."""
        out = drive(
            shown,
            [
                set_box("count", "5"),
                snap("count"),
                set_box("count", "4"),
                set_box("size", "2"),
                snap("size"),
                set_box("size", "1"),
                set_box("floor", "900"),
                snap("floor"),
            ],
        )
        budgeted = drive(
            shown, [{"do": "check", "id": "budget-on", "value": True}, snap("budget")]
        )
        out["snapshots"] += budgeted["snapshots"]
        weighted = drive(shown, [set_box("weight-0", "3"), snap("weights")])
        out["snapshots"] += weighted["snapshots"]
        for view in out["snapshots"]:
            words = view["texts"]["answer-placement"]
            assert words.endswith(f", {IN_SAMPLE}."), view["name"]
            assert "kept out" not in words, view["name"]
            assert IN_SAMPLE in view["texts"]["placement-detail"], view["name"]

    def test_a_layout_taken_from_the_tool_is_labelled_until_it_is_changed(
        self, shown: Shown
    ) -> None:
        """The best layout used as the reader's own, at other settings too; then one sensor moved."""
        r = shown.records
        best = list(dr.greedy(r, 4, shown.floor, 1.0).sensors)
        out = drive(
            shown,
            [
                snap("original"),
                {"do": "click", "id": "use-best"},
                snap("taken"),
                set_box("size", "0.5"),
                snap("another size"),
                {"do": "point", "map": "map-placement", "point": best[0]},
                snap("one removed"),
            ],
        )
        labelled = {
            v["name"]: IN_SAMPLE in v["texts"]["answer-coverage"]
            for v in out["snapshots"]
        }
        assert labelled == {
            "original": False,
            "taken": True,
            "another size": True,
            "one removed": False,
        }

    def test_the_share_belongs_to_its_own_records(self, trial: dict) -> None:
        """Another records file, a thinned page or no file at all holds none."""
        own = trial["folder"] / "own.json"
        write_held_out(own, trial["records"], 700.0)
        sha256 = hashlib.sha256(trial["records"].read_bytes()).hexdigest()
        page = trial["page"]
        read = page_data.held_out_shares(own, sha256, page)
        assert read == {
            "floor": 700.0,
            "size": 1.0,
            "shares": [
                {"sensors": 4, "share": 0.1234},
                {"sensors": 8, "share": 0.2345},
            ],
        }
        assert page_data.held_out_shares(own, "0" * 64, page) is None
        assert (
            page_data.held_out_shares(own, sha256, replace(page, spacing=0.2)) is None
        )
        assert page_data.held_out_shares(trial["folder"] / "none", sha256, page) is None


@pytest.mark.unit
class TestTheWording:
    """Prompt 123, section 1: a share is of simulated releases, never of likely ones."""

    def test_no_text_calls_a_release_likely(self) -> None:
        """No spot is likelier than another by default, so nothing claims "likely releases"."""
        texts = current_texts()
        assert len(texts) > 60
        for path in texts:
            words = HISTORY.sub("", one_line(path))
            assert not re.search(r"likely releases?\b", words, re.IGNORECASE), path

    @pytest.mark.parametrize(
        ("name", "said", "history"),
        [
            (
                "05_requirements.sysml",
                [
                    "These 4 sensors detect N% of simulated releases. The best 4 detect M%.",
                    "the share of simulated releases a layout of a given count detects",
                ],
                2,
            ),
            (
                "03_logical.sysml",
                ["what share of simulated releases a layout detects"],
                1,
            ),
        ],
    )
    def test_the_models_texts_say_simulated(
        self, name: str, said: list[str], history: int
    ) -> None:
        """REQ-U01, REQ-D08 and SupportDecisions, each with its earlier wording dated."""
        words = one_line(ROOT / "System-model" / name)
        for phrase in said:
            assert words.count(phrase) == 1, phrase
        assert len(HISTORY.findall(words)) == history


@pytest.mark.integration
class TestAVisitorsPage:
    """Prompt 123, section 2: what someone who has never seen the project finds, and where."""

    def test_the_parts_in_their_order(self, default: dict) -> None:
        """The answers, their map, the strip and the short limits; tracing; clean time; settings; limits."""
        order = default["order"]
        parts = [
            "back-link",
            "answer-placement",
            "answer-coverage",
            "map-placement",
            "use-configured",
            "count",
            "strip",
            "short-limits",
            "answer-backtrack",
            "map-backtrack",
            "answer-clean",
            "map-clean",
            "settings",
            "scope",
            "technical",
        ]
        assert [part for part in order if part in parts] == parts

    def test_the_link_back_goes_where_the_configuration_says(
        self, shown: Shown, default: dict
    ) -> None:
        assert default["links"]["Clean room project"] == shown.back_link

    def test_the_equipment_has_the_videos_names(
        self, shown: Shown, default: dict
    ) -> None:
        """Each label of the renderer's settings drawn on the maps, no configured name (prompt 124).

        A name too wide for its box is drawn a word to a line.
        """
        settings = yaml.safe_load(
            (CONFIGS / "display" / "visualize.yaml").read_text(encoding="utf-8")
        )
        room = yaml.safe_load(
            (CONFIGS / "clean_room_default.yaml").read_text(encoding="utf-8")
        )
        readable = default["readable"]
        names = [o["name"] for o in room["obstacles"]]
        assert len(names) == 4
        for name in names:
            label = settings["labels"][name]
            assert label in readable or set(label.split()) <= set(readable), label
            assert name.replace("_", " ") not in " | ".join(readable), name
        assert [name for name, _, _ in shown.regions[:4]] == [
            f"{settings['labels'][name]} top" for name in names
        ]

    def test_the_strip_and_the_three_limits_show_at_load(self, default: dict) -> None:
        """Nothing opened, nothing clicked; the settings and the limits in full likewise (AUD-13)."""
        hidden, readable = default["hidden"], default["readable"]
        for limit in (
            "One simulated room.",
            "A 2D slice through it, in normal operation.",
            "Particle results not checked against a measured room.",
        ):
            assert limit in readable
        lines = [key for key in default["texts"] if key.startswith("strip-")]
        assert len(lines) == 12  # the list itself and its eleven settings
        for key in [*lines, "strip", "short-limits", "settings", "scope", "size"]:
            assert not hidden[key], key
        for key in scope_words():
            assert not hidden[key], key

    def test_the_strip_follows_a_change(self, shown: Shown) -> None:
        """Every setting off its default: the value now beside the default (REQ-U02)."""
        steps = [
            set_box("size", "2"),
            set_box("floor", "1234.56"),
            {"do": "check", "id": "budget-on", "value": True},
            set_box("weight-0", "3"),
            set_box("tolerance", "30"),
            set_box("window", "300"),
            set_box("size-low", "0.5"),
            set_box("size-high", "50"),
            set_box("count", "6"),
        ]
        view = drive(shown, [*steps, snap("changed")])["snapshots"][0]
        weights = [3.0, *(w for _, _, w in shown.regions[1:])]
        state = {
            **default_state(shown),
            "size": 2.0,
            "floor": 1234.56,
            "budget": 60.0,
            "weights": weights,
            "tolerance": 30.0,
            "window": 300.0,
            "size_range": (0.5, 50.0),
            "count": 6,
        }
        want = strip_texts(shown, state)
        assert {key: view["texts"][key] for key in want} == want
        assert view["texts"]["strip-floor"] == (
            f"1235 per cubic metre (default {four_figures(shown.floor)} per cubic metre)"
        )
        changed = [key for key in want if "(default " in want[key]]
        assert len(changed) == 8

    def test_the_technical_details_are_closed_and_hold_the_identifiers(
        self, shown: Shown, default: dict
    ) -> None:
        """The record's hash, its commit, the configurations and the spots' names, in one block."""
        texts = default["texts"]
        assert default["hidden"]["technical-body"]
        assert "Technical details" in default["readable"]
        spot = shown.spot_names[demonstration_spot(shown)]
        assert texts["technical-spots"] == f"traced: {spot}; clean time: {spot}"
        for words in (
            shown.fingerprint,
            "configs/clean_room_default.yaml",
            "configs/decision/page.yaml",
            *shown.sensor_names,
        ):
            assert words in texts["technical-body"], words

    def test_every_kind_of_identifier_is_found(self, shown: Shown) -> None:
        """The control of ``drive``'s check: each kind's example, and a name of the records'."""
        for kind, (_, example) in IDENTIFIERS.items():
            assert kind in {k for k, _ in identifiers(shown, [example])}, kind
        name = shown.spot_names[0]
        assert ("a name in the records", f"at {name}") in identifiers(
            shown, [f"at {name}"]
        )

    def test_the_maps_take_the_dark_settings_colours(
        self, shown: Shown, default: dict
    ) -> None:
        """The reader's setting turned dark, then light again: the style sheet's colours both times."""
        style = (PAGE / "style.css").read_text(encoding="utf-8")
        light, dark = (
            dict(re.findall(r"(--map-[\w-]+):\s*([^;]+);", part))
            for part in style.split("@media (prefers-color-scheme: dark)", 1)
        )
        assert light.keys() == dark.keys() >= {"--map-air", "--map-ink", "--map-blue"}
        steps = [
            {"do": "scheme", "value": "dark"},
            snap("dark"),
            {"do": "scheme", "value": "light"},
            snap("light"),
        ]
        in_dark, back = drive(shown, steps)["snapshots"]
        assert back["maps"] == default["maps"]
        for name in ("map-placement", "map-backtrack", "map-clean"):
            drawn = in_dark["maps"][name]
            assert sum(drawn.values()) == sum(default["maps"][name].values()), name
            assert drawn[f"rect-fill:{dark['--map-air']}"] >= 1
            for value in set(light.values()) - set(dark.values()):
                assert not [op for op in drawn if op.endswith(f":{value}")], value
        # The words are the same but for how long the answers took.
        timed = {"timing": "", "technical": ""}
        assert in_dark["texts"] | timed == default["texts"] | timed

    def test_a_fingertip_on_a_sensor_removes_it(self, shown: Shown) -> None:
        """A touch beside a sensor's middle, on another point: the sensor goes, none is added.

        The same click by a mouse, outside the sensor's marker, adds the other
        point, as it would where the points lie closer than a fingertip.
        """
        centre = shown.records.point_centre
        scale = (960 - 2 * 28) / shown.room[0]
        free = np.nonzero(~shown.records.point_configured)[0]
        for p in free:
            gaps = scale * np.hypot(*(centre[free] - centre[p]).T)
            beside = free[(gaps > 7.0) & (gaps < 15.0)]
            if beside.size:
                break
        q = int(beside[0])
        steps = [
            {"do": "click", "id": "clear-sensors"},
            {"do": "point", "map": "map-placement", "point": int(p)},
            {"do": "point", "map": "map-placement", "point": q},
            snap("mouse"),
            {"do": "click", "id": "clear-sensors"},
            {"do": "point", "map": "map-placement", "point": int(p)},
            {"do": "point", "map": "map-placement", "point": q, "touch": True},
            snap("touch"),
        ]
        mouse, touch = drive(shown, steps)["snapshots"]
        base = default_state(shown)
        assert_shows(mouse, shown, {**base, "sensors": [int(p), q]})
        assert_shows(touch, shown, {**base, "sensors": []})


# Each numeric control, the values no answer can use, and the default it
# returns to (prompt 113b, finding 1). "abc" is what a reader can type; a
# number box holds it as empty, as a browser's does.
BAD_INPUTS = {
    "size": ("size", ["", "abc", "0", "-2"], "1"),
    "floor": ("floor", ["", "abc", "0", "-5"], None),
    "tolerance": ("tolerance", ["", "abc", "-1"], None),
    "window": ("window", ["", "abc", "-1"], None),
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
            good = {
                "floor": js_fixed(shown.floor, 1),
                "tolerance": js_number(shown.tolerance),
                "window": js_number(shown.window),
            }[box]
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
        """At both ends of the range and at one unit, each spot never clean is a capped run.

        The batch stopped on the room's own frames at the largest size's level,
        and from prompt 121 it records each spot's clean time at that size, so
        at the largest size a spot is not shown clean exactly when its run was
        capped, with no frame's allowance (prompt 120 allowed one at the two
        edge spots); at the other two sizes a capped run is the only one not
        shown clean.
        """
        r = shown.records
        if r.clean_sizes is None:
            # The product's records predate prompt 121 (prompt 122 makes them
            # again): their clean times between ladder levels are good to a frame.
            for size in (*shown.size_range, 1.0):
                clean = dr.clean_times(r, size)
                at = dr.clean_times(r, size, hold=0.0)
                never = np.isinf(clean) & ~shown.capped
                edge = r.run_end - r.hold - at > -r.frame_interval
                assert not (never & ~edge).any(), size
            return
        for size in (*shown.size_range, 1.0):
            clean = dr.clean_times(r, size)
            assert not (np.isinf(clean) & ~shown.capped).any(), size
        high = dr.clean_times(r, shown.size_range[1])
        assert np.array_equal(np.isinf(high), shown.capped)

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
            for p in shown.configured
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
        for p in shown.configured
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
        "window": state["window"],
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
class TestTheWindow:
    """Prompt 120, AUD-01: the time watched after the first detection, on the page.

    The detections carried over from the demonstration are traced at windows
    from their own span to far past it, at the default tolerance and at none:
    each sentence is the reference's at that window. A window shorter than
    the detections' span is refused in words.
    """

    def test_each_window_is_the_references(self, shown: Shown) -> None:
        """Each window's sentence is the reference's, on a layout where the window bites.

        The layout is the configured sensors and the candidates that read the
        most spots; the detection is the first to fire of the demonstration's
        release, the others declared silent. Of the layouts so made, the first
        whose count of fitting spots changes with the window is traced at
        each, so the page's window is shown to change its answer.
        """
        base = carried(shown)
        k, _ = demonstration_size(shown, shown.floor, 1.0, shown.size_range)
        r = shown.records
        spot = base["release_spot"]
        reach = np.isfinite(r.first_reach[:, :, k]).sum(axis=0)
        ranked = [
            int(p)
            for p in np.argsort(-reach, kind="stable")
            if p not in shown.configured
        ]
        for extra in (2, 4, 8, 16):
            sensors = sorted(shown.configured + ranked[:extra])
            fired = {
                p: float(r.first_reach[spot, p, k])
                for p in sensors
                if math.isfinite(r.first_reach[spot, p, k])
            }
            first = min(fired, key=lambda p: (fired[p], p))
            detections = {first: fired[first]}
            windows = (0.0, shown.window, 300.0)
            counts = {
                int(
                    dr.backtrack(
                        r, sensors, detections, shown.floor, shown.size_range, 0.0, w
                    ).consistent.sum()
                )
                for w in windows
            }
            if len(counts) > 1:
                break
        # What makes it bite: the window changes how many spots fit.
        assert len(counts) > 1, counts
        state = {**base, "sensors": sensors, "detections": detections}
        for tolerance in (shown.tolerance, 0.0):
            for window in windows:
                assert_answers(
                    shown, {**state, "tolerance": tolerance, "window": window}
                )

    def test_a_window_shorter_than_the_detections_is_refused(
        self, shown: Shown
    ) -> None:
        state = carried(shown)
        detections = dict(state["detections"])
        first = min(detections, key=lambda p: (detections[p], p))
        detections[first] -= 50.0
        times = detections.values()
        span = max(times) - min(times)
        got = assert_answers(
            shown, {**state, "detections": detections, "window": span - 1.0}
        )
        assert got["backtrack"].startswith("The sensors were watched")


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

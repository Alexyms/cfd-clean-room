"""The adapted room's configuration against prompt 114's statement of it (REQ-D08).

Every number is written here again from the prompt (Alex, 2026-12-15), not
read from the files under test: the room's size, the two ceiling diffusers'
spans and the velocity that gives 40 air changes an hour, the low return on
the left wall, the furniture, the ISO 14644-1 class 7 limits from the
standard's formula, the release (the equipment dust scenario's, named on
bench A's top) and the batch's cap. The files are read twice: as YAML, so a
key's literal value is checked, and through ``SimConfig`` and the batch's
loader, so what a run uses is checked too.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from src import release_batch as rb
from src.config import SimConfig
from src.mesh import Mesh

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
ADAPTED = CONFIGS / "clean_room_adapted.yaml"
DEFAULT = CONFIGS / "clean_room_default.yaml"
SCENARIO = CONFIGS / "scenario_equipment_dust_adapted.yaml"
DEFAULT_SCENARIO = CONFIGS / "scenario_equipment_dust.yaml"
BATCH = CONFIGS / "decision" / "release_batch_adapted.yaml"
DEFAULT_BATCH = CONFIGS / "decision" / "release_batch.yaml"

# Prompt 114, section 1.
WIDTH, HEIGHT = 8.0, 3.0
AIR_CHANGES_PER_HOUR = 40.0
DIFFUSERS = [(1.7, 2.3), (5.7, 6.3)]
DIFFUSER_WIDTH = 0.6
RETURN_SPAN = (0.1, 0.5)
FURNITURE = {
    "bench_a": (0.8, 2.6, 0.0, 0.9),
    "bench_b": (4.0, 5.8, 0.0, 0.9),
    "storage_cabinet": (7.0, 7.6, 0.0, 2.0),
}
ISO_CLASS = 7
LIMIT_AT_HALF_MICRON = 352_000.0
CAP = 1800.0
CABINET_FACE_HEIGHT = 1.5


def iso_limit(iso_class: int, diameter: float) -> float:
    """ISO 14644-1's C = 10^N (0.1 um / D)^2.08, to three significant figures."""
    value = 10.0**iso_class * (0.1e-6 / diameter) ** 2.08
    digits = 3 - 1 - math.floor(math.log10(value))
    return round(value, digits)


def raw(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def config() -> SimConfig:
    return SimConfig(ADAPTED)


@pytest.mark.unit
class TestTheRoom:
    """The room's size, openings, furniture and class (prompt 114, section 1)."""

    def test_the_section_is_the_default_rooms(self, config: SimConfig) -> None:
        assert (config.room_width, config.room_height) == (WIDTH, HEIGHT)
        default = SimConfig(DEFAULT)
        assert (config.nx, config.ny) == (default.nx, default.ny) == (320, 120)

    def test_two_ceiling_diffusers_give_40_air_changes(self, config: SimConfig) -> None:
        inlets = {
            n: b for n, b in config.boundaries.items() if b.type == "velocity_inlet"
        }
        assert len(inlets) == 2
        spans = sorted((b.x_start, b.x_end) for b in inlets.values())
        assert spans == DIFFUSERS
        supply = AIR_CHANGES_PER_HOUR * WIDTH * HEIGHT / 3600.0
        assert supply == pytest.approx(0.2667, abs=1e-4)
        for spec in inlets.values():
            assert spec.location == "top"
            assert spec.x_end - spec.x_start == pytest.approx(DIFFUSER_WIDTH)
            assert spec.hepa_filtered is True
            assert spec.concentration is None
            assert spec.velocity == pytest.approx(supply / 2.0 / DIFFUSER_WIDTH, 1e-12)
            assert spec.velocity == pytest.approx(0.222, abs=5e-4)
        total = sum(b.velocity * (b.x_end - b.x_start) for b in inlets.values())
        assert total == pytest.approx(supply, rel=1e-12)

    def test_the_inlet_turbulence_is_the_defaults(self, config: SimConfig) -> None:
        (supply,) = [
            b
            for b in SimConfig(DEFAULT).boundaries.values()
            if b.type == "velocity_inlet"
        ]
        for spec in config.boundaries.values():
            if spec.type == "velocity_inlet":
                assert spec.turbulence_intensity == supply.turbulence_intensity
                assert spec.dissipation_length == supply.dissipation_length

    def test_one_low_return_on_the_left_wall_and_nothing_else_open(
        self, config: SimConfig
    ) -> None:
        outlets = [b for b in config.boundaries.values() if b.type != "velocity_inlet"]
        assert len(outlets) == 1
        (outlet,) = outlets
        assert outlet.type == "fixed_flow_outlet"
        assert outlet.location == "left"
        assert (outlet.y_start, outlet.y_end) == RETURN_SPAN
        # No velocity stated: the return takes the whole supply.
        assert outlet.velocity is None
        # No floor return, no hood, no door: three segments in all.
        assert len(config.boundaries) == 3
        assert not any(b.location == "bottom" for b in config.boundaries.values())
        assert not any(b.location == "right" for b in config.boundaries.values())

    def test_the_furniture(self, config: SimConfig) -> None:
        got = {
            o.name: (o.x_start, o.x_end, o.y_start, o.y_end) for o in config.obstacles
        }
        assert got == FURNITURE

    def test_the_class_is_iso_7_from_the_formula(self, config: SimConfig) -> None:
        assert raw(ADAPTED)["thresholds"] == {"iso_class": ISO_CLASS}
        limits = config.class_thresholds("the adapted room")
        assert len(limits) == len(config.particle_sizes) == 5
        for diameter, limit in zip(config.particle_sizes, limits, strict=True):
            assert limit == iso_limit(ISO_CLASS, float(diameter)), diameter
        (half,) = [
            limit
            for d, limit in zip(config.particle_sizes, limits, strict=True)
            if math.isclose(float(d), 0.5e-6)
        ]
        assert half == LIMIT_AT_HALF_MICRON
        # The control: the same formula gives the default file's class 5.
        default = SimConfig(DEFAULT)
        for diameter, limit in zip(
            default.particle_sizes, default.class_thresholds("default"), strict=True
        ):
            assert limit == iso_limit(5, float(diameter))

    def test_every_other_section_is_the_defaults(self) -> None:
        mine, theirs = raw(ADAPTED), raw(DEFAULT)
        for section in (
            "mesh",
            "fluid",
            "particles",
            "solver",
            "transport",
            "turbulence",
            "placement",
        ):
            assert mine[section] == theirs[section], section
        assert mine["sensors"] == []

    def test_every_opening_and_edge_is_on_a_face_of_both_grids(
        self, config: SimConfig
    ) -> None:
        values = [v for span in DIFFUSERS for v in span] + list(RETURN_SPAN)
        values += [v for box in FURNITURE.values() for v in box]
        for cells in (0.1, 0.025):
            for v in values:
                assert abs(v / cells - round(v / cells)) < 1e-9, (v, cells)
        assert Mesh(config).cell_type.shape == (120, 320)


@pytest.mark.unit
class TestTheRelease:
    """The release: the reference's, named on bench A's top (prompt 114, section 1)."""

    def test_the_spectrum_duration_and_onset_are_the_references(self) -> None:
        (mine,) = raw(SCENARIO)["scenario"]["events"]
        (theirs,) = raw(DEFAULT_SCENARIO)["scenario"]["events"]
        assert mine["start"] == theirs["start"] == 10.0
        assert mine["duration"] == theirs["duration"] == 30.0
        assert mine["source"]["emission"] == theirs["source"]["emission"]
        for source in (mine["source"], theirs["source"]):
            assert source["x_end"] - source["x_start"] == pytest.approx(0.1)
            assert source["y_end"] - source["y_start"] == pytest.approx(0.1)
        assert raw(SCENARIO)["scenario"]["base"] == ADAPTED.name

    def test_its_named_spot_is_bench_a_top(self) -> None:
        (event,) = raw(SCENARIO)["scenario"]["events"]
        x0, x1, _, top = FURNITURE["bench_a"]
        box = event["source"]
        assert box["y_start"] == top
        assert x0 <= box["x_start"] < box["x_end"] <= x1
        assert (box["x_start"] + box["x_end"]) / 2.0 == pytest.approx((x0 + x1) / 2.0)


@pytest.mark.unit
class TestTheBatch:
    """The adapted room's batch: the default's but for the room, the spots and the cap."""

    def test_the_cap_and_the_unchanged_keys(self) -> None:
        mine, theirs = raw(BATCH)["batch"], raw(DEFAULT_BATCH)["batch"]
        assert mine["run"]["cap"] == CAP
        for key in (
            "first_end",
            "extension",
            "hold",
            "output_interval",
            "release_size",
        ):
            assert mine["run"][key] == theirs["run"][key], key
        for key in ("channel_diameter", "ladder", "counter", "backtracking", "backend"):
            assert mine[key] == theirs[key], key
        spec = rb.load_spec(BATCH)
        assert spec.base == ADAPTED.resolve()
        assert spec.scenario == SCENARIO.resolve()
        # The noise floor is the counting rule's, the default's: ~707 per m^3.
        assert spec.default_floor == rb.load_spec(DEFAULT_BATCH).default_floor

    def test_the_gates_two_spots(self) -> None:
        spec = rb.load_spec(BATCH)
        (event,) = raw(SCENARIO)["scenario"]["events"]
        bench_a = (event["source"]["x_start"], event["source"]["y_start"])
        cabinet = (FURNITURE["storage_cabinet"][0] - 0.1, CABINET_FACE_HEIGHT)
        assert list(spec.extra_spots) == [bench_a, cabinet]
        done = rb.setup(spec)
        boxes = done.spots.boxes[done.spots.extra]
        # The cabinet's spot touches its left face; no spot lies nearer it at that height.
        assert np.isclose(boxes[:, 1], FURNITURE["storage_cabinet"][0]).sum() == 1
        assert done.class_limit == LIMIT_AT_HALF_MICRON

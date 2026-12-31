"""Tests of the failed room's report (prompt 124, section 4): ``docs/reports/failed_room.md``.

The report's tables are written from ``rooms.json``, which is computed from
the batch files. Here, without those files, the report is held to the JSON,
the default room's column to the website's figures, which another script
computed, and the scored ranges to the predictions as committed. Where the
batch files are at hand the JSON regenerates to the same bytes.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "docs" / "reports" / "probe124"
sys.path.insert(0, str(PROBE))

import tables124 as tb  # noqa: E402 -- the probe's folder is not a package; path set above

from src import release_batch as rb  # noqa: E402 -- follows the probe's path
from src.mesh import Mesh  # noqa: E402 -- follows the probe's path

SITE_FIGURES = ROOT / "docs" / "reports" / "probe123" / "site_figures.json"


@pytest.fixture(scope="module")
def rooms() -> dict:
    """The committed numbers."""
    return json.loads(tb.VALUES.read_text(encoding="utf-8"))


@pytest.mark.unit
class TestTheReport:
    """The committed report and its numbers."""

    def test_the_tables_are_the_numbers(self, rooms: dict) -> None:
        text = tb.REPORT.read_text(encoding="utf-8")
        assert tb.with_tables(text, tb.render(rooms)) == text

    def test_a_number_changed_in_a_table_is_found(self, rooms: dict) -> None:
        """Planted: the failed room's configured four, a tenth of a point up, in the report."""
        text = tb.REPORT.read_text(encoding="utf-8")
        share = 100.0 * rooms["failed"]["coverage"]["configured_four"]
        changed = text.replace(f"{share:.1f}%", f"{share + 0.1:.1f}%")
        assert changed != text
        assert tb.with_tables(changed, tb.render(rooms)) != changed

    def test_the_default_rooms_column_is_the_websites_figures(
        self, rooms: dict
    ) -> None:
        figures = json.loads(SITE_FIGURES.read_text(encoding="utf-8"))
        room, clean = rooms["default"], figures["clean"]
        assert room["spots"] == len(figures["spots"])
        assert room["coverage"]["best"] == figures["coverage"]["in_sample"]
        held = {row["sensors"]: row for row in figures["held_out"]}
        assert room["coverage"]["held_out"] == held[4]
        assert room["clean"]["median"] == clean["median"]
        assert room["clean"]["nine_in_ten"] == clean["nine_in_ten"]
        assert room["clean"]["not_clean"] == clean["unfinished"]

    def test_the_ranges_scored_are_the_predictions_as_committed(self) -> None:
        """Each prediction's centre and range, read from ``predictions.md``'s own table."""
        lines = (PROBE / "predictions.md").read_text(encoding="utf-8").splitlines()
        rows = [line.split("|")[1:-1] for line in lines if line.startswith("| P")]
        assert len(rows) == len(tb.QUANTITIES) == 4
        for cells, quantity in zip(rows, tb.QUANTITIES, strict=True):
            for text, room in zip(cells[2:], ("designed", "failed"), strict=True):
                unit = 0.01 if "%" in text else 1.0
                read = [unit * float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
                assert read == pytest.approx(list(tb.PREDICTED[room][quantity])), text

    def test_the_places_of_the_spots_are_the_rooms(self) -> None:
        """The machines' edges in ``region``'s words are the configuration files'."""
        for name in (
            "clean_room_default",
            "clean_room_vents",
            "clean_room_vents_failed",
        ):
            config = tb.sf.SimConfig(ROOT / "configs" / f"{name}.yaml")
            boxes = [(o.x_start, o.x_end, o.y_end) for o in config.obstacles]
            assert boxes == [
                (1.5, 2.3, 2.0),
                (3.2, 4.5, 2.0),
                (5.0, 5.6, 2.0),
                (6.4, 7.6, 0.9),
            ]
        assert tb.region(1.4, 1.9).startswith("beside the door")
        assert tb.region(1.6, 2.0).startswith("above the machines")
        assert "2.3 to 3.2" in tb.region(3.1, 1.9)
        assert "4.5 to 5.0" in tb.region(4.6, 0.1)
        assert "5.6 to 6.4" in tb.region(6.3, 0.1)
        assert "behind the hood bench" in tb.region(7.7, 0.8)
        assert "over the hood bench" in tb.region(7.7, 0.9)


@pytest.fixture(scope="class")
def mesh() -> Mesh:
    """The failed room's mesh."""
    return Mesh(tb.sf.SimConfig(ROOT / "configs" / "clean_room_vents_failed.yaml"))


@pytest.mark.unit
class TestTheGaps:
    """The flow into the gaps between machines, and the speed near their floors."""

    def test_only_the_downward_flow_enters(self, mesh: Mesh) -> None:
        """Down at 0.4 m/s over 0.6 m of the gap's top and up at 0.1 over the other 0.3 m."""
        u, v = np.zeros((120, 321)), np.zeros((121, 320))
        v[80, 92:116], v[80, 116:128] = -0.4, 0.1
        v[80, 91] = v[80, 128] = v[79, 92:128] = v[
            81, 92:128
        ] = -7.0  # not the gap's top
        flow = tb.gap_flow(mesh, u, v, 2.3, 3.2)
        assert flow["entering"] == pytest.approx(0.24)
        assert flow["leaving"] == pytest.approx(0.03)

    def test_the_speed_is_the_lower_metres(self, mesh: Mesh) -> None:
        """3 and 4 m/s across and down in half the lower metre, still air in the other half."""
        u, v = np.zeros((120, 321)), np.zeros((121, 320))
        u[:20, 92:129], v[:21, 92:128] = 3.0, -4.0
        v[20, 92:128] = 0.0
        u[40:, :], v[41:, :] = 9.0, 9.0  # above the metre
        u[:, 130:], v[:, 130:] = 9.0, 9.0  # beside the gap
        # Nineteen rows at 5 m/s, and one whose top face is still: (3, 2) at its centre.
        expected = (19 * 5.0 + np.hypot(3.0, 2.0)) / 40
        assert tb.gap_flow(mesh, u, v, 2.3, 3.2)["speed"] == pytest.approx(expected)

    def test_a_wall_off_the_faces_is_refused(self, mesh: Mesh) -> None:
        u, v = np.zeros((120, 321)), np.zeros((121, 320))
        with pytest.raises(ValueError, match="not on a face"):
            tb.gap_flow(mesh, u, v, 2.31, 3.2)

    def test_a_gap_passes_on_what_its_return_takes(self, rooms: dict) -> None:
        """Continuity: in less out is the return's speed by its width, and nothing once blocked."""
        widths = {"Server rack to litho tool": 0.55, "Litho tool to etch chamber": 0.3}
        for name, open_ in (("default", 1.0), ("designed", 1.0), ("failed", 0.0)):
            flow = rooms[name]["flow"]
            for gap, width in widths.items():
                net = flow["gaps"][gap]["entering"] - flow["gaps"][gap]["leaving"]
                taken = open_ * flow["return_speed"] * width
                assert net == pytest.approx(taken, abs=1e-6), (name, gap)


@pytest.mark.integration
def test_the_numbers_are_the_batches() -> None:
    """``rooms.json`` from the batch files and run files; skipped where they are absent.

    The numbers are held to 1e-12 of themselves, not to their bytes: the file
    was written on Windows, and Linux's math library differs in a last digit.
    """
    needed = [f for n in tb.ROOMS for f in _files(n)]
    absent = [f.name for f in needed if not f.is_file()]
    if absent:
        pytest.skip(f"not here: {', '.join(absent)}")
    _assert_close(tb.compute(), json.loads(tb.VALUES.read_text("utf-8")), "rooms")


def _assert_close(got: object, want: object, where: str) -> None:
    """Two JSON values alike: the same keys, lengths and words, and numbers within 1e-12."""
    if isinstance(want, dict):
        assert isinstance(got, dict) and list(got) == list(want), where
        for key in want:
            _assert_close(got[key], want[key], f"{where}.{key}")
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), where
        for n, (one, other) in enumerate(zip(got, want, strict=True)):
            _assert_close(one, other, f"{where}[{n}]")
    elif isinstance(want, float):
        assert got == pytest.approx(want, rel=1e-12, abs=0.0), where
    else:
        assert got == want, where


@pytest.mark.unit
@pytest.mark.parametrize(
    "got",
    [
        {"a": [1.0, 2.0 * (1 + 1e-9)], "b": "x"},
        {"a": [1.0], "b": "x"},
        {"a": [1.0, 2.0], "b": "y"},
        {"a": [1.0, 2.0]},
    ],
    ids=["a number", "a length", "a word", "a key"],
)
def test_a_changed_number_length_word_or_key_is_not_alike(got: dict) -> None:
    want = {"a": [1.0, 2.0], "b": "x"}
    _assert_close({"a": [1.0, 2.0 * (1 + 2e-16)], "b": "x"}, want, "same")
    with pytest.raises(AssertionError):
        _assert_close(got, want, "changed")


def _files(name: str) -> tuple[Path, Path]:
    """A room's records and run file."""
    room = tb.site_data.ROOMS[name]
    return room.records, room.run


@pytest.mark.unit
def test_the_failed_room_holds_every_recorded_point_of_the_designed() -> None:
    """The failed room's points hold every point of the room as designed."""
    cells = []
    for name in ("designed", "failed"):
        config = rb.room_config(rb.load_spec(tb.site_data.ROOMS[name].batch))
        points = rb.record_points(config, Mesh(config)).cells
        cells.append({tuple(c) for c in points.tolist()})
    assert cells[0] < cells[1]

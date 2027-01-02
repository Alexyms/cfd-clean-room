"""Tests of the Phase 7 report's own tables (prompt 127): what one lost sensor costs, the suites.

The lost sensor's table in ``docs/reports/phase7_gate_report.md`` is written from
``docs/reports/probe127/lost_sensor.json``, which is read from the three rooms'
release batches. Here, without the batches, the report is held to the JSON;
where they are at hand the JSON regenerates to the same bytes.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe127"))

import tables127 as tb  # noqa: E402 -- the probe's folder is not a package; path set above


@pytest.fixture(scope="module")
def values() -> dict:
    """The committed numbers."""
    return json.loads(tb.VALUES.read_text(encoding="utf-8"))


@pytest.mark.unit
class TestTheLostSensor:
    """One sensor of four taken away, the other three kept."""

    def test_a_layout_without_each_of_its_sensors_by_hand(self) -> None:
        """Ten releases: place 0 alone sees two, place 2 alone three, both see one more."""
        detected = np.zeros((10, 4), dtype=bool)
        detected[[0, 1, 5], 0] = True
        detected[[2, 3, 4, 5], 2] = True
        detected[9, 3] = True  # a place that is not in the layout
        assert tb.losses(detected, [1, 0, 2]) == {
            "all": pytest.approx(0.6),
            "without": [pytest.approx(0.6), pytest.approx(0.4), pytest.approx(0.3)],
        }

    def test_the_tables_are_the_numbers(self, values: dict) -> None:
        for path, text in tb.outputs(values).items():
            assert path.read_text(encoding="utf-8") == text, path.name

    def test_a_number_changed_is_found(self, values: dict) -> None:
        """Planted: what is left without the first sensor, a tenth of a point up."""
        changed = copy.deepcopy(values)
        changed["rooms"]["designed"]["without"][0] += 0.001
        for path, text in tb.outputs(changed).items():
            assert path.read_text(encoding="utf-8") != text, path.name

    @pytest.mark.parametrize("times", [0, 1, 2])
    def test_a_sensor_must_stand_on_one_usable_place(
        self, monkeypatch: pytest.MonkeyPatch, values: dict, times: int
    ) -> None:
        """The layout's last position listed once is read; listed never or twice, refused."""
        *others, last = values["positions"]
        places = [*others, *[last] * times]
        detected = np.zeros((3, len(places)), dtype=bool)
        rooms = SimpleNamespace(
            usable=np.arange(len(places)),
            position=lambda place: places[place],
            spots=[None] * 3,
            full={name: SimpleNamespace(detected=detected) for name in tb.ROOMS},
        )
        monkeypatch.setattr(tb.t126, "Rooms", lambda: rooms)
        if times == 1:
            assert tb.compute()["positions"] == values["positions"]
            return
        with pytest.raises(ValueError, match="is not one usable place") as refusal:
            tb.compute()
        assert str(last) in str(refusal.value)


@pytest.mark.unit
class TestTheSuites:
    """The counts of the test runs, from their JUnit records."""

    RECORD = (
        "<testsuites><testsuite>"
        '<testcase classname="tests.test_a.TestA" name="test_one"/>'
        '<testcase classname="tests.test_a" name="test_two[a::b]"><failure/></testcase>'
        '<testcase classname="tests.test_a" name="test_three"><skipped/></testcase>'
        '<testcase classname="tests.test_a" name="test_four"><error/></testcase>'
        '<testcase classname="tests.test_a" name="test_five"><error/></testcase>'
        "</testsuite></testsuites>"
    )

    def test_each_outcome_is_counted_as_what_it_is(self, tmp_path: Path) -> None:
        record = tmp_path / "part.xml"
        record.write_text(self.RECORD, encoding="utf-8")
        found = tb.outcomes([record])
        assert tb.tally(list(found.values())) == {
            "tests": 5,
            "passed": 1,
            "failed": 1,
            "errors": 2,
            "skipped": 1,
        }
        with pytest.raises(ValueError, match="in two records"):
            tb.outcomes([record, record])

    def test_a_tiers_names_are_the_records(self, tmp_path: Path) -> None:
        record = tmp_path / "part.xml"
        record.write_text(self.RECORD, encoding="utf-8")
        listed = tmp_path / "linux.tiers"
        listed.write_text(
            "tier unit\ntests/test_a.py::TestA::test_one\n"
            "tests/test_a.py::test_two[a::b]\n\n2 tests collected\n"
            "tier validation\ntests/test_a.py::test_three\n",
            encoding="utf-8",
        )
        found = tb.outcomes([record])
        assert {k: [found[n] for n in v] for k, v in tb.tiers(listed).items()} == {
            "unit": ["passed", "failure"],
            "validation": ["skipped"],
        }


@pytest.mark.unit
class TestAHarnessRow:
    """What the report states of a row, which every run of it must repeat."""

    def written(self, path: Path, *runs: tuple[float, int]) -> Path:
        """A row's runs, each its accuracy's value and its outer iterations."""
        rows = [
            {
                "git_commit": "abc1234",
                "accuracy": {"metric": "error", "value": value, "passed": True},
                "outcome": {"stop_reason": "error_estimate"},
                "work": {"outer_iterations": outer},
                "time": {"wall_seconds": 90.0},
            }
            for value, outer in runs
        ]
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        return path

    def test_runs_that_repeat_are_one_row(self, tmp_path: Path) -> None:
        row = tb.row_of(self.written(tmp_path / "row.jsonl", (0.5, 70), (0.5, 70)))
        assert (row["value"], row["outer"], row["minutes"]) == (0.5, 70, 1.5)

    @pytest.mark.parametrize("second", [(0.25, 70), (0.5, 71)])
    def test_runs_that_differ_are_refused(
        self, tmp_path: Path, second: tuple[float, int]
    ) -> None:
        """In the value alone, or in the iterations alone."""
        path = self.written(tmp_path / "row.jsonl", (0.5, 70), second)
        with pytest.raises(ValueError, match="the row's runs differ") as refusal:
            tb.row_of(path)
        assert str(path) in str(refusal.value) and str(second) in str(refusal.value)


@pytest.mark.integration
def test_the_numbers_are_the_batches(values: dict) -> None:
    """``lost_sensor.json`` from the three full batches; skipped where they are absent."""
    needed = [tb.t126.site_data.ROOMS[name].records for name in tb.ROOMS]
    absent = [path.name for path in needed if not path.is_file()]
    if absent:
        pytest.skip(f"not here: {', '.join(absent)}")
    assert tb.compute() == values

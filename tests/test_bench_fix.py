"""Tests of the hood bench's report (prompt 128): ``docs/reports/bench_fix.md``.

The report's tables are written from three JSON files of ``docs/reports/probe128/``:
the changes' estimates with the raised bench's full runs, the list of spots that
were run, and the shares on releases kept out of the choice. Here the report is
held to the JSON, and the scripts to cases worked by hand; where the local
results are at hand the JSON regenerates to the same bytes.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe128"))

import tables128 as tb  # noqa: E402 -- the probe's folder is not a package; path set above

from src.config import SimConfig  # noqa: E402 -- follows the probe's path
from src.mesh import SOLID, Mesh  # noqa: E402 -- follows the probe's path

bench, listed, ho = tb.bench, tb.listed, tb.ho


@pytest.fixture(scope="module")
def values() -> dict:
    """The committed numbers of the changes and of the full runs."""
    return json.loads(tb.VALUES.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def held() -> dict:
    """The committed shares on releases kept out of the choice."""
    return json.loads(ho.VALUES.read_text(encoding="utf-8"))


@pytest.mark.unit
class TestTheReport:
    """The committed report and its numbers."""

    def test_the_tables_are_the_numbers(self, values: dict, held: dict) -> None:
        text = tb.REPORT.read_text(encoding="utf-8")
        assert tb.t124.with_tables(text, tb.render(values, held)) == text

    @pytest.mark.parametrize("what", ["estimate", "full run", "held out"])
    def test_a_number_changed_is_found(
        self, values: dict, held: dict, what: str
    ) -> None:
        """Planted: one spot never clean, one run a second longer, one share 0.1 point up."""
        values, held = copy.deepcopy(values), copy.deepcopy(held)
        if what == "estimate":
            values["changes"]["raised_20"]["after"]["never"] += 1
        elif what == "full run":
            values["full"][0]["full_after"] = 1.0 + (
                values["full"][0]["full_after"] or 0
            )
        else:
            held["held_out"]["4"]["failed"]["planned"]["mean"] += 0.001
        text = tb.REPORT.read_text(encoding="utf-8")
        assert tb.t124.with_tables(text, tb.render(values, held)) != text

    def test_every_flow_stopped_by_the_rule(self, values: dict) -> None:
        for name, change in values["changes"].items():
            if name != "designed":
                assert change["stop_reason"] == "error_estimate_and_continuity", name

    def test_every_listed_spot_was_run_and_no_other(self, values: dict) -> None:
        spots = json.loads(listed.VALUES.read_text(encoding="utf-8"))["spots"]
        assert [s["name"] for s in values["full"]] == [s["name"] for s in spots]
        assert all(s["groups"] for s in values["full"])


@pytest.mark.unit
class TestTheRooms:
    """Each changed room is the room as designed with its one change."""

    @pytest.fixture(scope="class")
    def spec(self) -> object:
        return bench.qe.load_states(bench.rs.STATES)

    def test_each_room_differs_in_its_change_alone(self, spec: object) -> None:
        base = yaml.safe_load(spec.base.read_text(encoding="utf-8"))
        for name, change in bench.load_changes().items():
            room = bench.room_document(change, spec)
            (was,) = [o for o in base["obstacles"] if o["name"] == bench.BENCH]
            (now,) = [o for o in room["obstacles"] if o["name"] == bench.BENCH]
            assert {k: v for k, v in now.items() if was[k] != v} == change.bench, name
            added = set(room["boundaries"]) - set(base["boundaries"])
            assert added == ({bench.VENT} if change.vent else set()), name
            now.update(was)
            # No velocity of its own: the returns share the flow, so it balances.
            vent = {"type": "fixed_flow_outlet", "location": "bottom", **change.vent}
            assert room["boundaries"].pop(bench.VENT, vent) == vent, name
            assert room == base, name

    def test_the_committed_room_is_the_tested_change(self, spec: object) -> None:
        """The file the full runs read."""
        change = bench.load_changes()[bench.TESTED]
        written = yaml.safe_load(bench.ROOM.read_text(encoding="utf-8"))
        assert written == bench.room_document(change, spec)

    def test_a_change_to_an_edge_the_bench_lacks_is_refused(self, spec: object) -> None:
        with pytest.raises(ValueError, match="the bench has no"):
            bench.room_document(bench.Change("a", "a", {"top": 1.0}, {}), spec)

    @pytest.mark.parametrize(
        "entry", [{}, {"bench": {"y_start": 0.1}, "vent": {"x_start": 7.7}}]
    )
    def test_a_change_is_one_thing(self, tmp_path: Path, entry: dict) -> None:
        path = tmp_path / "changes.yaml"
        path.write_text(
            yaml.safe_dump({"changes": {"a": {"words": "a", **entry}}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="one of the bench and a vent"):
            bench.load_changes(path)

    def test_a_spot_the_moved_bench_meets_is_covered(self, spec: object) -> None:
        """On the designed bench's top, whole or over its edge: in the raised one. In the gap: free."""
        change = bench.load_changes()[bench.TESTED]
        boxes = np.array(
            [[6.5, 6.6, 0.9, 1.0], [6.3, 6.5, 0.9, 1.0], [7.7, 7.8, 0.3, 0.4]]
        )
        raised = Mesh(SimConfig.from_dict(bench.room_document(change, spec)))
        assert bench.covered_spots(boxes, raised).tolist() == [True, True, False]
        designed = Mesh(SimConfig(spec.base))
        assert not bench.covered_spots(boxes, designed).any()
        assert (designed.cell_type == SOLID).sum() == (raised.cell_type == SOLID).sum()


@pytest.mark.unit
class TestTheList:
    """Why a spot is run."""

    @pytest.mark.parametrize(
        ("times", "why"),
        [
            ((120.0, 100.0, 120.0), []),
            ((120.5, 100.0, 120.0), [listed.WAS_LATE]),
            ((math.inf, 100.0, 50.0), [listed.WAS_LATE]),
            ((50.0, 110.0, 120.5), [listed.MADE_LATE]),
            ((50.0, 40.0, 60.0), []),
            ((50.0, 40.0, 60.5), [listed.MADE_SLOWER]),
            ((50.0, 40.0, math.inf), [listed.MADE_LATE, listed.MADE_SLOWER]),
            ((math.inf, math.inf, math.inf), [listed.WAS_LATE, listed.MADE_LATE]),
        ],
    )
    def test_a_designed_spots_reasons(
        self, times: tuple[float, float, float], why: list[str]
    ) -> None:
        assert listed.reasons(True, *times, 0.5) == why

    def test_a_new_spot_is_under_the_bench_or_on_it(self) -> None:
        nan = math.nan
        assert listed.reasons(False, nan, nan, 30.0, 0.0) == [listed.UNDER]
        assert listed.reasons(False, nan, nan, 30.0, 1.1) == [listed.ON_TOP]


@pytest.mark.unit
class TestTheFullRuns:
    """A run's clean time, the estimate's calls and the predictions."""

    def spot(self, *reasons: str, before: float | None = 50.0) -> dict:
        return {"reasons": list(reasons), "full_before": before}

    @pytest.mark.parametrize(
        ("reasons", "before", "full", "right"),
        [
            ((listed.WAS_LATE,), 130.0, 20.0, None),
            ((listed.MADE_LATE,), 50.0, 121.0, True),
            ((listed.MADE_LATE,), 50.0, 120.0, False),
            ((listed.MADE_SLOWER,), 50.0, 71.0, True),
            ((listed.MADE_SLOWER,), 50.0, 70.0, False),
            ((listed.MADE_LATE, listed.MADE_SLOWER), 110.0, 125.0, False),
            ((listed.MADE_LATE, listed.MADE_SLOWER), 80.0, 125.0, True),
        ],
    )
    def test_a_call_is_right_when_the_runs_show_all_of_it(
        self, reasons: tuple[str, ...], before: float, full: float, right: bool | None
    ) -> None:
        assert tb.called_right(self.spot(*reasons, before=before), full) is right

    def test_clean_is_shown_only_when_it_held(self) -> None:
        """At one unit's own size, and for the whole hold before the run's end."""
        sizes = np.array([0.5, 1.0, 2.0])
        since = np.array([10.0, 40.0, 90.0])
        ended = SimpleNamespace(room_clean_since=since, run_end=100.0)
        assert tb.shown_clean(ended, sizes, 60.0) == 40.0
        assert tb.shown_clean(ended, sizes, 60.5) == math.inf

    def test_each_prediction_is_read_from_the_runs(self) -> None:
        """Six made-up spots, every quantity worked by hand."""
        made = [
            # name, x, y, groups, full before, full after, estimate after, call
            ("gap", 7.7, 0.2, ["a"], None, 70.0, 75.0, None),
            ("stuck", 7.7, 0.4, ["a"], None, None, 90.0, None),
            ("top", 0.2, 2.6, ["a", "b"], 250.0, 240.0, 230.0, True),
            ("over", 6.6, 1.2, ["b"], 40.0, 75.0, 72.0, False),
            ("under", 6.6, 0.0, ["c"], None, 33.0, 40.0, None),
            ("on top", 7.4, 1.1, ["d"], None, None, 130.0, None),
        ]
        keys = ("name", "x", "y", "groups", "full_before", "full_after")
        full = [
            {
                **dict(zip(keys, row[:6], strict=True)),
                "estimate_after": row[6],
                "called_right": row[7],
                "designed": row[0] not in ("under", "on top"),
            }
            for row in made
        ]
        found = {k: v for k, (v, _) in tb.measured_full(full).items()}
        assert found == {
            "F1": 1,
            "F2": math.inf,
            "F3": 1,
            "F4": 1,
            "F5": 33.0,
            "F6": 35.0,
            "F7": math.inf,
        }

    def test_the_spots_left_out_are_the_ones_not_run(self) -> None:
        """The slowest and the largest loss are of two different spots, neither of them run."""
        estimates = [
            {"x": 0.0, "y": 0.0, "before": 100.0, "after": 300.0},
            {"x": 0.2, "y": 0.0, "before": 90.0, "after": 95.0},
            {"x": 0.0, "y": 0.2, "before": 30.0, "after": 45.0},
            {"x": 6.6, "y": 0.0, "before": None, "after": 33.0},
        ]
        found = tb.unrun(estimates, {(0.0, 0.0), (6.6, 0.0)})
        assert found == {"spots": 2, "slowest": 95.0, "largest_loss": 15.0}

    @pytest.mark.parametrize(
        ("value", "reach", "said"),
        [
            (-1.5, "-1.5 to +1.5", "holds"),
            (-1.51, "-1.5 to +1.5", "MISSES"),
            (63.0, "59.0 to 63.0%", "holds"),
            (63.04, "59.0 to 63.0%", "MISSES"),
            (100.0, "60 to 100 s", "holds"),
            (math.inf, "60 to 100 s", "MISSES"),
        ],
    )
    def test_a_range_is_held_to_its_ends(
        self, value: float, reach: str, said: str
    ) -> None:
        assert tb.verdict(value, reach) == said

    def test_every_prediction_is_scored_once(self, values: dict, held: dict) -> None:
        rows = tb.full_prediction_rows(values["full"])
        assert [r[0] for r in rows] == [f"F{n}" for n in range(1, 8)]
        rows = tb.held_out_prediction_rows(held)
        numbers = [f"H{n}" for n in range(1, 13)] + [f"D{n}" for n in range(1, 5)]
        assert [r[0] for r in rows] == numbers


@pytest.mark.unit
class TestTheSharesKeptOut:
    """A layout is scored on the part of the spots its choice did not see."""

    def test_the_parts_split_the_spots(self) -> None:
        parts = ho.parts(407)
        assert len(parts) == 100
        for start in range(0, 100, 5):
            fold = np.concatenate(parts[start : start + 5])
            assert np.sort(fold).tolist() == list(range(407))

    def test_a_layout_scored_on_its_own_training_spots_is_caught(self) -> None:
        """Every place sees one spot of its own, so a choice sees none of what was kept out.

        Scored on the spots it was chosen on, two places would see two of 16.
        """
        own = np.eye(20, dtype=bool)
        parts = [np.arange(n, n + 4) for n in range(0, 20, 4)]
        out = ho.score([own, own], own, {"room": own}, (2,), parts)["2"]["room"]
        for layout in ho.LAYOUTS:
            assert (out[layout]["lowest"], out[layout]["highest"]) == (0.0, 0.0)

    def test_each_layout_is_chosen_on_its_own_states(self) -> None:
        """One place sees all of normal running, another all after a failure; the room has failed."""
        normal, failed = np.zeros((2, 10, 3), dtype=bool)
        normal[:, 0], normal[:6, 1] = True, True
        failed[:, 1] = True
        parts = [np.arange(5), np.arange(5, 10)]
        rooms = {"normal": normal, "failed": failed}
        out = ho.score([normal, failed], normal, rooms, (1,), parts)["1"]
        assert out["failed"]["planned"]["mean"] == 1.0
        assert out["failed"]["normal"]["mean"] == 0.0
        assert out["failed"]["planned_ahead"] == 2
        assert out["normal"]["normal"]["mean"] == 1.0
        # Of the parts kept out, place 1 sees all five of one and one of the other.
        assert out["normal"]["planned"]["mean"] == pytest.approx(0.6)
        assert out["normal"]["gain"]["mean"] == pytest.approx(-0.4)


@pytest.mark.integration
def test_the_numbers_are_the_results(values: dict) -> None:
    """``bench_fix.json`` from the local estimates and records; skipped where absent."""
    needed = [
        bench.OUT / "estimate_raised_20.h5",
        tb.FULL / "records",
        bench.rs.OUT,
        listed.DESIGNED_RECORDS,
    ]
    absent = [p.name for p in needed if not p.exists()]
    if absent:
        pytest.skip(f"not here: {', '.join(absent)}")
    assert tb.compute() == values

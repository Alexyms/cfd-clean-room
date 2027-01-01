"""Tests of the planned failures' report (prompt 126, section 4): ``docs/reports/planned_failures.md``.

The report's tables are written from ``states.json``, which is computed from
the room states' estimates and the three full batches. Here, without those
files, the report is held to the JSON, the gate's readings to its limits, and
the scored ranges to the predictions as committed. Where the files are at hand
the JSON regenerates to the same bytes.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "docs" / "reports" / "probe126"
sys.path.insert(0, str(PROBE))

import tables126 as tb  # noqa: E402 -- the probe's folder is not a package; path set above

from src import quick_estimate as qe  # noqa: E402 -- follows the probe's path

LIMITS = [f.name for f in dataclasses.fields(qe.GateReading)]


@pytest.fixture(scope="module")
def values() -> dict:
    """The committed numbers."""
    return json.loads(tb.VALUES.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def spec() -> qe.StatesSpec:
    """The committed list of room states."""
    return qe.load_states(tb.rs.STATES)


def reading(values: dict, name: str) -> qe.GateReading:
    """One room's gate readings, from the numbers."""
    return qe.GateReading(**{key: values["gate"][name][key] for key in LIMITS})


@pytest.mark.unit
class TestTheReport:
    """The committed report and its numbers."""

    def test_the_tables_are_the_numbers(self, values: dict) -> None:
        text = tb.REPORT.read_text(encoding="utf-8")
        assert tb.t124.with_tables(text, tb.render(values)) == text

    @pytest.mark.parametrize("kind", ["states", "full"])
    def test_a_number_changed_is_found(self, values: dict, kind: str) -> None:
        """Planted: one share a tenth of a point up."""
        changed = copy.deepcopy(values)
        name = "normal" if kind == "states" else "designed"
        shares = changed[kind][name]
        (shares["shares"] if kind == "states" else shares)["4"]["chosen"] += 0.001
        text = tb.REPORT.read_text(encoding="utf-8")
        assert tb.t124.with_tables(text, tb.render(changed)) != text

    def test_every_share_that_is_an_estimate_says_so(self, values: dict) -> None:
        """REQ-D09: only the full batches' table holds shares that are not estimates."""
        tables = tb.render(values)
        for name, text in tables.items():
            head = text.splitlines()[0].lower()
            if name in ("layouts", "unanswered"):  # they hold no share
                assert "%" not in text
            elif name == "full":
                assert "full batch" in head and "estimate" not in text
            else:
                assert "estimate" in text.lower(), name
            if name.startswith(("planned", "held back", "left out", "weights")):
                assert "(shares are estimates)" in head, name

    def test_every_state_is_answered_or_named(
        self, values: dict, spec: qe.StatesSpec
    ) -> None:
        """Each state listed has the three layouts' shares or, its flow unsettled, none."""
        answered, unanswered = values["states"], values["unanswered"]
        assert sorted([*answered, *unanswered]) == sorted(s.name for s in spec.states)
        assert all("shares" not in state for state in unanswered.values())
        for state in spec.group(qe.PLANNED):
            assert state.name in answered
        text = tb.render(values)["unanswered"]
        for state in unanswered.values():
            assert state["outer"] >= 15000
            (row,) = [r for r in text.splitlines() if state["words"] in r]
            assert row.rstrip(" |").endswith("no answer")

    def test_the_chosen_layout_leads_over_the_planned_states(
        self, values: dict, spec: qe.StatesSpec
    ) -> None:
        """Its mean share is the planned states' own mean, no less than the normal layout's."""
        planned = [values["states"][s.name] for s in spec.group(qe.PLANNED)]
        for count in ("4", "8"):
            chosen = np.mean([s["shares"][count]["chosen"] for s in planned])
            normal = np.mean([s["shares"][count]["normal"] for s in planned])
            assert values["layouts"][count]["chosen"]["mean"] == pytest.approx(chosen)
            assert chosen >= normal

    def test_the_search_for_two_is_the_best_of_every_pair(self, values: dict) -> None:
        assert values["pair"]["search"] == pytest.approx(values["pair"]["every_pair"])

    def test_the_predictions_are_the_held_back_states(
        self, spec: qe.StatesSpec
    ) -> None:
        """Two for each, none for a state the layout was chosen on."""
        told = [(state, layout) for _, state, layout, _ in tb.predictions()]
        held = [s.words for s in spec.group(qe.HELD_BACK)]
        assert sorted(told) == sorted(
            (w, k) for w in held for k in ("chosen", "normal")
        )


@pytest.mark.unit
class TestTheGateOnRecord:
    """Section 0: the estimate against the three full batches, and the planted coarse grid."""

    @pytest.mark.parametrize("room", list(tb.ROOMS))
    def test_the_gate_holds(self, values: dict, spec: qe.StatesSpec, room: str) -> None:
        assert reading(values, room).fails(spec.gate) == []

    def test_the_coarse_grid_fails_it(self, values: dict, spec: qe.StatesSpec) -> None:
        """Planted: the same estimate on 160x60; the layouts' shares give it away."""
        fails = reading(values, tb.rs.COARSE).fails(spec.gate)
        assert "share_mean" in fails and "share_sd" in fails

    def test_the_chosen_four_cost_little_in_normal_running(self, values: dict) -> None:
        """The prompt's stop: no more than 4 points below the normal layout, full batch."""
        shares = values["full"]["designed"]["4"]
        assert shares["normal"] - shares["chosen"] <= 0.04


@pytest.mark.unit
class TestTheTables:
    """What the script does with numbers it is given."""

    HEAD = "| # | State | Layout | Predicted | Range |\n|---|---|---|---|---|\n"

    def written(self, path: Path, *rows: str) -> Path:
        path.write_text(self.HEAD + "\n".join(rows) + "\n", encoding="utf-8")
        return path

    def test_a_prediction_is_scored_against_its_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = self.written(
            tmp_path / "p.md",
            "| P1 | A | Chosen over the planned states | 40% | 35 to 45% |",
            "| P2 | A | Chosen for normal running | 30% | 25 to 35% |",
            "| P3 | B | Chosen over the planned states | 40% | 35 to 45% |",
        )
        found = tb.predictions(path)
        assert found[0] == ("P1", "A", "chosen", [0.40, 0.35, 0.45])
        monkeypatch.setattr(tb, "predictions", lambda: found)
        values = {
            "states": {
                "a": {"words": "A", "shares": {"4": {"chosen": 0.45, "normal": 0.351}}}
            },
            "unanswered": {"b": {"words": "B"}},
        }
        verdicts = [
            row.split("|")[-2].strip()
            for row in tb.prediction_table(values, "4").splitlines()[2:]
        ]
        assert verdicts == ["holds", "MISSES", "not scored"]

    @pytest.mark.parametrize(
        ("row", "words"),
        [
            ("| P1 | A | The best | 40% | 35 to 45% |", "predicts 'The best'"),
            (
                "| P1 | A | Chosen for normal running | 40% | 45 to 50% |",
                "not a centre and its range",
            ),
        ],
    )
    def test_a_row_it_cannot_score_is_refused(
        self, tmp_path: Path, row: str, words: str
    ) -> None:
        with pytest.raises(ValueError, match=re.escape(words)):
            tb.predictions(self.written(tmp_path / "p.md", row))

    def test_a_flow_continued_later_has_no_whole_time(self, values: dict) -> None:
        """Its time to the cap was an earlier call's and is not known; the table says so."""
        flow = SimpleNamespace(flow_seconds=120.0)
        assert tb.flow_seconds(flow, None) == 120.0
        assert tb.flow_seconds(flow, {"seconds": 30.0}) == 150.0
        assert tb.flow_seconds(flow, {"seconds": None}) is None
        changed = copy.deepcopy(values)
        changed["states"]["normal"]["flow_seconds"] = None
        (row,) = [
            line
            for line in tb.render(changed)["times"].splitlines()
            if line.startswith(f"| {values['states']['normal']['words']} |")
        ]
        assert row.split("|")[3].strip() == "not timed"

    def test_the_best_pair_by_hand(self) -> None:
        """Places 0 and 2 see three of four in one state and all in the other."""
        first = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=bool)
        second = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 1], [0, 0, 1]], dtype=bool)
        assert tb.best_pair([first, second]) == pytest.approx((0.75 + 1.0) / 2)


@pytest.mark.integration
def test_the_numbers_are_the_records(spec: qe.StatesSpec, values: dict) -> None:
    """``states.json`` from the estimates and the full batches; skipped where they are absent."""
    names = [*values["states"], tb.rs.FAILED, tb.rs.COARSE]
    needed = [tb.rs.record_path(tb.rs.OUT, name) for name in names]
    needed += [tb.site_data.ROOMS[name].records for name in tb.ROOMS]
    absent = [path.name for path in needed if not path.is_file()]
    if absent:
        pytest.skip(f"not here: {', '.join(absent)}")
    assert json.dumps(tb.compute(), indent=1) + "\n" == tb.VALUES.read_text("utf-8")

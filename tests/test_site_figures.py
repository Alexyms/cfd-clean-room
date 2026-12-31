"""Tests of the website's figures (prompt 123, section 4): ``scripts/site_figures.py``.

The committed JSON is checked against the values the strategy chat computed
apart, in Node from the page's own data, and against itself: the shares again
from the lists of spots, the limits against the rule's readings. The parts
that sum up a draw or a trace are checked on small records whose answers are
counted by hand here. Where the records and the run file are at hand, the
file regenerates to the same bytes.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import site_figures as sf  # noqa: E402 -- scripts/ is not a package; path set above

from src import decision_reference as dr  # noqa: E402 -- follows the scripts path
from src import release_batch as rb  # noqa: E402 -- follows the scripts path
from src.mesh import Mesh  # noqa: E402 -- follows the scripts path
from src.solver_staggered import ConvergenceRecord  # noqa: E402

FIGURES = ROOT / "docs" / "reports" / "probe123" / "site_figures.json"
TABLES = ROOT / "docs" / "reports" / "probe122" / "tables122.md"
RECORDS = Path(os.environ.get("CFD_DECISION_RECORDS", sf.RECORDS))
LEVELS = np.geomspace(1.0, 1000.0, 13)
FLOOR = 10.0


@pytest.fixture(scope="module")
def figures() -> dict:
    """The committed figures."""
    return json.loads(FIGURES.read_text(encoding="utf-8"))


def records_of(hits: np.ndarray) -> dr.ReleaseRecords:
    """Records in which point p detects spot s, at 5 s at every level, where HITS[s, p]."""
    spots, points = hits.shape
    first = np.where(hits, 5.0, np.inf)
    return dr.ReleaseRecords(
        levels=LEVELS,
        first_reach=np.repeat(first[:, :, None], LEVELS.size, axis=2),
        peak=np.where(hits, 10.0 * LEVELS[-1], 0.0),
        peak_time=np.where(hits, 6.0, np.inf),
        room_last_above=np.full((spots, LEVELS.size), -np.inf),
        room_peak=np.zeros(spots),
        room_peak_time=np.full(spots, -np.inf),
        run_end=np.full(spots, 600.0),
        spot_centre=np.stack([np.arange(spots) * 0.5, np.zeros(spots)], axis=1),
        point_configured=np.zeros(points, dtype=bool),
        class_limit=3520.0,
        hold=60.0,
        default_floor=FLOOR,
        tolerance=10.0,
        size_range=(0.1, 10.0),
        point_centre=np.stack([np.arange(points) * 1.0, np.ones(points)], axis=1),
        point_usable=np.ones(points, dtype=bool),
    )


def written(path: Path, batch: Path, **changed: str) -> Path:
    """A batch file of ``batch``'s room: every recorded point, one spot, nothing detected."""
    spec = rb.load_spec(batch)
    config = rb.room_config(spec)
    cells = rb.record_points(config, Mesh(config)).cells
    attrs = {
        "batch_sha256": spec.sha256,
        "base_sha256": rb.file_sha256(spec.base),
        **changed,
    }
    with h5py.File(path, "w") as handle:
        handle["point_cell"] = cells
        handle.attrs.update(attrs)
    return path


def greedy_by_hand(hits: np.ndarray, spots: np.ndarray, count: int) -> list[int]:
    """The points chosen one at a time for the most new spots of SPOTS, first on a tie."""
    chosen: list[int] = []
    seen: set[int] = set()
    for _ in range(count):
        gains = [
            -1
            if p in chosen
            else sum(bool(hits[s, p]) and int(s) not in seen for s in spots)
            for p in range(hits.shape[1])
        ]
        best = gains.index(max(gains))
        chosen.append(best)
        seen |= {int(s) for s in spots if hits[s, best]}
    return chosen


@pytest.mark.unit
class TestTheReaderOfARoom:
    """``room_records``: the batch file, its room and the rules it is judged by (prompt 124)."""

    FAILED = sf.BATCH.with_name("release_batch_vents_failed.yaml")
    DESIGNED = sf.BATCH.with_name("release_batch_vents.yaml")

    @pytest.fixture
    def records(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The records of whichever file is read: its own points, no answer in them."""

        def read(path: Path) -> dr.ReleaseRecords:
            with h5py.File(path, "r") as handle:
                cells = handle["point_cell"][()]
            made = records_of(np.zeros((1, len(cells)), dtype=bool))
            mesh = Mesh(rb.room_config(rb.load_spec(self.DESIGNED)))
            centre = np.stack([mesh.xc[cells[:, 1]], mesh.yc[cells[:, 0]]], axis=1)
            configured = np.arange(len(cells)) >= len(cells) - 4
            return dataclasses.replace(
                made, point_centre=centre, point_configured=configured
            )

        monkeypatch.setattr(sf.dr, "read_records", read)

    @pytest.mark.parametrize("name", ["batch_sha256", "base_sha256"])
    def test_a_file_made_under_another_configuration_is_refused(
        self, tmp_path: Path, name: str
    ) -> None:
        path = written(tmp_path / "r.h5", self.FAILED, **{name: "0" * 64})
        with pytest.raises(ValueError, match=f"not made under .*: {name} differs"):
            sf.room_records(path, self.FAILED)

    def test_the_failed_room_is_judged_with_the_designed_rooms_places(
        self, tmp_path: Path, records: None
    ) -> None:
        """The same cells usable in both rooms, and none that the designed room lacks."""
        failed = written(tmp_path / "f.h5", self.FAILED)
        designed = written(tmp_path / "d.h5", self.DESIGNED)
        own = sf.room_records(designed, self.DESIGNED)
        judged = sf.room_records(failed, self.FAILED, self.DESIGNED)
        alone = sf.room_records(failed, self.FAILED)

        def usable(room: sf.RoomRecords) -> set[tuple[int, int]]:
            return {tuple(c) for c in room.cells[room.records.point_usable].tolist()}

        assert usable(judged) == usable(own) != usable(alone)
        # The points the failed room alone has are named, not dropped in silence.
        there = {tuple(c) for c in own.cells.tolist()}
        lacking = [tuple(c) not in there for c in judged.cells.tolist()]
        assert judged.left_out[sf.NOT_A_CANDIDATE].tolist() == lacking
        assert 0 < sum(lacking) == len(judged.cells) - len(own.cells)
        assert sf.NOT_A_CANDIDATE not in own.left_out


@pytest.mark.unit
class TestCarried:
    """``carried``: a layout from one room's records to another's, by position (prompt 126)."""

    @staticmethod
    def room(
        centres: list[tuple[float, float]], configured: list[bool]
    ) -> dr.ReleaseRecords:
        """Records of points at CENTRES, some of them the room's own sensors."""
        made = records_of(np.zeros((1, len(centres)), dtype=bool))
        return dataclasses.replace(
            made,
            point_centre=np.array(centres),
            point_configured=np.array(configured),
        )

    def test_two_points_at_one_place_keep_their_kind(self) -> None:
        """A candidate that shares a sensor's cell is carried as the candidate (review 124, S2)."""
        source = self.room([(2.0, 1.0), (3.0, 1.0), (2.0, 1.0)], [False, False, True])
        target = self.room(
            [(1.0, 1.0), (3.0, 1.0), (2.0, 1.0), (2.0, 1.0)],
            [False, False, False, True],
        )
        assert sf.carried(source, target, [0, 1]) == [2, 1]
        assert sf.carried(source, target, [2, 0]) == [3, 2]

    def test_a_place_the_other_room_lacks_or_holds_twice_is_refused(self) -> None:
        source = self.room([(2.0, 1.0)], [False])
        for centres in ([(2.0, 1.5)], [(2.0, 1.0), (2.0, 1.0)]):
            target = self.room(centres, [False] * len(centres))
            with pytest.raises(ValueError, match="in the other room's records"):
                sf.carried(source, target, [0])

    def test_records_without_positions_are_refused(self) -> None:
        source = self.room([(2.0, 1.0)], [False])
        bare = dataclasses.replace(source, point_centre=None)
        with pytest.raises(ValueError, match="by position"):
            sf.carried(source, bare, [0])


@pytest.mark.unit
class TestTheParts:
    def test_the_held_out_share_is_on_spots_not_chosen_on(self) -> None:
        """Every fold of table T4b's draw by hand, for three layout sizes.

        Defects caught: the share scored on the training spots, and the
        search shown every spot.
        """
        rng = np.random.default_rng(3)
        hits = rng.random((40, 9)) < 0.25
        got = sf.held_out(records_of(hits), (1, 2, 4), FLOOR)
        draw = np.random.default_rng(122)
        shares: dict[int, list[float]] = {1: [], 2: [], 4: []}
        for _ in range(20):
            for fold in np.array_split(draw.permutation(40), 5):
                rest = np.setdiff1d(np.arange(40), fold)
                chosen = greedy_by_hand(hits, rest, 4)
                for count, values in shares.items():
                    values.append(hits[fold][:, chosen[:count]].any(axis=1).mean())
        for row, (count, values) in zip(got, shares.items(), strict=True):
            assert row["sensors"] == count
            assert row["mean"] == pytest.approx(np.mean(values), rel=1e-12)
            assert row["sd"] == pytest.approx(np.std(values, ddof=1), rel=1e-12)
            assert (row["lowest"], row["highest"]) == pytest.approx(
                (min(values), max(values)), rel=1e-12
            )
            assert row["in_training"] > row["mean"]

    def test_the_tracing_counts(self) -> None:
        """One sensor alone, both, neither: counted by the sensors that detect each spot.

        Every detection comes at the same delay, so the spots that match a
        release are those the same sensors detect.
        """
        hits = np.zeros((12, 3), dtype=bool)
        hits[0:3, 0] = True  # sensor 0 alone: 3 spots
        hits[3:8, 1] = True  # sensor 1 alone: 5
        hits[8:10, :2] = True  # both: 2
        hits[10, 2] = True  # a point outside the layout; spot 11 unseen by all
        got = sf.tracing(records_of(hits), (0, 1), FLOOR)
        assert got["sensors"] == 2
        assert got["detections"] == 10
        assert got["one_sensor_alone"] == 8
        assert got["matching_median"] == np.median([3] * 3 + [5] * 5 + [2] * 2)
        assert got["spread_median"] == np.median([1.0] * 3 + [2.0] * 5 + [0.5] * 2)

    def test_the_traced_size_is_the_ladders_nearest_one_unit(self) -> None:
        """At floor 10 the ladder 10^(k/4) serves 10^(1 - k/4) units: one unit is on it.

        At floor 12 the sizes are 12 / 10^(k/4), and 1.2 is nearer one than
        0.675. Defect caught: the size of the default release written down.
        """
        records = records_of(np.ones((2, 2), dtype=bool))
        assert sf.traced_size(records, 10.0) == (4, pytest.approx(1.0))
        assert sf.traced_size(records, 12.0) == (4, pytest.approx(1.2))

    def test_the_example_is_the_spot_named(self, monkeypatch: object) -> None:
        """The release at EXAMPLE and no other; refused where there is none or none detects it."""
        hits = np.zeros((6, 2), dtype=bool)
        hits[1:4, 1] = True
        records = records_of(hits)
        monkeypatch.setattr(sf, "EXAMPLE", (1.0, 0.0))
        got = sf.example(records, (0, 1), FLOOR)
        assert (got["spot"], got["x"], got["y"]) == (2, 1.0, 0.0)
        assert got["detections"] == [{"sensor": 2, "seconds": 5.0}]
        assert got["matching"] == [1, 2, 3]
        assert got["spread"] == 1.0
        # A delay of 5 s, read to the tolerance's 10 s, and none after it.
        assert got["released_before_first_detection"] == [0.0, 15.0]
        assert got["true_spot_kept"]
        monkeypatch.setattr(sf, "EXAMPLE", (1.2, 0.0))
        with pytest.raises(ValueError, match="no release spot"):
            sf.example(records, (0, 1), FLOOR)
        monkeypatch.setattr(sf, "EXAMPLE", (0.0, 0.0))
        with pytest.raises(ValueError, match="does not detect"):
            sf.example(records, (0, 1), FLOOR)

    def test_the_stop_is_read_as_the_rule_compares_it(self) -> None:
        """Each reading beside its own limit; the summed one over the through-flow."""
        config = rb.room_config(rb.load_spec(sf.BATCH))
        record = ConvergenceRecord(
            residual_history=(0.123456789, 2.0e-12),
            velocity_steps=(1.0,) * 100,
            viscosity_steps=(1.0,) * 100,
            stopping_rule="error_estimate",
            rule_version=6,
            readings={
                "estimate": 1.0e-7,
                "viscosity_estimate": 2.0e-7,
                "worst": 3.0e-14,
                "absolute_sum": 3.78e-12,
                "signed_sum": -4.0e-15,
            },
        )
        got = sf.convergence(record, "stopped", config)
        assert got["residual"] == [0.123457, 2.0e-12]
        assert got["outer_iterations"] == 2
        assert (got["stop"], got["rule_version"]) == ("stopped", 6)
        assert [row["value"] for row in got["read_at_stop"]] == pytest.approx(
            # The through-flow: 1.2 kg/m3 at 0.45 m/s through 7 m of supply.
            [1.0e-7, 2.0e-7, 1.0e-12, 3.0e-14, 4.0e-15],
            rel=1e-9,
        )
        assert [row["limit"] for row in got["read_at_stop"]] == [
            config.iteration_error_tol
        ] * 3 + [config.mass_imbalance_tol] * 2

    def test_the_check_refuses_a_file_that_differs(
        self, tmp_path: Path, monkeypatch: object, capsys: object
    ) -> None:
        """Written, current; one digit changed, or absent: exit 1."""
        monkeypatch.setattr(sf, "build", lambda records, run: '{"a": 1}\n')
        out = tmp_path / "figures.json"
        argv = ["--out", str(out)]
        assert sf.main([*argv, "--check"]) == 1
        assert sf.main(argv) == 0
        assert sf.main([*argv, "--check"]) == 0
        out.write_text('{"a": 2}\n', encoding="utf-8")
        assert sf.main([*argv, "--check"]) == 1
        assert "is not what" in capsys.readouterr().err


@pytest.mark.integration
class TestTheCommittedFigures:
    def test_the_values_computed_apart(self, figures: dict) -> None:
        """Section 4's list, from Node on the page's own data, to its rounding."""
        shares = figures["coverage"]["in_sample"]
        assert [f"{100 * shares[n - 1]:.1f}" for n in (4, 8, 12)] == [
            "46.9",
            "65.9",
            "73.0",
        ]
        assert len(shares) == 16
        assert shares[11:] == [shares[11]] * 5  # no gain after 12
        assert shares[10] < shares[11]
        rows = figures["tracing"]
        assert [r["sensors"] for r in rows] == [4, 8, 12]
        assert [(r["one_sensor_alone"], r["detections"]) for r in rows] == [
            (197, 197),
            (249, 276),
            (243, 307),
        ]
        assert [r["matching_median"] for r in rows] == [59, 47, 22]
        example = figures["example"]
        assert (round(example["x"], 2), round(example["y"], 2)) == (3.05, 1.65)
        assert len(example["matching"]) == 59
        # The page's demonstration is of the recorded size nearest one unit.
        assert figures["release_units"] == 1.0
        assert f"{figures['traced_release_units']:.4f}" == "0.9424"
        assert f"{example['spread']:.2f}" == "2.97"

    def test_the_round_3_tables(self, figures: dict) -> None:
        """The held-out share, the original four's and the clean times as tables122.md prints them."""
        text = TABLES.read_text(encoding="utf-8")
        (row,) = re.findall(
            r"^\| this round's records \| 46\.9% \| (.*?) \| (.*?) \|", text, re.M
        )
        four = figures["held_out"][0]
        assert row == (
            f"{100 * four['mean']:.1f}% (sd {100 * four['sd']:.1f}%; "
            f"{100 * four['lowest']:.1f}% to {100 * four['highest']:.1f}%)",
            f"{100 * four['in_training']:.1f}%",
        )
        assert [r["sensors"] for r in figures["held_out"]] == [4, 8, 12]
        assert f"{100 * figures['coverage']['original']:.1f}" == "20.4"
        clean = figures["clean"]
        assert f"{clean['median']:.1f}, {clean['nine_in_ten']:.1f}" == "42.7, 224.4"
        assert clean["unfinished"] == 16

    def test_the_lists_of_spots_give_the_shares(self, figures: dict) -> None:
        """Every share again, as a count of the spots listed."""
        spots = figures["spots"]
        assert len(spots) == 422
        union: set[int] = set()
        assert len(figures["best"]) == 12
        for sensor, share in zip(
            figures["best"], figures["coverage"]["in_sample"], strict=False
        ):
            union |= set(sensor["detects"])
            assert sensor["share"] == share == pytest.approx(len(union) / 422)
        # Twelve sensors reach every spot any permitted position detects.
        assert figures["coverage"]["largest"] == figures["best"][-1]["share"]
        seen = {s for sensor in figures["original"] for s in sensor["detects"]}
        assert seen == {n for n, spot in enumerate(spots) if spot["original"]}
        assert figures["coverage"]["original"] == pytest.approx(len(seen) / 422)

    def test_the_clean_times_hold_their_summary(self, figures: dict) -> None:
        """A time or null for each spot; the nulls are the unfinished."""
        clean = figures["clean"]
        assert len(clean["seconds"]) == 422
        assert clean["seconds"].count(None) == clean["unfinished"]
        ordered = sorted(t for t in clean["seconds"] if t is not None)
        below = sum(t <= clean["median"] for t in ordered)
        assert 0 <= below - 211 <= 1

    def test_the_flow_met_every_limit_it_stopped_by(self, figures: dict) -> None:
        """REQ-V04's figure: a residual to each outer iteration, each reading under its limit."""
        flow = figures["convergence"]
        assert flow["stop"] == "error_estimate_and_continuity"
        assert flow["rule_version"] == 6
        assert flow["outer_iterations"] == len(flow["residual"]) == 5716
        assert all(r > 0.0 for r in flow["residual"])
        assert len(flow["read_at_stop"]) == 5
        for row in flow["read_at_stop"]:
            assert 0.0 <= row["value"] < row["limit"], row["what"]

    def test_the_defaults_are_the_files_the_figures_came_from(self) -> None:
        """A run with no arguments reads the sources the committed file names.

        An older batch is kept beside this round's under a similar name.
        """
        source = json.loads(sf.OUT.read_text(encoding="utf-8"))["source"]
        assert source["records"] == sf.RECORDS.name
        assert source["run"] == sf.RUN.name

    @pytest.mark.skipif(
        not (RECORDS.exists() and sf.RUN.exists()),
        reason="the release batch's records or the dust run are not here",
    )
    def test_the_file_regenerates_to_the_same_bytes(self) -> None:
        """``--check`` against the records of record and the run file."""
        assert sf.main(["--records", str(RECORDS), "--check"]) == 0

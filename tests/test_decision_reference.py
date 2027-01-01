"""The decision tools' reference against brute force, each check shown failing on a plant.

Prompt 112 (REQ-D02 to REQ-D06). The records here are synthetic: each spot's
reading at each point, and the room's highest reading, are made as series at
stored frame times from smooth pulses of random height and width, and the
record is read off them by a loop written here, so nothing is shared with
``src/release_batch.py``. Each function of ``src/decision_reference.py`` is
compared with a computation of its own question done by brute force on the
series: a scan of the frames at a level on the ladder, a search over every
layout's addition, a search over release times. Off the ladder, the
interpolation the reference states (straight in the logarithm of the level)
is computed here by ``np.interp`` on the points it names.

Each check is then shown failing on the plant the prompt names, made by
editing one line of the module's source in a copy loaded here: a level read
one step off, the silent sensors ignored, the hold ignored, a weight dropped,
the greedy's tie broken the other way.
"""

import itertools
import math
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from src import decision_reference as dr

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "src" / "decision_reference.py").read_text(encoding="utf-8")

LEVELS = 1.0e-2 * 10.0 ** (np.arange(41) / 8.0)  # 0.01 to 1e3, eight a decade
FRAMES = np.arange(0.0, 300.0, 2.0)  # seconds from the release's start
# The frames' spacing, which a clean time adds to the last frame dirty to reach
# the first frame clean (prompt 120, AUD-02).
SPACING = float(FRAMES[1] - FRAMES[0])
HOLD = 30.0
LIMIT = 10.0


def planted(old: str, new: str) -> types.ModuleType:
    """The reference with one line of its source replaced, loaded as a module."""
    assert SOURCE.count(old) == 1, old
    module = types.ModuleType("planted_reference")
    module.__dict__["__name__"] = "planted_reference"
    import sys

    sys.modules["planted_reference"] = module
    exec(
        compile(SOURCE.replace(old, new), "planted_reference", "exec"), module.__dict__
    )
    return module


def pulse(times: np.ndarray, height: float, arrive: float, width: float) -> np.ndarray:
    """A reading that rises after ``arrive`` to ``height`` and decays over ``width``."""
    shifted = np.clip(times - arrive, 0.0, None) / width
    return height * shifted * np.exp(1.0 - shifted)


class Synthetic:
    """Series at FRAMES for spots x points and the room, and their record, built by hand."""

    def __init__(self, spots: int, points: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.series = np.zeros((spots, points, FRAMES.size))
        for s in range(spots):
            for p in range(points):
                if rng.random() < 0.25:
                    continue  # this point never reads this spot
                self.series[s, p] = pulse(
                    FRAMES,
                    10.0 ** rng.uniform(-1.5, 2.5),
                    rng.uniform(0.0, 120.0),
                    rng.uniform(5.0, 60.0),
                )
        self.room = np.zeros((spots, FRAMES.size))
        for s in range(spots):
            self.room[s] = np.maximum(
                self.series[s].max(axis=0),
                pulse(
                    FRAMES, 10.0 ** rng.uniform(1.5, 3.0), 0.0, rng.uniform(10.0, 80.0)
                ),
            )
        self.run_end = np.full(spots, FRAMES[-1])
        self.records = self._record(spots, points)

    def _record(self, spots: int, points: int) -> dr.ReleaseRecords:
        first = np.full((spots, points, LEVELS.size), np.inf)
        peak = np.zeros((spots, points))
        peak_time = np.full((spots, points), np.inf)
        last = np.full((spots, LEVELS.size), -np.inf)
        room_peak = np.zeros(spots)
        room_peak_time = np.full(spots, -np.inf)
        for s in range(spots):
            for p in range(points):
                values = self.series[s, p]
                peak[s, p] = values.max()
                for n, value in enumerate(values):
                    if value == peak[s, p] and value > 0.0:
                        peak_time[s, p] = FRAMES[n]
                        break
                for k, level in enumerate(LEVELS):
                    for n, value in enumerate(values):
                        if value >= level:
                            first[s, p, k] = FRAMES[n]
                            break
            room = self.room[s]
            room_peak[s] = room.max()
            for n in range(FRAMES.size - 1, -1, -1):
                if room[n] == room_peak[s]:
                    room_peak_time[s] = FRAMES[n]
                    break
            for k, level in enumerate(LEVELS):
                for n in range(FRAMES.size - 1, -1, -1):
                    if room[n] >= level:
                        last[s, k] = FRAMES[n]
                        break
        return dr.ReleaseRecords(
            levels=LEVELS,
            first_reach=first,
            peak=peak,
            peak_time=peak_time,
            room_last_above=last,
            room_peak=room_peak,
            room_peak_time=room_peak_time,
            run_end=self.run_end,
            spot_centre=np.stack(
                [np.arange(spots, dtype=float) * 0.5, np.zeros(spots)], axis=1
            ),
            point_configured=np.zeros(points, dtype=bool),
            class_limit=LIMIT,
            hold=HOLD,
            default_floor=1.0,
            tolerance=10.0,
            size_range=(0.1, 10.0),
            # The candidate rule with no stand among the points: every point
            # is a candidate (prompt 115; TestTheCandidateRule makes one).
            point_usable=np.ones(points, dtype=bool),
            frame_interval=np.full(spots, SPACING),
        )

    # -- brute force on the series --------------------------------------

    def first_at(self, s: int, p: int, level: float) -> float:
        """The first frame time the series is at or above ``level``."""
        for n, value in enumerate(self.series[s, p]):
            if value >= level:
                return float(FRAMES[n])
        return math.inf

    def room_last_at(self, s: int, level: float) -> float:
        """The last frame time any cell was at or above ``level``; -inf when none."""
        hits = [FRAMES[n] for n in range(FRAMES.size) if self.room[s, n] >= level]
        return float(hits[-1]) if hits else -math.inf


@pytest.fixture(scope="module")
def synthetic() -> Synthetic:
    return Synthetic(spots=14, points=9, seed=112)


def on_ladder(records: dr.ReleaseRecords, k: int, floor: float) -> float:
    """The size whose level floor / size is the ladder's level k."""
    return floor / records.levels[k]


# ---------------------------------------------------------------------------
# Detection: the first time a reading reaches a level (REQ-D02)
# ---------------------------------------------------------------------------


def brute_reach(synthetic: Synthetic, level: float) -> np.ndarray:
    """At a ladder level, the scan itself; off it, the stated interpolation by np.interp."""
    records = synthetic.records
    spots, points = records.peak.shape
    out = np.full((spots, points), np.inf)
    on = np.isclose(LEVELS, level, rtol=0.0, atol=0.0).any()
    for s in range(spots):
        for p in range(points):
            if on:
                out[s, p] = synthetic.first_at(s, p, level)
                continue
            if records.peak[s, p] < level:
                continue
            xs, ys = [], []
            for k, lev in enumerate(LEVELS):
                if math.isfinite(records.first_reach[s, p, k]):
                    xs.append(math.log(lev))
                    ys.append(records.first_reach[s, p, k])
            if records.peak[s, p] > LEVELS[len(xs) - 1]:
                xs.append(math.log(records.peak[s, p]))
                ys.append(records.peak_time[s, p])
            out[s, p] = float(np.interp(math.log(level), xs, ys))
    return out


@pytest.mark.unit
class TestDetection:
    """``reach_times`` and ``detection_times`` against the frames scanned."""

    def test_the_default_floor_is_twenty_in_one_sample(self) -> None:
        """REQ-D02's arithmetic: 20 / (28.3 L/min x 60 s), about 707 per m^3.

        The count is the batch configuration's, ISO 14644-1's 20 (prompt 120,
        AUD-24: no default in the code).
        """
        batch = (ROOT / "configs" / "decision" / "release_batch.yaml").read_text(
            encoding="utf-8"
        )
        count = yaml.safe_load(batch)["batch"]["counter"]["count"]
        assert count == 20
        floor = dr.default_floor(28.3e-3 / 60.0, 60.0, count)
        assert floor == pytest.approx(20.0 / 0.0283, rel=1e-12)
        assert 706.0 < floor < 708.0
        with pytest.raises(TypeError):
            dr.default_floor(28.3e-3 / 60.0, 60.0)  # type: ignore[call-arg]

    def test_every_ladder_level_is_the_scan(self, synthetic: Synthetic) -> None:
        """On the ladder the records are the scan, exactly."""
        for k in (0, 7, 20, 33, 40):
            got = dr.reach_times(synthetic.records, LEVELS[k])
            assert np.array_equal(got, brute_reach(synthetic, LEVELS[k]))

    @pytest.mark.parametrize("level", [0.0137, 0.5, 3.3, 47.0, 812.0])
    def test_between_levels_it_is_the_log_interpolation(
        self, synthetic: Synthetic, level: float
    ) -> None:
        """Off the ladder: straight in ln(level), the peak closing the bracket."""
        got = dr.reach_times(synthetic.records, level)
        want = brute_reach(synthetic, level)
        assert np.array_equal(np.isinf(got), np.isinf(want))
        np.testing.assert_allclose(
            got[np.isfinite(got)], want[np.isfinite(want)], rtol=1e-12
        )

    def test_detection_is_at_the_floor_over_the_size(
        self, synthetic: Synthetic
    ) -> None:
        """Detection at, just below and just above the floor (REQ-D02's test)."""
        records = synthetic.records
        s, p = np.argwhere(np.isfinite(records.peak_time) & (records.peak > 1.0))[0]
        floor = 50.0
        exact = floor / records.peak[s, p]  # the size whose floor is the peak
        at = dr.detection_times(records, [p], floor, exact)[s, 0]
        below = dr.detection_times(records, [p], floor, exact * (1.0 - 1e-9))[s, 0]
        above = dr.detection_times(records, [p], floor, exact * (1.0 + 1e-9))[s, 0]
        assert at == pytest.approx(records.peak_time[s, p])
        assert math.isinf(below)
        assert math.isfinite(above)

    def test_a_level_below_the_ladder_is_refused(self, synthetic: Synthetic) -> None:
        """The records do not read it."""
        with pytest.raises(ValueError, match="below the ladder"):
            dr.reach_times(synthetic.records, LEVELS[0] / 2.0)

    def test_the_plant_a_level_read_one_step_off_fails(
        self, synthetic: Synthetic
    ) -> None:
        """The plant: the bracket's lower level one step higher."""
        plant = planted(
            '    return int(np.searchsorted(levels, level, side="right")) - 1',
            '    return min(int(np.searchsorted(levels, level, side="right")), levels.size - 1)',
        )
        got = plant.reach_times(synthetic.records, LEVELS[20])
        assert not np.array_equal(got, brute_reach(synthetic, LEVELS[20]))


# ---------------------------------------------------------------------------
# Coverage (REQ-D03)
# ---------------------------------------------------------------------------


def brute_coverage(
    synthetic: Synthetic,
    sensors: list[int],
    level: float,
    weights: np.ndarray,
    budget: float | None,
) -> tuple[float, np.ndarray]:
    """Each spot's earliest detection by scanning, and the weighted share detected."""
    spots = synthetic.series.shape[0]
    time = np.full(spots, np.inf)
    covered = 0.0
    for s in range(spots):
        for p in sensors:
            time[s] = min(time[s], synthetic.first_at(s, p, level))
        if time[s] < math.inf and (budget is None or time[s] <= budget):
            covered += weights[s]
    return covered / weights.sum(), time


@pytest.mark.unit
class TestCoverage:
    """``coverage`` against the scan, with weights and a budget."""

    @pytest.mark.parametrize("budget", [None, 40.0, 90.0])
    def test_coverage_is_the_scans(
        self, synthetic: Synthetic, budget: float | None
    ) -> None:
        records = synthetic.records
        rng = np.random.default_rng(3)
        weights = rng.uniform(0.0, 3.0, records.peak.shape[0])
        floor = 20.0
        size = on_ladder(records, 22, floor)
        for layout in ([0], [2, 5], [1, 3, 8], []):
            got = dr.coverage(records, layout, floor, size, weights, budget)
            share, time = brute_coverage(synthetic, layout, LEVELS[22], weights, budget)
            assert got.share == pytest.approx(share, rel=1e-12)
            assert np.array_equal(got.time, time)

    def test_region_weights_take_the_last_region_holding_a_spot(
        self, synthetic: Synthetic
    ) -> None:
        """Uniform by default; a region's weight on the spots whose centres it holds."""
        records = synthetic.records
        assert np.array_equal(dr.region_weights(records), np.ones(14))
        weights = dr.region_weights(
            records, [(0.0, 2.0, -1, 1, 3.0), (1.0, 1.5, -1, 1, 0.5)]
        )
        x = records.spot_centre[:, 0]
        want = np.where((x >= 1.0) & (x <= 1.5), 0.5, np.where(x <= 2.0, 3.0, 1.0))
        assert np.array_equal(weights, want)

    def test_the_plant_a_weight_dropped_fails(self, synthetic: Synthetic) -> None:
        """The plant: the weights replaced by ones."""
        plant = planted(
            "    weights = _weights(records, weights)\n    spots = records.first_reach.shape[0]",
            "    weights = _weights(records, None)\n    spots = records.first_reach.shape[0]",
        )
        records = synthetic.records
        weights = np.linspace(0.1, 5.0, records.peak.shape[0])
        size = on_ladder(records, 22, 20.0)
        got = plant.coverage(records, [2, 5], 20.0, size, weights)
        share, _ = brute_coverage(synthetic, [2, 5], LEVELS[22], weights, None)
        assert got.share != pytest.approx(share, rel=1e-12)


# ---------------------------------------------------------------------------
# Placement (REQ-D04)
# ---------------------------------------------------------------------------


def brute_greedy(
    synthetic: Synthetic, count: int, level: float, weights: np.ndarray
) -> tuple[list[int], list[float]]:
    """At each step every candidate's layout scored by the scan; the best, lowest index on a tie."""
    points = synthetic.series.shape[1]
    chosen: list[int] = []
    shares: list[float] = []
    for _ in range(count):
        best, best_share = None, -1.0
        for c in range(points):
            if c in chosen:
                continue
            share, _ = brute_coverage(synthetic, [*chosen, c], level, weights, None)
            if share > best_share + 1e-15:
                best, best_share = c, share
        assert best is not None
        chosen.append(best)
        shares.append(best_share)
    return chosen, shares


@pytest.mark.unit
class TestPlacement:
    """``greedy`` against every addition scored by the scan."""

    @pytest.mark.parametrize("k", [12, 22, 30])
    def test_the_greedy_is_the_brute_forces(self, synthetic: Synthetic, k: int) -> None:
        records = synthetic.records
        weights = np.linspace(1.0, 2.0, records.peak.shape[0])
        size = on_ladder(records, k, 20.0)
        got = dr.greedy(records, 5, 20.0, size, weights)
        chosen, shares = brute_greedy(synthetic, 5, LEVELS[k], weights)
        assert list(got.sensors) == chosen
        np.testing.assert_allclose(got.shares, shares, rtol=1e-12)

    def test_a_tie_goes_to_the_lowest_candidate(self, synthetic: Synthetic) -> None:
        """Two identical candidates: the lower index is chosen first."""
        records = synthetic.records
        size = on_ladder(records, 12, 20.0)
        best = dr.greedy(records, 1, 20.0, size).sensors[0]
        assert best > 0  # the control: the best candidate is not the first
        twin = dr.ReleaseRecords(
            **{
                **records.__dict__,
                "first_reach": np.concatenate(
                    [records.first_reach[:, [best]], records.first_reach], axis=1
                ),
                "peak": np.concatenate([records.peak[:, [best]], records.peak], axis=1),
                "peak_time": np.concatenate(
                    [records.peak_time[:, [best]], records.peak_time], axis=1
                ),
                "point_configured": np.zeros(10, dtype=bool),
                "point_usable": np.ones(10, dtype=bool),
            }
        )
        assert dr.greedy(twin, 1, 20.0, size).sensors[0] == 0  # its twin, index 0

    def test_the_plant_the_tie_broken_the_other_way_fails(
        self, synthetic: Synthetic
    ) -> None:
        """The plant: argmax over the reversed gains, the highest index on a tie."""
        plant = planted(
            "        best = int(np.argmax(gains))",
            "        best = int(gains.size - 1 - np.argmax(gains[::-1]))",
        )
        records = synthetic.records
        weights = np.ones(records.peak.shape[0])
        size = on_ladder(records, 22, 20.0)
        got = plant.greedy(records, 9, 20.0, size, weights)
        chosen, _ = brute_greedy(synthetic, 9, LEVELS[22], weights)
        assert list(got.sensors) != chosen


@pytest.mark.unit
class TestTheCandidateRule:
    """Prompts 115 and 120: ``greedy`` defaults to the configured candidate rules.

    The rules (``configs/decision/page.yaml``) leave out a point below the
    lowest height on any surface (prompt 120, AUD-09; prompt 114 left out
    stands alone), and the points each geometric rule hands in. Here the best
    point of every candidate is set at 0.1 m, the others at 1 m, so a default
    that ignores the height picks it and one that keeps it does not.
    """

    def _ruled(
        self,
        synthetic: Synthetic,
        tmp_path: Path,
        lowest: float,
        excluded: dict[str, np.ndarray] | None = None,
    ) -> tuple[dr.ReleaseRecords, int, float]:
        records = replace(synthetic.records, point_usable=None)
        size = on_ladder(records, 22, 20.0)
        every = range(records.peak.shape[1])
        best = dr.greedy(records, 1, 20.0, size, candidates=every).sensors[0]
        heights = np.ones(records.peak.shape[1])
        heights[best] = 0.1
        centred = replace(
            records,
            point_centre=np.stack(
                [np.arange(heights.size, dtype=float), heights], axis=1
            ),
        )
        page = tmp_path / "page.yaml"
        text = (ROOT / "configs" / "decision" / "page.yaml").read_text(encoding="utf-8")
        assert text.count("height: 0.5") == 1
        page.write_text(
            text.replace("height: 0.5", f"height: {lowest}"), encoding="utf-8"
        )
        return dr.with_candidate_rule(centred, excluded or {}, page), best, size

    def test_the_default_leaves_out_the_low_point(
        self, synthetic: Synthetic, tmp_path: Path
    ) -> None:
        records, best, size = self._ruled(synthetic, tmp_path, 0.5)
        found = dr.greedy(records, 4, 20.0, size)
        assert best not in found.sensors
        usable = [p for p in range(records.peak.shape[1]) if p != best]
        assert found == dr.greedy(records, 4, 20.0, size, candidates=usable)
        # The control: with every point allowed the low point comes first.
        every = range(records.peak.shape[1])
        assert dr.greedy(records, 4, 20.0, size, candidates=every).sensors[0] == best

    def test_the_bound_is_the_configurations(
        self, synthetic: Synthetic, tmp_path: Path
    ) -> None:
        """A bound below the point's height keeps it: the value is read, not assumed."""
        records, best, size = self._ruled(synthetic, tmp_path, 0.05)
        assert records.point_usable is not None and records.point_usable.all()
        assert dr.greedy(records, 1, 20.0, size).sensors[0] == best

    def test_a_geometric_rule_leaves_its_points_out(
        self, synthetic: Synthetic, tmp_path: Path
    ) -> None:
        """A mask handed in by name leaves its points out; a configured sensor stays one."""
        points = synthetic.records.peak.shape[1]
        mask = np.zeros(points, dtype=bool)
        mask[[2, 5]] = True
        records, _, _ = self._ruled(
            synthetic, tmp_path, 0.05, {dr.IN_NARROW_GAPS: mask}
        )
        assert records.point_usable is not None
        assert not records.point_usable[[2, 5]].any()
        assert records.point_usable.sum() == points - 2
        configured = replace(records, point_configured=mask.copy())
        rules = dr.left_out(
            configured.point_centre, configured.point_configured, {"x": mask}, 0.05
        )
        assert not rules["x"].any() and not rules[dr.BELOW_HEIGHT].any()

    def test_no_rule_and_no_candidates_is_refused(self, synthetic: Synthetic) -> None:
        records = replace(synthetic.records, point_usable=None)
        with pytest.raises(ValueError, match="no candidate rule"):
            dr.greedy(records, 1, 20.0, 1.0)

    def test_the_plant_the_old_default_restored_fails(
        self, synthetic: Synthetic, tmp_path: Path
    ) -> None:
        """The plant: every point that is no configured sensor, the default before the rule."""
        plant = planted(
            "        candidates = np.nonzero(records.point_usable)[0]",
            "        candidates = np.nonzero(~records.point_configured)[0]",
        )
        records, best, size = self._ruled(synthetic, tmp_path, 0.5)
        assert best in plant.greedy(records, 4, 20.0, size).sensors

    def test_the_plant_a_mask_ignored_fails(
        self, synthetic: Synthetic, tmp_path: Path
    ) -> None:
        """The plant: the geometric rules' masks dropped."""
        plant = planted(
            "    for name, mask in excluded.items():\n"
            "        found[name] = candidate & np.asarray(mask, dtype=bool)\n",
            "",
        )
        mask = np.zeros(synthetic.records.peak.shape[1], dtype=bool)
        mask[3] = True
        found = plant.left_out(
            synthetic.records.point_centre
            if synthetic.records.point_centre is not None
            else np.ones((mask.size, 2)),
            np.zeros(mask.size, dtype=bool),
            {dr.ON_DOOR_LEAVES: mask},
            0.05,
        )
        assert dr.ON_DOOR_LEAVES not in found


@pytest.mark.unit
class TestTheRulesConfiguration:
    """Prompt 120, AUD-09: each rule and its reason read from the one configuration."""

    PAGE = ROOT / "configs" / "decision" / "page.yaml"

    def test_the_rules_are_the_files(self) -> None:
        rules = dr.candidate_rules(self.PAGE)
        assert (rules.lowest, rules.narrowest) == (0.5, 0.5)
        assert rules.door_segments == ("door",)
        assert set(rules.reasons) == set(dr.CANDIDATE_RULES)
        assert all(r.strip() for r in rules.reasons.values())

    @pytest.mark.parametrize(
        ("old", "new", "named"),
        [
            ("height: 0.5", "height: 0", "below_height.height"),
            ("height: 0.5", "height: true", "below_height.height"),
            ("width: 0.5", "width: -1", "in_narrow_gaps.width"),
            ("segments: [door]", "segments: door", "on_door_leaves.segments"),
            (
                "    on_floor_returns:\n      reason: a stand cannot stand",
                "    on_floor_returns:\n      why: a stand cannot stand",
                "on_floor_returns.reason",
            ),
            (
                "  candidates:\n    below_height:",
                "  candidates:\n    under_height:",
                "below_height is missing",
            ),
        ],
    )
    def test_a_bad_rule_is_refused(
        self, tmp_path: Path, old: str, new: str, named: str
    ) -> None:
        text = self.PAGE.read_text(encoding="utf-8")
        assert text.count(old) == 1, old
        path = tmp_path / "page.yaml"
        path.write_text(text.replace(old, new), encoding="utf-8")
        with pytest.raises(ValueError, match=named.replace(".", r"\.")):
            dr.candidate_rules(path)


# ---------------------------------------------------------------------------
# Backtracking (REQ-D05)
# ---------------------------------------------------------------------------


def brute_consistent(
    records: dr.ReleaseRecords,
    s: int,
    k: int,
    detecting: list[int],
    silent: list[int],
    observed: dict[int, float],
    tolerance: float,
    window: float | None = None,
) -> bool:
    """Is there a release time t0 meeting every condition? Searched over every place it could be.

    The conditions of prompt 120 (AUD-01), from the definition: each
    detecting sensor within ``tolerance`` of t0 plus its delay, t0 no later
    than the first detection, and no silent sensor that would have fired
    less than ``window - tolerance`` after the sensor that fired first (the
    lowest index among those at the first time). The timing conditions
    change only at t_i - d_i +- tolerance and at the first detection, so the
    candidates are those points, the midpoints between them and points
    beyond both ends; each is tested against the definition.
    """
    delays = {p: records.first_reach[s, p, k] for p in detecting + silent}
    if any(math.isinf(delays[p]) for p in detecting):
        return False
    first = min(observed.values())
    span = max(observed.values()) - first
    watched = span if window is None else window
    fired_first = min(p for p in detecting if observed[p] == first)
    for p in silent:
        if delays[p] - delays[fired_first] < watched - tolerance:
            return False
    marks = [first]
    for p in detecting:
        marks += [
            observed[p] - delays[p] - tolerance,
            observed[p] - delays[p] + tolerance,
        ]
    marks = sorted(marks)
    candidates = marks + [(a + b) / 2.0 for a, b in itertools.pairwise(marks)]
    candidates += [marks[0] - 1.0, marks[-1] + 1.0]
    return any(
        t0 <= first
        and all(abs(observed[p] - (t0 + delays[p])) <= tolerance for p in detecting)
        for t0 in candidates
    )


@pytest.mark.unit
class TestBacktracking:
    """``backtrack`` against a search over release times, size by size."""

    def _observe(self, records, spot, k, layout, release):
        """What a release at ``spot`` of the ladder's size k, at time ``release``, shows."""
        delays = records.first_reach[spot, layout, k]
        return {
            p: release + d
            for p, d in zip(layout, delays, strict=True)
            if math.isfinite(d)
        }

    @pytest.mark.parametrize("extra", [None, 0.0, 30.0, 200.0])
    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_the_consistent_spots_are_the_searchs(
        self, synthetic: Synthetic, seed: int, extra: float | None
    ) -> None:
        """Every spot's verdict is the search's, the window the span plus ``extra``.

        The true release is recovered at every window: its silent sensors never
        fire in the records' run, so they rule nothing out for it.
        """
        records = synthetic.records
        rng = np.random.default_rng(seed)
        floor, size_range, tolerance = 20.0, (0.3, 3.0), 10.0
        layout = sorted(rng.choice(9, size=4, replace=False).tolist())
        sizes = dr.ladder_sizes(records, floor, size_range)
        k_true, _ = sizes[rng.integers(len(sizes))]
        spot = int(rng.integers(14))
        observed = self._observe(records, spot, k_true, layout, 1000.0)
        if not observed:
            pytest.skip("the drawn release reaches no sensor of the layout")
        span = max(observed.values()) - min(observed.values())
        window = None if extra is None else span + extra
        got = dr.backtrack(
            records, layout, observed, floor, size_range, tolerance, window
        )
        detecting = sorted(observed)
        silent = [p for p in layout if p not in observed]
        want = np.array(
            [
                any(
                    brute_consistent(
                        records, s, k, detecting, silent, observed, tolerance, window
                    )
                    for k, _ in sizes
                )
                for s in range(14)
            ]
        )
        assert np.array_equal(got.consistent, want)
        assert got.consistent[spot]  # the known release is recovered

    def test_the_best_fit_centres_the_deviations(self, synthetic: Synthetic) -> None:
        """The release time recovered exactly when the observations are exact."""
        records = synthetic.records
        layout = list(range(9))
        k = dr.ladder_sizes(records, 20.0, (0.3, 3.0))[3][0]
        spot = int(np.argmax(np.isfinite(records.first_reach[:, :, k]).sum(axis=1)))
        observed = self._observe(records, spot, k, layout, 500.0)
        got = dr.backtrack(records, layout, observed, 20.0, (0.3, 3.0), 10.0)
        assert got.release_time[spot] == pytest.approx(500.0)
        assert got.spread[spot] == pytest.approx(0.0, abs=1e-9)

    def test_a_tie_in_spread_goes_to_the_smaller_size(
        self, synthetic: Synthetic
    ) -> None:
        """The best fit's size: the smallest spread, the smaller size on a tie.

        One detecting sensor and no silent one: every size that reaches the
        sensor fits it exactly, so every consistent size has a spread of 0 and
        the best fit is the smallest of them, its release time the detection
        less that size's delay. The consistent sizes are found here by the
        search over release times, size by size.
        """
        records = synthetic.records
        floor, size_range, tolerance = 20.0, (0.3, 3.0), 10.0
        sizes = dr.ladder_sizes(records, floor, size_range)
        s, p = next(
            (s, p)
            for s in range(14)
            for p in range(9)
            if sum(math.isfinite(records.first_reach[s, p, k]) for k, _ in sizes) >= 2
        )
        observed = {p: 400.0}
        fitting = [
            (size, k)
            for k, size in sizes
            if brute_consistent(records, s, k, [p], [], observed, tolerance)
        ]
        assert len(fitting) >= 2, "the control: at least two sizes tie"
        smallest, k_small = min(fitting)
        got = dr.backtrack(records, [p], observed, floor, size_range, tolerance)
        assert got.consistent[s]
        assert got.spread[s] == 0.0
        assert got.size[s] == smallest
        assert got.release_time[s] == 400.0 - records.first_reach[s, p, k_small]

    def test_the_plant_a_tie_to_the_larger_size_fails(
        self, synthetic: Synthetic
    ) -> None:
        """The plant: a later size of equal spread replaces the best fit."""
        plant = planted(
            "        better = fits & (spread < best_spread)",
            "        better = fits & (spread <= best_spread)",
        )
        records = synthetic.records
        floor, size_range, tolerance = 20.0, (0.3, 3.0), 10.0
        sizes = dr.ladder_sizes(records, floor, size_range)
        s, p = next(
            (s, p)
            for s in range(14)
            for p in range(9)
            if sum(math.isfinite(records.first_reach[s, p, k]) for k, _ in sizes) >= 2
        )
        got = plant.backtrack(records, [p], {p: 400.0}, floor, size_range, tolerance)
        smallest = min(
            size
            for k, size in sizes
            if brute_consistent(records, s, k, [p], [], {p: 400.0}, tolerance)
        )
        assert got.size[s] != smallest

    def test_the_plant_the_silent_sensors_ignored_fails(
        self, synthetic: Synthetic
    ) -> None:
        """The plant: no silent sensor bounds the release time."""
        plant = planted("        if silent:\n", "        if False:\n")
        records = synthetic.records
        floor, size_range, tolerance = 20.0, (0.3, 3.0), 10.0
        differs = False
        for seed in range(12):
            rng = np.random.default_rng(seed)
            layout = sorted(rng.choice(9, size=5, replace=False).tolist())
            sizes = dr.ladder_sizes(records, floor, size_range)
            k_true = sizes[rng.integers(len(sizes))][0]
            observed = self._observe(
                records, int(rng.integers(14)), k_true, layout, 0.0
            )
            if not observed or len(observed) == len(layout):
                continue
            got = plant.backtrack(
                records, layout, observed, floor, size_range, tolerance
            )
            detecting = sorted(observed)
            silent = [p for p in layout if p not in observed]
            want = [
                any(
                    brute_consistent(
                        records, s, k, detecting, silent, observed, tolerance
                    )
                    for k, _ in sizes
                )
                for s in range(14)
            ]
            differs |= not np.array_equal(got.consistent, np.array(want))
        assert differs


def hand_records(delays: np.ndarray, run_end: float = 600.0) -> dr.ReleaseRecords:
    """Records of a delay per (spot, point) that is the same at every ladder level.

    ``delays`` is [spots, points], seconds (inf for a point a spot never
    reaches). Every reached point peaks far above the ladder's top, so every
    ladder size in range reads the same delays: backtracking's search over
    sizes then turns on the timing rules alone.
    """
    spots, points = delays.shape
    first = np.repeat(delays[:, :, None], LEVELS.size, axis=2)
    reached = np.isfinite(delays)
    peak = np.where(reached, 10.0 * LEVELS[-1], 0.0)
    return dr.ReleaseRecords(
        levels=LEVELS,
        first_reach=first,
        peak=peak,
        peak_time=np.where(reached, delays + 1.0, np.inf),
        room_last_above=np.full((spots, LEVELS.size), -np.inf),
        room_peak=np.zeros(spots),
        room_peak_time=np.full(spots, -np.inf),
        run_end=np.full(spots, run_end),
        spot_centre=np.zeros((spots, 2)),
        point_configured=np.zeros(points, dtype=bool),
        class_limit=LIMIT,
        hold=HOLD,
        default_floor=1.0,
        tolerance=10.0,
        size_range=(0.1, 10.0),
        point_usable=np.ones(points, dtype=bool),
    )


def brute_interval(
    records: dr.ReleaseRecords,
    s: int,
    k: int,
    observed: dict[int, float],
    tolerance: float,
) -> tuple[float, float]:
    """The release times that fit every detection within the tolerance, none after the first.

    Read off the definition one sensor at a time: each detection allows
    [t - d - tolerance, t - d + tolerance]; the first detection caps the end.
    """
    low, high = -math.inf, min(observed.values())
    for p, t in observed.items():
        d = records.first_reach[s, p, k]
        low = max(low, t - d - tolerance)
        high = min(high, t - d + tolerance)
    return low, high


@pytest.mark.unit
class TestTheArgumentsRefused:
    """Arguments no records can answer are refused by name (prompt 127)."""

    @pytest.mark.parametrize("level", [0.0, -1.0, math.inf, math.nan])
    def test_a_level_that_is_not_positive(
        self, synthetic: Synthetic, level: float
    ) -> None:
        with pytest.raises(ValueError, match="a level must be positive and finite"):
            dr.reach_times(synthetic.records, level)

    def test_a_regions_weight_below_zero(self, synthetic: Synthetic) -> None:
        with pytest.raises(ValueError, match="weight must be non-negative, got -1"):
            dr.region_weights(synthetic.records, [(0.0, 1.0, 0.0, 1.0, -1.0)])

    @pytest.mark.parametrize("plant", ["short", "negative", "zero"])
    def test_spot_weights_of_another_shape_or_sign(
        self, synthetic: Synthetic, plant: str
    ) -> None:
        spots = synthetic.records.first_reach.shape[0]
        weights = np.ones(spots)
        if plant == "short":
            weights = weights[:-1]
        elif plant == "negative":
            weights[0] = -1.0
        else:
            weights[:] = 0.0
        with pytest.raises(ValueError, match="one non-negative value per spot"):
            dr.coverage(synthetic.records, [0], 1.0, 1.0, weights=weights)

    def test_a_page_with_no_candidate_rules(self, tmp_path: Path) -> None:
        path = tmp_path / "page.yaml"
        for text in ("page: {}\n", "page:\n"):
            path.write_text(text, encoding="utf-8")
            with pytest.raises(ValueError, match=r"page\.candidates is missing"):
                dr.candidate_rules(path)

    def test_records_with_no_centres(self, synthetic: Synthetic) -> None:
        assert synthetic.records.point_centre is None
        with pytest.raises(ValueError, match="carry no point centres"):
            dr.usable_candidates(synthetic.records, {}, 0.5)

    @pytest.mark.parametrize("beyond", [False, True])
    def test_a_layout_of_none_or_more_than_the_candidates(
        self, synthetic: Synthetic, beyond: bool
    ) -> None:
        points = synthetic.records.first_reach.shape[1]
        with pytest.raises(ValueError, match=f"count must be 1 to {points}"):
            dr.greedy(synthetic.records, points + 1 if beyond else 0, 1.0, 1.0)

    def test_backtracking_from_no_sensor_or_one_not_placed(
        self, synthetic: Synthetic
    ) -> None:
        for detections, named in (
            ({}, "at least one detection"),
            ({2: 5.0}, "one of the layout's"),
        ):
            with pytest.raises(ValueError, match=named):
                dr.backtrack(
                    synthetic.records, [0, 1], detections, 1.0, (0.1, 10.0), 10.0, 60.0
                )

    def test_a_recorded_clean_time_off_the_sizes_recorded(
        self, synthetic: Synthetic
    ) -> None:
        """No recorded size reaches it: the ladder answers, as where none is recorded."""
        spots = synthetic.records.first_reach.shape[0]
        recorded = replace(
            synthetic.records,
            clean_sizes=np.array([1.0, 2.0]),
            room_clean_since=np.zeros((spots, 2)),
        )
        for size in (0.5, 4.0):
            assert np.array_equal(
                dr.clean_times(recorded, size), dr.clean_times(synthetic.records, size)
            )
        assert (dr.clean_times(recorded, 1.0) == 0.0).all()
        with pytest.raises(ValueError, match="release size must be positive"):
            dr.clean_times(recorded, -1.0)


@pytest.mark.unit
class TestTheWindow:
    """Prompt 120, AUD-01 (2) to (4): silent sensors judged over the window watched."""

    # Spot 0's silent sensor would fire 7 s after the first, spot 1's never,
    # spot 2's 195 s after.
    DELAYS = np.array([[5.0, 12.0], [5.0, np.inf], [5.0, 200.0]])

    def test_a_silent_sensor_due_inside_the_window_rules_out_the_spot(self) -> None:
        records = hand_records(self.DELAYS)
        got = dr.backtrack(records, [0, 1], {0: 105.0}, 1.0, (0.1, 10.0), 10.0, 100.0)
        assert got.consistent.tolist() == [False, True, True]
        # A window shorter than the silent sensor's lag plus the tolerance
        # rules nothing out: 7 s is not shorter than 15 - 10.
        short = dr.backtrack(records, [0, 1], {0: 105.0}, 1.0, (0.1, 10.0), 10.0, 15.0)
        assert short.consistent.tolist() == [True, True, True]

    def test_a_window_shorter_than_the_detections_is_refused(self) -> None:
        records = hand_records(self.DELAYS)
        with pytest.raises(ValueError, match="at least the detections' span"):
            dr.backtrack(
                records, [0, 1], {0: 100.0, 1: 150.0}, 1.0, (0.1, 10.0), 10.0, 40.0
            )

    def test_the_first_sensor_on_a_tie_is_the_lowest_index(self) -> None:
        """Two sensors fire together; the silent one's lag is read from point 0's delay."""
        delays = np.array([[5.0, 9.0, 20.0]])
        records = hand_records(delays)
        # From point 0 the silent sensor lags 15 s, from point 1 it lags 11 s:
        # a window of 24 s with 10 s of tolerance keeps the first, not the second.
        got = dr.backtrack(
            records, [0, 1, 2], {0: 50.0, 1: 50.0}, 1.0, (0.1, 10.0), 10.0, 24.0
        )
        assert got.consistent[0]

    def test_the_release_time_lies_in_the_interval_reported(
        self, synthetic: Synthetic
    ) -> None:
        records = synthetic.records
        floor, size_range, tolerance = 20.0, (0.3, 3.0), 10.0
        sizes = dict(dr.ladder_sizes(records, floor, size_range))
        checked = 0
        for seed in range(8):
            rng = np.random.default_rng(seed)
            layout = sorted(rng.choice(9, size=4, replace=False).tolist())
            k = list(sizes)[rng.integers(len(sizes))]
            spot = int(rng.integers(14))
            observed = {
                p: 1000.0 + records.first_reach[spot, p, k] + rng.uniform(-5.0, 5.0)
                for p in layout[:2]
                if math.isfinite(records.first_reach[spot, p, k])
            }
            if not observed:
                continue
            got = dr.backtrack(records, layout, observed, floor, size_range, tolerance)
            for s in np.nonzero(got.consistent)[0]:
                k_best = next(j for j, size in sizes.items() if size == got.size[s])
                low, high = brute_interval(records, s, k_best, observed, tolerance)
                assert got.earliest[s] == pytest.approx(low, abs=1e-9)
                assert got.latest[s] == pytest.approx(high, abs=1e-9)
                assert low - 1e-9 <= got.release_time[s] <= high + 1e-9
                checked += 1
        assert checked > 0

    def test_off_ladder_sizes_are_the_searchs(self, synthetic: Synthetic) -> None:
        """A release of a size between two ladder sizes, traced over the ladder.

        Its delays are the reference's own interpolation (``reach_times``),
        and the search over release times is made size by size on the ladder,
        as for a size on it. The true spot may be lost: a silent sensor that
        fires at the next larger ladder size, or a detecting one that does
        not reach at the next smaller, rules it out at both; the report
        counts how often on the product's records (prompt 120).
        """
        records = synthetic.records
        floor, size_range, tolerance = 20.0, (0.3, 3.0), 10.0
        sizes = dr.ladder_sizes(records, floor, size_range)
        compared = 0
        for (_, low), (_, high) in itertools.pairwise(sizes):
            size = math.sqrt(low * high)  # midway in the logarithm, off the ladder
            delays = dr.reach_times(records, floor / size)
            for spot in range(14):
                layout = [0, 2, 4, 6, 8]
                observed = {
                    p: 300.0 + delays[spot, p]
                    for p in layout
                    if math.isfinite(delays[spot, p])
                }
                if not observed:
                    continue
                got = dr.backtrack(
                    records, layout, observed, floor, size_range, tolerance
                )
                detecting = sorted(observed)
                silent = [p for p in layout if p not in observed]
                want = [
                    any(
                        brute_consistent(
                            records, s, k, detecting, silent, observed, tolerance
                        )
                        for k, _ in sizes
                    )
                    for s in range(14)
                ]
                assert got.consistent.tolist() == want
                compared += 1
        assert compared > 0

    def test_the_plant_the_window_ignored_fails(self) -> None:
        """The plant: silent sensors judged with no window."""
        plant = planted(
            "                fits &= (after_first >= window - tolerance).all(axis=1)",
            "                fits &= (after_first >= -tolerance).all(axis=1)",
        )
        records = hand_records(self.DELAYS)
        got = plant.backtrack(
            records, [0, 1], {0: 105.0}, 1.0, (0.1, 10.0), 10.0, 100.0
        )
        assert got.consistent.tolist() != [False, True, True]

    def test_the_plant_the_time_not_clamped_fails(self, synthetic: Synthetic) -> None:
        """The plant: the centre reported whether or not it is feasible."""
        plant = planted(
            "        best_time[better] = clamped[better]",
            "        best_time[better] = centre[better]",
        )
        records = hand_records(np.array([[0.0, 8.0]]))
        # Implied release times 100 and 107: the centre 103.5 follows the
        # first detection at 100, the interval is [97, 100].
        observed = {0: 100.0, 1: 115.0}
        good = dr.backtrack(records, [0, 1], observed, 1.0, (0.1, 10.0), 10.0)
        bad = plant.backtrack(records, [0, 1], observed, 1.0, (0.1, 10.0), 10.0)
        assert good.release_time[0] == 100.0
        assert bad.release_time[0] > 100.0


@pytest.mark.unit
class TestCausality:
    """Prompt 120, AUD-01 (1): no release time follows the first detection."""

    def test_no_release_follows_its_first_firing(self) -> None:
        """Two sensors read at the release instant: one fired at 100 s, the other at 115 s.

        Spot 0's delays are both 0, so the release times that fit the two
        within 10 s are [105, 110]: every one after the first detection, so
        the spot cannot be the source. Spot 1's delays (0 and 15) fit at
        t0 = 100 exactly, the control that a causal fit is kept.
        """
        records = hand_records(np.array([[0.0, 0.0], [0.0, 15.0]]))
        observed = {0: 100.0, 1: 115.0}
        got = dr.backtrack(records, [0, 1], observed, 1.0, (0.1, 10.0), 10.0)
        first = min(observed.values())
        assert got.consistent[1]
        assert got.release_time[1] == pytest.approx(100.0)
        assert not got.consistent[0]
        fitted = got.consistent
        assert (got.release_time[fitted] <= first).all()

    def test_the_plant_causality_dropped_fails(self) -> None:
        """The plant: release times after the first detection allowed."""
        plant = planted(
            "            fits = all_reached & (spread <= tolerance) & (lower <= first)",
            "            fits = all_reached & (spread <= tolerance)",
        )
        records = hand_records(np.array([[0.0, 0.0], [0.0, 15.0]]))
        got = plant.backtrack(
            records, [0, 1], {0: 100.0, 1: 115.0}, 1.0, (0.1, 10.0), 10.0
        )
        assert got.consistent[0]


# ---------------------------------------------------------------------------
# Clean time (REQ-D06)
# ---------------------------------------------------------------------------


def brute_clean(synthetic: Synthetic, level: float, hold: float) -> np.ndarray:
    """An independent scan of the stored room maximum series, level on the ladder.

    Clean from the first frame after the last one at or above the level
    (prompt 120, AUD-02); from the start when none was; never when the last
    frame is.
    """
    spots = synthetic.room.shape[0]
    out = np.empty(spots)
    for s in range(spots):
        dirty = np.nonzero(synthetic.room[s] >= level)[0]
        if not dirty.size:
            clean = 0.0
        elif dirty[-1] + 1 == FRAMES.size:
            clean = math.inf
        else:
            clean = float(FRAMES[dirty[-1] + 1])
        out[s] = clean if synthetic.run_end[s] - clean >= hold else math.inf
    return out


@pytest.mark.unit
class TestCleanTime:
    """``clean_times`` against the room's series scanned."""

    @pytest.mark.parametrize("k", [0, 8, 16, 24, 32, 40])
    def test_on_the_ladder_it_is_the_scan(self, synthetic: Synthetic, k: int) -> None:
        records = synthetic.records
        size = LIMIT / LEVELS[k]
        got = dr.clean_times(records, size)
        assert np.array_equal(got, brute_clean(synthetic, LEVELS[k], HOLD))

    def test_a_run_too_short_for_the_hold_is_longer_than_it_allows(
        self, synthetic: Synthetic
    ) -> None:
        """A hold longer than the run: every spot that was ever dirty is inf."""
        records = synthetic.records
        size = LIMIT / LEVELS[10]
        got = dr.clean_times(records, size, hold=FRAMES[-1] + 1.0)
        dirty = records.room_peak >= LEVELS[10]
        assert np.isinf(got[dirty]).all()

    def test_between_levels_it_is_the_log_interpolation(
        self, synthetic: Synthetic
    ) -> None:
        records = synthetic.records
        level = 2.7
        got = dr.clean_times(records, LIMIT / level, hold=0.0)
        for s in range(14):
            if records.room_peak[s] < level:
                assert got[s] == 0.0
                continue
            xs, ys = [], []
            for k, lev in enumerate(LEVELS):
                if math.isfinite(records.room_last_above[s, k]):
                    xs.append(math.log(lev))
                    ys.append(records.room_last_above[s, k])
            if records.room_peak[s] > LEVELS[len(xs) - 1]:
                xs.append(math.log(records.room_peak[s]))
                ys.append(records.room_peak_time[s])
            clean = float(np.interp(math.log(level), xs, ys)) + SPACING
            # Dirty at the last frame: the run never shows it clean.
            want = clean if clean <= records.run_end[s] else math.inf
            assert got[s] == pytest.approx(want, rel=1e-12)

    def test_the_plant_the_hold_ignored_fails(self, synthetic: Synthetic) -> None:
        """The plant: the clean time reported whatever the run's length after it."""
        plant = planted(
            "    return np.where(records.run_end - clean >= hold, clean, np.inf)",
            "    return clean",
        )
        records = synthetic.records
        size = LIMIT / LEVELS[4]
        got = plant.clean_times(records, size, hold=200.0)
        assert not np.array_equal(got, brute_clean(synthetic, LEVELS[4], 200.0))

    def test_the_two_ends_of_the_ladder(self) -> None:
        """The peak closing the bracket, a level never reached, and below the ladder.

        Three room series set by hand at FRAMES, so each case takes its branch
        by construction and not where a random pulse happens to fall, read off
        by ``Synthetic._record``'s loops. Each case asserts its branch is taken
        before it compares. The expected values come from scans of the series
        written here and ``np.interp`` on the points the rule names, never from
        the reference's own helpers. A level is asked as ``limit`` with a size
        of one where it must be exact; the large release below the ladder is
        asked as a size against the record's class limit, as a user asks it.
        """
        k = 16  # the room's peak sits between LEVELS[16] and LEVELS[17]
        rooms = np.stack(
            [
                # 0: peak strictly between two rungs, at t = 50 s, not the last frame
                pulse(FRAMES, math.sqrt(LEVELS[k] * LEVELS[k + 1]), 10.0, 40.0),
                # 1: peak above the top rung, at t = 30 s
                pulse(FRAMES, 3000.0, 0.0, 30.0),
                # 2: peak at 0.5, under the levels asked of it in case 3
                pulse(FRAMES, 0.5, 10.0, 10.0),
            ]
        )
        hand = Synthetic.__new__(Synthetic)
        hand.series = np.zeros((rooms.shape[0], 1, FRAMES.size))
        hand.room = rooms
        hand.run_end = np.full(rooms.shape[0], FRAMES[-1])
        records = hand._record(rooms.shape[0], 1)

        def last_at_or_above(s: int, level: float) -> float:
            """The last frame time room s is at or above ``level``."""
            return float(FRAMES[np.nonzero(rooms[s] >= level)[0][-1]])

        def peak_point(s: int) -> tuple[float, float]:
            """Room s's maximum and the last frame time it stands there."""
            top = float(rooms[s].max())
            return top, float(FRAMES[np.nonzero(rooms[s] == top)[0][-1]])

        # Case 1: no cell reached LEVELS[k + 1], so the room's peak
        # and its last time close the bracket below the top rung.
        s = 0
        level = math.sqrt(LEVELS[k] * records.room_peak[s])
        top, top_time = peak_point(s)
        assert np.isinf(records.room_last_above[s, k + 1]), "case 1: branch"
        assert LEVELS[k] < level < records.room_peak[s] < LEVELS[k + 1], "case 1"
        assert top_time < hand.run_end[s], "case 1: the peak must not be the last frame"
        want = np.interp(
            math.log(level),
            [math.log(LEVELS[k]), math.log(top)],
            [last_at_or_above(s, LEVELS[k]), top_time],
        )
        got = dr.clean_times(records, 1.0, limit=level, hold=0.0)[s]
        assert got == pytest.approx(want + SPACING, rel=1e-12), "case 1"

        # Case 2: a level at or above the top rung, under the peak.
        s = 1
        level = 1800.0
        top, top_time = peak_point(s)
        assert LEVELS[-1] <= level < records.room_peak[s], "case 2: branch"
        want = np.interp(
            math.log(level),
            [math.log(LEVELS[-1]), math.log(top)],
            [last_at_or_above(s, LEVELS[-1]), top_time],
        )
        got = dr.clean_times(records, 1.0, limit=level, hold=0.0)[s]
        assert got == pytest.approx(want + SPACING, rel=1e-12), "case 2"

        # Case 3: a release so small that the room never reaches the
        # limit's level is clean from its start, on the ladder and above it.
        s = 2
        for level in (LEVELS[24], 2000.0):
            assert level > records.room_peak[s], "case 3: branch"
            assert hand.run_end[s] - 0.0 >= HOLD, "case 3: the run meets the hold"
            got = dr.clean_times(records, 1.0, limit=level)[s]
            assert got == 0.0, f"case 3 at {level:g}"
            # The rule as written: a hold longer than the run fails even a
            # clean time of 0, so this is inf. It sits here only to show that
            # the 0 above comes from the never-reached branch, not the hold's.
            longer = dr.clean_times(records, 1.0, limit=level, hold=FRAMES[-1] + 1.0)
            assert math.isinf(longer[s]), f"case 3 with a hold past the run, {level:g}"

        # Case 4: a release so large that limit / size
        # falls below the lowest rung is refused, never extrapolated.
        for factor in (0.999, 0.5):
            size = LIMIT / (factor * LEVELS[0])
            answer = None
            with pytest.raises(ValueError, match="below the ladder"):
                answer = dr.clean_times(records, size)
            assert answer is None, f"case 4 at {factor} x the lowest rung"
        # On the lowest rung itself it is an answer, the scan of each room.
        got = dr.clean_times(records, 1.0, limit=LEVELS[0], hold=0.0)
        # Clean from the frame after the last dirty one; dirty at the run's
        # last frame, never shown clean.
        firsts = [last_at_or_above(s, LEVELS[0]) + SPACING for s in range(3)]
        want = [t if t <= FRAMES[-1] else np.inf for t in firsts]
        assert np.array_equal(got, want), "case 4 on the lowest rung"

    def test_a_level_equal_to_a_peak_or_to_a_rung(self) -> None:
        """The two edges where a level equals a value the bracket reads.

        Two room series set by hand, read off by ``Synthetic._record``'s loops.
        Room 0's peak lies strictly between two rungs, and the level asked is
        the peak itself: the room reached it, so it is clean only after the
        last time it stood there. Room 1's peak is a rung exactly (a pulse at
        its crest is its height to the last bit), and the level asked is that
        rung: the bracket's two ends are the same level, and the time is the
        lower end's. Each expected value is a scan of the series written here.
        """
        k = 16
        rooms = np.stack(
            [
                pulse(FRAMES, math.sqrt(LEVELS[k] * LEVELS[k + 1]), 10.0, 40.0),
                pulse(FRAMES, LEVELS[k], 10.0, 40.0),  # crest at t = 50 s
            ]
        )
        hand = Synthetic.__new__(Synthetic)
        hand.series = np.zeros((rooms.shape[0], 1, FRAMES.size))
        hand.room = rooms
        hand.run_end = np.full(rooms.shape[0], FRAMES[-1])
        records = hand._record(rooms.shape[0], 1)

        def last_at_or_above(s: int, level: float) -> float:
            """The last frame time room s is at or above ``level``."""
            return float(FRAMES[np.nonzero(rooms[s] >= level)[0][-1]])

        # A level equal to the room's peak, between two rungs.
        s = 0
        level = float(records.room_peak[s])
        assert LEVELS[k] < level < LEVELS[k + 1], "at the peak: branch"
        got = dr.clean_times(records, 1.0, limit=level, hold=0.0)[s]
        assert got == pytest.approx(last_at_or_above(s, level) + SPACING, rel=1e-12), (
            "at the peak"
        )
        assert got > 0.0, "at the peak: reached, so not clean from the start"

        # A level equal to a rung that is also the room's peak.
        s = 1
        assert records.room_peak[s] == LEVELS[k], "on a rung: the peak is the rung"
        assert np.isneginf(records.room_last_above[s, k + 1]), "on a rung: branch"
        got = dr.clean_times(records, 1.0, limit=LEVELS[k], hold=0.0)[s]
        assert got == last_at_or_above(s, LEVELS[k]) + SPACING, "on a rung"

    def test_the_plant_the_last_dirty_frame_fails(self, synthetic: Synthetic) -> None:
        """The plant: clean from the last frame dirty, main's rule before prompt 120."""
        plant = planted(
            "    clean = np.where(above, last + records.frame_interval, 0.0)",
            "    clean = np.where(above, last, 0.0)",
        )
        size = LIMIT / LEVELS[16]
        got = plant.clean_times(synthetic.records, size)
        assert not np.array_equal(got, brute_clean(synthetic, LEVELS[16], HOLD))

    def test_records_without_a_frame_interval_are_refused(
        self, synthetic: Synthetic
    ) -> None:
        records = replace(synthetic.records, frame_interval=None)
        with pytest.raises(ValueError, match="no frame interval"):
            dr.clean_times(records, 1.0)

    @pytest.mark.parametrize(
        ("old", "new", "case"),
        [
            (
                "    above = records.room_peak >= level",
                "    above = records.room_peak > level",
                "at the peak",
            ),
            (
                "fraction = np.where(span > 0.0,",
                "fraction = np.where(span >= 0.0,",
                "on a rung",
            ),
        ],
        ids=["peak_strict", "span_at_zero"],
    )
    def test_the_plants_at_a_peak_or_a_rung_fail(
        self, old: str, new: str, case: str
    ) -> None:
        """The plants: the reached test made strict, and a bracket of zero width divided."""
        plant = planted(old, new)
        original = dr.clean_times
        dr.clean_times = plant.clean_times
        try:
            with pytest.raises(AssertionError, match=case):
                self.test_a_level_equal_to_a_peak_or_to_a_rung()
        finally:
            dr.clean_times = original


@pytest.mark.unit
class TestTheMedian:
    """Prompt 120, AUD-02: the page's "half of all spots", a true median."""

    @pytest.mark.parametrize(
        ("values", "want"),
        [
            ([3.0], 3.0),
            ([4.0, 1.0, 3.0], 3.0),
            ([4.0, 1.0, 3.0, 2.0], 2.5),
            ([1.0, math.inf], math.inf),
            ([1.0, 2.0, math.inf, math.inf], math.inf),
            ([1.0, 2.0, 5.0, math.inf], 3.5),
        ],
    )
    def test_the_middle_values_meaned_on_an_even_count(
        self, values: list[float], want: float
    ) -> None:
        assert dr.median(np.array(values)) == want
        # The count's middle, by the definition: half the values at or below.
        if math.isfinite(want):
            assert float(np.median(values)) == want

    def test_no_value_or_a_nan_is_refused(self) -> None:
        for values in ([], [1.0, math.nan]):
            with pytest.raises(ValueError, match="at least one value and no NaN"):
                dr.median(np.array(values))

    def test_the_plant_the_lower_middle_fails(self) -> None:
        """The plant: the lower of the two middle values, main's page rule."""
        plant = planted(
            "    return float((ordered[middle - 1] + ordered[middle]) / 2.0)",
            "    return float(ordered[middle - 1])",
        )
        assert plant.median(np.array([1.0, 2.0, 3.0, 4.0])) != 2.5


@pytest.mark.unit
class TestThePercentile:
    """Prompt 122, AUD-12: the clean time's tail by the nearest rank, inf kept."""

    @pytest.mark.parametrize(
        ("values", "percent", "want"),
        [
            ([3.0], 90, 3.0),
            (list(range(1, 11)), 90, 9.0),
            (list(range(1, 11)), 91, 10.0),
            (list(range(1, 11)), 100, 10.0),
            (list(range(1, 11)), 1, 1.0),
            (list(range(1, 423)), 90, 380.0),
            (list(range(1, 423)), 95, 401.0),
            ([1.0, 2.0, math.inf, math.inf], 50, 2.0),
            ([1.0, 2.0, math.inf, math.inf], 75, math.inf),
        ],
    )
    def test_the_value_at_the_nearest_rank(
        self, values: list[float], percent: int, want: float
    ) -> None:
        """The value of rank ceil(percent n / 100), counted here by the definition."""
        assert dr.percentile(np.array(values, dtype=np.float64), percent) == want
        ordered = sorted(values)
        at_or_below = sum(v <= want for v in ordered)
        # At least percent of the values at or below it, and fewer below it.
        assert 100 * at_or_below >= percent * len(values)
        assert 100 * sum(v < want for v in ordered) < percent * len(values)

    def test_bad_arguments_are_refused(self) -> None:
        for values in ([], [1.0, math.nan]):
            with pytest.raises(ValueError, match="at least one value and no NaN"):
                dr.percentile(np.array(values), 90)
        for percent in (0, 101, 90.0, True):
            with pytest.raises(ValueError, match="whole number from 1 to 100"):
                dr.percentile(np.array([1.0]), percent)

    def test_the_plant_an_interpolated_percentile_fails(self) -> None:
        """The plant: NumPy's interpolated percentile, which is no value of the set."""
        plant = planted(
            "    return float(ordered[rank - 1])",
            "    return float(np.percentile(ordered, percent))",
        )
        assert plant.percentile(np.arange(1.0, 11.0), 90) != 9.0


@pytest.mark.unit
class TestTheTracingsSpread:
    """Prompt 122, AUD-11: how far apart the spots a tracing leaves are, and when."""

    def _records(self, centres: list[tuple[float, float]]) -> dr.ReleaseRecords:
        delays = np.full((len(centres), 2), 5.0)
        return replace(hand_records(delays), spot_centre=np.array(centres))

    def test_the_widest_pair(self) -> None:
        """The largest distance between two consistent centres, by a loop over every pair."""
        rng = np.random.default_rng(122)
        centres = [tuple(c) for c in rng.uniform(0.0, 8.0, (30, 2))]
        records = self._records(centres)
        consistent = rng.random(30) < 0.4
        want = max(
            math.dist(centres[a], centres[b])
            for a in range(30)
            for b in range(30)
            if consistent[a] and consistent[b]
        )
        assert dr.region_spread(records, consistent) == pytest.approx(want, rel=1e-15)

    def test_one_spot_and_none(self) -> None:
        records = self._records([(1.0, 1.0), (4.0, 5.0)])
        assert dr.region_spread(records, np.array([False, True])) == 0.0
        assert math.isnan(dr.region_spread(records, np.array([False, False])))

    def test_the_release_interval_spans_every_consistent_spot(self) -> None:
        """Earliest of the earliest, latest of the latest, over the spots that fit only."""
        found = dr.Backtrack(
            consistent=np.array([True, False, True]),
            size=np.array([1.0, np.nan, 2.0]),
            release_time=np.array([0.0, np.nan, 3.0]),
            spread=np.array([1.0, np.nan, 1.0]),
            earliest=np.array([-4.0, -99.0, 1.0]),
            latest=np.array([2.0, 99.0, 5.0]),
        )
        assert dr.release_interval(found) == (-4.0, 5.0)
        none = replace(found, consistent=np.zeros(3, dtype=bool))
        assert all(math.isnan(v) for v in dr.release_interval(none))

    def test_the_plant_the_first_pair_only_fails(self) -> None:
        """The plant: the distance from the first consistent spot only, not every pair."""
        plant = planted(
            "    for n in range(centres.shape[0]):",
            "    for n in range(1):",
        )
        # The widest pair, (0, 0) to (4, 4), leaves the first spot out.
        records = self._records([(1.0, 0.0), (0.0, 0.0), (4.0, 4.0)])
        everyone = np.ones(3, dtype=bool)
        assert dr.region_spread(records, everyone) == math.sqrt(32.0)
        assert plant.region_spread(records, everyone) == 5.0

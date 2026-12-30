"""Tests of the comparator of REQ-N03 level 2 (``scripts/compare_runs.py``, ADR-017 H).

The measures first, on planted arrays: a difference read the same whichever its
sign, a time reached in one run only read as a move of infinity (a move that
straddles a threshold), a move across an interval's end read in the step of the
later time, and a field in each of the three tiers. Test 85 S1 found these
unpinned in prompt 85's comparators, from which these come.

Then whole run files: one short dust release on 80x30 run on the reference, and
copies of its file with one record planted, each of which the comparison must
read as the failing verdict of its kind (a decision, a field, a stop, a budget
verdict and the closure), and the unchanged copy as a pass, bit for bit.
"""

import json
import math
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_runs  # noqa: E402 -- scripts/ is not a package; path set above
from compare_runs import (  # noqa: E402 -- follows sys.path.insert
    BAND,
    BETWEEN,
    BEYOND,
    BUDGET,
    CLOSED,
    CONCENTRATION,
    DECISION,
    FIELD,
    INSIDE,
    LEFTOVER,
    POINTWISE,
    STOP,
    Comparison,
    Item,
    Moves,
    check_band,
    compare,
    grid_index,
    index_moves,
    moved,
    pointwise,
    relative,
    tier,
)

from src.config import SimConfig  # noqa: E402 -- follows sys.path.insert
from src.io_manager import (  # noqa: E402 -- follows sys.path.insert
    BUDGET_TERMS,
    ArrivalRecord,
    RunFile,
    SweepCounts,
    config_text,
)
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert
from src.monitor import sensor_cells  # noqa: E402 -- follows sys.path.insert
from src.placement import (  # noqa: E402 -- follows sys.path.insert
    ClearUnits,
    arrival_from_run,
    clear_units,
)
from src.time_integration import Provenance, run  # noqa: E402
from validation.transport_cases import conservation_keys  # noqa: E402

CONFIGS = ROOT / "configs"
# A stored budget's terms by name: the leftover's running absolute sum follows the
# leftover since prompt 121, so neither the content nor the leftover is the last.
CURRENT = BUDGET_TERMS.index("current")
LEFTOVER_TERM = BUDGET_TERMS.index("leftover")
PROVENANCE = Provenance("test", "2026-11-26T00:00:00", "test-machine", 0)


# ---- The measures --------------------------------------------------------------


@pytest.mark.unit
def test_relative_reads_a_difference_of_either_sign_the_same() -> None:
    """A cell moved up or down by d reads as d over the largest magnitude.

    Defect caught: the difference taken signed, which reads a field the port
    lowered as no difference (test 85 S1, P14).
    """
    a = np.linspace(1.0, 10.0, 12).reshape(3, 4)
    up, down = a.copy(), a.copy()
    up[1, 2] += 1e-9
    down[1, 2] -= 1e-9
    assert relative(a, a.copy()) == 0.0
    assert relative(a, up) == pytest.approx(1e-10, rel=1e-6)
    assert relative(a, down) == pytest.approx(1e-10, rel=1e-6)
    # A negative field: the scale is its largest magnitude, not its largest value.
    assert relative(-a, -up) == pytest.approx(1e-10, rel=1e-6)


@pytest.mark.unit
def test_relative_reads_a_change_of_kind_as_infinite() -> None:
    """A value gone non-finite, an infinity changed, a shape changed: infinity.

    NaN where both are NaN and an infinity where both hold it compare equal.
    Defect caught: prompt 85's measure, which compared the finite entries of
    both and so read a cell the port made NaN as no difference.
    """
    a = np.array([[1.0, 2.0], [np.nan, np.inf]])
    assert relative(a, a.copy()) == 0.0
    gone = a.copy()
    gone[0, 0] = np.nan
    assert relative(a, gone) == math.inf
    flipped = a.copy()
    flipped[1, 1] = -np.inf
    assert relative(a, flipped) == math.inf
    assert relative(a, np.ones((2, 3))) == math.inf
    assert relative(np.zeros(3), np.array([0.0, 1e-300, 0.0])) == math.inf


@pytest.mark.unit
def test_pointwise_reads_either_sign_above_the_floor_only() -> None:
    """The largest |b - a| / |a| where |a| is at least the floor, either sign."""
    a = np.array([1.0, 100.0, 0.5])
    b = np.array([1.0 - 1e-6, 100.0 + 2e-6, 0.5 + 1.0])
    assert pointwise(a, b, 0.9) == pytest.approx(1e-6, rel=1e-6)
    assert pointwise(a, b, 0.4) == pytest.approx(2.0, rel=1e-12)
    assert pointwise(a, b, 1000.0) == 0.0
    assert pointwise(a, np.array([np.nan, 100.0, 0.5]), 0.9) == math.inf


@pytest.mark.unit
@pytest.mark.parametrize("name", list(BAND))
def test_tier_reads_each_of_the_three(name: str) -> None:
    """At or below the spread inside; to the limit between; above it beyond.

    Defect caught: the two bounds swapped, which reads a difference ten times
    the spread as inside it.
    """
    spread, limit = BAND[name]
    assert spread < limit
    assert tier(0.0, name) == INSIDE
    assert tier(spread, name) == INSIDE
    assert tier(spread * 1.01, name) == BETWEEN
    assert tier(limit, name) == BETWEEN
    assert tier(limit * 1.01, name) == BEYOND
    assert tier(math.inf, name) == BEYOND


@pytest.mark.unit
def test_check_band_accepts_the_band_and_a_spread_at_its_limit() -> None:
    """The comparator's own band passes, and so does a spread equal to its limit."""
    check_band()
    check_band({name: (limit, limit) for name, (_, limit) in BAND.items()})


@pytest.mark.unit
@pytest.mark.parametrize("name", list(BAND))
@pytest.mark.parametrize(
    "spread", [1.01, math.nan, -1.0], ids=["above", "nan", "negative"]
)
def test_check_band_refuses_a_spread_above_its_limit(name: str, spread: float) -> None:
    """A spread above its limit (or not a spread) on any field is refused by name.

    Defect caught: prompt 97's probe set the 320x120 pointwise concentration's
    first tier to 4.8e-6 and the leftover's to 7.6e-8, above their limits of
    1e-6 and 1e-8, so a field beyond its limit read as inside its spread.
    """
    band = dict(BAND)
    limit = band[name][1]
    band[name] = (spread * limit, limit)
    with pytest.raises(ValueError, match="spread exceeds its limit") as refused:
        check_band(band)
    message = str(refused.value)
    assert f"{name} (spread" in message
    assert message.count("(spread") == 1


@pytest.mark.unit
def test_check_band_names_every_field_above_its_limit() -> None:
    """A band with every field's spread above its limit is refused naming each one.

    Defect caught: a refusal that stops at, or names only, the first wrong
    field (test 97 S3), so a band read against several grids' spreads shows one
    fault per run.
    """
    band = {name: (2.0 * limit, limit) for name, (_, limit) in BAND.items()}
    with pytest.raises(ValueError, match="spread exceeds its limit") as refused:
        check_band(band)
    message = str(refused.value)
    for name in BAND:
        assert f"{name} (spread" in message
    assert message.count("(spread") == len(BAND)


@pytest.mark.unit
def test_check_band_accepts_a_spread_of_zero() -> None:
    """A measured spread of exactly zero is a band, and is accepted.

    Defect caught: the lower bound written ``0.0 < spread`` (review 97 S10),
    which refuses a field that no variant moved.
    """
    check_band({name: (0.0, limit) for name, (_, limit) in BAND.items()})
    check_band({name: (-0.0, limit) for name, (_, limit) in BAND.items()})


@pytest.mark.unit
def test_check_band_refuses_a_limit_that_is_not_finite() -> None:
    """An infinite limit bounds nothing and is refused."""
    band = dict(BAND)
    band[POINTWISE] = (band[POINTWISE][0], math.inf)
    with pytest.raises(ValueError, match="spread exceeds its limit"):
        check_band(band)


@pytest.mark.unit
def test_compare_refuses_a_band_beyond_its_limit_before_reading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``compare`` checks the module's band before it opens either file.

    Defect caught: the refusal left out of ``compare``, so a caller that patches
    ``BAND`` with a grid's spreads, as prompt 97's probe did, is not refused.
    """
    monkeypatch.setitem(compare_runs.BAND, POINTWISE, (4.8e-6, 1.0e-6))
    absent = tmp_path / "absent.h5"
    with pytest.raises(ValueError, match="concentration, pointwise"):
        compare(absent, absent)


# Two intervals: ten steps of 0.1 s to 1.0 s, then five of 0.2 s to 2.0 s.
TIMES = np.concatenate([np.linspace(0.0, 1.0, 11), np.linspace(1.2, 2.0, 5)])


@pytest.mark.unit
def test_grid_index_is_the_nearest_time_and_keeps_never_and_none() -> None:
    """A time falls on the grid time nearest it; inf and NaN stay as given.

    A time that was added to and subtracted from (latency plus onset) is a
    rounding off its step and still falls on that step. Defect caught: the first
    time at or after it, which puts a time a rounding above its step on the
    next one, and so reads a decision that did not move as moved by one.
    """
    wobble = 1.0 + 4.0e-16
    times = np.array([0.0, 0.1 * wobble, 1.0, 1.0 / wobble, 1.2, 2.0, np.inf, np.nan])
    index = grid_index(TIMES, times)
    np.testing.assert_array_equal(index[:6], [0, 1, 10, 10, 11, 15])
    assert index[6] == math.inf and math.isnan(index[7])
    # A time before the first grid time, or past the last, falls on the end one.
    np.testing.assert_array_equal(grid_index(TIMES, np.array([-1.0, 5.0])), [0, 15])
    assert grid_index(TIMES, np.array([0.45]))[0] in (4, 5)
    with pytest.raises(ValueError, match="at least one"):
        grid_index(np.array([]), np.array([1.0]))


@pytest.mark.unit
def test_index_moves_count_the_steps_between_the_indexes_across_a_switch() -> None:
    """Across the switch a time moved from 1.0 s to 1.2 s is one step, either way.

    The two are steps 10 and 11 of the run, whatever their lengths. Defect
    caught: the move read in a step's length (two steps from the earlier time's
    0.1 s, or half a step), or as signed (minus one).
    """
    ref = np.array([1.0, 1.2, 0.5, 0.5])
    other = np.array([1.2, 1.0, 0.7, 0.3])
    np.testing.assert_array_equal(index_moves(ref, other, TIMES), [1.0, 1.0, 2.0, 2.0])


@pytest.mark.unit
def test_index_moves_read_each_run_on_its_own_grid() -> None:
    """Two runs whose steps differ: a time is a step of its own run.

    The other run's steps are twice as long, so its step 5 is at 1.0 s where
    the reference's step 10 is: the index differs by five, not zero.
    """
    other_grid = np.linspace(0.0, 2.0, 11)
    moves = index_moves(np.array([1.0]), np.array([1.0]), TIMES, other_grid)
    assert moves[0] == 5.0
    assert index_moves(np.array([1.0]), np.array([1.0]), TIMES, TIMES)[0] == 0.0


@pytest.mark.unit
def test_a_threshold_crossed_in_one_run_only_is_a_move_of_infinity() -> None:
    """A time in one run and never in the other moves by infinity, either way.

    Both never is no move; both NaN (a SOLID cell) is not compared. Defect
    caught: a straddling move read as no move (test 85 S1, P17).
    """
    ref = np.array([0.5, np.inf, np.inf, np.nan, 0.5])
    other = np.array([np.inf, 0.5, np.inf, np.nan, 0.5])
    out = moved(ref, other, 0.1)
    assert out[0] == math.inf and out[1] == math.inf
    assert out[2] == 0.0 and math.isnan(out[3]) and out[4] == 0.0
    counts = Moves.of(out)
    assert (counts.compared, counts.one, counts.more, counts.only) == (4, 0, 0, 2)
    assert not counts.equal


@pytest.mark.unit
def test_moves_count_one_step_more_and_the_largest() -> None:
    """One is any move up to a step, more is above it; a fraction is not no move.

    Defect caught: a move rounded to the nearest step, which reads 0.4 of a
    step as none (test 96 B1).
    """
    counts = Moves.of(np.array([0.0, 0.4, 1.0, 2.0, 3.0, np.nan]))
    assert (counts.compared, counts.one, counts.more, counts.only) == (5, 2, 2, 0)
    assert counts.largest == 3.0
    assert Moves.of(np.zeros(4)).equal
    assert not Moves.of(np.array([0.0, 0.4])).equal
    assert not Moves.of(np.array([0.0, 2.0])).equal


def _stop(apart: int) -> Item:
    return Item("stop", "s", apart <= 1, {"kind": STOP, "apart": apart})


@pytest.mark.unit
def test_a_middle_tier_field_passes_only_when_an_outer_stop_is_one_apart() -> None:
    """Explained by a stop one apart; not by equal stops, nor by stops two apart.

    Beyond the limit fails whatever the stops say.
    """
    assert compare_runs._explained([_stop(0), _stop(1)])
    assert not compare_runs._explained([_stop(0), _stop(0)])
    assert not compare_runs._explained([_stop(1), _stop(2)])
    assert not compare_runs._explained([])
    spread, limit = BAND["u"]
    inside = compare_runs._field("u", spread, "u", False, "")
    between = compare_runs._field("u", spread * 2, "u", False, "")
    explained = compare_runs._field("u", spread * 2, "u", True, "")
    beyond = compare_runs._field("u", limit * 2, "u", True, "")
    assert inside.passed and inside.detail["tier"] == INSIDE
    assert not between.passed and between.detail["tier"] == BETWEEN
    assert explained.passed
    assert not beyond.passed and beyond.detail["tier"] == BEYOND


@pytest.mark.unit
def test_the_verdict_names_each_failing_kind_once() -> None:
    """PASS with no failing item; FAIL naming each kind once, in the items' order."""
    good = Item("decision", "a", True, {"kind": DECISION})
    assert Comparison([good], {}).verdict == "PASS"
    items = [
        Item("stop", "s", False, {"kind": STOP}),
        Item("field", "f", False, {"kind": FIELD, "tier": BEYOND}),
        Item("field", "g", False, {"kind": FIELD, "tier": BEYOND}),
        good,
    ]
    comparison = Comparison(items, {})
    assert comparison.failures == [STOP, FIELD]
    assert comparison.verdict == f"FAIL: {STOP}; {FIELD}"
    assert not comparison.first_tier


# ---- Whole run files -----------------------------------------------------------


def _prebuilt(name: str) -> Path | None:
    """A run file built once for many runs of these tests, or None.

    ``CFD_COMPARE_RUNS`` names a folder that holds ``dust.h5`` and ``clean.h5``,
    made by this module's fixtures on the same commit (the planted-defect runner
    of ``docs/reports/probe96/variants96.py`` builds them once for its
    comparator plants, none of which changes how a run is made). The tests only
    copy from them.
    """
    folder = os.environ.get("CFD_COMPARE_RUNS")
    path = None if folder is None else Path(folder) / name
    return path if path is not None and path.exists() else None


def build_dust(path: Path) -> None:
    """A short dust release on 80x30 from rest, on the reference, written to PATH.

    The release from 2 s to 6 s and the run to 10.6 s, so that its maps and the
    clear times have entries and its last stored frame lies close to the one
    before it (the last gap is 0.02 of the spacing, as in every product run,
    whose last step ends between two frames); the grid and the tolerance are
    the suite's coarse ones (``tests/test_time_integration.py``).
    """
    raw = yaml.safe_load(
        (CONFIGS / "scenario_equipment_dust.yaml").read_text(encoding="utf-8")
    )
    raw["scenario"]["base"] = str(CONFIGS / "clean_room_default.yaml")
    raw["domain"] = {"nx": 80, "ny": 30}
    raw["solver"]["mass_imbalance_tol"] = (
        conservation_keys()["conservation_limit"] * 1.2 * (0.1 * 0.1) / 60.0
    )
    raw["solver"]["t_end"] = 10.6
    raw["scenario"]["events"][0]["start"] = 2.0
    raw["scenario"]["events"][0]["duration"] = 4.0
    run(SimConfig.from_dict(raw), path, provenance=PROVENANCE)


def build_clean(path: Path, dust: Path) -> None:
    """A clean-out on 80x30 to 30 s on the dust release's flow state, written to PATH.

    The flow state is the dust release's (``flows_from``: a source and an
    initial condition change no boundary), so only the march is run. Its
    sensors open and close alerts and read a 100:1 recovery before 30 s.
    """
    raw = yaml.safe_load(
        (CONFIGS / "scenario_clean_out.yaml").read_text(encoding="utf-8")
    )
    raw["scenario"]["base"] = str(CONFIGS / "clean_room_default.yaml")
    raw["domain"] = {"nx": 80, "ny": 30}
    raw["solver"]["mass_imbalance_tol"] = (
        conservation_keys()["conservation_limit"] * 1.2 * (0.1 * 0.1) / 60.0
    )
    raw["solver"]["t_end"] = 30.0
    run(SimConfig.from_dict(raw), path, flows_from=dust, provenance=PROVENANCE)


def build_runs(folder: Path) -> None:
    """Both fixtures' run files in FOLDER, for ``CFD_COMPARE_RUNS`` (``_prebuilt``)."""
    folder.mkdir(parents=True, exist_ok=True)
    build_dust(folder / "dust.h5")
    build_clean(folder / "clean.h5", folder / "dust.h5")


@pytest.fixture(scope="module")
def dust(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The short dust release (``build_dust``)."""
    if (built := _prebuilt("dust.h5")) is not None:
        return built
    path = tmp_path_factory.mktemp("dust") / "dust.h5"
    build_dust(path)
    return path


def _copy(source: Path, tmp_path: Path, name: str) -> Path:
    out = tmp_path / f"{name}.h5"
    shutil.copy(source, out)
    return out


def _flow_group(handle: h5py.File) -> h5py.Group:
    (key,) = list(handle["flow"])
    return handle["flow"][key]


def _move_outer(group: h5py.Group, by: int) -> None:
    """A flow state's outer count moved by BY, as a run that stopped elsewhere.

    The state's convergence record (prompt 117) holds one residual per outer
    iteration of the state it was written with, and the run file refuses it
    against another count, so a forged count drops it: the state then reads
    as written before the record, which the comparison does not read.
    """
    group.attrs["outer"] = int(group.attrs["outer"]) + by
    if by and "convergence" in group:
        del group["convergence"]


@pytest.mark.integration
def test_a_copy_passes_bit_for_bit(dust: Path, tmp_path: Path) -> None:
    """The run against its own copy: PASS, every field inside, every record bitwise."""
    comparison = compare(dust, _copy(dust, tmp_path, "copy"))
    assert comparison.verdict == "PASS"
    assert comparison.first_tier
    assert comparison.bitwise and all(comparison.bitwise.values())
    names = [item.name for item in comparison.items]
    # The run reaches what the items read: finite arrival times and clear times.
    assert any(name.startswith("arrival times") for name in names)
    assert any(name.startswith("cells' clear times") for name in names)
    arrival = next(i for i in comparison.items if i.name.startswith("arrival times"))
    assert arrival.detail["compared"] > 0
    # What "equal" covers: the cells the release reached, the same on both sides.
    assert arrival.detail["reached, ref"] == arrival.detail["reached, other"] > 0
    assert arrival.detail["reached, ref"] < arrival.detail["compared"]


@pytest.mark.integration
def test_the_report_says_the_convergence_record_is_not_compared(
    dust: Path, tmp_path: Path
) -> None:
    """Prompt 118's preamble c: the record's silence never reads as convergence matched.

    Against a copy whose flow state's convergence record holds another path
    to the same stop (its residual series reversed, its readings changed),
    the verdict is unchanged and the report's last line says the record is
    not compared and why. Defects caught: the line dropped from the report;
    the record read into a verdict the report does not say it reads.
    """

    def other_path(handle: h5py.File) -> None:
        record = _flow_group(handle)["convergence"]
        residuals = record["residual_history"][()]
        assert residuals.size > 1
        record["residual_history"][...] = residuals[::-1]
        readings = record["readings"].attrs
        for name in list(readings):
            readings[name] = 2.0 * float(readings[name])

    other = _planted(dust, tmp_path, "other_path", other_path)
    comparison = compare(dust, other)
    assert comparison.verdict == compare(dust, dust).verdict == "PASS"
    lines = compare_runs.report(comparison)
    assert lines[-1] == compare_runs.NOT_COMPARED
    assert "convergence record" in lines[-1]
    assert "different orders" in lines[-1]
    assert [line for line in lines[:-1] if "convergence" in line] == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("factor", "level"),
    [(1.0e-8, INSIDE), (3.0e-7, BETWEEN), (1.0e-5, BEYOND)],
)
def test_a_class_field_moved_reads_in_its_tier(
    dust: Path, tmp_path: Path, factor: float, level: str
) -> None:
    """Class 2's frames scaled by 1 + f: inside passes, between and beyond fail.

    Between fails here because every stop is equal, so none explains it.
    """
    other = _copy(dust, tmp_path, "class")
    with h5py.File(other, "r+") as handle:
        data = handle["transport/C_2"]
        data[...] = data[...] * (1.0 + factor)
    comparison = compare(dust, other)
    item = next(
        i for i in comparison.items if i.name.startswith("concentration, every")
    )
    assert item.detail["tier"] == level
    assert item.detail["difference"] == pytest.approx(factor, rel=1e-3)
    if level == INSIDE:
        assert comparison.verdict == "PASS"
        assert not comparison.bitwise["frames"]
    else:
        assert FIELD in comparison.failures


@pytest.mark.integration
@pytest.mark.parametrize(("outer", "passes"), [(0, False), (1, True), (2, False)])
def test_a_flow_field_in_the_middle_tier_needs_an_outer_stop_one_apart(
    dust: Path, tmp_path: Path, outer: int, passes: bool
) -> None:
    """u scaled by 1 + 2e-9, the outer count moved by 0, 1 or 2.

    One apart explains the field and passes; equal counts leave it unexplained;
    two apart fails the stop and explains nothing.
    """
    other = _copy(dust, tmp_path, "flow")
    with h5py.File(other, "r+") as handle:
        group = _flow_group(handle)
        group["u_faces"][...] = group["u_faces"][...] * (1.0 + 2.0e-9)
        _move_outer(group, outer)
    comparison = compare(dust, other)
    item = next(i for i in comparison.items if i.name.startswith("u, state"))
    assert item.detail["tier"] == BETWEEN
    assert (comparison.verdict == "PASS") is passes
    if outer == 2:
        assert comparison.failures[0] == STOP
    if outer == 0:
        assert comparison.failures == [FIELD]


def _scaled_class_frames(handle: h5py.File, factor: float) -> None:
    """Every class's frames scaled by 1 + factor: the concentration's two items move."""
    for name in handle["transport"]:
        if name.startswith("C_"):
            data = handle["transport"][name]
            data[...] = data[...] * (1.0 + factor)


def _scaled_sensor_channels(handle: h5py.File, factor: float) -> None:
    """The sensor channels scaled by 1 + factor."""
    data = handle["transport/sensors/channels"]
    data[...] = data[...] * (1.0 + factor)


def _moved_leftover(handle: h5py.File, factor: float) -> None:
    """Class 0's leftover raised by factor of its supply, the content lowered by as much.

    The budget still closes (the residual is unchanged), so only the leftover's
    change and, past REQ-T05's limit, the verdict move.
    """
    budgets = handle["transport/budgets"]
    values = budgets[...]
    supplied = values[-1, 0, 0] + values[-1, 0, 1] + values[-1, 0, 3]
    values[-1, 0, LEFTOVER_TERM] += factor * supplied
    values[-1, 0, CURRENT] -= factor * supplied
    budgets[...] = values


@pytest.mark.integration
@pytest.mark.parametrize(
    ("plant", "prefix"),
    [
        (_scaled_class_frames, "concentration, every"),
        (_scaled_class_frames, "concentration, pointwise"),
        (_scaled_sensor_channels, "sensor channels"),
        (_moved_leftover, "leftover / supplied"),
    ],
    ids=["frames", "pointwise", "sensors", "leftover"],
)
@pytest.mark.parametrize("outer", [0, 1])
def test_a_class_field_in_the_middle_tier_is_not_explained_by_the_outer_count(
    dust: Path,
    tmp_path: Path,
    plant: Callable[[h5py.File, float], None],
    prefix: str,
    outer: int,
) -> None:
    """A class field between its spread and its limit fails, one outer count apart or not.

    ADR-017 H lets the stop counts explain a middle-tier field only when they
    are of the kind that moved it that far in the probe: an outer count one
    apart moved the class fields by 2.7e-11 at most, inside their first tier,
    and a Jacobi sweep, which a run file does not record, moved them further.
    So the comparator reads the field as beyond the limit and says why, where
    the same count explains a flow field. The leftover moves by 3e-9 of the
    supply, the others by 3e-7.

    Defect caught: the flag that explains a flow field handed to a class field
    (test 96 B1), at each of the four items that read it.
    """
    other = _copy(dust, tmp_path, "middle")
    factor = 3.0e-9 if plant is _moved_leftover else 3.0e-7
    with h5py.File(other, "r+") as handle:
        plant(handle, factor)
        group = _flow_group(handle)
        _move_outer(group, outer)
    comparison = compare(dust, other)
    item = next(i for i in comparison.items if i.name.startswith(prefix))
    assert item.detail["tier"] == BETWEEN
    assert not item.passed
    assert item.detail["explained by the stops"] is False
    if plant is _scaled_sensor_channels:
        assert item.detail["note"] == compare_runs.MIDDLE_TIER_NOTE
    else:
        # A class field says why the counts do not explain it: the product room
        # has no measured effect of one flipped stop since prompt 121 (and 80x30
        # had none before it, prompt 99).
        assert item.detail["note"].startswith(compare_runs.MIDDLE_TIER_NOTE)
        assert compare_runs.ROOM_UNMEASURED in item.detail["note"]
    assert FIELD in comparison.failures
    # The stop is within one: it is the field that fails, not the stop.
    assert STOP not in comparison.failures


@pytest.mark.integration
def test_a_class_field_inside_its_spread_passes_with_the_outer_count_one_apart(
    dust: Path, tmp_path: Path
) -> None:
    """The control: the same plant at a hundredth of the size is inside and passes."""
    other = _copy(dust, tmp_path, "inside")
    with h5py.File(other, "r+") as handle:
        _scaled_class_frames(handle, 3.0e-9)
        group = _flow_group(handle)
        _move_outer(group, 1)
    assert compare(dust, other).verdict == "PASS"


@pytest.mark.integration
def test_a_stop_for_another_reason_fails(dust: Path, tmp_path: Path) -> None:
    """The same outer count, another reason: a stop that differs."""
    other = _copy(dust, tmp_path, "reason")
    with h5py.File(other, "r+") as handle:
        _flow_group(handle).attrs["stop_reason"] = "velocity_step_below_tol"
    assert compare(dust, other).failures == [STOP]


def _arrival_planted(dust: Path, tmp_path: Path, name: str, change: str) -> Comparison:
    other = _copy(dust, tmp_path, name)
    with h5py.File(other, "r+") as handle:
        maps = handle["arrival/first_above"]
        values = maps[...]
        times = handle["transport/sensors/times"][...]
        index = tuple(np.argwhere(np.isfinite(values) & (values > times[1]))[0])
        if change == "later":
            at = int(np.searchsorted(times, values[index]))
            values[index] = times[at + 1]
        else:
            values[index] = np.inf
        maps[...] = values
    return compare(dust, other)


@pytest.mark.integration
@pytest.mark.parametrize("change", ["later", "never"])
def test_an_arrival_moved_one_step_or_never_reached_fails(
    dust: Path, tmp_path: Path, change: str
) -> None:
    """One cell's arrival a step later, or never: a decision that differs.

    Defects caught: a move of one step read as none; a threshold crossed in one
    run only read as no move.
    """
    comparison = _arrival_planted(dust, tmp_path, change, change)
    assert comparison.failures == [DECISION]
    item = next(i for i in comparison.items if i.name.startswith("arrival times"))
    if change == "later":
        assert (item.detail["moved one"], item.detail["one only"]) == (1, 0)
        assert item.detail["reached, ref"] == item.detail["reached, other"]
    else:
        assert (item.detail["moved one"], item.detail["one only"]) == (0, 1)
        # A cell the reference reaches and the other never does.
        assert item.detail["reached, ref"] == item.detail["reached, other"] + 1


@pytest.mark.integration
def test_an_alert_the_reference_did_not_open_fails(dust: Path, tmp_path: Path) -> None:
    """An alert added to the other run's table: a decision that differs."""
    other = _copy(dust, tmp_path, "alert")
    with h5py.File(other, "r+") as handle:
        group = handle["transport/alerts"]
        times = handle["transport/sensors/times"][...]
        row = {
            "step_on": (np.int64, 5),
            "step_off": (np.int64, 7),
            "size_class": (np.int64, 0),
            "sensor": (np.int64, 0),
            "t_on": (np.float64, times[5]),
            "t_off": (np.float64, times[7]),
            "reading_on": (np.float64, 1.0e9),
            "peak": (np.float64, 1.0e9),
            "peak_t": (np.float64, times[5]),
        }
        for column, (dtype, value) in row.items():
            old = group[column][...]
            del group[column]
            group.create_dataset(column, data=np.append(old, value).astype(dtype))
    comparison = compare(dust, other)
    assert comparison.failures == [DECISION]
    item = next(i for i in comparison.items if i.name.startswith("alerts'"))
    assert item.detail["one only"] == 2


@pytest.mark.integration
def test_a_leftover_beyond_req_t05_fails_the_budget_verdict(
    dust: Path, tmp_path: Path
) -> None:
    """Class 0's leftover at the end set to a thousandth of its supply.

    Its verdict against REQ-T05 differs (and so do the closure and the
    leftover's change, which move with it).
    """
    other = _copy(dust, tmp_path, "leftover")
    with h5py.File(other, "r+") as handle:
        budgets = handle["transport/budgets"]
        values = budgets[...]
        supplied = values[-1, 0, 0] + values[-1, 0, 1] + values[-1, 0, 3]
        values[-1, 0, LEFTOVER_TERM] = 1.0e-3 * supplied
        budgets[...] = values
    comparison = compare(dust, other)
    assert BUDGET in comparison.failures
    item = next(
        i for i in comparison.items if i.name.startswith("every class's budget")
    )
    assert item.detail["ref"][0] is True and item.detail["other"][0] is False


@pytest.mark.integration
def test_a_budget_that_does_not_close_fails_the_closure(
    dust: Path, tmp_path: Path
) -> None:
    """Class 0's content at the end moved by a billionth of its supply: no closure.

    Nothing else moves: the verdict's one failing kind is the closure.
    """
    other = _copy(dust, tmp_path, "closure")
    with h5py.File(other, "r+") as handle:
        budgets = handle["transport/budgets"]
        values = budgets[...]
        supplied = values[-1, 0, 0] + values[-1, 0, 1] + values[-1, 0, 3]
        values[-1, 0, CURRENT] += 1.0e-9 * supplied
        budgets[...] = values
    comparison = compare(dust, other)
    assert comparison.failures == [CLOSED]


def _quiet_cell(path: Path) -> tuple[int, int, int, float, np.ndarray]:
    """A cell of the last channel that the run never reads above after the release.

    Returns its class (the channel's), its (j, i), the class's threshold and the
    stored frames' times.
    """
    units = clear_units({"run": path})
    with h5py.File(path, "r") as handle:
        thresholds = handle["arrival/thresholds"][()]
        times = handle["transport/times"][()]
    k = len(thresholds) - 1
    quiet = np.argwhere(units.clear[k] == units.ends[k])
    j, i = (int(v) for v in quiet[len(quiet) // 2])
    return k, j, i, float(thresholds[k]), times


@pytest.mark.integration
def test_a_clear_time_that_moves_onto_the_last_frame_is_a_move_of_one(
    dust: Path, tmp_path: Path
) -> None:
    """A cell's clear time from the second-to-last frame to the last fails the item.

    One cell is put at twice its threshold on the third-to-last frame in both
    files and on the second-to-last in one, so its clear time is the
    second-to-last frame's in the first and the last frame's in the second. The
    last stored frame is the run's last step, 0.02 of the spacing after the one
    before it, so the move is a fiftieth of the unit the old reading used (the
    largest gap) and rounded to none (test 96 B1, ``own_clear2.py``). A decision
    is equal only when it falls at the same frame (ADR-017 H, item 1).

    Defect caught: a clear time's move counted in the largest gap between
    frames.
    """
    k, j, i, threshold, times = _quiet_cell(dust)
    gap = float(times[-1] - times[-2])
    assert gap < 0.1 * float(np.diff(times).max()), "the premise: a short last gap"
    first = _copy(dust, tmp_path, "clear_a")
    second = _copy(dust, tmp_path, "clear_b")
    for path, frames in ((first, (-3,)), (second, (-3, -2))):
        with h5py.File(path, "r+") as handle:
            for frame in frames:
                handle[f"transport/C_{k}"][frame, j, i] = 2.0 * threshold
    comparison = compare(first, second)
    cells = next(x for x in comparison.items if x.name.startswith("cells' clear"))
    assert (cells.detail["moved one"], cells.detail["moved more"]) == (1, 0)
    assert cells.detail["one only"] == 0
    assert not cells.passed
    assert DECISION in comparison.failures


def _named_core(path: Path) -> None:
    """Rewrite the run file's stored configuration to name ``solver.backend: core``."""
    mapping = RunFile(path).read_config().mapping
    mapping["solver"]["backend"] = "core"
    with h5py.File(path, "r+") as handle:
        del handle["config/yaml"]
        handle["config"].create_dataset("yaml", data=config_text(mapping))


@pytest.mark.integration
def test_a_core_run_file_is_read_where_the_core_is_not_built(
    dust: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file whose configuration names the core is compared and analysed without it.

    The comparator, the arrival maps and the clear times each rebuild a
    ``SimConfig`` from the stored mapping. Where ``_cfdcore`` cannot be imported
    (Windows) they still read it; only building a core solver or march refuses
    (test 96 S4, review 96 S5). The module is hidden, so this holds where the
    core is built too.

    Defect caught: the module looked for when a configuration loads.
    """
    other = _copy(dust, tmp_path, "core_named")
    _named_core(other)
    monkeypatch.setitem(sys.modules, "_cfdcore", None)
    assert RunFile(other).read_config().mapping["solver"]["backend"] == "core"
    assert compare_runs.Run(other).config.backend == "core"
    assert arrival_from_run(other).maps.shape[0] == 1
    assert clear_units({"run": other}).clear.shape[0] == 5
    comparison = compare(dust, other)
    assert comparison.verdict == "PASS"


# ---- Every item pinned (test 96 B2, review 96 B2 and B3) ----------------------
#
# One planted run-file test per item the comparator reports, each of which fails
# under the defect that reads the item wrongly or not at all. They run on the
# dust release above and on a short clean-out on the same flow state, which has
# the alerts, the recovery times and the clean-out's clear times the dust release
# lacks.


@pytest.fixture(scope="module")
def clean(dust: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The clean-out on the dust release's flow state (``build_clean``)."""
    if (built := _prebuilt("clean.h5")) is not None:
        return built
    path = tmp_path_factory.mktemp("clean") / "clean.h5"
    build_clean(path, dust)
    return path


def _planted(source: Path, tmp_path: Path, name: str, change: Callable) -> Path:
    """A copy of SOURCE with CHANGE applied to its open file."""
    other = _copy(source, tmp_path, name)
    with h5py.File(other, "r+") as handle:
        change(handle)
    return other


def _item(comparison: Comparison, prefix: str) -> Item:
    """The one item whose name starts with PREFIX."""
    (item,) = [i for i in comparison.items if i.name.startswith(prefix)]
    return item


def _supplied(values: np.ndarray, frame: int, k: int = 0) -> float:
    """Class K's particles supplied by FRAME: initial, inflow and source."""
    return float(values[frame, k, 0] + values[frame, k, 1] + values[frame, k, 3])


def _scale_dataset(name: str, factor: float) -> Callable[[h5py.File], None]:
    def change(handle: h5py.File) -> None:
        data = handle[name]
        data[...] = data[...] * (1.0 + factor)

    return change


# -- The decisions --


@pytest.mark.integration
def test_an_arrival_moved_by_more_than_one_step_fails(
    dust: Path, tmp_path: Path
) -> None:
    """One cell's arrival three steps later: a move of more than one, counted so.

    Defect caught: a move of more than one step read as equal.
    """

    def change(handle: h5py.File) -> None:
        maps = handle["arrival/first_above"]
        values = maps[...]
        times = handle["transport/sensors/times"][...]
        index = tuple(np.argwhere(np.isfinite(values) & (values > times[1]))[0])
        at = int(np.searchsorted(times, values[index]))
        values[index] = times[at + 3]
        maps[...] = values

    comparison = compare(dust, _planted(dust, tmp_path, "three", change))
    item = _item(comparison, "arrival times")
    assert (item.detail["moved one"], item.detail["moved more"]) == (0, 1)
    assert item.detail["largest"] == pytest.approx(3.0)
    assert not item.passed and comparison.failures == [DECISION]


def _alert_row(handle: h5py.File) -> int:
    """The alert that opens and closes with room between, alone of its sensor and class."""
    group = handle["transport/alerts"]
    on, off = group["step_on"][()], group["step_off"][()]
    key = list(
        zip(group["sensor"][()].tolist(), group["size_class"][()].tolist(), strict=True)
    )
    for row in np.argsort(on):
        if key.count(key[row]) == 1 and off[row] - on[row] > 3:
            return int(row)
    raise AssertionError("no alert of the clean-out opens and closes on its own")


def _move_alert(handle: h5py.File, column: str) -> None:
    """The alert row's opening (``step_on``) or closing (``step_off``) a step later."""
    group = handle["transport/alerts"]
    times = handle["transport/sensors/times"][()]
    row = _alert_row(handle)
    steps, stamps = group[column][()], group["t_" + column[5:]][()]
    steps[row] += 1
    stamps[row] = times[steps[row]]
    group[column][...] = steps
    group["t_" + column[5:]][...] = stamps


@pytest.mark.integration
def test_an_alert_opened_a_step_later_moves_the_alert_and_its_sensors_latency(
    clean: Path, tmp_path: Path
) -> None:
    """One alert opened a step later: the alert item and the latency item each read one.

    Defects caught: an alert's opening step not compared, and the latencies
    compared with themselves.
    """
    comparison = compare(clean, _planted(clean, tmp_path, "open", _opening))
    for prefix in ("alerts'", "the file's sensors' latencies"):
        item = _item(comparison, prefix)
        assert (item.detail["moved one"], item.detail["moved more"]) == (1, 0), prefix
        assert item.detail["one only"] == 0 and not item.passed
    assert comparison.failures == [DECISION]


def _opening(handle: h5py.File) -> None:
    _move_alert(handle, "step_on")


def _closing(handle: h5py.File) -> None:
    _move_alert(handle, "step_off")


@pytest.mark.integration
def test_an_alert_closed_a_step_later_moves_the_alert_alone(
    clean: Path, tmp_path: Path
) -> None:
    """One alert closed a step later: the alert item reads one, the latencies none.

    A latency is read from the opening, so a closing moves no latency.

    Defect caught: an alert's closing step not compared.
    """
    comparison = compare(clean, _planted(clean, tmp_path, "close", _closing))
    alerts = _item(comparison, "alerts'")
    assert (alerts.detail["moved one"], alerts.detail["moved more"]) == (1, 0)
    assert not alerts.passed
    assert _item(comparison, "the file's sensors' latencies").passed
    assert comparison.failures == [DECISION]


@pytest.mark.integration
def test_a_recovery_time_a_step_later_fails(clean: Path, tmp_path: Path) -> None:
    """The first channel's 100:1 recovery time one step later: a move of one.

    Defect caught: the clean-out's recovery times compared with themselves.
    """

    def change(handle: h5py.File) -> None:
        times = handle["transport/sensors/times"][()]
        data = handle["recovery/recovery_time"]
        values = data[()]
        assert np.isfinite(values[0]), "the premise: the clean-out recovers by 30 s"
        values[0] += times[1] - times[0]
        data[...] = values

    comparison = compare(clean, _planted(clean, tmp_path, "recovery", change))
    item = _item(comparison, "recovery times")
    assert (item.detail["moved one"], item.detail["moved more"]) == (1, 0)
    assert not item.passed and comparison.failures == [DECISION]


@pytest.mark.integration
def test_a_hold_claimed_by_one_run_only_fails(clean: Path, tmp_path: Path) -> None:
    """The recovery record's hold set in one run: the run's end differs."""

    def change(handle: h5py.File) -> None:
        handle["recovery"].attrs["held"] = np.True_

    comparison = compare(clean, _planted(clean, tmp_path, "hold", change))
    item = _item(comparison, "the hold")
    assert (item.detail["ref"], item.detail["other"]) == (False, True)
    assert not item.passed and DECISION in comparison.failures


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "dataset", "item_name", "bump"),
    [
        ("times", "transport/sensors/times", "the step times", 1.0e-9),
        ("steps", "transport/steps", "the run's last step", 1),
        ("final_time", "transport/times", "the run's last time", 1.0e-6),
    ],
)
def test_the_runs_end_and_its_step_times_are_compared(
    dust: Path, tmp_path: Path, name: str, dataset: str, item_name: str, bump: float
) -> None:
    """One step time, the last step or the last time moved: that item fails.

    A step time 1e-9 s later, the last frame's step one later, its time 1e-6 s
    later.

    Defects caught: each of the three always passing, or comparing the
    reference with itself.
    """

    def change(handle: h5py.File) -> None:
        data = handle[dataset]
        values = data[()]
        values[100 if name == "times" else -1] += bump
        data[...] = values

    comparison = compare(dust, _planted(dust, tmp_path, name, change))
    item = _item(comparison, item_name)
    assert not item.passed and DECISION in comparison.failures


def _cleared_from(frame: int) -> Callable[[h5py.File], None]:
    """Every class's frames from FRAME on set to zero: the room is clear from there."""

    def change(handle: h5py.File) -> None:
        for name in handle["transport"]:
            if name.startswith("C_"):
                handle["transport"][name][frame:] = 0.0

    return change


@pytest.mark.integration
def test_the_rooms_clear_time_moved_by_a_cell_above_its_threshold_fails(
    dust: Path, tmp_path: Path
) -> None:
    """A cleared room against the same room with one cell above on a late frame.

    Every frame from the sixth on is zero in the reference, so its room is
    clear from the first frame it reads. One cell is put at twice its
    threshold on the third-to-last frame of the other, so the room, and
    that cell, are clear a frame or more later.

    Defects caught: the room's clear times compared with themselves, and the
    cells' too.
    """
    k, j, i, threshold, _ = _quiet_cell(dust)
    reference = _planted(dust, tmp_path, "room_ref", _cleared_from(5))

    def change(handle: h5py.File) -> None:
        _cleared_from(5)(handle)
        handle[f"transport/C_{k}"][-3, j, i] = 2.0 * threshold

    comparison = compare(reference, _planted(dust, tmp_path, "room_late", change))
    for prefix in ("room clear times", "cells' clear times"):
        item = _item(comparison, prefix)
        assert item.detail["moved one"] + item.detail["moved more"] >= 1, prefix
        assert not item.passed and item.detail["one only"] == 0, prefix
    assert DECISION in comparison.failures


# -- The fields --


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "dataset"),
    [
        ("u", "u_faces"),
        ("v", "v_faces"),
        ("p", "p"),
        ("k", "k"),
        ("eps", "eps"),
        ("nu_t", "nu_t"),
    ],
)
def test_each_of_the_six_flow_fields_is_read(
    dust: Path, tmp_path: Path, name: str, dataset: str
) -> None:
    """Each flow field scaled by 1 + 1e-6 fails its own item, and no other's.

    Defect caught: only some of the six fields compared (test 96 B2: of u, v, p,
    k, eps and nu_t only u).
    """

    def change(handle: h5py.File) -> None:
        group = _flow_group(handle)
        data = group[dataset]
        data[...] = data[...] * (1.0 + 1.0e-6)

    comparison = compare(dust, _planted(dust, tmp_path, name, change))
    failing = [
        i.name for i in comparison.items if i.criterion == "field" and not i.passed
    ]
    assert [n.split(",")[0] for n in failing] == [name]
    item = next(i for i in comparison.items if i.name.startswith(f"{name}, state"))
    assert item.detail["tier"] == BEYOND and comparison.failures == [FIELD]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("plant", "prefix", "factor"),
    [
        (_scaled_class_frames, "concentration, every", 1.0e-4),
        (_scaled_class_frames, "concentration, pointwise", 1.0e-4),
        (_scaled_sensor_channels, "sensor channels", 1.0e-4),
        (_moved_leftover, "leftover / supplied", 1.0e-6),
    ],
    ids=["frames", "pointwise", "sensors", "leftover"],
)
def test_each_class_field_reads_beyond_its_limit(
    dust: Path, tmp_path: Path, plant: Callable, prefix: str, factor: float
) -> None:
    """Each class field moved past its limit fails, whatever the stops say.

    Defect caught: the concentration, the pointwise measure, the sensor channels
    or the leftover's change compared with the reference itself.
    """
    other = _copy(dust, tmp_path, "beyond")
    with h5py.File(other, "r+") as handle:
        plant(handle, factor)
        group = _flow_group(handle)
        _move_outer(group, 1)
    item = _item(compare(dust, other), prefix)
    assert item.detail["tier"] == BEYOND and not item.passed
    assert "note" not in item.detail


def _lowest_read_cell(handle: h5py.File, floor: float) -> tuple[int, tuple, float]:
    """The class, the (frame, j, i) and the value of the smallest entry at or above FLOOR
    of its class's threshold."""
    thresholds = handle["arrival/thresholds"][()]
    best = None
    for k, threshold in enumerate(thresholds):
        frames = handle[f"transport/C_{k}"][()]
        reads = np.where(frames >= floor * threshold, frames, np.inf)
        at = np.unravel_index(np.argmin(reads), reads.shape)
        if np.isfinite(reads[at]) and (best is None or reads[at] / threshold < best[2]):
            best = (k, tuple(int(v) for v in at), float(reads[at] / threshold))
    assert best is not None
    return best


@pytest.mark.integration
def test_the_pointwise_measure_reads_cells_from_a_hundredth_of_the_threshold(
    dust: Path, tmp_path: Path
) -> None:
    """A cell just above a hundredth of its threshold, moved by 1e-4 of itself.

    The frame measure, over the class's largest value, stays inside its spread;
    the pointwise measure reads the cell and fails. A cell just below the
    hundredth moved the same is not read: both pass.

    Defects caught: the pointwise measure compared with itself, its floor at
    the threshold, and its floor at nothing.
    """
    with h5py.File(dust, "r") as handle:
        k, at, _ = _lowest_read_cell(handle, 0.01)
        threshold = float(handle["arrival/thresholds"][k])
        values = handle[f"transport/C_{k}"][()]
    below = np.where(values < 0.01 * threshold, values, 0.0)
    cell = np.unravel_index(np.argmax(below), below.shape)
    assert 0.0 < values[cell] < 0.01 * threshold, "the premise: a cell below the floor"

    def moved(position: tuple) -> Callable[[h5py.File], None]:
        def change(handle: h5py.File) -> None:
            data = handle[f"transport/C_{k}"]
            data[position] = data[position] * (1.0 + 1.0e-4)

        return change

    read = compare(dust, _planted(dust, tmp_path, "read", moved(at)))
    assert _item(read, "concentration, every").passed
    pointwise_item = _item(read, "concentration, pointwise")
    assert pointwise_item.detail["tier"] == BEYOND and not pointwise_item.passed
    skipped = compare(dust, _planted(dust, tmp_path, "skipped", moved(cell)))
    assert _item(skipped, "concentration, pointwise").passed
    assert skipped.verdict == "PASS"


# -- The budgets, their signs and the stops --


@pytest.mark.integration
def test_a_leftover_below_the_references_fails_the_verdict_and_the_change(
    dust: Path, tmp_path: Path
) -> None:
    """Class 0's leftover lowered by a thousandth of its supply, the content raised.

    The residual is unchanged, so the closure holds; the leftover's magnitude is
    beyond REQ-T05's limit (the verdict differs) and its change beyond its limit.
    The other sign of ``test_a_leftover_beyond_req_t05_fails_the_budget_verdict``.

    Defects caught: the absolute value of the leftover's change, and of the
    leftover in the verdict, removed or the sign reversed (review 96 B3).
    """
    other = _planted(
        dust, tmp_path, "lowered", lambda handle: _moved_leftover(handle, -1.0e-3)
    )
    comparison = compare(dust, other)
    verdict = _item(comparison, "every class's budget")
    assert verdict.detail["ref"][0] is True and verdict.detail["other"][0] is False
    change = _item(comparison, "leftover / supplied")
    assert change.detail["tier"] == BEYOND and not change.passed
    assert change.detail["difference"] == pytest.approx(1.0e-3, rel=1e-3)
    assert _item(comparison, "the budget's closure").passed


@pytest.mark.integration
def test_a_content_lowered_by_a_billionth_fails_the_closure(
    dust: Path, tmp_path: Path
) -> None:
    """Class 0's content at the end lowered by a billionth of its supply: no closure.

    The residual is positive; ``test_a_budget_that_does_not_close_fails_the_closure``
    raises it, which makes the residual negative.

    Defect caught: the closure's residual read signed, or its sign reversed
    (review 96 B3).
    """

    def change(handle: h5py.File) -> None:
        budgets = handle["transport/budgets"]
        values = budgets[...]
        values[-1, 0, CURRENT] -= 1.0e-9 * _supplied(values, -1)
        budgets[...] = values

    comparison = compare(dust, _planted(dust, tmp_path, "lowered_content", change))
    assert comparison.failures == [CLOSED]
    closure = _item(comparison, "the budget's closure")
    assert closure.detail["other"] == pytest.approx(1.0e-9, rel=1e-3)


@pytest.mark.integration
def test_the_budgets_residual_and_its_leftover_are_each_read_against_req_t05(
    dust: Path, tmp_path: Path
) -> None:
    """A class's verdict reads both ratios, each by itself.

    The content lowered by a thousandth of the supply moves the residual alone;
    the leftover raised by as much with the content lowered moves the leftover
    alone. Each leaves the class's verdict False.

    Defects caught: a verdict that reads one of its two ratios (review 96 B3,
    test 96 B2).
    """

    def residual_only(handle: h5py.File) -> None:
        budgets = handle["transport/budgets"]
        values = budgets[...]
        values[-1, 0, CURRENT] -= 1.0e-3 * _supplied(values, -1)
        budgets[...] = values

    for name, change in (
        ("residual", residual_only),
        ("leftover", lambda handle: _moved_leftover(handle, 1.0e-3)),
    ):
        comparison = compare(dust, _planted(dust, tmp_path, name, change))
        verdict = _item(comparison, "every class's budget")
        assert verdict.detail["ref"][0] is True, name
        assert verdict.detail["other"][0] is False, name
        assert not verdict.passed, name


@pytest.mark.integration
@pytest.mark.parametrize("side", ["other", "reference"])
def test_the_closure_is_read_on_every_stored_frame_of_both_runs(
    dust: Path, tmp_path: Path, side: str
) -> None:
    """A budget that does not close on the fourth frame, in either run, fails.

    Nothing else moves: the frame is not the last, and the verdict and the
    leftover read the end.

    Defects caught: the closure read on the last frame only, or on one run's
    frames only.
    """

    def change(handle: h5py.File) -> None:
        budgets = handle["transport/budgets"]
        values = budgets[...]
        values[3, 0, CURRENT] += 1.0e-9 * _supplied(values, 3)
        budgets[...] = values

    planted = _planted(dust, tmp_path, "frame", change)
    comparison = compare(dust, planted) if side == "other" else compare(planted, dust)
    assert comparison.failures == [CLOSED]
    closure = _item(comparison, "the budget's closure")
    assert closure.detail["ref" if side == "reference" else "other"] > 1.0e-12


@pytest.mark.integration
def test_a_budget_that_is_not_a_number_does_not_close(
    dust: Path, tmp_path: Path
) -> None:
    """A NaN residual on a stored frame fails the closure.

    ``max`` skips a NaN, so the closure had read an open budget as closed
    (review 96 S1). The outflow is the term made NaN: a NaN initial or current
    content reads as None (no step yet), which the closure leaves out.
    """

    def change(handle: h5py.File) -> None:
        budgets = handle["transport/budgets"]
        values = budgets[...]
        values[3, 0, 2] = np.nan  # the outflow: a NaN content reads as None
        budgets[...] = values

    comparison = compare(dust, _planted(dust, tmp_path, "nan", change))
    assert comparison.failures == [CLOSED]
    assert _item(comparison, "the budget's closure").detail["other"] == math.inf


@pytest.mark.integration
def test_a_flow_state_held_by_one_run_only_fails_the_stop(
    dust: Path, tmp_path: Path
) -> None:
    """A run whose flow state is under another fingerprint: both runs' states fail.

    Defect caught: a flow state in one run only passing.
    """

    def change(handle: h5py.File) -> None:
        (key,) = list(handle["flow"])
        handle["flow"].move(key, "0" * 64)

    comparison = compare(dust, _planted(dust, tmp_path, "moved", change))
    stops = [i for i in comparison.items if i.criterion == "stop"]
    assert len(stops) == 2 and not any(i.passed for i in stops)
    assert sorted((i.detail["ref"], i.detail["other"]) for i in stops) == [
        (False, True),
        (True, False),
    ]
    assert STOP in comparison.failures and not comparison.bitwise["flow states"]


@pytest.mark.integration
def test_a_middle_tier_flow_field_leaves_the_run_out_of_its_first_tier(
    dust: Path, tmp_path: Path
) -> None:
    """u at 2e-9 with the outer count one apart passes, and is not inside its spread.

    The verdict is PASS and ``first_tier`` False, in the object and in its JSON.

    Defect caught: ``first_tier`` true with a field between its spread and its
    limit.
    """
    other = _copy(dust, tmp_path, "tiers")
    with h5py.File(other, "r+") as handle:
        group = _flow_group(handle)
        group["u_faces"][...] = group["u_faces"][...] * (1.0 + 2.0e-9)
        _move_outer(group, 1)
    comparison = compare(dust, other)
    assert comparison.verdict == "PASS"
    assert not comparison.first_tier
    assert comparison.as_dict()["first_tier"] is False
    assert compare(dust, _copy(dust, tmp_path, "same")).first_tier


# -- The command line --


@pytest.mark.integration
def test_the_command_line_exits_one_on_a_fail_and_zero_on_a_pass(
    dust: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``main`` prints the verdict, writes the JSON and returns 0 on PASS, 1 on FAIL.

    Defect caught: an exit status of 0 whatever the verdict.
    """
    same = _copy(dust, tmp_path, "cli_same")
    out = tmp_path / "pass.json"
    assert compare_runs.main([str(dust), str(same), "--json", str(out)]) == 0
    assert "verdict: PASS" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "PASS"
    failing = _planted(
        dust,
        tmp_path,
        "cli_fail",
        lambda handle: _scale_dataset("transport/C_2", 1.0e-4)(handle),
    )
    out = tmp_path / "fail.json"
    assert compare_runs.main([str(dust), str(failing), "--json", str(out)]) == 1
    assert "verdict: FAIL" in capsys.readouterr().out
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["verdict"].startswith("FAIL") and written["first_tier"] is False


@pytest.mark.unit
def test_clear_times_of_runs_with_another_number_of_units_are_a_move_of_infinity() -> (
    None
):
    """Two runs whose clear units differ in number cannot be read against each other."""
    stub = ClearUnits(
        np.zeros((2, 3, 3)),
        np.zeros(2),
        (np.array([0.0, 1.0]),) * 2,
        (np.zeros(2),) * 2,
        np.ones(2),
        (("a", 0), ("a", 1)),
        "cumulative",
    )
    short = stub._replace(clear=stub.clear[:1], times=stub.times[:1])
    moves = compare_runs._frame_moves(stub, short, stub.clear, short.clear)
    assert moves.tolist() == [math.inf]
    same = compare_runs._frame_moves(stub, stub, stub.clear, stub.clear)
    assert same.shape == (18,) and not same.any()


# -- The placement of several scenarios (review 96 B2) --


def _file_sensors(path: Path) -> tuple[tuple[int, int], ...]:
    """The cells of the run file's four sensors."""
    config = compare_runs.Run(path).config
    return tuple(sensor_cells(config, Mesh(config)))


def _arrivals_at(
    cells: Sequence[tuple[int, int]], steps: int
) -> Callable[[h5py.File], None]:
    """The first event's arrival at each of CELLS, every channel, STEPS after the onset."""

    def change(handle: h5py.File) -> None:
        maps = handle["arrival/first_above"]
        values = maps[...]
        times = handle["transport/sensors/times"][()]
        base = int(np.searchsorted(times, float(handle["arrival/onsets"][0])))
        for j, i in cells:
            values[0, :, j, i] = times[base + steps]
        maps[...] = values

    return change


def _placement_items(ref: Path, other: Path) -> dict[str, Item]:
    """``compare_placement`` of one scenario's pair, its items by name."""
    items = compare_runs.compare_placement({"dust": (ref, other)})
    return {item.name: item for item in items}


@pytest.mark.integration
def test_the_placement_of_a_run_against_its_copy_is_equal_in_every_item(
    dust: Path, tmp_path: Path
) -> None:
    """The detection units, then per rule four layouts' cells, their order and latencies.

    Four layouts (the file's four and the three searched pools) under two rules,
    and the 20 unit latencies of each rule (four layouts, five units).
    """
    items = _placement_items(dust, _copy(dust, tmp_path, "same"))
    assert len(items) == 1 + 2 * (4 + 2)
    assert all(item.passed for item in items.values())
    latencies = items["worst_case: the layouts' unit latencies"]
    assert latencies.detail["compared"] == 20 and latencies.detail["largest"] == 0.0


@pytest.mark.integration
def test_a_layout_whose_cells_and_order_differ_fails_the_placement(
    dust: Path, tmp_path: Path
) -> None:
    """The file's four sensors reached a step after the onset in the other run only.

    The searched layouts then pick a sensor's cell in the other run (the cells
    differ), the file's four moves from last to first (the order differs) and a
    unit read at a cell reached in one run only moves by infinity. The file's
    own cells and the units are the same, and pass.

    Defects caught: the placement compared on one side's runs, a layout's cells
    not compared, the layouts' order not compared, and a latency reached in one
    run only read as no move (review 96 B2).
    """
    reference = _copy(dust, tmp_path, "placement_ref")
    other = _planted(
        dust, tmp_path, "placement_early", _arrivals_at(_file_sensors(dust), 1)
    )
    items = _placement_items(reference, other)
    assert items["the detection units"].passed
    for rule in ("worst_case", "mean"):
        assert items[f"{rule}: the file's four layout's cells"].passed
        moved_cells = [
            items[f"{rule}: the {pool} layout's cells"] for pool in ("product", "free")
        ]
        assert [not item.passed for item in moved_cells] == [True, True]
        for item in moved_cells:
            assert item.detail["ref"] != item.detail["other"]
        order = items[f"{rule}: the layouts' order"]
        assert not order.passed and order.detail["ref"] != order.detail["other"]
        assert order.detail["ref"][-1] == "file's four"
        assert order.detail["other"][0] == "file's four"
        latencies = items[f"{rule}: the layouts' unit latencies"]
        assert not latencies.passed and latencies.detail["one only"] > 0


@pytest.mark.integration
def test_a_layouts_latency_a_step_later_fails_the_placement_by_one(
    dust: Path, tmp_path: Path
) -> None:
    """One sensor cell reached five steps after the onset in one run, six in the other.

    The layouts are the same, so every cells item and the order pass; the
    layouts that read that cell (the file's four, and a pool that picks it, five
    units each) move by one step and by no more.

    Defects caught: the layouts' latencies not compared, and a latency's move
    counted in the wrong step.
    """
    cell = _file_sensors(dust)[:1]
    first = _planted(dust, tmp_path, "latency_5", _arrivals_at(cell, 5))
    second = _planted(dust, tmp_path, "latency_6", _arrivals_at(cell, 6))
    items = _placement_items(first, second)
    for name, item in items.items():
        if "unit latencies" in name:
            assert item.detail["moved one"] >= 5, "the file's four, five units"
            assert item.detail["moved more"] == 0
            assert item.detail["one only"] == 0 and not item.passed
        else:
            assert item.passed, name


@pytest.mark.integration
def test_a_placement_pair_on_other_step_times_moves_the_latencies(
    dust: Path, tmp_path: Path
) -> None:
    """The other run's step times halved: the same arrival times fall on other steps.

    Each run's latencies are read on its own steps, so times that are equal fall
    on steps far apart where the runs' steps differ.

    Defect caught: the other run's times placed on the reference's steps.
    """

    def change(handle: h5py.File) -> None:
        data = handle["transport/sensors/times"]
        data[...] = data[...] * 0.5

    items = _placement_items(dust, _planted(dust, tmp_path, "halved", change))
    for rule in ("worst_case", "mean"):
        latencies = items[f"{rule}: the layouts' unit latencies"]
        assert latencies.detail["moved more"] > 0 and not latencies.passed


SECOND_ONSET = 6.0


def _with_second_event(
    source: Path, tmp_path: Path, name: str, cell: tuple[int, int], steps: int
) -> Path:
    """A copy of SOURCE with a second contaminating event in longer steps.

    The dust release's file has one event, at 2 s, and one length of step. The
    copy's arrival record gains a second event at 6 s that reaches one cell,
    CELL, in every channel ``steps`` of its own steps later, and every step
    from 6 s on is made twice as long (the step times stretched about the
    second onset), as the flow of a state at half the velocity would have it.
    So the second event's steps are not the first's, as a scenario whose events
    lie in intervals of different flows has them.
    """
    other = _copy(source, tmp_path, name)
    with h5py.File(other, "r+") as handle:
        times = handle["transport/sensors/times"]
        values = times[()]
        start = int(np.searchsorted(values, SECOND_ONSET))
        values[start:] = values[start] + 2.0 * (values[start:] - values[start])
        times[...] = values
    file = RunFile(other)
    first = file.read_arrival()
    reached = np.full_like(first.first_above[:1], np.inf)
    reached[0, :, cell[0], cell[1]] = values[start + steps]
    file.write_arrival(
        ArrivalRecord(
            thresholds=first.thresholds,
            event_names=(*first.event_names, "second"),
            onsets=np.array([*first.onsets, SECOND_ONSET]),
            first_above=np.concatenate([first.first_above, reached]),
            t_final=first.t_final,
            counting=first.counting,
        )
    )
    return other


@pytest.mark.integration
def test_a_second_events_latency_is_read_from_its_own_onset_and_steps(
    dust: Path, tmp_path: Path
) -> None:
    """A unit of the second event, whose steps are twice the first's, moved by one step.

    One cell is reached three steps after the second onset in one run and four in
    the other, on steps twice as long as the first event's. Read from the second
    event's onset the move is one step; read from the first's (2 s, in the short
    steps) it is two. Every layout that holds the cell moves by one and by no more.

    Defect caught: every unit's latency added to the first event's onset (review
    96 B2), which reads a later event's moves in another interval's steps.
    """
    cell = _file_sensors(dust)[0]
    first = _with_second_event(dust, tmp_path, "second_3", cell, 3)
    second = _with_second_event(dust, tmp_path, "second_4", cell, 4)
    items = _placement_items(first, second)
    assert items["the detection units"].detail["ref"][-1][1] == "second"
    for rule in ("worst_case", "mean"):
        latencies = items[f"{rule}: the layouts' unit latencies"]
        assert latencies.detail["compared"] == 40
        assert latencies.detail["moved one"] >= 5
        assert latencies.detail["moved more"] == 0 and latencies.detail["one only"] == 0
        assert not latencies.passed


@pytest.mark.integration
def test_every_decision_reports_how_many_each_run_reached(clean: Path) -> None:
    """The clean-out's decisions say how many of their entries each run reached.

    A decision never reached in either run compares as no move, so the counts say
    what "every decision equal" covers (review 96 S7): 20 alerts, the finite
    arrival times, latencies, clear times and recovery times, the same on both
    sides of a copy.
    """
    comparison = compare(clean, clean)
    for prefix, minimum in (
        ("alerts'", 20),
        ("arrival times", 1),
        ("the file's sensors' latencies", 1),
        ("cells' clear times", 1),
        ("room clear times", 0),
        ("recovery times", 1),
    ):
        detail = _item(comparison, prefix).detail
        assert detail["reached, ref"] == detail["reached, other"] >= minimum, prefix
    assert _item(comparison, "alerts'").detail["reached, ref"] == 20


# ---- The sweep counts (prompt 99, ADR-018 I) -----------------------------------


def _counts(
    sweeps: list[list[int]], capped: list[list[bool]] | None = None
) -> SweepCounts:
    """Planted counts: one row per step from 1 on, one column per class."""
    array = np.array(sweeps, dtype=np.int32)
    flags = np.zeros(array.shape, bool) if capped is None else np.array(capped)
    return SweepCounts(np.arange(1, array.shape[0] + 1), array, flags)


def _counts_from(first: int, sweeps: list[list[int]]) -> SweepCounts:
    """Planted counts of the steps FIRST on, as many as the rows: another file's window."""
    array = np.array(sweeps, dtype=np.int32)
    steps = np.arange(first, first + array.shape[0])
    return SweepCounts(steps, array, np.zeros(array.shape, bool))


@pytest.mark.unit
def test_count_flips_counts_only_the_steps_that_differ_class_by_class() -> None:
    """Per class, the steps whose counts differ, which way, by how much, and the caps.

    Defects caught: the count taken over the steps that agree; the classes'
    counts summed or read under another class; more and fewer swapped.
    """
    ref = _counts([[3, 5], [3, 5], [4, 5], [4, 6]], [[0, 0], [0, 0], [0, 1], [0, 1]])
    other = _counts([[3, 5], [4, 5], [4, 7], [2, 6]], [[0, 0], [0, 0], [1, 0], [0, 0]])
    flips, why = compare_runs.count_flips(ref, other)
    assert why == ""
    assert flips is not None
    assert flips.steps == 4
    assert flips.differ == (2, 1)
    assert flips.more == (1, 1) and flips.fewer == (1, 0)
    assert flips.largest == (2, 2)
    assert flips.capped_ref == (0, 2) and flips.capped_other == (1, 0)
    assert flips.total == 3
    same, _ = compare_runs.count_flips(ref, ref)
    assert same is not None and same.differ == (0, 0) and same.total == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ref", "other", "words"),
    [
        (None, _counts([[1]]), "the reference's run file holds none"),
        (_counts([[1]]), None, "the other run's file holds none"),
        (None, None, "neither run file holds any"),
        (_counts([[1], [1]]), _counts([[1]]), "of other steps"),
        (_counts([[1], [2]]), _counts_from(2, [[1], [2]]), "of other steps"),
        (_counts([[1, 1]]), _counts([[1]]), "classes"),
    ],
    ids=[
        "reference unknown",
        "other unknown",
        "both unknown",
        "steps",
        "steps shifted",
        "classes",
    ],
)
def test_count_flips_is_unknown_where_the_counts_cannot_be_matched(
    ref: SweepCounts | None, other: SweepCounts | None, words: str
) -> None:
    """No counts, or counts of other steps or classes: unknown, with the reason."""
    flips, why = compare_runs.count_flips(ref, other)
    assert flips is None
    assert why.startswith(compare_runs.COUNTS_UNKNOWN) and words in why


# The effects the run-file tests plant for 80x30, which has none of record: one
# flip moves each class field by a tenth of the plants' 3e-7 (3e-9 for the
# leftover), so that four flips explain them and two do not.
PLANTED_ONE_FLIP = {CONCENTRATION: 1.0e-7, POINTWISE: 1.0e-7, LEFTOVER: 1.0e-9}
# ONE_FLIP's key for them: the product room, which the test runs are, at 80x30.
PRODUCT_80X30 = (compare_runs.PRODUCT_ROOM, 80, 30)


def _flip(
    classes: Sequence[int], steps: int, by: int = 1
) -> Callable[[h5py.File], None]:
    """A plant: the other run's counts raised by BY at its first STEPS steps, per class."""

    def change(handle: h5py.File) -> None:
        data = handle["transport/sweeps/sweeps"]
        values = data[...]
        for k in classes:
            values[:steps, k] += by
        data[...] = values

    return change


def _class_plant(
    plant: Callable[[h5py.File, float], None], flips: Callable[[h5py.File], None]
) -> Callable[[h5py.File], None]:
    """The class field moved into its middle tier, and the counts planted."""

    def change(handle: h5py.File) -> None:
        plant(handle, 3.0e-9 if plant is _moved_leftover else 3.0e-7)
        flips(handle)

    return change


CLASS_PLANTS = [
    (_scaled_class_frames, "concentration, every"),
    (_scaled_class_frames, "concentration, pointwise"),
    (_moved_leftover, "leftover / supplied"),
]
CLASS_IDS = ["frames", "pointwise", "leftover"]
EVERY_CLASS = range(5)


@pytest.mark.integration
def test_a_copy_reports_no_flipped_stop_and_its_counts_bitwise(
    dust: Path, tmp_path: Path
) -> None:
    """The run file holds counts, and against its copy none differs."""
    comparison = compare(dust, _copy(dust, tmp_path, "copy"))
    assert comparison.flips is not None and comparison.flips_unknown == ""
    assert comparison.flips.total == 0
    assert comparison.flips.steps == _counted_steps(dust)
    assert comparison.bitwise["sweep counts"]
    lines = compare_runs.report(comparison)
    assert any(line.startswith("  flipped stops: 0 class-steps") for line in lines)
    assert comparison.as_dict()["flips"]["differ"] == [0, 0, 0, 0, 0]


def _counted_steps(path: Path) -> int:
    """The steps a run file's counts cover."""
    counts = RunFile(path).read_sweep_counts()
    assert counts is not None
    return int(counts.steps.size)


@pytest.mark.integration
def test_the_comparator_counts_the_planted_flips_per_class(
    dust: Path, tmp_path: Path
) -> None:
    """Class 1 flipped at three steps by one more, class 3 at five by one fewer.

    Defects caught: the count taken over the steps that agree; a class's
    flips read under another class; the bitwise flag not reading the counts.
    """
    other = _planted(
        dust,
        tmp_path,
        "flips",
        lambda h: (_flip([1], 3)(h), _flip([3], 5, by=-1)(h)),
    )
    comparison = compare(dust, other)
    flips = comparison.flips
    assert flips is not None
    assert flips.differ == (0, 3, 0, 5, 0)
    assert flips.more == (0, 3, 0, 0, 0) and flips.fewer == (0, 0, 0, 5, 0)
    assert flips.total == 8
    assert not comparison.bitwise["sweep counts"]
    # The counts are reported, not judged: every item still passes.
    assert comparison.verdict == "PASS"


@pytest.mark.integration
@pytest.mark.parametrize(("plant", "prefix"), CLASS_PLANTS, ids=CLASS_IDS)
def test_a_class_field_in_the_middle_tier_is_explained_by_enough_flips(
    dust: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable,
    prefix: str,
) -> None:
    """Four flips per class and a measured effect: the middle tier passes, explained.

    Each class's difference (3e-7, or 3e-9 for the leftover) is at most four
    times one flip's planted effect (1e-7, 1e-9). The item names each class
    above the spread with its flips and bound.
    """
    monkeypatch.setitem(compare_runs.ONE_FLIP, PRODUCT_80X30, PLANTED_ONE_FLIP)
    other = _planted(
        dust, tmp_path, "explained", _class_plant(plant, _flip(EVERY_CLASS, 4))
    )
    comparison = compare(dust, other)
    item = _item(comparison, prefix)
    assert item.detail["tier"] == BETWEEN
    assert item.passed and item.detail["explained by the stops"] is True
    assert item.detail["note"] == compare_runs.EXPLAINED_NOTE
    rows = item.detail["per class"]
    assert rows and all(r["differing steps"] == 4 for r in rows)
    assert all(r["difference"] <= r["bound"] for r in rows)
    assert comparison.verdict == "PASS"
    assert not comparison.first_tier


@pytest.mark.integration
@pytest.mark.parametrize(("plant", "prefix"), CLASS_PLANTS, ids=CLASS_IDS)
@pytest.mark.parametrize(
    ("case", "words"),
    [
        ("count zero", compare_runs.NO_FLIP),
        ("effect exceeded", compare_runs.EFFECT_EXCEEDED),
        ("grid unmeasured", compare_runs.GRID_UNMEASURED),
        ("counts unknown", compare_runs.COUNTS_UNKNOWN),
        ("another class flipped", compare_runs.NO_FLIP),
    ],
)
def test_a_class_field_in_the_middle_tier_stays_unexplained(
    dust: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable,
    prefix: str,
    case: str,
    words: str,
) -> None:
    """Each reading that leaves the middle tier unexplained, on a planted pair.

    - count zero: no count differs;
    - effect exceeded: two flips per class, whose bound (2e-7) the 3e-7 exceeds;
    - grid unmeasured: four flips, and no effect of record on 80x30;
    - counts unknown: four flips, and the other file's counts removed (a file
      written before prompt 99);
    - another class flipped: class 0 moved alone, the flips in class 1.

    Defects caught: a middle tier explained with the counts unknown; the effect
    of the wrong grid (320x120's, which would explain these); a class's field
    explained by another class's flips; the bound not read.
    """
    if case != "grid unmeasured":
        monkeypatch.setitem(compare_runs.ONE_FLIP, PRODUCT_80X30, PLANTED_ONE_FLIP)
    # 320x120's effects are larger than the plants: read on the wrong grid
    # they would explain all of these.
    monkeypatch.setitem(
        compare_runs.ONE_FLIP,
        (compare_runs.PRODUCT_ROOM, 320, 120),
        {CONCENTRATION: 1.0, POINTWISE: 1.0, LEFTOVER: 1.0},
    )

    def remove(handle: h5py.File) -> None:
        del handle["transport/sweeps"]

    def class_zero_alone(handle: h5py.File, factor: float) -> None:
        if plant is _moved_leftover:
            # Class 0's leftover alone already, by the leftover's own size.
            plant(handle, 3.0e-9)
            return
        data = handle["transport/C_0"]
        data[...] = data[...] * (1.0 + factor)

    flips = {
        "count zero": _flip(EVERY_CLASS, 0),
        "effect exceeded": _flip(EVERY_CLASS, 2),
        "grid unmeasured": _flip(EVERY_CLASS, 4),
        "counts unknown": lambda h: (_flip(EVERY_CLASS, 4)(h), remove(h)),
        "another class flipped": _flip([1], 4),
    }[case]
    moved = class_zero_alone if case == "another class flipped" else plant
    other = _planted(dust, tmp_path, "unexplained", _class_plant(moved, flips))
    comparison = compare(dust, other)
    item = _item(comparison, prefix)
    assert item.detail["tier"] == BETWEEN
    assert not item.passed and item.detail["explained by the stops"] is False
    assert item.detail["note"].startswith(compare_runs.MIDDLE_TIER_NOTE)
    assert words in item.detail["note"]
    assert FIELD in comparison.failures
    if case == "counts unknown":
        assert comparison.flips is None
        assert comparison.flips_unknown.startswith(compare_runs.COUNTS_UNKNOWN)
        assert any(
            line.startswith(f"  flipped stops: {compare_runs.COUNTS_UNKNOWN}")
            for line in compare_runs.report(comparison)
        )


@pytest.mark.integration
def test_the_sensor_channels_are_not_explained_by_the_flips(
    dust: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The channels keep their rule: flips and an effect leave their middle tier failing."""
    monkeypatch.setitem(compare_runs.ONE_FLIP, PRODUCT_80X30, PLANTED_ONE_FLIP)

    def change(handle: h5py.File) -> None:
        _scaled_sensor_channels(handle, 3.0e-7)
        _flip(EVERY_CLASS, 4)(handle)

    comparison = compare(dust, _planted(dust, tmp_path, "sensors", change))
    item = _item(comparison, "sensor channels")
    assert item.detail["tier"] == BETWEEN and not item.passed
    assert item.detail["note"] == compare_runs.MIDDLE_TIER_NOTE


# Where the two class readings must differ: 320x120's pointwise effect is 2.6 times
# its concentration's (6.81e-8 and 2.58e-8), so a field read with the other's
# constant is explained when it should not be, or the reverse.
DISTINCT_ONE_FLIP = {CONCENTRATION: 1.0e-7, POINTWISE: 2.6e-7, LEFTOVER: 1.0e-9}
CLASS_ITEMS = ["concentration, every", "concentration, pointwise"]


def _scaled_class(k: int, factor: float) -> Callable[[h5py.File], None]:
    """A plant: class K's frames scaled by 1 + FACTOR, every other class's unchanged."""
    return _scale_dataset(f"transport/C_{k}", factor)


@pytest.mark.integration
@pytest.mark.parametrize("prefix", CLASS_ITEMS)
def test_a_second_class_above_the_spread_needs_flips_of_its_own(
    dust: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """Class 0 at 3e-7 with four flips, class 1 at 2.5e-7 with none: unexplained.

    The class of the largest difference is bounded by its own flips here
    (four times 1e-7), so a reading of that class alone would pass the field.
    The class without flips is the smaller of the two. The item names class 1
    and lists both classes with their flips and bounds.

    Defect caught: the middle tier read on the class of the largest difference
    alone, which the test of the other class flipped (the largest class without
    flips) cannot see (test 99 B1, review 99 B1).
    """
    monkeypatch.setitem(compare_runs.ONE_FLIP, PRODUCT_80X30, PLANTED_ONE_FLIP)

    def change(handle: h5py.File) -> None:
        _scaled_class(0, 3.0e-7)(handle)
        _scaled_class(1, 2.5e-7)(handle)
        _flip([0], 4)(handle)

    comparison = compare(dust, _planted(dust, tmp_path, "second", change))
    item = _item(comparison, prefix)
    assert item.detail["tier"] == BETWEEN
    assert not item.passed and item.detail["explained by the stops"] is False
    assert f"{compare_runs.NO_FLIP} for class [1]" in item.detail["note"]
    rows = {row["class"]: row for row in item.detail["per class"]}
    assert set(rows) == {0, 1}
    assert rows[0]["differing steps"] == 4 and rows[1]["differing steps"] == 0
    assert rows[0]["difference"] <= rows[0]["bound"]
    assert FIELD in comparison.failures


@pytest.mark.integration
@pytest.mark.parametrize("prefix", CLASS_ITEMS)
def test_a_class_inside_the_spread_needs_no_flips(
    dust: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """The control of the test above: class 1 at 1e-9, inside the spread, with no flips.

    Class 0's flips explain the field; class 1 is not listed, since only the
    classes above the spread are read.

    Defect caught: every class with any difference required to flip.
    """
    monkeypatch.setitem(compare_runs.ONE_FLIP, PRODUCT_80X30, PLANTED_ONE_FLIP)

    def change(handle: h5py.File) -> None:
        _scaled_class(0, 3.0e-7)(handle)
        _scaled_class(1, 1.0e-9)(handle)
        _flip([0], 4)(handle)

    comparison = compare(dust, _planted(dust, tmp_path, "inside", change))
    item = _item(comparison, prefix)
    assert item.detail["tier"] == BETWEEN
    assert item.passed and item.detail["explained by the stops"] is True
    assert [row["class"] for row in item.detail["per class"]] == [0]


@pytest.mark.integration
def test_the_concentration_and_the_pointwise_reading_are_read_by_their_own_effect(
    dust: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every class at 5e-7 with three flips: the concentration is beyond its bound, the
    pointwise reading within its own.

    The effects planted differ as 320x120's do: the concentration's three flips
    bound 3e-7, the pointwise reading's 7.8e-7, and the frames' scaling moves
    both readings by 5e-7. A reading with the other's constant reads one of the
    two wrongly.

    Defects caught: the concentration read with the pointwise reading's effect,
    and the reverse; the pointwise reading read against the concentration's
    band and effect (test 99 B1).
    """
    monkeypatch.setitem(compare_runs.ONE_FLIP, PRODUCT_80X30, DISTINCT_ONE_FLIP)

    def change(handle: h5py.File) -> None:
        _scaled_class_frames(handle, 5.0e-7)
        _flip(EVERY_CLASS, 3)(handle)

    comparison = compare(dust, _planted(dust, tmp_path, "own_effect", change))
    frames = _item(comparison, "concentration, every")
    point = _item(comparison, "concentration, pointwise")
    assert frames.detail["tier"] == point.detail["tier"] == BETWEEN
    assert not frames.passed
    assert f"{compare_runs.EFFECT_EXCEEDED} for class" in frames.detail["note"]
    assert point.passed and point.detail["explained by the stops"] is True
    assert frames.detail["one flip"] == DISTINCT_ONE_FLIP[CONCENTRATION]
    assert point.detail["one flip"] == DISTINCT_ONE_FLIP[POINTWISE]
    assert all(
        row["bound"] == row["differing steps"] * DISTINCT_ONE_FLIP[POINTWISE]
        for row in point.detail["per class"]
    )


@pytest.mark.integration
def test_the_pointwise_reading_is_read_against_its_own_spread(
    dust: Path, tmp_path: Path
) -> None:
    """Every class at 4e-8: past the concentration's spread (2.7e-8), inside the pointwise's (5.8e-8).

    Defect caught: the pointwise reading read against the concentration's band
    (test 99 B1: the spread's half of the plant passed every test at the merge
    base).
    """
    comparison = compare(
        dust, _planted(dust, tmp_path, "spreads", _class_frames_scaled(4.0e-8))
    )
    frames = _item(comparison, "concentration, every")
    point = _item(comparison, "concentration, pointwise")
    assert frames.detail["tier"] == BETWEEN and not frames.passed
    assert point.detail["tier"] == INSIDE and point.passed
    assert frames.detail["spread"] == BAND[CONCENTRATION][0]
    assert point.detail["spread"] == BAND[POINTWISE][0]


def _class_frames_scaled(factor: float) -> Callable[[h5py.File], None]:
    """A plant: every class's frames scaled by 1 + FACTOR."""

    def change(handle: h5py.File) -> None:
        _scaled_class_frames(handle, factor)

    return change


@pytest.mark.integration
def test_counts_of_other_steps_are_unknown_whatever_their_number(
    dust: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other file's counts are of steps shifted by one, as many as the reference's.

    The counts are matched by their steps, not by their position: the pair reads
    unknown, the middle tier is unexplained and the counts are not bitwise,
    although four steps differ by position and class 0 is moved by what four
    flips would bound.

    Defect caught: counts of two files compared by position where their numbers
    of steps are equal (test 99 S2).
    """
    monkeypatch.setitem(compare_runs.ONE_FLIP, PRODUCT_80X30, PLANTED_ONE_FLIP)

    def change(handle: h5py.File) -> None:
        steps = handle["transport/sweeps/steps"]
        steps[...] = steps[...] + 1
        _flip([0], 4)(handle)
        _scaled_class(0, 3.0e-7)(handle)

    comparison = compare(dust, _planted(dust, tmp_path, "shifted", change))
    assert comparison.flips is None
    assert "of other steps" in comparison.flips_unknown
    item = _item(comparison, "concentration, every")
    assert item.detail["tier"] == BETWEEN and not item.passed
    assert compare_runs.COUNTS_UNKNOWN in item.detail["note"]
    assert not comparison.bitwise["sweep counts"]


# ---- The room the effects were measured in (Alex, 2026-11-29) -------------------

PRODUCT_BASE = CONFIGS / "clean_room_default.yaml"
SCENARIO_FILES = (
    "scenario_clean_out.yaml",
    "scenario_door_leak.yaml",
    "scenario_equipment_dust.yaml",
    "scenario_filter_breach.yaml",
    "scenario_seal_leak.yaml",
)
GRIDS = ((320, 120), (160, 60), (80, 30))


def _scenario(name: str, grid: tuple[int, int] | None = None) -> SimConfig:
    """A scenario file of the repository on GRID, its base an absolute path."""
    raw = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))
    raw["scenario"]["base"] = str(PRODUCT_BASE)
    if grid is not None:
        raw["domain"] = {"nx": grid[0], "ny": grid[1]}
    return SimConfig.from_dict(raw)


def _edited(config: SimConfig, change: Callable[[dict], None]) -> SimConfig:
    """A configuration of CONFIG's mapping with CHANGE applied: the same run, another room."""
    mapping = config.merged_mapping()
    change(mapping)
    return SimConfig.from_dict(mapping)


def _obstacle_wider(mapping: dict) -> None:
    mapping["obstacles"][0]["x_end"] += 0.001


@pytest.mark.unit
@pytest.mark.parametrize("name", SCENARIO_FILES)
@pytest.mark.parametrize("grid", GRIDS, ids=lambda g: f"{g[0]}x{g[1]}")
def test_every_scenario_is_the_product_room_at_every_grid(
    name: str, grid: tuple[int, int]
) -> None:
    """The five scenarios that take the base file, at three grids: PRODUCT_ROOM.

    The constant is the fingerprint of ``configs/clean_room_default.yaml``'s
    room at the scenarios' fluid, transport and particle sections (prompts 100
    and 100b), so an edit of the room there or of those settings moves it, the
    effects of ``ONE_FLIP`` stop applying, and this test says so.

    Defect caught: a fingerprint that reads the grid or a section of the run.
    """
    config = _scenario(name, grid)
    assert (config.nx, config.ny) == grid
    assert compare_runs.room_fingerprint(config.merged_mapping()) == (
        compare_runs.PRODUCT_ROOM
    )


def _base_file(grid: tuple[int, int], cfl_number: float | None = None) -> SimConfig:
    """The base file on GRID, at its own cfl_number or at CFL_NUMBER."""
    raw = yaml.safe_load(PRODUCT_BASE.read_text(encoding="utf-8"))
    raw["domain"] = {**raw["domain"], "nx": grid[0], "ny": grid[1]}
    if cfl_number is not None:
        raw["transport"]["cfl_number"] = cfl_number
    return SimConfig.from_dict(raw)


@pytest.mark.unit
@pytest.mark.parametrize("grid", GRIDS[:2], ids=lambda g: f"{g[0]}x{g[1]}")
def test_the_base_file_at_its_own_cfl_number_reads_unmeasured(
    grid: tuple[int, int],
) -> None:
    """The base file steps its transport at 0.1, the scenarios at 0.4: unmeasured.

    The effects of one flip were measured on the dust release at 0.4 (prompt
    97b). At a measured grid the base file has no effect, and the reason names
    the room's reading; set to the scenarios' 0.4 it is the product setting, so
    the transport's step is what moved it (check 99b, carried to prompt 100).

    Defect caught: a fingerprint of the room's geometry alone, which explains a
    middle tier at a step the effects were not measured at.
    """
    base = _base_file(grid)
    assert base.transport.cfl_number == 0.1
    assert compare_runs.room_fingerprint(base.merged_mapping()) != (
        compare_runs.PRODUCT_ROOM
    )
    effect, why = compare_runs.one_flip_effect(base, base)
    assert effect is None and why.startswith(compare_runs.ROOM_UNMEASURED)
    scenario = _scenario("scenario_equipment_dust.yaml", grid)
    for ref, other in ((base, scenario), (scenario, base)):
        effect, why = compare_runs.one_flip_effect(ref, other)
        assert effect is None and why.startswith(compare_runs.ROOM_UNMEASURED)
    at_scenarios = _base_file(grid, cfl_number=0.4)
    assert compare_runs.room_fingerprint(at_scenarios.merged_mapping()) == (
        compare_runs.PRODUCT_ROOM
    )
    # Since prompt 121 the product room has no measured effect (MEASURED_ROOM's
    # are the room before it), so the product setting reads unmeasured too.
    effect, why = compare_runs.one_flip_effect(at_scenarios, scenario)
    assert effect is None and why.startswith(compare_runs.ROOM_UNMEASURED)


@pytest.mark.unit
def test_another_room_is_not_the_product_room() -> None:
    """Each part of the room and of the settings moves the fingerprint; the rest does not.

    The other base files of the repository (a vented room, a closed return, a
    supply on the left) are other rooms. A width, an obstacle, the mesh and a
    boundary's value each make another, and so does each key of what sets a
    class step and its stop (prompt 100, section 0): ``cfl_number``,
    ``diffusion_tol``, ``max_diffusion_iter``, ``leftover_share``,
    ``conservation_limit``, the advection scheme and the turbulent Schmidt
    number, a particle class's size, a class more, and each of the particles'
    other keys (density, mean free path, the HEPA reference; prompt 121 retired
    the film thickness). The fluid's keys do too (prompt 100b: the particle physics
    reads the viscosity and the temperature, and the key errs strict). The
    grid, the solver and the scenario do not, and a width of 8 is the one of
    8.0.

    Defects caught: a fingerprint that leaves a part of the room or a setting
    out; one that reads the run's sections.
    """
    config = _scenario("scenario_equipment_dust.yaml", (320, 120))
    product = compare_runs.room_fingerprint(config.merged_mapping())
    assert product == compare_runs.PRODUCT_ROOM
    others = {}
    for name in (
        "clean_room_vents.yaml",
        "clean_room_vents_failed.yaml",
        "clean_room_l1_return3_closed.yaml",
        "clean_room_l2_left_supply.yaml",
    ):
        mapping = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))
        others[name] = compare_runs.room_fingerprint(mapping)
    assert product not in others.values()
    assert len(set(others.values())) == len(others)

    def narrower(mapping: dict) -> None:
        mapping["domain"]["width"] = 7.9

    def stretched(mapping: dict) -> None:
        mapping["mesh"]["x"]["stretch_ratio"] = 1.05

    def faster(mapping: dict) -> None:
        mapping["boundaries"]["hepa_supply"]["velocity"] = 0.46

    def transport(key: str, value: object) -> Callable[[dict], None]:
        def change(mapping: dict) -> None:
            mapping["transport"][key] = value

        change.__name__ = f"transport.{key}"
        return change

    def larger_class(mapping: dict) -> None:
        mapping["particles"]["sizes"][0] = 0.11e-6

    def another_class(mapping: dict) -> None:
        mapping["particles"]["sizes"] = [*mapping["particles"]["sizes"], 2.0e-6]
        for event in mapping["scenario"]["events"]:
            emission = event["source"]["emission"]
            event["source"]["emission"] = [*emission, emission[-1]]

    def particles(key: str, value: object) -> Callable[[dict], None]:
        def change(mapping: dict) -> None:
            mapping["particles"][key] = value

        change.__name__ = f"particles.{key}"
        return change

    def other_efficiency(mapping: dict) -> None:
        mapping["particles"]["hepa_reference"]["efficiencies"][0] = 0.9999

    def other_diameters(mapping: dict) -> None:
        mapping["particles"]["hepa_reference"]["diameters"][0] = 0.11e-6

    def fluid(key: str, value: float) -> Callable[[dict], None]:
        def change(mapping: dict) -> None:
            mapping["fluid"][key] = value

        change.__name__ = f"fluid.{key}"
        return change

    def not_the_rooms(mapping: dict) -> None:
        mapping["domain"]["width"] = 8
        mapping["solver"]["t_end"] = 61.0
        mapping["scenario"]["events"] = mapping["scenario"]["events"][:1]

    settings = (
        transport("cfl_number", 0.3),
        transport("diffusion_tol", 0.99e-8),
        transport("max_diffusion_iter", 199),
        transport("leftover_share", 0.2),
        transport("conservation_limit", 2.0e-4),
        transport("advection_scheme", "upwind"),
        transport("turbulent_schmidt", 0.8),
        larger_class,
        another_class,
        particles("density", 1100.0),
        particles("mean_free_path", 70.0e-9),
        other_efficiency,
        other_diameters,
        fluid("viscosity", 2.0e-5),
        fluid("temperature", 295.0),
        fluid("density", 1.3),
    )
    for change in (_obstacle_wider, narrower, stretched, faster, *settings):
        edited = _edited(config, change)
        assert compare_runs.room_fingerprint(edited.merged_mapping()) != product, (
            change.__name__
        )
    same = _edited(config, not_the_rooms)
    assert compare_runs.room_fingerprint(same.merged_mapping()) == product


@pytest.mark.unit
def test_one_flip_is_the_effect_of_the_product_room_at_a_measured_grid_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The effect for a pair: its room's at a grid it was measured on, else why none.

    Since prompt 121 the product room has no measured effect: ONE_FLIP holds
    the room before it (MEASURED_ROOM), so every grid of the product room reads
    unmeasured. With the measured effects keyed to the product room (planted),
    320x120 and 160x60 read theirs; another room at 320x120 has none, and
    neither has a pair of which one run is in another room; the product room
    at 80x30 has none for its grid. Each reads as it says.

    Defects caught: the effect keyed by the grid alone, applied to a room it
    was not measured in; a pair read by its reference's room alone; the
    effects of the room before prompt 121 applied to the room after it.
    """
    product = _scenario("scenario_equipment_dust.yaml", (320, 120))
    assert compare_runs.PRODUCT_ROOM != compare_runs.MEASURED_ROOM
    assert {key[0] for key in compare_runs.ONE_FLIP} == {compare_runs.MEASURED_ROOM}
    for grid in ((320, 120), (160, 60)):
        config = _scenario("scenario_equipment_dust.yaml", grid)
        effect, why = compare_runs.one_flip_effect(config, config)
        assert effect is None and why.startswith(compare_runs.ROOM_UNMEASURED)
    for grid in ((320, 120), (160, 60)):
        monkeypatch.setitem(
            compare_runs.ONE_FLIP,
            (compare_runs.PRODUCT_ROOM, *grid),
            compare_runs.ONE_FLIP[(compare_runs.MEASURED_ROOM, *grid)],
        )
    for grid in ((320, 120), (160, 60)):
        config = _scenario("scenario_equipment_dust.yaml", grid)
        effect, why = compare_runs.one_flip_effect(config, config)
        assert why == ""
        assert effect == compare_runs.ONE_FLIP[(compare_runs.MEASURED_ROOM, *grid)]
    effect, why = compare_runs.one_flip_effect(product, product)
    assert effect is not None and effect[CONCENTRATION] == 2.58e-8
    small = _scenario("scenario_equipment_dust.yaml", (80, 30))
    effect, why = compare_runs.one_flip_effect(small, small)
    assert effect is None and why.startswith(compare_runs.GRID_UNMEASURED)
    assert "80x30" in why
    other = _edited(product, _obstacle_wider)
    assert (other.nx, other.ny) == (320, 120)
    for ref, second in ((other, other), (product, other), (other, product)):
        effect, why = compare_runs.one_flip_effect(ref, second)
        assert effect is None and why.startswith(compare_runs.ROOM_UNMEASURED)
        assert "320x120" in why


@pytest.mark.unit
def test_a_class_field_at_320x120_in_another_room_is_not_explained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flips explain a measured room's middle tier at 320x120, not another room's.

    Four flips in class 0 and a difference of 1e-7 (above the spread, below
    four times 2.58e-8 = 1.03e-7): explained in the product room with 320x120's
    measured effects keyed to it (planted: since prompt 121 they are the room
    before it, MEASURED_ROOM's), and unexplained, saying the room, in a room
    with one obstacle wider by a millimetre.

    Defect caught: the constants of 320x120 applied to every room of that grid.
    """
    monkeypatch.setitem(
        compare_runs.ONE_FLIP,
        (compare_runs.PRODUCT_ROOM, 320, 120),
        compare_runs.ONE_FLIP[(compare_runs.MEASURED_ROOM, 320, 120)],
    )
    product = _scenario("scenario_equipment_dust.yaml", (320, 120))
    ref = _counts([[3, 3, 3, 3, 3]] * 6)
    shifted = [[4, 3, 3, 3, 3]] * 4 + [[3, 3, 3, 3, 3]] * 2
    flips, _ = compare_runs.count_flips(ref, _counts(shifted))
    difference = [1.0e-7, 0.0, 0.0, 0.0, 0.0]
    for config, explained in (
        (product, True),
        (_edited(product, _obstacle_wider), False),
    ):
        effect, why = compare_runs.one_flip_effect(config, config)
        reading = compare_runs.FlipReading(flips, "", effect, why)
        ok, reason, rows = reading.explains(CONCENTRATION, difference)
        assert ok is explained
        if explained:
            assert reason == "" and rows[0]["differing steps"] == 4
        else:
            assert reason.startswith(compare_runs.ROOM_UNMEASURED) and rows == []


@pytest.mark.integration
@pytest.mark.parametrize("which", ["other", "both"])
@pytest.mark.parametrize(
    ("plant", "prefix"), CLASS_PLANTS[:2], ids=["frames", "pointwise"]
)
def test_a_run_in_another_room_stays_unexplained_whatever_its_flips(
    dust: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable,
    prefix: str,
    which: str,
) -> None:
    """The stored room of one run, or of both, is not the product room's: no effect applies.

    The grid's effect is planted for 80x30 of the product room, and four flips
    in every class would explain the field there (the test above of the planted
    pairs). Here the other run's stored configuration, or both runs', has an
    obstacle a millimetre wider, no cell of the 80x30 mesh the other: the
    middle tier is unexplained, and the note names the room.

    Defect caught: the effect read from the grid alone.
    """
    monkeypatch.setitem(compare_runs.ONE_FLIP, PRODUCT_80X30, PLANTED_ONE_FLIP)

    def another_room(handle: h5py.File) -> None:
        mapping = yaml.safe_load(handle["config/yaml"].asstr()[()])
        _obstacle_wider(mapping)
        del handle["config/yaml"]
        handle["config"].create_dataset("yaml", data=config_text(mapping))

    reference = dust
    if which == "both":
        reference = _planted(dust, tmp_path, "room_ref", another_room)

    def change(handle: h5py.File) -> None:
        _class_plant(plant, _flip(EVERY_CLASS, 4))(handle)
        if which == "other":
            another_room(handle)

    other = _planted(reference, tmp_path, "room_other", change)
    comparison = compare(reference, other)
    item = _item(comparison, prefix)
    assert item.detail["tier"] == BETWEEN
    assert not item.passed and item.detail["explained by the stops"] is False
    assert compare_runs.ROOM_UNMEASURED in item.detail["note"]
    assert comparison.flips is not None and comparison.flips.total > 0


@pytest.mark.integration
def test_two_files_without_counts_are_not_known_to_be_bitwise_in_them(
    dust: Path, tmp_path: Path
) -> None:
    """Neither file holds counts (before prompt 99): the flag is unknown, not yes.

    One file with counts and one without is a no. The rest of the records still
    read bitwise, and the line says unknown.

    Defects caught: two absent records reported as equal (review 99 S1); the
    absence of one side read as unknown.
    """

    def remove(handle: h5py.File) -> None:
        del handle["transport/sweeps"]

    old = _planted(dust, tmp_path, "old_a", remove)
    older = _planted(dust, tmp_path, "old_b", remove)
    both = compare(old, older)
    assert both.bitwise["sweep counts"] is None
    assert all(v for k, v in both.bitwise.items() if k != "sweep counts")
    assert both.flips is None and both.verdict == "PASS"
    assert any("sweep counts unknown" in line for line in compare_runs.report(both))
    assert json.loads(json.dumps(both.as_dict()["bitwise"]))["sweep counts"] is None
    for ref, other in ((dust, old), (old, dust)):
        one = compare(ref, other)
        assert one.bitwise["sweep counts"] is False
    assert compare(dust, dust).bitwise["sweep counts"] is True


@pytest.mark.integration
@pytest.mark.parametrize("dataset", ["sweeps", "capped", "steps"])
def test_the_bitwise_flag_of_the_counts_reads_each_of_their_datasets(
    dust: Path, tmp_path: Path, dataset: str
) -> None:
    """One dataset of the other run's counts changed, the others equal: not bitwise.

    The sweep counts at one step; a solve's cap flag at one step, the counts
    unchanged; and the step numbers moved on by one, the counts and flags
    unchanged. Under the device's bit-for-bit path the flag is a verdict, so
    each must read False (check 99b, test 99 S2).

    Defects caught: the flag not reading the cap flags, or the counts' steps
    (test 99 S2's ``cmp_bitwise_capped_self`` and ``cmp_bitwise_steps_self``).
    """

    def change(handle: h5py.File) -> None:
        data = handle[f"transport/sweeps/{dataset}"]
        values = data[...]
        if dataset == "sweeps":
            values[0, 0] += 1
        elif dataset == "capped":
            values[0, 0] = not values[0, 0]
        else:
            values = values + 1
        data[...] = values

    other = _planted(dust, tmp_path, f"bitwise_{dataset}", change)
    comparison = compare(dust, other)
    assert comparison.bitwise["sweep counts"] is False
    assert all(v for k, v in comparison.bitwise.items() if k != "sweep counts")


@pytest.mark.unit
def test_a_difference_equal_to_its_bound_is_explained() -> None:
    """Four flips and a difference of exactly four times one flip's effect: explained.

    The rule is "at most that count times the largest effect" (the module's
    docstring), so the bound itself is inside it; a hair above is not.

    Defect caught: the bound read as strict (test 99 S2's ``cmp_bound_strict``).
    """
    one = 2.5e-8
    ref = _counts([[3, 3, 3, 3, 3]] * 6)
    shifted = [[4, 3, 3, 3, 3]] * 4 + [[3, 3, 3, 3, 3]] * 2
    flips, _ = compare_runs.count_flips(ref, _counts(shifted))
    reading = compare_runs.FlipReading(flips, "", {CONCENTRATION: one}, "")
    at_bound = 4 * one
    assert at_bound > compare_runs.BAND[CONCENTRATION][0]
    ok, reason, rows = reading.explains(CONCENTRATION, [at_bound, 0.0, 0.0, 0.0, 0.0])
    assert ok and reason == "" and rows[0]["bound"] == at_bound
    above = np.nextafter(at_bound, 1.0)
    ok, reason, _ = reading.explains(CONCENTRATION, [above, 0.0, 0.0, 0.0, 0.0])
    assert not ok and reason.startswith(compare_runs.EFFECT_EXCEEDED)


@pytest.mark.unit
def test_steps_with_fewer_sweeps_count_as_flips() -> None:
    """The other run took one sweep fewer at four steps: four flips, as one more would be.

    Defect caught: the count of differing steps taken as those with more sweeps
    alone (test 99 S2's ``cmp_more_counts_as_flips``), which reads a run whose
    stops came early as unflipped.
    """
    ref = _counts([[4, 3, 3, 3, 3]] * 6)
    fewer = [[3, 3, 3, 3, 3]] * 4 + [[4, 3, 3, 3, 3]] * 2
    flips, _ = compare_runs.count_flips(ref, _counts(fewer))
    assert flips is not None and flips.more[0] == 0 and flips.fewer[0] == 4
    reading = compare_runs.FlipReading(flips, "", {CONCENTRATION: 2.5e-8}, "")
    ok, reason, rows = reading.explains(CONCENTRATION, [9.0e-8, 0.0, 0.0, 0.0, 0.0])
    assert ok and reason == "" and rows[0]["differing steps"] == 4


@pytest.mark.unit
def test_the_effects_of_record_are_the_measured_ones_rounded_up() -> None:
    """ONE_FLIP holds T17a's largest of one sweep more and one fewer, on two grids.
    Both are the room's they were measured in: the product room before prompt
    121 (MEASURED_ROOM).

    The measured values (prompt 97b's flips files at fd24efb) are pinned here
    with the constants; each constant is at or above its measurement and within
    a part in a hundred of it.
    """
    measured = {
        (compare_runs.MEASURED_ROOM, 320, 120): (
            2.5724882461954447e-08,
            6.807436652025977e-08,
            7.153511273953051e-10,
        ),
        (compare_runs.MEASURED_ROOM, 160, 60): (
            4.9143255072270086e-08,
            1.100569366465953e-07,
            2.267061899798156e-09,
        ),
    }
    assert set(compare_runs.ONE_FLIP) == set(measured)
    for grid, values in measured.items():
        for band, value in zip(
            (CONCENTRATION, POINTWISE, LEFTOVER), values, strict=True
        ):
            constant = compare_runs.ONE_FLIP[grid][band]
            assert value <= constant <= value * 1.01, (grid, band)


# ---------------------------------------------------------------------------
# Two run files, byte for byte (prompt 107b; test 107 B3)


def _laid_out_file(path: Path) -> Path:
    """A small file laid out as a run file: /config, a flow state, /transport, /arrival."""
    with h5py.File(path, "w") as handle:
        handle.attrs["layout"] = 1
        config = handle.create_group("config")
        config.attrs.update(
            sha256="a" * 64, commit="abc1234", started="t", machine="m", concurrent=0
        )
        flow = handle.create_group("flow").create_group("f" * 64)
        flow.attrs.update(outer=12, wall_seconds=3.5)
        flow.create_group("rule_readings").attrs["residual"] = 1e-6
        flow.create_group("stage_seconds").attrs["pressure"] = 1.25
        transport = handle.create_group("transport")
        transport.create_dataset("C_0", data=np.linspace(0.0, 1.0, 12).reshape(3, 4))
        transport.create_dataset("steps", data=np.arange(5, dtype=np.int64))
        transport.create_dataset("times", data=0.1 * np.arange(1, 6))
        transport["C_0"].attrs["terms"] = "initial"
        handle.create_group("arrival").attrs["t_final"] = 60.0
    return path


def _set_bit(handle: h5py.File) -> None:
    data = handle["transport/C_0"]
    data[2, 3] = np.nextafter(data[2, 3], np.inf)


def _make_negative_zero(handle: h5py.File) -> None:
    handle["transport/C_0"][0, 0] = -0.0


def _retype_steps(handle: h5py.File) -> None:
    # The same bytes as the original's steps, read as unsigned.
    raw = handle["transport/steps"][()].view(np.uint64)
    del handle["transport/steps"]
    handle["transport"].create_dataset("steps", data=raw)


def _reshape_times(handle: h5py.File) -> None:
    raw = handle["transport/times"][()].reshape(-1, 1)
    del handle["transport/times"]
    handle["transport"].create_dataset("times", data=raw)


# The measured attributes and the allowed ones, and what a file_differences must
# say of each change: (name, the change, whether the files are equal, and the one
# field of the result that lists it).
FILE_CHANGES: list[tuple[str, Callable[[h5py.File], None], bool, str]] = [
    ("nothing", lambda h: None, True, ""),
    ("a value's last bit", _set_bit, False, "datasets"),
    ("a zero made a negative zero", _make_negative_zero, False, "datasets"),
    ("a dtype with the same bytes", _retype_steps, False, "datasets"),
    ("a shape with the same bytes", _reshape_times, False, "datasets"),
    (
        "a dataset removed",
        lambda h: h["transport"].__delitem__("times"),
        False,
        "only_first",
    ),
    (
        "a dataset added",
        lambda h: h["transport"].create_dataset("extra", data=np.arange(3)),
        False,
        "only_second",
    ),
    (
        "a dataset's attribute",
        lambda h: h["transport/C_0"].attrs.update(terms="x"),
        False,
        "attributes",
    ),
    (
        "a group's attribute",
        lambda h: h["arrival"].attrs.update(t_final=61.0),
        False,
        "attributes",
    ),
    ("a root attribute", lambda h: h.attrs.update(layout=2), False, "attributes"),
    ("a root attribute added", lambda h: h.attrs.update(extra=1), False, "attributes"),
    (
        "config's configuration hash",
        lambda h: h["config"].attrs.update(sha256="b" * 64),
        False,
        "attributes",
    ),
    (
        "a flow state's outer count",
        lambda h: h["flow"]["f" * 64].attrs.update(outer=13),
        False,
        "attributes",
    ),
    (
        "a flow state's residual reading",
        lambda h: h["flow"]["f" * 64]["rule_readings"].attrs.update(residual=2e-6),
        False,
        "attributes",
    ),
    (
        "config's commit (measured)",
        lambda h: h["config"].attrs.update(commit="0000000"),
        True,
        "measured",
    ),
    (
        "config's start time (measured)",
        lambda h: h["config"].attrs.update(started="u"),
        True,
        "measured",
    ),
    (
        "a flow state's wall seconds (measured)",
        lambda h: h["flow"]["f" * 64].attrs.update(wall_seconds=9.0),
        True,
        "measured",
    ),
    (
        "a flow state's stage seconds (measured)",
        lambda h: h["flow"]["f" * 64]["stage_seconds"].attrs.update(pressure=9.0),
        True,
        "measured",
    ),
    (
        "config's device stages (allowed)",
        lambda h: h["config"].attrs.update(device_stages='["march"]'),
        True,
        "allowed",
    ),
    (
        "config's device resumes (allowed)",
        lambda h: h["config"].attrs.update(device_resumes='[{"resume": 1}]'),
        True,
        "allowed",
    ),
    (
        "device resumes on another group",
        lambda h: h["arrival"].attrs.update(device_resumes="[]"),
        False,
        "attributes",
    ),
    (
        "a commit on another group",
        lambda h: h["transport"].attrs.update(commit="x"),
        False,
        "attributes",
    ),
    (
        "wall seconds outside a flow state",
        lambda h: h["arrival"].attrs.update(wall_seconds=1.0),
        False,
        "attributes",
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "equal", "where"),
    [pytest.param(c, e, w, id=n) for n, c, e, w in FILE_CHANGES],
)
def test_file_differences_lists_each_change_where_it_belongs(
    tmp_path: Path, change: Callable[[h5py.File], None], equal: bool, where: str
) -> None:
    """One change to a copy of a file is listed in its place, and ``equal`` says what it means.

    A dataset's last bit, a negative zero, a dtype or a shape with the same
    bytes, a dataset added or removed and any attribute of a dataset, a group or
    the root are differences; /config's provenance and a flow state's times are
    measured and not read; /config's stage list and resume record are allowed,
    and are differences anywhere else. Defects caught (test 107 B3): a file
    compared with itself, a dataset's bytes, dtype or shape not read, every
    attribute counted as measured, any attribute of /config allowed, every
    attribute of a flow state counted as measured, a dataset one file lacks
    ignored, differing attributes ignored.
    """
    first = _laid_out_file(tmp_path / "first.h5")
    second = tmp_path / "second.h5"
    shutil.copyfile(first, second)
    with h5py.File(second, "a") as handle:
        change(handle)
    found = compare_runs.file_differences(first, second)
    listed = {
        "datasets": bool(found.datasets),
        "only_first": bool(found.only_first),
        "only_second": bool(found.only_second),
        "attributes": bool(found.attributes),
        "allowed": bool(found.allowed),
        "measured": found.measured > 0,
    }
    assert found.equal is equal, found
    assert [k for k, v in listed.items() if v] == ([where] if where else []), found
    swapped = compare_runs.file_differences(second, first)
    assert swapped.equal is equal
    assert (swapped.only_first, swapped.only_second) == (
        found.only_second,
        found.only_first,
    )


@pytest.mark.unit
def test_file_differences_names_what_differs(tmp_path: Path) -> None:
    """The result names the dataset or the attribute, so that a failure says where."""
    first = _laid_out_file(tmp_path / "first.h5")
    second = tmp_path / "second.h5"
    shutil.copyfile(first, second)
    with h5py.File(second, "a") as handle:
        _set_bit(handle)
        handle["config"].attrs["device_resumes"] = "[]"
        handle["arrival"].attrs["t_final"] = 61.0
        handle["transport"].create_dataset("extra", data=np.arange(3))
    found = compare_runs.file_differences(first, second)
    assert found.datasets == ("transport/C_0",)
    assert found.attributes == ("arrival@t_final",)
    assert found.allowed == ("config@device_resumes",)
    assert found.only_second == ("transport/extra",) and found.only_first == ()

"""The decision tools' reference: the four questions answered from the release records.

Prompt 112 (REQ-D02 to REQ-D06). The release batch (``src/release_batch.py``)
holds, for a release of one unit at each spot of a lattice, the first time the
configured channel reaches each level of a ladder at every candidate sensor
point, and the last time any air cell was at or above each level. This module
reads nothing else and imports nothing of the solvers: its functions are pure
functions of those records and the user's choices, written so a second
implementation (prompt 113's page) can follow them line by line and must give
the same answers.

Two rules every function shares:

- **Linearity.** Transport is linear in the amount released and the room's
  background is zero, so a release ``size`` times the unit reaches a level
  ``L`` exactly when the unit release reaches ``L / size``. Every question is
  asked of the unit records at a level per unit release.
- **Between ladder levels, interpolate in the logarithm of the level.** A time
  at a level between two levels of the ladder is the straight line between
  the times at the two levels, with the natural logarithm of the level as
  the abscissa. Above the highest level a reading reached, the record's peak
  and its time close the bracket; past the peak the level is never reached.

Times are seconds from the release's start, resolved to the run's stored
frames. ``inf`` means never: a sensor that never detects, a room not clean by
the run's end plus the hold.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import yaml


@dataclass(frozen=True)
class ReleaseRecords:
    """The batch file's arrays (``CFD_Interfaces::ReleaseRecord``), read back.

    Parameters
    ----------
    levels : np.ndarray
        [levels] float64, ascending, particles per cubic metre per unit release.
    first_reach : np.ndarray
        [spots, points, levels] float64, seconds; inf where never reached.
    peak : np.ndarray
        [spots, points] float64: the highest reading per unit release.
    peak_time : np.ndarray
        [spots, points] float64: the first time the peak was read; inf when
        the reading stayed at zero.
    room_last_above : np.ndarray
        [spots, levels] float64: the last time any air cell was at or above
        the level; -inf where none ever was.
    room_peak : np.ndarray
        [spots] float64: the room's highest reading per unit release.
    room_peak_time : np.ndarray
        [spots] float64: the last time the room stood at its peak.
    run_end : np.ndarray
        [spots] float64: the last time the run read.
    spot_centre : np.ndarray
        [spots, 2] float64, metres.
    point_configured : np.ndarray
        [points] bool: a configured sensor, not a candidate.
    class_limit : float
        The channel's class limit, particles per cubic metre.
    hold : float
        Seconds a room must stay clean past its clean time.
    default_floor : float
        REQ-D02's default noise floor, particles per cubic metre.
    tolerance : float
        Backtracking's default timing tolerance, seconds.
    size_range : tuple[float, float]
        The smallest and largest release size the records serve.
    point_centre : np.ndarray or None
        [points, 2] float64, metres: each point's cell centre; None where a
        test builds records without it.
    """

    levels: np.ndarray
    first_reach: np.ndarray
    peak: np.ndarray
    peak_time: np.ndarray
    room_last_above: np.ndarray
    room_peak: np.ndarray
    room_peak_time: np.ndarray
    run_end: np.ndarray
    spot_centre: np.ndarray
    point_configured: np.ndarray
    class_limit: float
    hold: float
    default_floor: float
    tolerance: float
    size_range: tuple[float, float]
    point_centre: np.ndarray | None = None


def read_records(path: str | Path) -> ReleaseRecords:
    """Read a batch file into ``ReleaseRecords``, every time as float64."""
    with h5py.File(path, "r") as handle:
        attrs = handle.attrs
        size_range = attrs["size_range"]
        return ReleaseRecords(
            levels=handle["levels"][()],
            first_reach=handle["first_reach"][()].astype(np.float64),
            peak=handle["peak"][()],
            peak_time=handle["peak_time"][()].astype(np.float64),
            room_last_above=handle["room_last_above"][()],
            room_peak=handle["room_peak"][()],
            room_peak_time=handle["room_peak_time"][()],
            run_end=handle["spot_run_end"][()],
            spot_centre=handle["spot_centre"][()],
            point_configured=handle["point_configured"][()],
            class_limit=float(attrs["class_limit"]),
            hold=float(attrs["hold"]),
            default_floor=float(attrs["default_floor"]),
            tolerance=float(attrs["tolerance"]),
            size_range=(float(size_range[0]), float(size_range[1])),
            point_centre=handle["point_centre"][()],
        )


def default_floor(flow_rate: float, sample_time: float, count: float = 20.0) -> float:
    """REQ-D02's noise floor: ``count`` particles in one sample's volume.

    Parameters
    ----------
    flow_rate : float
        The counter's sample flow, cubic metres per second.
    sample_time : float
        Seconds.
    count : float
        Particles in one sample, 20 by ISO 14644-1 Annex A.4.4.

    Returns
    -------
    float
        Particles per cubic metre: count / (flow_rate x sample_time).
    """
    return count / (flow_rate * sample_time)


def _bracket(levels: np.ndarray, level: float) -> int:
    """The index k with levels[k] <= level < levels[k + 1] (k = last at or above the top).

    Raises
    ------
    ValueError
        If the level is below the ladder's lowest, which no record reads.
    """
    if not (math.isfinite(level) and level > 0.0):
        raise ValueError(f"a level must be positive and finite, got {level}")
    if level < levels[0]:
        raise ValueError(
            f"the level {level:.6g} per unit release is below the ladder's lowest, "
            f"{levels[0]:.6g}: the records do not read it"
        )
    return int(np.searchsorted(levels, level, side="right")) - 1


def _between(
    level: float,
    low: np.ndarray,
    t_low: np.ndarray,
    high: np.ndarray,
    t_high: np.ndarray,
) -> np.ndarray:
    """The time at ``level`` on the straight line in ln(level) from (low, t_low) to (high, t_high).

    Where the two levels are equal the low end's time is returned.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        span = np.log(high) - np.log(low)
        fraction = np.where(span > 0.0, (math.log(level) - np.log(low)) / span, 0.0)
    return t_low + (t_high - t_low) * fraction


def reach_times(
    records: ReleaseRecords, level: float, points: Sequence[int] | None = None
) -> np.ndarray:
    """The first time each point's reading reaches ``level``, for a release of one unit.

    Interpolated in the logarithm of the level between the two ladder levels
    around it. The lower one, ``levels[k]``, is reached whenever ``level`` is
    (the reading only rises to its peak). The upper one closes the bracket if
    it was reached; otherwise the point's peak and the time it was first read
    close it, since the reading reached the peak and no level above. A level
    above the point's peak is never reached: ``inf``.

    Parameters
    ----------
    records : ReleaseRecords
    level : float
        Particles per cubic metre per unit release, at least the ladder's
        lowest level.
    points : Sequence[int] or None
        Point indices; every point when None.

    Returns
    -------
    np.ndarray
        [spots, points] float64, seconds from the release's start.
    """
    chosen = slice(None) if points is None else np.asarray(points, dtype=np.int64)
    first = records.first_reach[:, chosen, :]
    peak = records.peak[:, chosen]
    peak_time = records.peak_time[:, chosen]
    levels = records.levels
    k = _bracket(levels, level)
    t_low = first[..., k]
    if k + 1 < levels.size:
        upper_reached = np.isfinite(first[..., k + 1])
        high = np.where(upper_reached, levels[k + 1], peak)
        t_high = np.where(upper_reached, first[..., k + 1], peak_time)
    else:
        high, t_high = peak, peak_time
    reached = peak >= level
    with np.errstate(invalid="ignore"):
        times = _between(level, np.full(peak.shape, levels[k]), t_low, high, t_high)
    return np.where(reached, times, np.inf)


def detection_times(
    records: ReleaseRecords, sensors: Sequence[int], floor: float, size: float
) -> np.ndarray:
    """Each sensor's detection time for a release of ``size`` at each spot (REQ-D02).

    A sensor detects when the channel's rise above the steady background,
    which is zero, reaches the noise floor: the unit release's reading
    reaches ``floor / size`` (linearity).

    Parameters
    ----------
    records : ReleaseRecords
    sensors : Sequence[int]
        Point indices.
    floor : float
        Particles per cubic metre.
    size : float
        The release, in units.

    Returns
    -------
    np.ndarray
        [spots, sensors] float64, seconds from the release's start; inf where
        the sensor never detects.
    """
    return reach_times(records, floor / size, sensors)


def region_weights(
    records: ReleaseRecords,
    regions: Sequence[tuple[float, float, float, float, float]] = (),
    default: float = 1.0,
) -> np.ndarray:
    """Each release spot's weight: uniform, unless the user weights regions.

    Parameters
    ----------
    records : ReleaseRecords
    regions : Sequence[tuple[float, float, float, float, float]]
        (x_start, x_end, y_start, y_end, weight), metres: a spot whose centre
        lies in the box, edges included, takes the weight of the last region
        listed that holds it.
    default : float
        The weight of a spot no region holds.

    Returns
    -------
    np.ndarray
        [spots] float64, non-negative.
    """
    weights = np.full(records.spot_centre.shape[0], float(default))
    x, y = records.spot_centre[:, 0], records.spot_centre[:, 1]
    for x0, x1, y0, y1, weight in regions:
        if weight < 0.0:
            raise ValueError(f"a region's weight must be non-negative, got {weight}")
        inside = (x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)
        weights[inside] = weight
    return weights


@dataclass(frozen=True)
class Coverage:
    """A layout's coverage over the release spots (REQ-D03).

    Parameters
    ----------
    share : float
        The weighted share of spots detected.
    time : np.ndarray
        [spots] float64: the layout's detection time, the earliest of its
        sensors; inf where none detects.
    detected : np.ndarray
        [spots] bool: detected, within the budget when one is given.
    """

    share: float
    time: np.ndarray
    detected: np.ndarray


def _weights(records: ReleaseRecords, weights: np.ndarray | None) -> np.ndarray:
    spots = records.first_reach.shape[0]
    if weights is None:
        return np.ones(spots)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (spots,) or (weights < 0.0).any() or weights.sum() <= 0.0:
        raise ValueError(
            "weights must be one non-negative value per spot, not all zero"
        )
    return weights


def coverage(
    records: ReleaseRecords,
    sensors: Sequence[int],
    floor: float,
    size: float,
    weights: np.ndarray | None = None,
    budget: float | None = None,
) -> Coverage:
    """The weighted share of release spots a layout detects, and when (REQ-D03).

    A spot is detected when some sensor's detection time is finite and, with
    a time budget, at or below it. Weights are uniform unless given
    (``region_weights``).

    Parameters
    ----------
    records : ReleaseRecords
    sensors : Sequence[int]
        The layout's point indices; an empty layout detects nothing.
    floor : float
        Particles per cubic metre.
    size : float
        The release, in units.
    weights : np.ndarray or None
        [spots], non-negative.
    budget : float or None
        Seconds from the release's start.

    Returns
    -------
    Coverage
    """
    weights = _weights(records, weights)
    spots = records.first_reach.shape[0]
    if len(sensors):
        time = detection_times(records, sensors, floor, size).min(axis=1)
    else:
        time = np.full(spots, np.inf)
    detected = np.isfinite(time)
    if budget is not None:
        detected &= time <= budget
    return Coverage(float(weights[detected].sum() / weights.sum()), time, detected)


@dataclass(frozen=True)
class Placement:
    """A greedy layout and its coverage after each sensor added (REQ-D04).

    Parameters
    ----------
    sensors : tuple[int, ...]
        Point indices, in the order added.
    shares : tuple[float, ...]
        The layout's coverage share after each sensor, in the same order.
    """

    sensors: tuple[int, ...]
    shares: tuple[float, ...]


def lowest_stand(path: str | Path) -> float:
    """The lowest stand the decision tools place a sensor on, metres (prompt 114).

    Read from the page's configuration (``configs/decision/page.yaml``,
    ``page.candidates.lowest_stand``), the one place the value is held: the
    page's data converter reads it there too.

    Raises
    ------
    ValueError
        If the key is missing or not a positive finite number.
    """
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        value = document["page"]["candidates"]["lowest_stand"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path}: page.candidates.lowest_stand is missing") from error
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{path}: page.candidates.lowest_stand must be a number")
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{path}: page.candidates.lowest_stand must be positive")
    return float(value)


def usable_candidates(
    records: ReleaseRecords, stand_only: np.ndarray, lowest: float
) -> np.ndarray:
    """The candidates a layout may use: every one but a stand below ``lowest`` (prompt 114).

    A sensor at the floor is impractical in a real room (Alex, 2026-12-15),
    so a point that only a stand can hold is left out below ``lowest``
    metres; a point on a wall, the ceiling or furniture is kept at any
    height. The records keep every point; only the choice of candidates
    changes.

    Parameters
    ----------
    records : ReleaseRecords
        With ``point_centre``.
    stand_only : np.ndarray
        [points] bool: a point no surface but a stand can hold
        (``release_batch.stand_only``).
    lowest : float
        Metres, ``lowest_stand``.

    Returns
    -------
    np.ndarray
        Point indices, ascending.
    """
    if records.point_centre is None:
        raise ValueError("the records carry no point centres")
    low = np.asarray(stand_only, dtype=bool) & (records.point_centre[:, 1] < lowest)
    return np.nonzero(~records.point_configured & ~low)[0]


def greedy(
    records: ReleaseRecords,
    count: int,
    floor: float,
    size: float,
    weights: np.ndarray | None = None,
    budget: float | None = None,
    candidates: Sequence[int] | None = None,
) -> Placement:
    """A layout of ``count`` sensors chosen greedily for coverage (REQ-D04).

    Each step adds the candidate that detects the most weight of the spots
    the layout does not yet detect (``coverage``'s rule), and on a tie the
    candidate of the lowest point index. A stated heuristic, not an optimum.

    Parameters
    ----------
    records : ReleaseRecords
    count : int
        Sensors to place, at least one and at most the candidates.
    floor : float
    size : float
    weights : np.ndarray or None
    budget : float or None
    candidates : Sequence[int] or None
        Point indices the search may use; every point that is not a
        configured sensor when None.

    Returns
    -------
    Placement
    """
    weights = _weights(records, weights)
    if candidates is None:
        candidates = np.nonzero(~records.point_configured)[0]
    candidates = np.asarray(sorted(int(c) for c in candidates), dtype=np.int64)
    if not 1 <= count <= candidates.size:
        raise ValueError(f"count must be 1 to {candidates.size}, got {count}")
    time = detection_times(records, candidates, floor, size)
    hits = np.isfinite(time)
    if budget is not None:
        hits &= time <= budget
    covered = np.zeros(hits.shape[0], dtype=bool)
    available = np.ones(candidates.size, dtype=bool)
    chosen: list[int] = []
    shares: list[float] = []
    for _ in range(count):
        gains = (hits & ~covered[:, None]).astype(np.float64).T @ weights
        gains[~available] = -1.0
        best = int(np.argmax(gains))
        available[best] = False
        covered |= hits[:, best]
        chosen.append(int(candidates[best]))
        shares.append(float(weights[covered].sum() / weights.sum()))
    return Placement(tuple(chosen), tuple(shares))


@dataclass(frozen=True)
class Backtrack:
    """Which release spots a set of detections is consistent with (REQ-D05).

    Parameters
    ----------
    consistent : np.ndarray
        [spots] bool.
    size : np.ndarray
        [spots] float64: the release size of the best fit, NaN where none.
    release_time : np.ndarray
        [spots] float64: the best fit's release time, on the detections' clock.
    spread : np.ndarray
        [spots] float64: the best fit's largest deviation, seconds.
    """

    consistent: np.ndarray
    size: np.ndarray
    release_time: np.ndarray
    spread: np.ndarray


def ladder_sizes(
    records: ReleaseRecords, floor: float, size_range: tuple[float, float]
) -> list[tuple[int, float]]:
    """The release sizes on the ladder within a range: (level index, size), smallest first.

    A size is on the ladder when ``floor / size`` is one of its levels, so its
    detection times are the records' own, with no interpolation.
    """
    low, high = size_range
    found = [
        (k, floor / level)
        for k, level in enumerate(records.levels)
        if low <= floor / level <= high
    ]
    return sorted(found, key=lambda pair: pair[1])


def backtrack(
    records: ReleaseRecords,
    layout: Sequence[int],
    detections: Mapping[int, float],
    floor: float,
    size_range: tuple[float, float],
    tolerance: float,
) -> Backtrack:
    """The release spots consistent with the detections seen, release time and size unknown.

    A spot is consistent when, for some release size on the ladder within
    ``size_range`` (``ladder_sizes``) and some release time t0, every
    detecting sensor's predicted detection time t0 + d lies within
    ``tolerance`` of its observed one, and no silent sensor of the layout
    would have detected by the last observed detection: t0 + d > that time
    for each, with d its predicted delay (inf for one that never detects).

    For one size the release times that fit every detecting sensor form the
    interval [max(t - d) - tolerance, min(t - d) + tolerance]; the silent
    sensors need t0 > max over them of (last - d). The spot is consistent
    with that size when the interval is not empty and its upper end exceeds
    the silent bound. The release time that best fits is the one that
    centres the deviations, (max(t - d) + min(t - d)) / 2, and its spread is
    half their range. Of the sizes that are consistent, the best fit is the
    one of the smallest spread, the smaller size on a tie.

    Parameters
    ----------
    records : ReleaseRecords
    layout : Sequence[int]
        Every sensor of the layout, point indices.
    detections : Mapping[int, float]
        Each detecting sensor (a point of the layout) and the time it
        detected, on any one clock; at least one.
    floor : float
        The noise floor the sensors detect at, particles per cubic metre.
    size_range : tuple[float, float]
        The sizes the user considers, in units.
    tolerance : float
        Seconds.

    Returns
    -------
    Backtrack
    """
    if not detections:
        raise ValueError("backtracking needs at least one detection")
    if not set(detections) <= set(layout):
        raise ValueError("every detecting sensor must be one of the layout's")
    detecting = sorted(detections)
    silent = sorted(set(layout) - set(detecting))
    observed = np.array([detections[s] for s in detecting], dtype=np.float64)
    last = float(observed.max())
    spots = records.first_reach.shape[0]
    consistent = np.zeros(spots, dtype=bool)
    best_size = np.full(spots, np.nan)
    best_time = np.full(spots, np.nan)
    best_spread = np.full(spots, np.inf)
    for k, size in ladder_sizes(records, floor, size_range):
        delays = records.first_reach[:, detecting, k]
        implied = observed[None, :] - delays
        all_reached = np.isfinite(delays).all(axis=1)
        with np.errstate(invalid="ignore"):
            latest = implied.max(axis=1)
            earliest = implied.min(axis=1)
            spread = (latest - earliest) / 2.0
        upper = earliest + tolerance
        fits = all_reached & (spread <= tolerance)
        if silent:
            silent_delays = records.first_reach[:, silent, k]
            bound = (last - silent_delays).max(axis=1)
            with np.errstate(invalid="ignore"):
                fits &= upper > bound
        better = fits & (spread < best_spread)
        consistent |= fits
        best_size[better] = size
        best_time[better] = ((latest + earliest) / 2.0)[better]
        best_spread[better] = spread[better]
    best_spread[~consistent] = np.nan
    return Backtrack(consistent, best_size, best_time, best_spread)


def clean_times(
    records: ReleaseRecords,
    size: float,
    limit: float | None = None,
    hold: float | None = None,
) -> np.ndarray:
    """When the whole room is clean after a release of ``size`` at each spot (REQ-D06).

    Clean is every air cell's channel below the class limit to the run's end:
    after the last time any cell was at or above it. For the unit records the
    level is ``limit / size``; the last time at or above it is interpolated
    in the logarithm of the level between the two ladder levels around it,
    the upper one replaced by the room's peak and the last time it stood
    there when no cell reached the upper level. A level above the room's
    peak was never reached: clean from the release's start, 0. A spot whose
    run does not continue at least ``hold`` past that time is longer than the
    run allows: inf.

    Parameters
    ----------
    records : ReleaseRecords
    size : float
        The release, in units.
    limit : float or None
        Particles per cubic metre; the record's class limit when None.
    hold : float or None
        Seconds; the record's hold when None.

    Returns
    -------
    np.ndarray
        [spots] float64, seconds from the release's start; inf where the run
        does not show the room clean for the hold.
    """
    limit = records.class_limit if limit is None else limit
    hold = records.hold if hold is None else hold
    level = limit / size
    levels = records.levels
    k = _bracket(levels, level)
    a_low = records.room_last_above[:, k]
    if k + 1 < levels.size:
        upper_above = np.isfinite(records.room_last_above[:, k + 1])
        high = np.where(upper_above, levels[k + 1], records.room_peak)
        a_high = np.where(
            upper_above, records.room_last_above[:, k + 1], records.room_peak_time
        )
    else:
        high, a_high = records.room_peak, records.room_peak_time
    above = records.room_peak >= level
    with np.errstate(invalid="ignore"):
        last = _between(level, np.full(high.shape, levels[k]), a_low, high, a_high)
    clean = np.where(above, last, 0.0)
    return np.where(records.run_end - clean >= hold, clean, np.inf)


@dataclass(frozen=True)
class RoomMeasures:
    """A room's answers on the measures that mean the same in any room (REQ-D08).

    Parameters
    ----------
    shares : tuple[float, ...]
        The share of likely releases (every spot equally likely) the best
        layout detects, for each sensor count from 1, in order.
    clean : np.ndarray
        [spots] float64: each spot's clean time against the room's own class
        limit (``clean_times``); inf where its run does not show it clean.
    never : np.ndarray
        [spots] bool: the room never reached its class limit after the release.
    never_share, not_shown_share : float
        The shares of the spots that never exceeded the limit, and that the
        run does not show clean.
    not_shown_bound : float
        The least time from the release's start that a spot not shown clean
        is confirmed above the limit up to: its run's last reading less the
        hold; inf when every spot is shown clean.
    median : float
        The median spot's clean time, seconds; inf when more than half are not
        shown clean.
    within : tuple[float, ...]
        The share of the spots clean within each of the times asked, seconds.
    """

    shares: tuple[float, ...]
    clean: np.ndarray
    never: np.ndarray
    never_share: float
    not_shown_share: float
    not_shown_bound: float
    median: float
    within: tuple[float, ...]


def room_measures(
    records: ReleaseRecords,
    floor: float,
    size: float,
    counts: int,
    within: Sequence[float],
    candidates: Sequence[int] | None = None,
) -> RoomMeasures:
    """One room's side of the comparison of two rooms (REQ-D08, prompt 114).

    Only measures that mean the same in rooms of different classes: the share
    of releases the best layout of each count detects, at a noise floor set by
    the counter, not the room; and the clean time against the room's own
    class limit, with the share of releases that never exceeded it. No
    concentration is compared across rooms. Every spot weighs the same: a
    region of one room is no region of the other.

    Parameters
    ----------
    records : ReleaseRecords
    floor : float
        Particles per cubic metre.
    size : float
        Units of the release.
    counts : int
        The largest sensor count; greedy's shares from 1 to it.
    within : Sequence[float]
        Seconds from the release's start.
    candidates : Sequence[int] or None
        As ``greedy``'s.

    Returns
    -------
    RoomMeasures
    """
    layout = greedy(records, counts, floor, size, candidates=candidates)
    clean = clean_times(records, size)
    never = records.room_peak < records.class_limit / size
    spots = clean.size
    ordered = np.sort(clean)
    capped = np.isinf(clean)
    bound = (
        float((records.run_end[capped] - records.hold).min())
        if capped.any()
        else math.inf
    )
    return RoomMeasures(
        shares=layout.shares,
        clean=clean,
        never=never,
        never_share=float(never.sum() / spots),
        not_shown_share=float(capped.sum() / spots),
        not_shown_bound=bound,
        median=float(ordered[(spots - 1) // 2]),
        within=tuple(float((clean <= t).sum() / spots) for t in within),
    )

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
- **Clean is from the first frame after the last one dirty** (prompt 120,
  AUD-02): the room is clean from the first stored frame after the last one
  at which any air cell was at or above the level, the definition the
  batch's stop (``release_batch.clean_since``) and the page share.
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
from dataclasses import dataclass, replace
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
    point_usable : np.ndarray or None
        [points] bool: the candidates the configured rules allow, every
        point that is no configured sensor and that no rule leaves out
        (``with_candidate_rule``, prompts 115 and 120). None until the rules
        are applied: the batch file does not hold the room's geometry, so
        ``read_records`` cannot, and ``greedy`` then needs its candidates
        named.
    frame_interval : np.ndarray or None
        [spots] float64, seconds: the spacing of each run's stored frames
        (the median), which ``clean_times`` adds to the last frame dirty to
        reach the first frame clean; None where a test builds records
        without it.
    clean_sizes : np.ndarray or None
        [sizes] float64, ascending: the release sizes the batch read each
        spot's clean time at (prompt 121); None for records made before.
    room_clean_since : np.ndarray or None
        [spots, sizes] float64, seconds: each spot's clean time at each of
        ``clean_sizes`` at the class limit, read from the frames
        (``release_batch.clean_since``); 0 where the room never reached the
        level, inf where the last frame was dirty. None with ``clean_sizes``.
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
    point_usable: np.ndarray | None = None
    frame_interval: np.ndarray | None = None
    clean_sizes: np.ndarray | None = None
    room_clean_since: np.ndarray | None = None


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
            frame_interval=handle["spot_frame_interval"][()].astype(np.float64),
            clean_sizes=(
                handle["clean_sizes"][()] if "clean_sizes" in handle else None
            ),
            room_clean_since=(
                handle["room_clean_since"][()].astype(np.float64)
                if "room_clean_since" in handle
                else None
            ),
        )


def default_floor(flow_rate: float, sample_time: float, count: float) -> float:
    """REQ-D02's noise floor: ``count`` particles in one sample's volume.

    Parameters
    ----------
    flow_rate : float
        The counter's sample flow, cubic metres per second.
    sample_time : float
        Seconds.
    count : float
        Particles in one sample: ISO 14644-1 Annex A.4.4's 20, a standard's
        value held in ``configs/decision/release_batch.yaml``
        (``batch.counter.count``), never a default here (prompt 120, AUD-24).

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


# The candidate rules' names in configs/decision/page.yaml (prompt 120, AUD-09).
BELOW_HEIGHT = "below_height"
ON_FLOOR_RETURNS = "on_floor_returns"
ON_DOOR_LEAVES = "on_door_leaves"
IN_NARROW_GAPS = "in_narrow_gaps"
# Prompt 121 (Alex, 2026-12-19): the door's swing and a clear exit path.
STANDS_NEAR_DOORS = "stands_near_doors"
# Prompt 124: the openings machines blow out of or draw in through.
ON_MACHINE_VENTS = "on_machine_vents"
CANDIDATE_RULES = (
    BELOW_HEIGHT,
    ON_FLOOR_RETURNS,
    ON_DOOR_LEAVES,
    IN_NARROW_GAPS,
    STANDS_NEAR_DOORS,
    ON_MACHINE_VENTS,
)


@dataclass(frozen=True)
class CandidateRules:
    """The rules that leave points out of the candidates (prompt 114; prompt 120, AUD-09).

    Read from ``configs/decision/page.yaml`` (``page.candidates``), the one
    place they are held: the page's data converter reads them there too.

    Parameters
    ----------
    lowest : float
        Metres: a point below it is left out, on any surface or a stand.
    door_segments : tuple[str, ...]
        The boundary segments that are doors: a point within the placement's
        standoff of a door's leaf is left out.
    narrowest : float
        Metres: a point in a gap narrower than this is left out.
    reasons : dict[str, str]
        Each rule's reason, by its name in ``CANDIDATE_RULES``.
    door_clearance : float
        Metres: a point only a stand holds, whose stand comes within this
        distance of a door's leaf (``door_segments``), is left out (prompt
        121, Alex 2026-12-19).

    Notes
    -----
    Two rules take no value. The returns a stand may not stand over are the
    configuration's floor openings, and the machine vents (prompt 124) are
    its openings on obstacles' faces, kept clear by the placement's standoff.
    """

    lowest: float
    door_segments: tuple[str, ...]
    narrowest: float
    reasons: dict[str, str]
    door_clearance: float


def _positive_number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where} must be a number")
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{where} must be positive")
    return float(value)


def candidate_rules(path: str | Path) -> CandidateRules:
    """The candidate rules of the page's configuration, checked.

    Raises
    ------
    ValueError
        If a rule or its reason is missing, a number is not positive and
        finite, or the door segments are not a list of names.
    """
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        section = document["page"]["candidates"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path}: page.candidates is missing") from error
    where = f"{path}: page.candidates"
    reasons = {}
    for name in CANDIDATE_RULES:
        rule = section.get(name) if isinstance(section, Mapping) else None
        if not isinstance(rule, Mapping):
            raise ValueError(f"{where}.{name} is missing")
        reason = rule.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{where}.{name}.reason must be a sentence")
        reasons[name] = reason
    segments = section[ON_DOOR_LEAVES].get("segments")
    if not isinstance(segments, list) or not all(
        isinstance(s, str) and s for s in segments
    ):
        raise ValueError(f"{where}.{ON_DOOR_LEAVES}.segments must be a list of names")
    return CandidateRules(
        lowest=_positive_number(
            section[BELOW_HEIGHT].get("height"), f"{where}.{BELOW_HEIGHT}.height"
        ),
        door_segments=tuple(segments),
        narrowest=_positive_number(
            section[IN_NARROW_GAPS].get("width"), f"{where}.{IN_NARROW_GAPS}.width"
        ),
        reasons=reasons,
        door_clearance=_positive_number(
            section[STANDS_NEAR_DOORS].get("distance"),
            f"{where}.{STANDS_NEAR_DOORS}.distance",
        ),
    )


def left_out(
    point_centre: np.ndarray,
    point_configured: np.ndarray,
    excluded: Mapping[str, np.ndarray],
    lowest: float,
) -> dict[str, np.ndarray]:
    """Each candidate rule's points, by its name: the height rule here, the rest as given.

    A sensor low in the room is impractical to install and service (Alex,
    2026-12-15, for stands; prompt 120 for every surface), so a point below
    ``lowest`` metres is left out wherever it is. The rules that read the
    room's geometry (a stand over a floor return, a door's leaf, a narrow
    gap, a stand near a door, a machine's vent) are worked out from the configuration by
    ``release_batch.candidate_exclusions`` and handed in.

    Parameters
    ----------
    point_centre : np.ndarray
        [points, 2] float64, metres.
    point_configured : np.ndarray
        [points] bool.
    excluded : Mapping[str, np.ndarray]
        Each geometric rule's [points] bool mask, by its name.
    lowest : float
        Metres, ``CandidateRules.lowest``.

    Returns
    -------
    dict[str, np.ndarray]
        [points] bool per rule, the height rule first; a configured sensor
        is in none.
    """
    candidate = ~np.asarray(point_configured, dtype=bool)
    found = {BELOW_HEIGHT: candidate & (np.asarray(point_centre)[:, 1] < lowest)}
    for name, mask in excluded.items():
        found[name] = candidate & np.asarray(mask, dtype=bool)
    return found


def usable_candidates(
    records: ReleaseRecords, excluded: Mapping[str, np.ndarray], lowest: float
) -> np.ndarray:
    """The candidates a layout may use: every one no rule leaves out (``left_out``).

    The records keep every point; only the choice of candidates changes.

    Returns
    -------
    np.ndarray
        Point indices, ascending.
    """
    if records.point_centre is None:
        raise ValueError("the records carry no point centres")
    out = np.zeros(records.point_configured.shape[0], dtype=bool)
    rules = left_out(records.point_centre, records.point_configured, excluded, lowest)
    for mask in rules.values():
        out |= mask
    return np.nonzero(~records.point_configured & ~out)[0]


def with_candidate_rule(
    records: ReleaseRecords, excluded: Mapping[str, np.ndarray], page: str | Path
) -> ReleaseRecords:
    """The records with the configured candidate rules applied (prompt 115; prompt 120).

    The rules are ``usable_candidates`` at the height the page's
    configuration holds (``candidate_rules``), the value the page's data
    converter reads, so the reference's default candidates are the page's.

    Parameters
    ----------
    records : ReleaseRecords
        With ``point_centre``.
    excluded : Mapping[str, np.ndarray]
        The geometric rules' masks (``release_batch.candidate_exclusions``).
    page : str or Path
        The page's configuration, ``configs/decision/page.yaml``.

    Returns
    -------
    ReleaseRecords
        The same records with ``point_usable`` set.
    """
    usable = np.zeros(records.point_configured.shape[0], dtype=bool)
    usable[usable_candidates(records, excluded, candidate_rules(page).lowest)] = True
    return replace(records, point_usable=usable)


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
        Point indices the search may use; when None, the candidates the
        configured rule allows (``records.point_usable``, prompt 115).

    Returns
    -------
    Placement

    Raises
    ------
    ValueError
        If ``candidates`` is None and the records carry no candidate rule
        (``with_candidate_rule``): the points before the rules, stands at the
        floor among them, are never a silent default.
    """
    weights = _weights(records, weights)
    if candidates is None:
        if records.point_usable is None:
            raise ValueError(
                "the records carry no candidate rule: apply with_candidate_rule, "
                "or name the candidates"
            )
        candidates = np.nonzero(records.point_usable)[0]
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
        [spots] float64: the best fit's release time, on the detections'
        clock, inside the feasible interval; NaN where none.
    spread : np.ndarray
        [spots] float64: the best fit's largest deviation, seconds.
    earliest : np.ndarray
        [spots] float64: the earliest release time the best fit allows,
        seconds on the detections' clock; NaN where none.
    latest : np.ndarray
        [spots] float64: the latest, never after the first detection; NaN
        where none.
    """

    consistent: np.ndarray
    size: np.ndarray
    release_time: np.ndarray
    spread: np.ndarray
    earliest: np.ndarray
    latest: np.ndarray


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
    window: float | None = None,
) -> Backtrack:
    """The release spots consistent with the detections seen, release time and size unknown.

    A spot is consistent when, for some release size on the ladder within
    ``size_range`` (``ladder_sizes``), three things hold (prompt 120,
    AUD-01):

    - **Timing.** Some release time t0 puts every detecting sensor's
      predicted detection time t0 + d within ``tolerance`` of its observed
      one, d its predicted delay.
    - **Causality.** That t0 is no later than the first detection: a release
      never follows its first firing.
    - **Silence over the window.** The sensors were watched for ``window``
      seconds after the first detection. Let d_f be the delay to the sensor
      that fired first (on a tie, the lowest point index among them). A
      silent sensor of delay d_q would have fired d_q - d_f after it, so the
      spot is excluded when d_q - d_f < window - tolerance for any silent
      sensor (inf for one that never detects, which excludes nothing).

    For one size the release times that meet the first two form the interval
    [max(t - d) - tolerance, min(min(t - d) + tolerance, t_first)], which is
    not empty when its ends are in order: the spread, half the range of
    t - d, is at most the tolerance, and max(t - d) - tolerance is at most
    the first detection t_first. The release time that best fits centres the
    deviations, (max(t - d) + min(t - d)) / 2, clamped into that interval;
    its spread is half their range. Of the sizes that are consistent, the
    best fit is the one of the smallest spread, the smaller size on a tie,
    and its interval is reported with it.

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
    window : float or None
        Seconds the sensors were watched after the first detection, at least
        the span of the detections; the span itself when None (the
        observation known to have lasted until the last detection).

    Returns
    -------
    Backtrack

    Raises
    ------
    ValueError
        If no detection is given, a detecting sensor is not the layout's, or
        the window is not a finite number at least the detections' span.
    """
    if not detections:
        raise ValueError("backtracking needs at least one detection")
    if not set(detections) <= set(layout):
        raise ValueError("every detecting sensor must be one of the layout's")
    detecting = sorted(detections)
    silent = sorted(set(layout) - set(detecting))
    observed = np.array([detections[s] for s in detecting], dtype=np.float64)
    first = float(observed.min())
    span = float(observed.max()) - first
    if window is None:
        window = span
    if not (math.isfinite(window) and window >= span):
        raise ValueError(
            f"the window must be a finite number of seconds at least the "
            f"detections' span, {span}, got {window}"
        )
    # The sensor that fired first: the lowest index among those at the first time.
    first_sensor = int(np.argmax(observed == first))
    spots = records.first_reach.shape[0]
    consistent = np.zeros(spots, dtype=bool)
    best_size = np.full(spots, np.nan)
    best_time = np.full(spots, np.nan)
    best_spread = np.full(spots, np.inf)
    best_earliest = np.full(spots, np.nan)
    best_latest = np.full(spots, np.nan)
    for k, size in ladder_sizes(records, floor, size_range):
        delays = records.first_reach[:, detecting, k]
        implied = observed[None, :] - delays
        all_reached = np.isfinite(delays).all(axis=1)
        with np.errstate(invalid="ignore"):
            latest = implied.max(axis=1)
            earliest = implied.min(axis=1)
            spread = (latest - earliest) / 2.0
            lower = latest - tolerance
            upper = np.minimum(earliest + tolerance, first)
            fits = all_reached & (spread <= tolerance) & (lower <= first)
        if silent:
            silent_delays = records.first_reach[:, silent, k]
            with np.errstate(invalid="ignore"):
                after_first = silent_delays - delays[:, first_sensor, None]
                fits &= (after_first >= window - tolerance).all(axis=1)
        better = fits & (spread < best_spread)
        consistent |= fits
        best_size[better] = size
        centre = (latest + earliest) / 2.0
        with np.errstate(invalid="ignore"):
            clamped = np.minimum(np.maximum(centre, lower), upper)
        best_time[better] = clamped[better]
        best_spread[better] = spread[better]
        best_earliest[better] = lower[better]
        best_latest[better] = upper[better]
    best_spread[~consistent] = np.nan
    return Backtrack(
        consistent, best_size, best_time, best_spread, best_earliest, best_latest
    )


def region_spread(records: ReleaseRecords, consistent: np.ndarray) -> float:
    """How far apart the spots a tracing leaves can be: the largest distance between two (AUD-11).

    The largest distance between the centres of two consistent spots,
    metres: 0 for one spot, NaN for none. The page shows it beside the count
    of spots, so that a count of spots close together reads apart from one
    spread across the room (prompt 122).

    Parameters
    ----------
    records : ReleaseRecords
    consistent : np.ndarray
        [spots] bool, ``Backtrack.consistent``.

    Returns
    -------
    float
    """
    centres = records.spot_centre[np.asarray(consistent, dtype=bool)]
    if centres.shape[0] == 0:
        return math.nan
    widest = 0.0
    for n in range(centres.shape[0]):
        dx = centres[n:, 0] - centres[n, 0]
        dy = centres[n:, 1] - centres[n, 1]
        widest = max(widest, float(np.sqrt(dx * dx + dy * dy).max()))
    return widest


def release_interval(found: Backtrack) -> tuple[float, float]:
    """The release times a tracing allows at any spot it leaves: the earliest and the latest.

    The smallest ``earliest`` and the largest ``latest`` over the consistent
    spots, seconds on the detections' clock; (NaN, NaN) for none (prompt 122,
    AUD-11).
    """
    if not found.consistent.any():
        return math.nan, math.nan
    return (
        float(found.earliest[found.consistent].min()),
        float(found.latest[found.consistent].max()),
    )


def clean_times(
    records: ReleaseRecords,
    size: float,
    limit: float | None = None,
    hold: float | None = None,
) -> np.ndarray:
    """When the whole room is clean after a release of ``size`` at each spot (REQ-D06).

    Clean is every air cell's channel below the class limit to the run's end,
    from the first stored frame after the last one at which any cell was at
    or above it (prompt 120, AUD-02: the batch's stop reads the same frame,
    ``release_batch.clean_since``). For the unit records the level is
    ``limit / size``; the last time at or above it is interpolated in the
    logarithm of the level between the two ladder levels around it, the
    upper one replaced by the room's peak and the last time it stood there
    when no cell reached the upper level, and the next frame is one frame
    spacing later (``frame_interval``: exact where the frames are evenly
    spaced, as within a run's segment; at a segment's seam the next frame
    may come sooner). A level above the room's peak was never reached: clean
    from the release's start, 0. A spot whose run does not continue at least
    ``hold`` past its clean time is longer than the run allows: inf.

    Records that carry ``clean_sizes`` (prompt 121) give each spot's clean time
    at those sizes directly, at the class limit: at a recorded size it is the
    record's, read from the frames, with nothing interpolated; between two
    recorded sizes it is on the straight line in ln(size) between their
    clean times (inf where the larger size's is). The ladder's reading above
    is kept for another limit and for older records.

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

    Raises
    ------
    ValueError
        If the records carry no frame interval.
    """
    if records.frame_interval is None:
        raise ValueError("the records carry no frame interval")
    limit = records.class_limit if limit is None else limit
    hold = records.hold if hold is None else hold
    recorded = _recorded_clean(records, size, limit)
    if recorded is not None:
        return np.where(records.run_end - recorded >= hold, recorded, np.inf)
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
    clean = np.where(above, last + records.frame_interval, 0.0)
    return np.where(records.run_end - clean >= hold, clean, np.inf)


def _recorded_clean(
    records: ReleaseRecords, size: float, limit: float
) -> np.ndarray | None:
    """Each spot's clean time at ``size`` from the sizes the batch recorded; None off them.

    None where the records carry no recorded sizes, the limit is not the
    class limit they were read at, or the size lies outside them.
    """
    sizes, since = records.clean_sizes, records.room_clean_since
    if sizes is None or since is None or limit != records.class_limit:
        return None
    if not (math.isfinite(size) and size > 0.0):
        raise ValueError(f"a release size must be positive and finite, got {size}")
    if size < sizes[0] or size > sizes[-1]:
        return None
    k = int(np.searchsorted(sizes, size, side="right")) - 1
    if sizes[k] == size or k + 1 == sizes.size:
        return np.array(since[:, k], dtype=np.float64)
    low, high = since[:, k], since[:, k + 1]
    with np.errstate(invalid="ignore"):
        line = _between(
            size,
            np.full(low.shape, sizes[k]),
            low,
            np.full(low.shape, sizes[k + 1]),
            high,
        )
    # A larger release is never clean sooner: inf at the larger size is inf here.
    return np.where(np.isinf(high), np.inf, line)


def percentile(values: np.ndarray, percent: int) -> float:
    """A percentile of times, infinities among them, by the nearest rank (prompt 122, AUD-12).

    The value of rank ceil(percent n / 100) among the n values in ascending
    order, the first rank at the least: the smallest value at or above which
    lie no more than 100 - percent percent of the values. It is one of the
    values, never interpolated, so it is inf when that many spots are not
    shown clean.

    Parameters
    ----------
    values : np.ndarray
        [n] float64, n at least one; inf allowed, NaN not.
    percent : int
        1 to 100.

    Raises
    ------
    ValueError
        If there is no value, a value is NaN, or the percent is not a whole
        number from 1 to 100.
    """
    if (
        isinstance(percent, bool)
        or not isinstance(percent, int)
        or not 1 <= percent <= 100
    ):
        raise ValueError(
            f"a percentile must be a whole number from 1 to 100, got {percent}"
        )
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if ordered.size == 0 or np.isnan(ordered).any():
        raise ValueError("a percentile needs at least one value and no NaN")
    rank = max(1, math.ceil(percent * ordered.size / 100))
    return float(ordered[rank - 1])


def median(values: np.ndarray) -> float:
    """The median of times, infinities among them: the page's "half of all spots".

    On an even count the mean of the two middle values (prompt 120, AUD-02),
    which is inf when either is.

    Parameters
    ----------
    values : np.ndarray
        [n] float64, n at least one; inf allowed, NaN not.

    Raises
    ------
    ValueError
        If there is no value or a value is NaN.
    """
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    if ordered.size == 0 or np.isnan(ordered).any():
        raise ValueError("a median needs at least one value and no NaN")
    middle = ordered.size // 2
    if ordered.size % 2:
        return float(ordered[middle])
    return float((ordered[middle - 1] + ordered[middle]) / 2.0)

"""Prompt 122, section 4: the headline's quantities, computed from a release batch's file.

    python docs/reports/probe122/headline122.py RECORDS LABEL          # writes records/headline_LABEL.json
    python docs/reports/probe122/headline122.py RECORDS LABEL --check  # exit 1 if it is not current

RECORDS is the batch file (``results/decision/release_records.h5``, local);
LABEL names the record written (``base``: the records before this round,
prompt 113's batch at ee6f8e8, the predictions' baseline; ``new``: this
round's). Everything is a function of the records, the page's candidate rules
(``configs/decision/page.yaml``, rounds 1 and 2, the door's clearance
included) and ``src/decision_reference.py``: no solver runs. At the default
noise floor (REQ-D02), a release of one unit and the 0.5 um cumulative
channel unless a field says otherwise:

- ``in_sample``: the best four (greedy over the usable candidates) and the
  configured four, each with its coverage and its sensors' positions;
- ``cross_validation``: 5-fold random cross-validation of the best four, 20
  repeats (seed 122): greedy on four folds' spots, coverage on the fifth; the
  configured four's coverage on the same held-out folds;
- ``bootstrap``: 200 resamples of the spots with replacement (seed 122),
  greedy on each; how often each in-sample sensor is chosen again, exactly and
  within 0.25 m;
- ``blocks``: spatial block cross-validation (a stress test: releases in a
  region the layout was not chosen on): halves, four strips and eight tiles;
- ``floors``: the best four re-chosen at 10, 100, the default and 3,520 per
  cubic metre, and the default floor's four at each;
- ``clean``: the clean time at each recorded size (or the ladder's reading for
  records without recorded sizes), median, 90th and 95th percentile by the
  nearest rank, the spots not shown clean and where they are;
- ``backtracking``: the page's demonstration on the best four at every spot it
  detects: the spots consistent, the region's spread, the release-time
  interval, the share of detections a sensor alone made.
"""

import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import page_data  # noqa: E402 -- follows sys.path.insert

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert
from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert

HERE = Path(__file__).resolve().parent
PAGE = ROOT / "configs" / "decision" / "page.yaml"
BATCH = ROOT / "configs" / "decision" / "release_batch.yaml"
SEED = 122
FOLDS, REPEATS, RESAMPLES = 5, 20, 200
NEAR = 0.25  # metres: a bootstrap sensor this close to an in-sample one counts as near
FLOORS = (10.0, 100.0, None, 3520.0)  # None: the records' default floor
SIZE = 1.0
COUNT = 4
# Rules added after this round (prompt 124): listed only where they leave a point
# out, so the record of round 3 stands unless one of them changes an answer.
RULES_SINCE = (dr.ON_MACHINE_VENTS,)
PERCENTS = (50, 90, 95)
# The spatial blocks, (name, x0, x1, y0, y1) in metres, over the 8 m by 3 m room;
# a spot belongs to the first block holding its centre (x0 <= x < x1, y0 <= y < y1).
BLOCKS = {
    "halves": [("left", 0, 4, 0, 3), ("right", 4, 8, 0, 3)],
    "strips": [(f"x {a}-{a + 2} m", a, a + 2, 0, 3) for a in (0, 2, 4, 6)],
    "tiles": [
        (f"x {a}-{a + 2} m, y {b}-{b + 1.5} m", a, a + 2, b, b + 1.5)
        for a in (0, 2, 4, 6)
        for b in (0.0, 1.5)
    ],
}
SURFACE_NAMES = {
    1: "wall",
    2: "ceiling",
    4: "furniture top",
    8: "furniture side",
    16: "stand",
}


def _finite(x: float) -> float | str:
    """A number for JSON: inf and NaN as words."""
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(x)


class Room:
    """The records with the page's candidate rules applied, and the room they were read in."""

    def __init__(self, path: Path) -> None:
        self.path = path
        records = dr.read_records(path)
        self.spec = page_data.load_page_spec(PAGE)
        rules = self.spec.rules
        self.config = rb.room_config(rb.load_spec(BATCH))
        self.mesh = Mesh(self.config)
        with h5py.File(path, "r") as handle:
            self.cells = handle["point_cell"][()]
            self.attrs = {
                k: page_data._attribute(handle.attrs[k]) for k in handle.attrs
            }
        self.excluded = rb.candidate_exclusions(
            self.config,
            self.mesh,
            self.cells,
            rules.door_segments,
            rules.narrowest,
            rules.door_clearance,
        )
        self.records = dr.with_candidate_rule(records, self.excluded, PAGE)
        self.usable = np.nonzero(self.records.point_usable)[0]
        self.configured = np.nonzero(self.records.point_configured)[0].tolist()
        self.floor = self.records.default_floor
        self.bits = page_data.surface_bits(self.config, self.mesh, self.cells)
        self.spots = self.records.spot_centre.shape[0]

    def sensor(self, p: int) -> dict:
        """A point's position and the surfaces it is on."""
        x, y = self.records.point_centre[p]
        surfaces = [n for bit, n in SURFACE_NAMES.items() if self.bits[p] & bit]
        return {
            "point": int(p),
            "x": float(x),
            "y": float(y),
            "surfaces": surfaces or ["configured"],
        }

    def best(self, floor: float, weights: np.ndarray | None = None) -> dr.Placement:
        return dr.greedy(self.records, COUNT, floor, SIZE, weights=weights)

    def share(
        self, sensors: list[int], floor: float, weights: np.ndarray | None = None
    ) -> float:
        return dr.coverage(self.records, sensors, floor, SIZE, weights=weights).share


def in_sample(room: Room) -> dict:
    best = room.best(room.floor)
    out = {}
    for label, sensors, shares in (
        ("best", list(best.sensors), list(best.shares)),
        ("configured", room.configured, None),
    ):
        out[label] = {
            "coverage": room.share(sensors, room.floor),
            "sensors": [room.sensor(p) for p in sensors],
        }
        if shares is not None:
            out[label]["shares"] = shares
    out["usable_candidates"] = int(room.usable.size)
    out["candidates"] = int((~room.records.point_configured).sum())
    out["rules"] = {
        name: int(mask.sum())
        for name, mask in dr.left_out(
            room.records.point_centre,
            room.records.point_configured,
            room.excluded,
            room.spec.rules.lowest,
        ).items()
        if name not in RULES_SINCE or mask.any()
    }
    return out


def _fold_scores(room: Room, test: np.ndarray) -> tuple[float, float, float]:
    """(best four's held-out share, its training share, the configured four's held-out share)."""
    train = np.ones(room.spots)
    train[test] = 0.0
    held = np.zeros(room.spots)
    held[test] = 1.0
    chosen = room.best(room.floor, weights=train)
    return (
        room.share(list(chosen.sensors), room.floor, held),
        chosen.shares[-1],
        room.share(room.configured, room.floor, held),
    )


def cross_validation(room: Room) -> dict:
    rng = np.random.default_rng(SEED)
    best, train, configured, repeat_means = [], [], [], []
    for _ in range(REPEATS):
        order = rng.permutation(room.spots)
        this = []
        for fold in np.array_split(order, FOLDS):
            b, t, c = _fold_scores(room, fold)
            best.append(b)
            train.append(t)
            configured.append(c)
            this.append(b)
        repeat_means.append(float(np.mean(this)))
    return {
        "folds": FOLDS,
        "repeats": REPEATS,
        "seed": SEED,
        "best_mean": float(np.mean(best)),
        "best_sd": float(np.std(best, ddof=1)),
        "best_sd_of_repeat_means": float(np.std(repeat_means, ddof=1)),
        "best_min": float(np.min(best)),
        "best_max": float(np.max(best)),
        "train_mean": float(np.mean(train)),
        "configured_mean": float(np.mean(configured)),
        "configured_sd": float(np.std(configured, ddof=1)),
        "folds_best_above_configured": int(
            np.sum(np.array(best) > np.array(configured))
        ),
    }


def bootstrap(room: Room) -> dict:
    rng = np.random.default_rng(SEED)
    chosen = list(room.best(room.floor).sensors)
    centre = room.records.point_centre
    exact = np.zeros(len(chosen), dtype=int)
    near = np.zeros(len(chosen), dtype=int)
    out_of_bag = []
    for _ in range(RESAMPLES):
        counts = np.bincount(
            rng.integers(0, room.spots, room.spots), minlength=room.spots
        )
        picked = list(room.best(room.floor, weights=counts.astype(np.float64)).sensors)
        for n, p in enumerate(chosen):
            exact[n] += p in picked
            gaps = np.hypot(*(centre[picked] - centre[p]).T)
            near[n] += bool((gaps <= NEAR + 1e-9).any())
        unseen = (counts == 0).astype(np.float64)
        if unseen.sum() > 0:
            out_of_bag.append(room.share(picked, room.floor, unseen))
    return {
        "resamples": RESAMPLES,
        "seed": SEED,
        "near": NEAR,
        "sensors": [
            {
                **room.sensor(p),
                "exact": int(exact[n]) / RESAMPLES,
                "near": int(near[n]) / RESAMPLES,
            }
            for n, p in enumerate(chosen)
        ],
        "out_of_bag_mean": float(np.mean(out_of_bag)),
    }


def blocks(room: Room) -> dict:
    x, y = room.records.spot_centre[:, 0], room.records.spot_centre[:, 1]
    out = {}
    for scheme, parts in BLOCKS.items():
        taken = np.zeros(room.spots, dtype=bool)
        rows = []
        for name, x0, x1, y0, y1 in parts:
            inside = ~taken & (x0 <= x) & (x < x1) & (y0 <= y) & (y < y1)
            taken |= inside
            test = np.nonzero(inside)[0]
            if not test.size:
                continue
            b, t, c = _fold_scores(room, test)
            rows.append(
                {
                    "block": name,
                    "spots": int(test.size),
                    "best": b,
                    "train": t,
                    "configured": c,
                }
            )
        weights = np.array([r["spots"] for r in rows], dtype=np.float64)
        out[scheme] = {
            "blocks": rows,
            "best_weighted": float(
                np.dot(weights, [r["best"] for r in rows]) / weights.sum()
            ),
            "configured_weighted": float(
                np.dot(weights, [r["configured"] for r in rows]) / weights.sum()
            ),
        }
    return out


def floors(room: Room) -> dict:
    default_four = list(room.best(room.floor).sensors)
    rows = []
    for floor in FLOORS:
        level = room.floor if floor is None else floor
        best = room.best(level)
        rows.append(
            {
                "floor": level,
                "default": floor is None,
                "best": best.shares[-1],
                "sensors": [room.sensor(p) for p in best.sensors],
                "same_as_default": len(set(best.sensors) & set(default_four)),
                "default_four": room.share(default_four, level),
                "configured": room.share(room.configured, level),
            }
        )
    return {"rows": rows}


def _clusters(centres: np.ndarray, reach: float) -> list[list[int]]:
    """Groups of spots, each spot within ``reach`` of another in its group."""
    left = list(range(len(centres)))
    groups = []
    while left:
        group = [left.pop(0)]
        n = 0
        while n < len(group):
            here = centres[group[n]]
            near = [s for s in left if np.hypot(*(centres[s] - here)) <= reach]
            for s in near:
                left.remove(s)
            group += near
            n += 1
        groups.append(sorted(group))
    return groups


def clean(room: Room) -> dict:
    records = room.records
    sizes = (
        [float(s) for s in records.clean_sizes]
        if records.clean_sizes is not None
        else [0.01, 0.1, 1.0, 10.0, 100.0]
    )
    reach = float(room.attrs["spacing"]) * math.sqrt(2.0) + 1e-6
    rows = []
    for size in sizes:
        times = dr.clean_times(records, size)
        censored = np.nonzero(np.isinf(times))[0]
        groups = []
        for group in _clusters(records.spot_centre[censored], reach):
            where = records.spot_centre[censored[group]]
            groups.append(
                {
                    "spots": len(group),
                    "x": [float(where[:, 0].min()), float(where[:, 0].max())],
                    "y": [float(where[:, 1].min()), float(where[:, 1].max())],
                }
            )
        rows.append(
            {
                "size": size,
                "median": _finite(dr.median(times)),
                **{
                    f"p{q}": _finite(dr.percentile(times, q))
                    for q in PERCENTS
                    if q != 50
                },
                "longest_shown": _finite(float(times[np.isfinite(times)].max())),
                "censored": int(censored.size),
                "where": groups,
            }
        )
    return {
        "spots": room.spots,
        "recorded_sizes": records.clean_sizes is not None,
        "rows": rows,
    }


def backtracking(room: Room) -> dict:
    records = room.records
    layout = list(room.best(room.floor).sensors)
    k, size = min(
        dr.ladder_sizes(records, room.floor, records.size_range),
        key=lambda pair: (abs(math.log(pair[1] / SIZE)), pair[1]),
    )
    counts, spreads, widths, alone, truth = [], [], [], 0, 0
    for s in range(room.spots):
        delays = records.first_reach[s, layout, k]
        seen = {
            p: float(d) for p, d in zip(layout, delays, strict=True) if math.isfinite(d)
        }
        if not seen:
            continue
        first = min(seen.values())
        found = dr.backtrack(
            records,
            layout,
            seen,
            room.floor,
            records.size_range,
            records.tolerance,
            float(records.run_end[s]) - first,
        )
        counts.append(int(found.consistent.sum()))
        spreads.append(dr.region_spread(records, found.consistent))
        earliest, latest = dr.release_interval(found)
        widths.append(latest - earliest)
        alone += len(seen) == 1
        truth += bool(found.consistent[s])
    detected = len(counts)
    return {
        "layout": [room.sensor(p) for p in layout],
        "size": size,
        "detected": detected,
        "matching_median": float(np.median(counts)),
        "matching_min": int(min(counts)),
        "matching_max": int(max(counts)),
        "spread_median": float(np.median(spreads)),
        "spread_min": float(min(spreads)),
        "spread_max": float(max(spreads)),
        "interval_median": float(np.median(widths)),
        "one_sensor_alone": alone,
        "true_spot_kept": truth,
    }


def build(path: Path) -> str:
    room = Room(path)
    record = {
        "source": {
            "file": path.name,
            "sha256": page_data.file_sha256(path),
            "commit": room.attrs.get("commit"),
            "output_interval": room.attrs.get("output_interval"),
            "flow_rule_version": room.attrs.get("flow_rule_version"),
            "spots": room.spots,
            "default_floor": room.floor,
            "frame_interval_median": float(np.median(room.records.frame_interval)),
        },
        "in_sample": in_sample(room),
        "cross_validation": cross_validation(room),
        "bootstrap": bootstrap(room),
        "blocks": blocks(room),
        "floors": floors(room),
        "clean": clean(room),
        "backtracking": backtracking(room),
    }
    return json.dumps(record, indent=1) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    check = "--check" in args
    path, label = (
        Path(a) if n == 0 else a
        for n, a in enumerate(x for x in args if x != "--check")
    )
    out = HERE / "records" / f"headline_{label}.json"
    text = build(path)
    if check:
        if out.read_text(encoding="utf-8") != text:
            print(f"{out} is not what {path} gives", file=sys.stderr)
            return 1
        print(f"{out} is current")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

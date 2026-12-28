"""Prompt 122, section 3: one release at three transport CFL numbers, read as the batch reads it.

    python docs/reports/probe122/cfl122.py RUN_DIR SPOT           # writes records/cfl122.json
    python docs/reports/probe122/cfl122.py RUN_DIR SPOT --check   # exit 1 if it is not current

RUN_DIR holds the release at spot SPOT (a name of the batch's lattice) run on
320x120 under ``cuda`` at CFL 0.4, 0.2 and 0.1 with a frame every 100 steps
(``SPOT_cfl04.h5``, ``SPOT_cfl02.h5``, ``SPOT_cfl01.h5``, made by
``results/builder122/wsl/runs.sh cfl``). Each run is read by the batch's own
reader (``release_batch.frame_series``, per unit release from the release's
start) at the configured sensors and the best four of this round's records
(``records/headline_new.json``): at each point, the first frame at or above
each of three levels (the default noise floor over a release of 10, 1 and 0.1
units), the peak and its time; and the room's clean time at one unit and at
the largest size (``release_batch.clean_since`` at the class limit over the
size). The spread of each between the three runs is set against the frame
interval at CFL 0.4 (AUD-21).
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert

HERE = Path(__file__).resolve().parent
OUT = HERE / "records" / "cfl122.json"
BATCH = ROOT / "configs" / "decision" / "release_batch.yaml"
RUNS = {"0.4": "cfl04", "0.2": "cfl02", "0.1": "cfl01"}
SIZES = (10.0, 1.0, 0.1)  # the levels: the default floor over each


def _word(x: float) -> float | str:
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(x)


def read(path: Path, done: rb.BatchSetup, points: rb.Points) -> dict:
    """One run's times at the points and the room's clean times."""
    import h5py

    series = rb.frame_series(
        path,
        points,
        done.live,
        done.classes,
        done.onset,
        done.spec.release_size,
    )
    with h5py.File(path, "r") as handle:
        steps = np.diff(handle["transport/sensors/times"][()])
    floor = done.spec.default_floor
    out = {
        "dt_median": float(np.median(steps)),
        "frame_interval": float(np.median(np.diff(series.times))),
        "run_end": float(series.times[-1]),
        "points": {},
    }
    for n, name in enumerate(points.names):
        reading = series.readings[:, n]
        first = {}
        for size in SIZES:
            hit = np.nonzero(reading >= floor / size)[0]
            first[f"{size:g}"] = (
                _word(float(series.times[hit[0]])) if hit.size else None
            )
        peak = int(np.argmax(reading))
        out["points"][name] = {
            "first_reach": first,
            "peak": float(reading[peak]),
            "peak_time": float(series.times[peak]),
        }
    out["room_clean"] = {
        f"{size:g}": _word(rb.clean_since(series, done.class_limit / size))
        for size in (1.0, done.spec.size_range[1])
    }
    return out


def build(folder: Path, spot: str) -> str:
    done = rb.setup(rb.load_spec(BATCH))
    headline = json.loads((HERE / "records" / "headline_new.json").read_text("utf-8"))
    best = [s["point"] for s in headline["in_sample"]["best"]["sensors"]]
    chosen = [int(p) for p in np.nonzero(done.points.configured)[0]] + best
    names = [
        done.points.names[p] or f"best {n - int(done.points.configured.sum()) + 1}"
        for n, p in enumerate(chosen)
    ]
    points = rb.Points(
        done.points.cells[chosen],
        tuple(names),
        done.points.configured[chosen],
        done.points.centres[chosen],
    )
    record = {
        "spot": spot,
        "points": {
            name: [float(c) for c in centre]
            for name, centre in zip(names, points.centres, strict=True)
        },
        "levels": {f"{s:g}": done.spec.default_floor / s for s in SIZES},
        "runs": {
            cfl: read(folder / f"{spot}_{tag}.h5", done, points)
            for cfl, tag in RUNS.items()
        },
    }
    return json.dumps(record, indent=1) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    check = "--check" in args
    folder, spot = (a for a in args if a != "--check")
    text = build(Path(folder), spot)
    if check:
        if OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT} is not what the runs in {folder} give", file=sys.stderr)
            return 1
        print(f"{OUT} is current")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

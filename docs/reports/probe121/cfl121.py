"""Prompt 121, section 5c: one release at three transport CFL numbers, its sensor times.

    python docs/reports/probe121/cfl121.py RUN_DIR

Reads the dust release at CFL 0.4 (``dust_320x120.h5``), 0.2 and 0.1
(``dust_320x120_cfl02.h5``, ``dust_320x120_cfl01.h5``) and writes
records/cfl.json: at each sensor and on each of the 0.5 um and 5 um classes'
counter channels (the channels the sensors read: classes at and above the
size), the arrival (the first step at or above the counter's floor), the peak
and its time, and the clean time (the first step after the last one at or above
the floor; null where it never was, +inf where the last step still was). The
spread between the three is set against the frame interval and the CFL 0.4
run's own step. Report-only (AUD-21).

Each run's room block is ``state121.scenario``'s reading of the same file: the
room clean on the 0.5 um channel at the class limit (the first frame after the
last one any air cell was at or above it), and the 0.5 um class's floor and
wall deposition and outflow at the last frame, each a share of the particles
supplied (prompt 122, preamble d: the block is the script's, not a hand copy).

    python docs/reports/probe121/cfl121.py RUN_DIR --check

writes nothing and exits 1 when records/cfl.json is not what the runs give.
"""

import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import state121  # noqa: E402 -- follows sys.path.insert

OUT = HERE / "records" / "cfl.json"
# The counter's floor, particles per cubic metre (state121.FLOOR's).
FLOOR = 20.0 / (4.71667e-4 * 60.0)
RUNS = {
    0.4: "dust_320x120.h5",
    0.2: "dust_320x120_cfl02.h5",
    0.1: "dust_320x120_cfl01.h5",
}
CHANNELS = {"0.5 um": 2, "5 um": 4}


def _times(series: np.ndarray, times: np.ndarray) -> dict:
    hit = np.nonzero(series >= FLOOR)[0]
    peak = int(np.argmax(series))
    if not hit.size:
        clean = None
    elif hit[-1] == series.size - 1:
        clean = math.inf
    else:
        clean = float(times[hit[-1] + 1])
    return {
        "arrival": float(times[hit[0]]) if hit.size else None,
        "peak": float(series[peak]),
        "peak_time": float(times[peak]),
        "clean": clean,
    }


def read(path: Path) -> dict:
    with h5py.File(path, "r") as handle:
        times = handle["transport/sensors/times"][()]
        channels = handle["transport/sensors/channels"][()]
        names = [str(n) for n in handle["transport/sensors"].attrs["names"]]
        frames = handle["transport/times"][()]
        steps = np.diff(times)
        out = {
            "commit": str(handle["config"].attrs.get("commit", "")),
            "dt_median": float(np.median(steps)),
            "frame_interval": float(np.median(np.diff(frames))),
            "sensors": {},
        }
        for n, name in enumerate(names):
            out["sensors"][name] = {
                label: _times(channels[:, c, n], times) for label, c in CHANNELS.items()
            }
    return out


def room(path: Path) -> dict:
    """The run's room block: its clean time and the 0.5 um class's budget shares."""
    out = state121.scenario(path)
    budget = out["deposition"]["2"]
    return {
        "room_clean_05um": out["room_clean_05um"],
        "deposition_floor_05um": budget["floor"],
        "deposition_wall_05um": budget["wall"],
        "outflow_05um": budget["outflow"],
    }


def build(folder: Path) -> str:
    """records/cfl.json's text from the three runs in ``folder``."""
    record = {}
    for cfl, name in RUNS.items():
        record[str(cfl)] = read(folder / name) | {"room": room(folder / name)}
    return json.dumps(record, indent=1).replace("Infinity", '"inf"')


def main(argv: list[str] | None = None) -> int:
    """Write records/cfl.json, or with ``--check`` compare it; the exit status."""
    args = sys.argv[1:] if argv is None else argv
    check = "--check" in args
    folder = Path(next(a for a in args if a != "--check"))
    text = build(folder)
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

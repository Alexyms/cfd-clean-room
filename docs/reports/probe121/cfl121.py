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
"""

import json
import math
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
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


def main() -> None:
    folder = Path(sys.argv[1])
    record = {str(cfl): read(folder / name) for cfl, name in RUNS.items()}
    out = HERE / "records" / "cfl.json"
    text = json.dumps(record, indent=1).replace("Infinity", '"inf"')
    out.write_text(text, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

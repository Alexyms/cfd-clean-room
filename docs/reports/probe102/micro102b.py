"""The three CPU kernels the branch rewrote, timed by themselves (review 102 S3).

    PYTHONPATH=<a build of _cfdcore>:<the checkout> python docs/reports/probe102/micro102b.py --which base --run 1

``channel_fields`` (``add_cells``), ``ArrivalMaps2.update`` (``map_cells``) and
``Recovery2.update`` (``local_cells``) on the product grid, 320x120 with five
classes and five channels, over fields whose cells lie on both sides of the
thresholds. Each call is timed alone over REPEATS repeats of CALLS calls and the
median repeat kept. One process a build, ``--which`` naming it; the records go
to ``results/builder102b/micro/``. ``tables102.py`` reads them.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402 -- follows sys.path.insert
import probe102  # noqa: E402 -- follows sys.path.insert
from probe102 import ROOT  # noqa: E402 -- follows sys.path.insert

from src import core_backend  # noqa: E402 -- follows sys.path.insert
from src.config import SimConfig  # noqa: E402 -- follows sys.path.insert
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert

OUT = ROOT / "results" / "builder102b" / "micro"
CALLS = 100
REPEATS = 9
CLASSES = 5


def median_call(call: object) -> float:
    """The median over REPEATS of the mean time of CALLS calls, in seconds."""
    call()
    repeats = []
    for _ in range(REPEATS):
        started = time.perf_counter()
        for _ in range(CALLS):
            call()
        repeats.append((time.perf_counter() - started) / CALLS)
    return statistics.median(repeats)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", required=True)
    parser.add_argument("--run", type=int, default=1)
    args = parser.parse_args(argv)
    import _cfdcore

    config = SimConfig(probe102.config_path("core", "dust320"))
    mesh = Mesh(config)
    grid = core_backend.core_grid(mesh)
    ny, nx = mesh.cell_type.shape
    rng = np.random.default_rng(102)
    fields = np.ascontiguousarray(rng.uniform(0.0, 2.0, (CLASSES, ny, nx)))
    channels = [list(range(k, CLASSES)) for k in range(CLASSES)]
    thresholds = [1.0] * CLASSES
    sensors = [(ny // 2, nx // 3), (ny // 3, nx // 2)]
    keys = {"target": [0.5] * CLASSES, "defined": [True] * CLASSES, "hold": None}
    means = [1.0] * CLASSES
    maps = _cfdcore.ArrivalMaps2(grid, thresholds, [0.0], channels)
    tracker = _cfdcore.Recovery2(grid, thresholds, keys, sensors, channels)
    clock = iter(range(1, 10**9))
    record = {
        "which": args.which,
        "run": args.run,
        "module": _cfdcore.__file__,
        "grid": f"{nx}x{ny}",
        "classes": CLASSES,
        "calls": CALLS,
        "repeats": REPEATS,
        "commit": probe102.commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "windows_before": probe102.probe90.windows_load(),
        "seconds": {
            "channel_fields": median_call(
                lambda: _cfdcore.channel_fields(grid, fields, channels)
            ),
            "ArrivalMaps2.update": median_call(
                lambda: maps.update(float(next(clock)), fields)
            ),
            "Recovery2.update": median_call(
                lambda: tracker.update(float(next(clock)), fields, means)
            ),
        },
    }
    record["windows_after"] = probe102.probe90.windows_load()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.which}_{args.run}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(args.which, args.run, json.dumps(record["seconds"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

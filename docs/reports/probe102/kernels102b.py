"""Prompt 102b's checks: the CPU kernels the branch rewrote, and the device's time after the removal.

    python docs/reports/probe102/kernels102b.py vec
    python docs/reports/probe102/kernels102b.py time --which base --side core --run 1

Review 102 S3: ``map_cells`` (``core/src/arrival.cpp``), ``local_cells``
(``recovery.cpp``) and ``add_cells`` (``channels.cpp``) now call the helpers of
``core/include/cfdcore/march_cells.hpp``. CLAUDE.md asks, after a change of a
kernel, for the compiler's vectorisation report of it and its time against the
build of the commit before.

``vec`` reads the reports that ``results/builder102b/vec.sh`` wrote (GCC's
``-fopt-info-vec-optimized`` for the three files at main and at the head, under
the core's flags) and counts, for each file, the loops vectorised (each loop of
a given source line once) and the report lines.

``time`` is one process of the timing, run under WSL2 with ``PYTHONPATH`` at the
build to time (``--which`` names it): the window of prompt 102's prediction (d),
the dust release's last interval on 320x120 from its first frame, marched by
direct calls of ``march(n)`` for all its steps, ROUNDS calls after one that is
not kept. ``--side core`` times ``March2``, which main's build has too;
``--side cuda`` times ``DeviceMarch2``, the device held busy first as
``probe102`` holds it before each timed call. Each record names the build's file
and the machine's state (Windows' busiest processes, the power state, the
fixed calibration loop) before and after. ``tables102.py`` reads the records.
"""

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import probe102  # noqa: E402 -- follows sys.path.insert
from probe102 import ROOT  # noqa: E402 -- follows sys.path.insert

OUT = ROOT / "results" / "builder102b"
FILES = ("arrival", "recovery", "channels")
GRID = "320x120"
ROUNDS = 5
REPORT_LINE = re.compile(
    r"^(?P<where>.+?):(?P<line>\d+):(?P<col>\d+): optimized: (?P<what>.+)$"
)


def vec() -> None:
    """Count the vectorisation reports: loops (a source line once) and report lines."""
    out: dict = {
        "compiler": (OUT / "vec" / "compiler.txt").read_text(encoding="utf-8").strip()
    }
    for which in ("base", "head"):
        for name in FILES:
            lines = (
                (OUT / "vec" / f"{which}_{name}.txt")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            kinds: Counter[str] = Counter()
            places: dict[str, set[tuple[str, int]]] = {"loop": set(), "block": set()}
            kernel_loops = 0
            for line in lines:
                found = REPORT_LINE.match(line)
                if found is None:
                    continue
                what = found["what"]
                kind = "loop" if what.startswith("loop vectorized") else "block"
                kinds[kind] += 1
                where = (Path(found["where"]).name, int(found["line"]))
                places[kind].add(where)
                # The kernel's own loop: the report names a line of the file's
                # block function (a `for` over the block's cells).
                if kind == "loop" and Path(found["where"]).name == f"{name}.cpp":
                    kernel_loops += 1
            out[f"{which}_{name}"] = {
                "loop_lines": kinds["loop"],
                "loop_places": len(places["loop"]),
                "block_lines": kinds["block"],
                "block_places": len(places["block"]),
                "kernel_loop_lines": kernel_loops,
                "loop_at": sorted(f"{f}:{n}" for f, n in places["loop"]),
            }
    (OUT / "vec.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


def timed(which: str, side: str, run: int) -> None:
    """One process: ROUNDS timed calls of the window's march on build WHICH."""
    import _cfdcore

    started_load = probe102.probe90.windows_load()
    before = probe102.probe90.calibration()
    state = probe102.window_state(
        GRID, side, probe102.LINUX_RUNS / "timing" / f"{GRID}_{side}_kernels.h5"
    )
    plan = state[1][-1]
    n = plan.steps
    walls, held, ends = [], [], []
    for call in range(ROUNDS + 1):
        busy = probe102.hold_busy(GRID) if side == "cuda" else 0.0
        march = probe102.fresh_march(state, plan)
        if side == "cuda":
            # The interval's upload left the device idle: hold it again.
            busy += probe102.hold_busy(GRID)
        started = time.perf_counter()
        result = march.march(n)
        wall = time.perf_counter() - started
        assert len(result["step"]) == n
        if call > 0:
            walls.append(wall)
            held.append(busy)
            ends.append(probe102.probe90.digest(march.class_fields()))
        print(which, side, run, call, f"{wall:.4f} s", flush=True)
    record = {
        "which": which,
        "side": side,
        "run": run,
        "grid": GRID,
        "steps": n,
        "march": type(march).__name__,
        "module": _cfdcore.__file__,
        "commit": probe102.commit(),
        "walls_s": walls,
        "held_s": held,
        "end": sorted(set(ends)),
        "windows_before": started_load,
        "windows_after": probe102.probe90.windows_load(),
        "calibration_before": before,
        "calibration_after": probe102.probe90.calibration(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    folder = OUT / "time"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{which}_{side}_{run}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("vec", "time"))
    parser.add_argument("--which", default="head")
    parser.add_argument("--side", choices=("core", "cuda"), default="core")
    parser.add_argument("--run", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "vec":
        vec()
    else:
        timed(args.which, args.side, args.run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

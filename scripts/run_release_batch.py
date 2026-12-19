#!/usr/bin/env python
"""Run the release batch (REQ-D01, prompt 112) and write its batch file.

Run from the repository root with the project's interpreter; on the device,
under WSL2 with the working directory on the Linux file system (CLAUDE.md):

    python scripts/run_release_batch.py configs/decision/release_batch.yaml \\
        --flows-from results/builder108/runs/cuda/dust_320x120.h5 \\
        --work ~/scratch112/batch --out results/decision/release_records.h5

Each spot without a record in ``--work`` is run through
``scripts/run_scenario.py`` (which takes the device's lock for a ``cuda`` run)
and its record written whole; a killed batch is resumed by the same command.
When every spot has its record, the batch file is assembled in ``--work`` and
copied to ``--out``. ``--only`` runs the named spots alone and assembles
nothing; ``--spacing`` overrides the configuration's lattice spacing;
``--list`` prints the spots and exits.

The exit status is 0 when the batch file was written (or, with ``--only``,
the spots ran), 1 when a run failed, 2 when the configuration or the room
was refused.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert

EXIT_DONE = 0
EXIT_FAILED = 1
EXIT_REFUSED = 2


def commit() -> str:
    """The checkout's commit, short, or ``unknown``."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    """Run the batch; the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("spec", type=Path, help="the batch configuration")
    parser.add_argument(
        "--flows-from", type=Path, help="the run file of the flow state"
    )
    parser.add_argument("--work", type=Path, help="the working directory")
    parser.add_argument("--out", type=Path, help="where the batch file is copied")
    parser.add_argument("--spacing", type=float, help="the lattice spacing, metres")
    parser.add_argument("--only", nargs="+", help="run these spots alone")
    parser.add_argument("--list", action="store_true", help="print the spots and exit")
    args = parser.parse_args(argv)
    try:
        spec = rb.load_spec(args.spec)
        if args.spacing is not None:
            spec = rb.with_spacing(spec, args.spacing)
        done = rb.setup(spec)
    except (TypeError, ValueError) as error:
        print(f"run_release_batch: refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    print(
        f"{len(done.spots.names)} spots ({int(done.spots.extra.sum())} extra), "
        f"{len(done.points.names)} points, {done.levels.size} levels, "
        f"spacing {spec.spacing} m"
    )
    if args.list:
        for name, extra in zip(done.spots.names, done.spots.extra, strict=True):
            print(f"{name}{'  extra' if extra else ''}")
        return EXIT_DONE
    if args.flows_from is None or args.work is None or args.out is None:
        parser.error("--flows-from, --work and --out are needed to run")
    space = rb.Workspace(args.work.expanduser())
    started = time.perf_counter()

    def progress(name: str) -> None:
        held = len(list(space.records.glob("*.h5")))
        print(
            f"{name}: record written ({held} of {len(done.spots.names)}, "
            f"{time.perf_counter() - started:.0f} s)",
            flush=True,
        )

    try:
        rb.run_batch(
            done, args.flows_from, space, after_record=progress, only=args.only
        )
        if args.only is None:
            rb.write_batch(done, space, args.out, commit(), args.flows_from)
            print(f"wrote {args.out}")
    except rb.BatchError as error:
        print(f"run_release_batch: {error}", file=sys.stderr)
        return EXIT_FAILED
    return EXIT_DONE


if __name__ == "__main__":
    raise SystemExit(main())

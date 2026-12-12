"""Prompt 112's gate: two prompt 110 spots timed on 320x120 under cuda, and the projection.

Usage, under WSL2 from the repository root, with the project's interpreter
against the installed ``_cfdcore`` (``results/builder110/py.sh``'s settings):

    python docs/reports/probe112/gate112.py time        # the two spots, alone on the device
    python docs/reports/probe112/gate112.py reproduce   # their readings against prompt 110's
    python docs/reports/probe112/gate112.py project     # the batch per spacing, and the choice

``time`` runs each spot of ``SPOTS`` as the batch runs it (``run_batch``,
``configs/decision/release_batch.yaml``), on the flow state of prompt 110's
runs, in a working directory on the Linux file system, one after the other.
Before each it lists the device's compute processes and holds the device busy
for a second (ADR-018 F, ``probe108.hold_busy``). Each ``scripts/run_scenario.py``
call is timed; a spot's wall time is its record's, from its first call to its
record in place. The kept run file and the record file are copied to
``results/builder112/gate/``.

``reproduce`` compares each spot's kept run file with prompt 110's run file of
the same release (``results/builder110/runs/``) over prompt 110's steps: the
step numbers, the times, every sensor's reading per class and per channel,
each bit for bit.

``project`` counts the spots of the lattice at each spacing of ``SPACINGS``,
projects the batch's wall time as the count times the two spots' mean, and as
the count times a spot run to the cap (the mean segment's time five times
over), assembles the two spots' records into a batch file to measure a spot's
bytes on disk, and chooses the finest spacing whose projected time fits
``BUDGET_HOURS``.

Every record goes to ``docs/reports/probe112/records/`` as JSON;
``tables112.py`` makes the tables from them.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe108"))

from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert

SPEC = ROOT / "configs" / "decision" / "release_batch.yaml"
FLOWS_FROM = ROOT / "results" / "builder108" / "runs" / "cuda" / "dust_320x120.h5"
PROMPT110_RUNS = ROOT / "results" / "builder110" / "runs"
SPOTS = ("dust_x380_y200", "dust_x510_y200")
SPACINGS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
BUDGET_HOURS = 10.0
WORK = Path.home() / "scratch112" / "gate"
COPIES = ROOT / "results" / "builder112" / "gate"
RECORDS = HERE / "records"
# The run file's sensor datasets compared with prompt 110's.
SENSOR_DATASETS = (
    "transport/sensors/steps",
    "transport/sensors/times",
    "transport/sensors/readings",
    "transport/sensors/channels",
)


def write(name: str, record: object) -> None:
    """One JSON record."""
    RECORDS.mkdir(parents=True, exist_ok=True)
    (RECORDS / name).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def device_users() -> list[str]:
    """The device's compute processes, as nvidia-smi lists them."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    except OSError as error:
        return [f"nvidia-smi: {error}"]
    return [line.strip() for line in out.splitlines() if line.strip()]


def environment() -> dict:
    """The software and the commit the timings ran on."""
    import _cfdcore

    return {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
        "cfdcore": _cfdcore.__file__,
        "commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip(),
    }


def time_spots() -> int:
    """Run and time the two spots, alone on the device; 0 when both ran."""
    import probe108

    spec = rb.load_spec(SPEC)
    done = rb.setup(spec)
    if WORK.exists():
        shutil.rmtree(WORK)
    space = rb.Workspace(WORK)
    COPIES.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in SPOTS:
        calls: list[dict] = []

        def timed(arguments: list[str], log: Path, calls: list[dict] = calls) -> int:
            started = time.perf_counter()
            status = rb.script_runner(arguments, log)
            calls.append(
                {
                    "restart": "--restart" in arguments,
                    "seconds": time.perf_counter() - started,
                    "exit": status,
                }
            )
            return status

        users = device_users()
        held = probe108.hold_busy()
        started = time.perf_counter()
        rb.run_batch(done, FLOWS_FROM, space, runner=timed, only=[name])
        wall = time.perf_counter() - started
        record = rb.read_spot(space.record(name), done.key)
        rows.append(
            {
                "name": name,
                "wall_seconds": wall,
                "calls": calls,
                "segments": list(record.segments),
                "run_end": record.run_end,
                "capped": record.capped,
                "frame_interval": record.frame_interval,
                "users_before": users,
                "held_seconds": held,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        )
        print(f"{name}: {wall:.1f} s, segments {record.segments}", flush=True)
        for path in space.kept.glob(name + "*"):
            shutil.copyfile(path, COPIES / path.name)
        shutil.copyfile(space.record(name), COPIES / f"{name}.record.h5")
    write("gate_times.json", {"spots": rows, "environment": environment()})
    return 0


def reproduce() -> int:
    """Each spot's readings against prompt 110's run file; 0 when every one is equal."""
    rows = []
    for name in SPOTS:
        ours = COPIES / f"{name}.h5"
        theirs = PROMPT110_RUNS / f"{name}.h5"
        with h5py.File(ours, "r") as a, h5py.File(theirs, "r") as b:
            last = int(b["transport/sensors/steps"][-1])
            keep = a["transport/sensors/steps"][()] <= last
            row = {"name": name, "prompt110_last_step": last, "datasets": {}}
            for key in SENSOR_DATASETS:
                mine = a[key][()][keep]
                other = b[key][()]
                equal = mine.shape == other.shape and np.array_equal(mine, other)
                row["datasets"][key] = {
                    "shape": list(other.shape),
                    "bitwise_equal": bool(equal),
                }
            row["steps_after"] = int((~keep).sum())
        rows.append(row)
    write("reproduction.json", {"spots": rows})
    equal = all(d["bitwise_equal"] for r in rows for d in r["datasets"].values())
    print("reproduced bit for bit" if equal else "NOT reproduced", flush=True)
    return 0 if equal else 1


def project() -> int:
    """The batch's projected time and size per spacing, and the spacing chosen."""
    timing = json.loads((RECORDS / "gate_times.json").read_text(encoding="utf-8"))
    spots = timing["spots"]
    mean_spot = float(np.mean([s["wall_seconds"] for s in spots]))
    segment_seconds = [c["seconds"] for s in spots for c in s["calls"]]
    mean_segment = float(np.mean(segment_seconds))
    spec = rb.load_spec(SPEC)
    cap_segments = len(rb.segment_ends(spec))
    capped_spot = mean_segment * cap_segments

    done = rb.setup(spec)
    pick = [done.spots.names.index(n) for n in SPOTS]
    two = rb.Spots(
        tuple(done.spots.names[i] for i in pick),
        done.spots.boxes[pick],
        done.spots.extra[pick],
    )
    subset = replace(done, spots=two)
    space = rb.Workspace(WORK)
    out = WORK / "two_spots.h5"
    rb.write_batch(subset, space, out, "gate")
    with h5py.File(out, "r") as handle:
        stored = {name: handle[name].id.get_storage_size() for name in handle}
    per_spot = sum(
        size
        for name, size in stored.items()
        if not name.startswith(("levels", "point_"))
    ) / len(SPOTS)
    shared = sum(
        size for name, size in stored.items() if name.startswith(("levels", "point_"))
    )
    rows = []
    for spacing in SPACINGS:
        count = len(rb.setup(rb.with_spacing(spec, spacing)).spots.names)
        rows.append(
            {
                "spacing": spacing,
                "spots": count,
                "hours_at_the_mean": count * mean_spot / 3600.0,
                "hours_all_capped": count * capped_spot / 3600.0,
                "record_megabytes": (shared + count * per_spot) / 1.0e6,
            }
        )
    fitting = [r for r in rows if r["hours_at_the_mean"] <= BUDGET_HOURS]
    chosen = min(fitting, key=lambda r: r["spacing"]) if fitting else None
    write(
        "projection.json",
        {
            "mean_spot_seconds": mean_spot,
            "mean_segment_seconds": mean_segment,
            "segments_to_the_cap": cap_segments,
            "capped_spot_seconds": capped_spot,
            "bytes_per_spot": per_spot,
            "bytes_shared": shared,
            "stored_bytes_two_spots": stored,
            "budget_hours": BUDGET_HOURS,
            "rows": rows,
            "chosen_spacing": None if chosen is None else chosen["spacing"],
        },
    )
    print(json.dumps(rows, indent=1))
    print("chosen spacing:", None if chosen is None else chosen["spacing"])
    return 0 if chosen is not None else 1


def main(argv: list[str]) -> int:
    """Run one stage."""
    stages = {"time": time_spots, "reproduce": reproduce, "project": project}
    if len(argv) != 1 or argv[0] not in stages:
        print(__doc__)
        return 2
    return stages[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

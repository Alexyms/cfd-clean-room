"""Prompt 112b's plants: each defect applied to a scratch copy, the two test files run.

    python docs/reports/probe112/plants112b.py --scratch DIR --out records/round1_plants.json

``DIR`` is an empty folder outside the checkout. The script archives HEAD into
one tree per plant (and one for the clean run), changes one line of one source
file in a tree, runs ``tests/test_decision_reference.py`` and
``tests/test_release_batch.py`` there, and records which tests failed. The
checkout is never touched, so a plant cannot be left behind in it.
"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FILES = ["tests/test_decision_reference.py", "tests/test_release_batch.py"]
# The classes added by prompt 112b: a plant must fail these and nothing else.
NEW_CLASSES = ("TestTheReferenceOnTheBatch", "TestTheRecordsTimeOrigin")
READER = "src/decision_reference.py"
BATCH = "src/release_batch.py"
FRAME = "0.0881057268722467"  # the 80x30 batch's frame interval, seconds

PLANTS = [
    {
        "id": "B1-i",
        "what": "run_end read from room_peak_time",
        "file": READER,
        "old": 'run_end=handle["spot_run_end"][()],',
        "new": 'run_end=handle["room_peak_time"][()],',
    },
    {
        "id": "B1-ii",
        "what": "peak_time read from peak",
        "file": READER,
        "old": 'peak_time=handle["peak_time"][()].astype(np.float64),',
        "new": 'peak_time=handle["peak"][()].astype(np.float64),',
    },
    {
        "id": "B1-iii",
        "what": "size_range returned in reverse order",
        "file": READER,
        "old": "size_range=(float(size_range[0]), float(size_range[1])),",
        "new": "size_range=(float(size_range[1]), float(size_range[0])),",
    },
    {
        "id": "B1-iv",
        "what": "first_reach not widened to float64",
        "file": READER,
        "old": 'first_reach=handle["first_reach"][()].astype(np.float64),',
        "new": 'first_reach=handle["first_reach"][()],',
    },
    {
        "id": "B1-v",
        "what": "room_peak and room_peak_time swapped",
        "file": READER,
        "old": 'room_peak=handle["room_peak"][()],\n'
        '            room_peak_time=handle["room_peak_time"][()],',
        "new": 'room_peak=handle["room_peak_time"][()],\n'
        '            room_peak_time=handle["room_peak"][()],',
    },
    {
        "id": "B2-i",
        "what": "the record's times not shifted by the release's start",
        "file": BATCH,
        "old": "return FrameSeries(times[after] - onset, readings, room)",
        "new": "return FrameSeries(times[after], readings, room)",
    },
    {
        "id": "B2-ii",
        "what": "the start replaced by the frame interval",
        "file": BATCH,
        "old": "return FrameSeries(times[after] - onset, readings, room)",
        "new": "return FrameSeries(times[after] - float(np.median(np.diff(times))), "
        "readings, room)",
    },
    {
        "id": "C-i",
        "what": "coverage's weights taken one spot off",
        "file": READER,
        "old": "return Coverage(float(weights[detected].sum() / weights.sum()), time, detected)",
        "new": "return Coverage(float(np.roll(weights, 1)[detected].sum() / weights.sum()), "
        "time, detected)",
    },
    {
        "id": "C-ii",
        "what": "coverage's detection time one 80x30 frame late",
        "file": READER,
        "old": "time = detection_times(records, sensors, floor, size).min(axis=1)",
        "new": f"time = detection_times(records, sensors, floor, size).min(axis=1) + {FRAME}",
    },
    {
        "id": "C-iii",
        "what": "coverage's time budget strict (< for <=)",
        "file": READER,
        "old": "        detected &= time <= budget\n    return Coverage(",
        "new": "        detected &= time < budget\n    return Coverage(",
    },
]


def make_tree(destination: Path) -> None:
    """Archive HEAD into ``destination``."""
    destination.mkdir(parents=True)
    archive = destination.parent / f"{destination.name}.tar"
    with archive.open("wb") as handle:
        subprocess.run(
            ["git", "--no-optional-locks", "archive", "HEAD"],
            cwd=ROOT,
            stdout=handle,
            check=True,
        )
    with tarfile.open(archive) as tar:
        tar.extractall(destination)
    archive.unlink()


def run_tests(tree: Path, label: str) -> dict:
    """Run the two test files in ``tree`` and return what failed."""
    junit = tree.parent / f"{label}.xml"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *FILES,
            "-q",
            "-p",
            "no:cacheprovider",
            "-W",
            "ignore",
            f"--junitxml={junit}",
        ],
        cwd=tree,
        env=env,
        capture_output=True,
        text=True,
    )
    cases = ET.parse(junit).getroot().iter("testcase")
    failed, total = [], 0
    for case in cases:
        total += 1
        if case.find("failure") is not None or case.find("error") is not None:
            failed.append(f"{case.get('classname').split('.')[-1]}::{case.get('name')}")
    return {
        "exit": process.returncode,
        "tests": total,
        "failed": sorted(failed),
        "new_failed": sorted(f for f in failed if f.startswith(NEW_CLASSES)),
        "others_failed": sorted(f for f in failed if not f.startswith(NEW_CLASSES)),
    }


def one(args: tuple[dict | None, Path]) -> dict:
    """Apply a plant (None for the clean run) to its tree, run, and record."""
    plant, tree = args
    record = dict(plant or {"id": "clean", "what": "no plant"})
    if plant:
        target = tree / plant["file"]
        text = target.read_text(encoding="utf-8")
        assert text.count(plant["old"]) == 1, plant["id"]
        target.write_text(
            text.replace(plant["old"], plant["new"]), encoding="utf-8", newline="\n"
        )
    record.update(run_tests(tree, record["id"]))
    return record


def main() -> int:
    """Make the trees, run every plant at once, write the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.scratch.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(
        ["git", "--no-optional-locks", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    jobs = [(None, arguments.scratch / "clean")] + [
        (plant, arguments.scratch / plant["id"]) for plant in PLANTS
    ]
    for _, tree in jobs:
        make_tree(tree)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(one, jobs))
    document = {"commit": head, "files": FILES, "runs": results}
    arguments.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    for row in results:
        print(
            row["id"],
            row["tests"],
            "failed",
            len(row["failed"]),
            "new",
            len(row["new_failed"]),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

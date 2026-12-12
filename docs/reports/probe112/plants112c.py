"""Prompt 112c's plants: each defect applied to a scratch copy, the two test files run.

    python docs/reports/probe112/plants112c.py --scratch DIR --out records/round2_plants.json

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
# The test added by prompt 112c: each of P1 to P6 must fail it.
NEW_TEST = "TestCleanTime::test_the_two_ends_of_the_ladder"
READER = "src/decision_reference.py"
WORKERS = 3  # at most three pytest processes at a time (.claude/commands/cfd-test.md)

PLANTS = [
    {
        "id": "P1",
        "what": "below the top rung, the peak's time replaced by the run's end",
        "line": 593,
        "file": READER,
        "old": "            upper_above, records.room_last_above[:, k + 1], records.room_peak_time",
        "new": "            upper_above, records.room_last_above[:, k + 1], records.run_end",
    },
    {
        "id": "P2",
        "what": "at the top rung, the peak's time replaced by the run's end",
        "line": 596,
        "file": READER,
        "old": "        high, a_high = records.room_peak, records.room_peak_time",
        "new": "        high, a_high = records.room_peak, records.run_end",
    },
    {
        "id": "P3",
        "what": "the peak never closes the bracket below the top rung",
        "line": 591,
        "file": READER,
        "old": "        high = np.where(upper_above, levels[k + 1], records.room_peak)",
        "new": "        high = levels[k + 1]",
    },
    {
        "id": "P4",
        "what": "a never-reached level not set to zero",
        "line": 600,
        "file": READER,
        "old": "    clean = np.where(above, last, 0.0)",
        "new": "    clean = last",
    },
    {
        "id": "P5",
        "what": "a never-reached level clean at the run's end",
        "line": 600,
        "file": READER,
        "old": "    clean = np.where(above, last, 0.0)",
        "new": "    clean = np.where(above, last, records.run_end)",
    },
    {
        "id": "P6",
        "what": "clean_times clamps below the lowest rung instead of refusing",
        "line": 587,
        "file": READER,
        "old": "    k = _bracket(levels, level)\n    a_low",
        "new": '    k = max(int(np.searchsorted(levels, level, side="right")) - 1, 0)\n'
        "    a_low",
    },
    {
        "id": "P7",
        "what": "the shared guard below the lowest rung removed",
        "line": 149,
        "file": READER,
        "old": "    if level < levels[0]:",
        "new": "    if False:",
    },
    {
        "id": "P8",
        "what": "the asked level for the upper rung in the bracket (builder's own)",
        "line": 591,
        "file": READER,
        "old": "        high = np.where(upper_above, levels[k + 1], records.room_peak)",
        "new": "        high = np.where(upper_above, level, records.room_peak)",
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
    failed, total, message = [], 0, None
    for case in cases:
        total += 1
        bad = case.find("failure")
        bad = case.find("error") if bad is None else bad
        if bad is None:
            continue
        name = f"{case.get('classname').split('.')[-1]}::{case.get('name')}"
        failed.append(name)
        if name == NEW_TEST:
            # The first line of pytest's message names the case that failed.
            message = (bad.get("message") or "").splitlines()[0]
    return {
        "exit": process.returncode,
        "tests": total,
        "failed": sorted(failed),
        "new_failed": NEW_TEST in failed,
        "new_message": message,
        "others_failed": sorted(f for f in failed if f != NEW_TEST),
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
    """Make the trees, run the plants three at a time, write the record."""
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
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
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
            row["new_failed"],
            row["new_message"],
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

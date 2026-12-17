"""Prompt 116b's plants: each defect applied to a scratch copy, four test files run.

    python docs/reports/probe116/plants116b.py --scratch DIR --out records/round2_plants.json

``DIR`` is an empty folder outside the checkout. The script archives HEAD into
one tree per plant (and one for the clean run), changes one line of
``src/config.py`` in a tree, runs the four files below there, and records which
tests failed. The checkout is never touched, so a plant cannot be left behind
in it.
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
FILES = [
    "tests/test_config.py",
    "tests/test_fixed_flow_outlet.py",
    "tests/test_boundary_registry.py",
    "tests/test_scenarios.py",
]
SOURCE = "src/config.py"
# The test added by prompt 116b and its four cases (labels, in the order of the prompt).
NEW_TEST = "TestBalanceWithComponentInlets::test_a_closed_box_balances_to_one_part_in_a_billion"
CASES = [
    "inside-outflow-above",
    "inside-outflow-below",
    "outside-outflow-above",
    "outside-outflow-below",
]
OUTSIDE = ["outside-outflow-above", "outside-outflow-below"]
INSIDE = ["inside-outflow-above", "inside-outflow-below"]
WORKERS = 3  # at most three pytest processes at a time (.claude/commands/cfd-test.md)

CONSTANT = "\nBALANCE_TOLERANCE = 1.0e-9\n"
CLOSED_BOX_LINE = "            if abs(inflow - outflow) > BALANCE_TOLERANCE * max(abs(inflow), outflow):\n"
RECIRCULATION_LINE = (
    "        if abs(returned - drawn) > BALANCE_TOLERANCE * max(returned, drawn):\n"
)

PLANTS = [
    {
        "id": "P1",
        "what": "the tolerance 1.0e-9 replaced by 1.0e-2 (the tester's plant)",
        "line": 905,
        "old": CONSTANT,
        "new": "\nBALANCE_TOLERANCE = 1.0e-2\n",
        "must_fail": OUTSIDE,
    },
    {
        "id": "P2",
        "what": "the tolerance 1.0e-9 replaced by 1.0e-12 (tightened to the mesh's)",
        "line": 905,
        "old": CONSTANT,
        "new": "\nBALANCE_TOLERANCE = 1.0e-12\n",
        "must_fail": INSIDE,
    },
    {
        "id": "P3",
        "what": "the tolerance 1.0e-9 replaced by 1.0e-8 (ten times too loose)",
        "line": 905,
        "old": CONSTANT,
        "new": "\nBALANCE_TOLERANCE = 1.0e-8\n",
        "must_fail": OUTSIDE,
    },
    {
        "id": "P4",
        "what": "the tolerance 1.0e-9 replaced by 5.0e-10 (half the stated value)",
        "line": 905,
        "old": CONSTANT,
        "new": "\nBALANCE_TOLERANCE = 5.0e-10\n",
        "must_fail": INSIDE,
    },
    {
        "id": "P5",
        "what": "the closed-box check reads 1.0e-2 in its own line only",
        "line": 2400,
        "old": CLOSED_BOX_LINE,
        "new": CLOSED_BOX_LINE.replace("BALANCE_TOLERANCE", "1.0e-2"),
        "must_fail": OUTSIDE,
    },
    {
        "id": "P6",
        "what": "the closed-box check drops the absolute value of inflow minus outflow",
        "line": 2400,
        "old": CLOSED_BOX_LINE,
        "new": CLOSED_BOX_LINE.replace("abs(inflow - outflow)", "(inflow - outflow)"),
        "must_fail": ["outside-outflow-above"],
    },
    {
        "id": "P7",
        "what": "the recirculation check reads 1.0e-2 in its own line only (expected to survive)",
        "line": 2272,
        "old": RECIRCULATION_LINE,
        "new": RECIRCULATION_LINE.replace("BALANCE_TOLERANCE", "1.0e-2"),
        "must_fail": [],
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
        tar.extractall(destination, filter="data")
    archive.unlink()


def run_tests(tree: Path, label: str) -> dict:
    """Run the four files in ``tree`` and return what failed."""
    junit = tree.parent / f"{label}.xml"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *FILES,
            "-q",
            "--tb=no",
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
    failed, total, seen = [], 0, {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        total += 1
        name = f"{case.get('classname').split('.')[-1]}::{case.get('name')}"
        bad = case.find("failure")
        bad = case.find("error") if bad is None else bad
        if name.startswith(NEW_TEST + "["):
            label_of_case = name[len(NEW_TEST) + 1 : -1]
            seen[label_of_case] = None if bad is None else (bad.get("message") or "")
        if bad is not None:
            failed.append(name)
    new_failed = sorted(k for k, v in seen.items() if v is not None)
    return {
        "exit": process.returncode,
        "tests": total,
        "new_cases_run": sorted(seen),
        "new_failed": new_failed,
        "new_messages": {k: v.splitlines()[0] for k, v in seen.items() if v},
        "others_failed": sorted(f for f in failed if not f.startswith(NEW_TEST + "[")),
    }


def one(args: tuple[dict | None, Path]) -> dict:
    """Apply a plant (None for the clean run) to its tree, run, and record."""
    plant, tree = args
    record = dict(plant or {"id": "clean", "what": "no plant", "must_fail": []})
    if plant:
        target = tree / SOURCE
        text = target.read_text(encoding="utf-8")
        assert text.count(plant["old"]) == 1, plant["id"]
        # The plant's text sits on the line the record names.
        head = text[: text.index(plant["old"])]
        first = head.count("\n") + 1 + (1 if plant["old"].startswith("\n") else 0)
        assert first == plant["line"], (plant["id"], first)
        target.write_text(
            text.replace(plant["old"], plant["new"]), encoding="utf-8", newline="\n"
        )
    record.pop("old", None)
    record.pop("new", None)
    record.update(run_tests(tree, record["id"]))
    record["expected_met"] = sorted(record["new_failed"]) == sorted(record["must_fail"])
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
    document = {
        "commit": head,
        "files": FILES,
        "new_test": NEW_TEST,
        "cases": CASES,
        "runs": results,
    }
    arguments.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    for row in results:
        print(
            row["id"],
            row["tests"],
            "new failed",
            row["new_failed"],
            "expected met",
            row["expected_met"],
            "others",
            len(row["others_failed"]),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

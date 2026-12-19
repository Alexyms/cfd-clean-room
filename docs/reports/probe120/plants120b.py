"""Prompt 120b's planted defects in ``results_for``, run against tests/test_sysml_tool.py.

Run from the repository root with the project's interpreter:

    python docs/reports/probe120/plants120b.py [--work DIR] [--head REF]

Each run is a ``git archive`` copy outside the checkout (under ``--work``,
default the system's temporary folder), with at most one line of
``results_for`` in ``scripts/sysml_tool.py`` replaced. ``tests/test_sysml_tool.py``
runs in each copy with its JUnit file written beside it, at most three
pytest processes at a time, and the outcome of every test is read from that
file. The record ``records/plants120b.json`` lists, for each run, the line
planted, the new test's outcome and every test that failed.

Runs: ``clean`` (the head), ``before`` (3b2425f's ``results_for`` with the
head's test file, the test shown failing before the fix) and the plants
P1 to P5 (P1 and P2 named by the prompt, P3 to P5 the builder's own).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[3]
RECORD = Path(__file__).with_name("records") / "plants120b.json"
BEFORE = "3b2425f"
TOOL = "scripts/sysml_tool.py"
TESTS = "tests/test_sysml_tool.py"
NEW_TEST = "tests.test_sysml_tool.TestAParameterNamed::test_an_id_is_a_whole_part_of_a_joined_id"
WORKERS = 3


@dataclass(frozen=True)
class Plant:
    """One run: a copy of ``ref``, with ``old`` replaced by ``new`` in the tool."""

    name: str
    what: str
    old: str = ""
    new: str = ""
    ref: str = ""
    must_fail: bool = True


PLANTS = (
    Plant("clean", "the head as committed", must_fail=False),
    Plant(
        "before",
        f"{BEFORE}'s results_for with the head's test file: the test before the fix",
        ref=BEFORE,
    ),
    Plant(
        "P1",
        "the exact match restored: a result kept when its id ends in the label",
        "        return [r for r in results if covered(r)]",
        "        return [r for r in results if r.node == node or "
        '(r.node.startswith(base + "::") and r.node.endswith(f"[{parameter}]"))]',
    ),
    Plant(
        "P2",
        "the label matched as a substring of the id (test 120's T4)",
        '            parts = joined.split("-")',
        "            return parameter in joined",
    ),
    Plant(
        "P3",
        "only the id's first part read: the label second, [budget-trial], dropped",
        '            parts = joined.split("-")',
        '            parts = joined.split("-")[:width]',
    ),
    Plant(
        "P4",
        "only tests under the name: a named test's own joined ids dropped",
        '            if owner != base and not owner.startswith(base + "::"):',
        '            if not owner.startswith(base + "::"):',
    ),
    Plant(
        "P5",
        "a label holding a '-' read as one part, never matched",
        '        label = parameter.split("-")',
        "        label = [parameter]",
    ),
)


def head() -> str:
    """The checkout's commit, in full."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout.strip()


def archive(ref: str, into: Path) -> None:
    """Unpack ``git archive ref`` into ``into``."""
    data = subprocess.run(
        ["git", "archive", "--format=tar", ref],
        capture_output=True,
        check=True,
        cwd=ROOT,
    ).stdout
    with tarfile.open(fileobj=BytesIO(data)) as tar:
        tar.extractall(into, filter="data")


def show(ref: str, path: str) -> bytes:
    """A file's bytes at ``ref``."""
    return subprocess.run(
        ["git", "show", f"{ref}:{path}"], capture_output=True, check=True, cwd=ROOT
    ).stdout


def prepare(plant: Plant, commit: str, work: Path) -> Path:
    """The plant's tree: the head (or ``plant.ref``) with its one line replaced."""
    tree = work / plant.name
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    if plant.ref:
        archive(plant.ref, tree)
        (tree / TESTS).write_bytes(show(commit, TESTS))
    else:
        archive(commit, tree)
    if plant.old:
        path = tree / TOOL
        text = path.read_bytes().decode("utf-8")
        # A miss is refused: a plant that replaces nothing would pass as caught.
        if text.count(plant.old) != 1:
            raise SystemExit(
                f"{plant.name}: the planted line occurs {text.count(plant.old)} times"
            )
        path.write_bytes(text.replace(plant.old, plant.new).encode("utf-8"))
    return tree


def run(plant: Plant, tree: Path) -> dict[str, object]:
    """Run the test file in ``tree`` and read every test's outcome from its JUnit file."""
    junit = tree / "results120b.xml"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            TESTS,
            "-q",
            "-p",
            "no:cacheprovider",
            f"--junitxml={junit}",
        ],
        capture_output=True,
        text=True,
        cwd=tree,
        env=env,
    )
    outcomes: dict[str, str] = {}
    if junit.is_file():
        for case in ElementTree.parse(junit).getroot().iter("testcase"):
            node = f"{case.get('classname')}::{case.get('name')}"
            tags = {child.tag for child in case}
            outcomes[node] = (
                "failed"
                if tags & {"failure", "error"}
                else "skipped"
                if "skipped" in tags
                else "passed"
            )
    failed = sorted(n for n, o in outcomes.items() if o == "failed")
    new = outcomes.get(NEW_TEST, "absent")
    caught = new == "failed"
    return {
        "name": plant.name,
        "what": plant.what,
        "ref": plant.ref or "head",
        "old": plant.old,
        "new": plant.new,
        "exit": done.returncode,
        "junit": junit.is_file(),
        "tests": len(outcomes),
        "passed": sum(o == "passed" for o in outcomes.values()),
        "failed": len(failed),
        "skipped": sum(o == "skipped" for o in outcomes.values()),
        "new_test": new,
        "verdict": (
            ("caught" if caught else "survived")
            if plant.must_fail
            else ("clean" if not failed and done.returncode == 0 else "not clean")
        ),
        "other_failed": [n for n in failed if n != NEW_TEST],
    }


def main() -> None:
    """Prepare every tree, run them three at a time, and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--work", type=Path, default=Path(tempfile.gettempdir()) / "plants120b"
    )
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args()
    commit = subprocess.run(
        ["git", "rev-parse", args.head],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout.strip()
    work = args.work.resolve()
    if work == ROOT or ROOT in work.parents:
        raise SystemExit("the work folder must lie outside the checkout")
    trees = [(plant, prepare(plant, commit, work)) for plant in PLANTS]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        runs = list(pool.map(lambda pair: run(*pair), trees))
    for entry in runs:
        print(
            f"{entry['name']}: {entry['verdict']}, new test {entry['new_test']}, "
            f"{entry['failed']} failed, others {entry['other_failed']}"
        )
    RECORD.parent.mkdir(exist_ok=True)
    RECORD.write_text(
        json.dumps(
            {"head": commit, "before": BEFORE, "file": TESTS, "runs": runs}, indent=1
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

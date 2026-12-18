"""Prompt 117b's plants: each defect applied to a scratch copy of HEAD, its tests run.

    python docs/reports/probe117/plants117b.py --scratch DIR \
        --out docs/reports/probe117/records/plants_copy.json

``DIR`` is an empty folder outside the checkout. The script archives HEAD into
one tree per plant and one clean tree, changes one line of
``src/time_integration.py`` in a plant's tree, runs the four test files that
run ``flows_from`` there, and records which tests failed. The checkout is
never touched. A plant names the new test as "must fail" or not; the record
says whether the new test's result is what the plant was expected to give, and
lists every other test that failed beside it. It also records how many flow
states the kept file of the new test's fixture holds, which says whether the
wrong-key plant (X4) can differ from the head on that fixture at all.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import plants117 as base

replaced = base.replaced
TIME = "src/time_integration.py"
FILES = [
    "tests/test_time_integration.py",
    "tests/test_run_scenario_resume.py",
    "tests/test_compare_runs.py",
    "tests/test_io_manager.py",
]
NEW_TEST = (
    "tests/test_time_integration.py::TestConvergenceOnRecord::"
    "test_a_kept_state_is_copied_with_its_convergence_record"
)

READ_LINE = "        record = source.read_flow_state(key)\n"
RECORD_LINE = "                convergence=record.convergence,\n"
REPLACE = '__import__("dataclasses").replace'


def on_record(expression: str) -> str:
    """The copy's ``convergence=`` argument line with ``expression`` in place."""
    return f"                convergence={expression},\n"


PLANTS = [
    replaced(
        "X1",
        "F1",
        TIME,
        955,
        "the copy is written with no convergence record (test 117's X10)",
        RECORD_LINE,
        on_record("None"),
        FILES,
        [NEW_TEST],
    ),
    replaced(
        "X2",
        "F1",
        TIME,
        955,
        "the copy keeps its record but the rule's readings are emptied",
        RECORD_LINE,
        on_record(
            f"({REPLACE}(record.convergence, readings={{}}) "
            "if record.convergence is not None else None)"
        ),
        FILES,
        [NEW_TEST],
    ),
    replaced(
        "X3",
        "F1",
        TIME,
        955,
        "the copy's residual series is written reversed",
        RECORD_LINE,
        on_record(
            f"{REPLACE}(record.convergence, "
            "residual_history=record.convergence.residual_history[::-1])"
        ),
        FILES,
        [NEW_TEST],
    ),
    replaced(
        "X4",
        "F1",
        TIME,
        947,
        "the copy takes the record of the first key the source holds",
        READ_LINE,
        READ_LINE
        + f"        record = {REPLACE}(record, convergence=source.read_flow_state("
        "source.flow_fingerprints()[0]).convergence)\n",
        FILES,
        [],
    ),
    replaced(
        "X5",
        "F1",
        TIME,
        955,
        "the copy's residual series is narrowed to float32 on the way",
        RECORD_LINE,
        on_record(
            f"{REPLACE}(record.convergence, residual_history=tuple("
            '[float(__import__("numpy").float32(v)) '
            "for v in record.convergence.residual_history]))"
        ),
        FILES,
        [NEW_TEST],
    ),
    replaced(
        "X6",
        "F1",
        TIME,
        955,
        "the copy's rule version is dropped",
        RECORD_LINE,
        on_record(f"{REPLACE}(record.convergence, rule_version=None)"),
        FILES,
        [NEW_TEST],
    ),
]


def kept_keys(tree: Path) -> int:
    """How many flow states the new test's source file holds, read in ``tree``."""
    code = (
        "import sys, tempfile; from pathlib import Path; "
        "sys.path.insert(0, '.'); "
        "from src.config import SimConfig; from src.io_manager import RunFile; "
        "from tests.test_time_integration import PROVENANCE, held_clean_out, run; "
        "folder = Path(tempfile.mkdtemp(dir=sys.argv[1])); "
        "record = run(SimConfig.from_dict(held_clean_out(checkpoint_interval=500)), "
        "folder / 'run.h5', provenance=PROVENANCE); "
        "print(len(RunFile(record.path).flow_fingerprints()))"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", code, str(tree.parent)],
        cwd=tree,
        capture_output=True,
        text=True,
        check=True,
    )
    return int(done.stdout.strip().splitlines()[-1])


def one(job: tuple[dict, Path]) -> dict:
    """Apply a plant (none for a clean run) to its tree, run its tests, record."""
    plant, tree = job
    record = dict(plant)
    if plant.get("old"):
        target = tree / plant["file"]
        text = target.read_text(encoding="utf-8")
        assert text.count(plant["old"]) == 1, plant["id"]
        head = text[: text.index(plant["old"])]
        assert head.count("\n") + 1 == plant["line"], (
            plant["id"],
            head.count("\n") + 1,
        )
        target.write_text(
            text.replace(plant["old"], plant["new"]), encoding="utf-8", newline="\n"
        )
    record.pop("old", None)
    record.pop("new", None)
    record["extra"] = []
    record.update(base.run_tests(tree, record["id"], plant["tests"]))
    new_failed = NEW_TEST in record["failed_watched"]
    record["met"] = new_failed == bool(plant["must_fail"])
    return record


def main() -> int:
    """Make the trees, run the plants three at a time, write the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.scratch.mkdir(parents=True, exist_ok=True)
    base.WATCHED = (NEW_TEST,)
    head = subprocess.run(
        ["git", "--no-optional-locks", "rev-parse", "--short", "HEAD"],
        cwd=base.ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    clean = {
        "id": "clean",
        "item": "-",
        "file": "-",
        "line": "-",
        "what": "no plant",
        "tests": FILES,
        "must_fail": [],
    }
    jobs = [(p, arguments.scratch / p["id"]) for p in [clean, *PLANTS]]
    for _, tree in jobs:
        base.make_tree(tree)
    with ThreadPoolExecutor(max_workers=base.WORKERS) as pool:
        results = list(pool.map(one, jobs))
    keys = kept_keys(jobs[0][1])
    document = {
        "commit": head,
        "kept_file_flow_states": keys,
        "new_test": NEW_TEST,
        "runs": results,
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    for row in results:
        print(
            row["id"],
            row["tests"],
            "new test failed",
            NEW_TEST in row["failed_watched"],
            "met",
            row["met"],
            "others",
            len(row["others_failed"]),
        )
    print("flow states in the kept file:", keys)
    return 0


if __name__ == "__main__":
    sys.exit(main())

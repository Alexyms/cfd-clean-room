"""Prompt 118's preamble plants: each defect applied to a scratch copy of HEAD, its tests run.

    python docs/reports/probe118/plants118.py --scratch DIR --group a-reference \
        --out docs/reports/probe118/records/plants_a_reference.json
    python docs/reports/probe118/plants118.py --scratch DIR --group a-core --make
    (under WSL2, in the same folder) python docs/reports/probe118/plants118.py \
        --scratch DIR --group a-core --run --head HASH \
        --out docs/reports/probe118/records/plants_a_core.json

``DIR`` is an empty folder outside the checkout. The script archives HEAD into
one tree per plant and one clean tree per test file, changes one line of one
file in a plant's tree, runs the plant's test files there and records which
tests failed (``docs/reports/probe117/plants117.py``'s helpers). The checkout is
never touched. A plant names the tests it must fail; the record says whether
the watched tests that failed are exactly those, and lists every other test
that failed beside them.

The core's group needs the compiled core, which is built under WSL2 and read
from the Linux environment, while ``git archive`` runs on Windows: ``--make``
makes its trees on Windows, and ``--run`` runs them under WSL2 with
``CFD_CORE_REQUIRED=1``, so that a core that cannot be imported is an error,
not a skip.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "probe117"))

import plants117 as base

replaced = base.replaced
SOLVER = "src/solver_staggered.py"
IO = "src/io_manager.py"
COMPARE = "scripts/compare_runs.py"
WORKFLOW = ".github/workflows/ci.yml"
TIME_TESTS = "tests/test_time_integration.py"
COMPARE_TESTS = "tests/test_compare_runs.py"
CI_TESTS = "tests/test_ci_workflow.py"

ON_RECORD = f"{TIME_TESTS}::TestConvergenceOnRecord"
ON_THE_CORE = f"{TIME_TESTS}::TestConvergenceOnRecordOnTheCore"
REFERENCE_VSTEP = f"{ON_RECORD}::test_a_velocity_step_solves_record_is_its_own"
CORE_VSTEP = f"{ON_THE_CORE}::test_the_cpu_cores_velocity_step_record_is_its_own"
CORE_DUST = f"{ON_THE_CORE}::test_the_cpu_cores_record_is_its_own"
NOT_COMPARED = (
    f"{COMPARE_TESTS}::test_the_report_says_the_convergence_record_is_not_compared"
)
PARITY_NAMED = f"{CI_TESTS}::test_the_core_job_names_every_parity_module"
WATCHED = (
    REFERENCE_VSTEP,
    CORE_VSTEP,
    CORE_DUST,
    NOT_COMPARED,
    PARITY_NAMED,
)

WRITE_LINE = (
    "        values = np.asarray(getattr(convergence, name), dtype=np.float64)\n"
)
READING_LINE = (
    '                readings["residual"] = checkpoint.residual_history[-1]\n'
)


def preamble_a(tests: list[str], must: list[str]) -> list[dict]:
    """Item a's plants, each watched by ``must`` in ``tests``."""
    return [
        replaced(
            "A1",
            "a",
            IO,
            2460,
            "the residual series written one entry short (the prompt's plant)",
            WRITE_LINE,
            WRITE_LINE.rstrip("\n")
            + '[: -1 if name == "residual_history" else None]\n',
            tests,
            must,
        ),
        replaced(
            "A2",
            "a",
            SOLVER,
            1438,
            "the velocity_step reading takes the first residual (test 117's V7)",
            READING_LINE,
            READING_LINE.replace("[-1]", "[0]"),
            tests,
            must,
        ),
        replaced(
            "A3",
            "a",
            SOLVER,
            1438,
            "the velocity_step reading left out of the record",
            READING_LINE,
            "                pass\n",
            tests,
            must,
        ),
    ]


GROUPS = {
    "a-reference": preamble_a([ON_RECORD], [REFERENCE_VSTEP]),
    # The core's two record tests share the writer and the solver's record with
    # the reference: A1 fails both, A2 and A3 the velocity_step one alone.
    "a-core": [
        {**plant, "id": f"{plant['id']}-core", "tests": [ON_THE_CORE], "must_fail": m}
        for plant, m in zip(
            preamble_a([ON_THE_CORE], []),
            ([CORE_DUST, CORE_VSTEP], [CORE_VSTEP], [CORE_VSTEP]),
            strict=True,
        )
    ],
    "b": [
        replaced(
            "B1",
            "b",
            WORKFLOW,
            213,
            "the core job no longer names tests/test_time_integration.py",
            "            tests/test_core_cuda_flow.py \\\n"
            "            tests/test_time_integration.py\n",
            "            tests/test_core_cuda_flow.py\n",
            [CI_TESTS],
            [PARITY_NAMED],
        ),
    ],
    "c": [
        replaced(
            "C1",
            "c",
            COMPARE,
            1818,
            "the report's statement that the convergence record is not compared dropped",
            "    lines.append(NOT_COMPARED)\n",
            "",
            [COMPARE_TESTS],
            [NOT_COMPARED],
        ),
    ],
}


def run_one(job: tuple[dict, Path]) -> dict:
    """``plants117.one`` on a tree made already, the plant applied or not."""
    plant, tree = job
    record = dict(plant)
    record.pop("old", None)
    record.pop("new", None)
    record["extra"] = []
    record.update(base.run_tests(tree, record["id"], plant["tests"]))
    record["met"] = record["failed_watched"] == sorted(record["must_fail"])
    return record


def apply(plant: dict, tree: Path) -> None:
    """Change the plant's one line in ``tree``, checking the line's number."""
    if not plant.get("old"):
        return
    target = tree / plant["file"]
    text = target.read_text(encoding="utf-8")
    assert text.count(plant["old"]) == 1, plant["id"]
    head = text[: text.index(plant["old"])]
    assert head.count("\n") + 1 == plant["line"], (plant["id"], head.count("\n") + 1)
    target.write_text(
        text.replace(plant["old"], plant["new"]), encoding="utf-8", newline="\n"
    )


def main() -> int:
    """Make the trees and run them, or one of the two, and write the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--group", choices=sorted(GROUPS), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--make", action="store_true", help="make the trees only")
    parser.add_argument("--run", action="store_true", help="run trees made already")
    parser.add_argument("--head", help="the commit the trees were made from (--run)")
    arguments = parser.parse_args()
    base.WATCHED = WATCHED
    plants = GROUPS[arguments.group]
    files = sorted({f for p in plants for f in p["tests"]})
    clean = [
        {
            "id": f"clean-{Path(f.split('::')[0]).stem}",
            "item": "-",
            "file": "-",
            "line": "-",
            "what": "no plant",
            "tests": [f],
            "must_fail": [],
        }
        for f in files
    ]
    jobs = [(p, arguments.scratch / arguments.group / p["id"]) for p in clean + plants]
    if not arguments.run:
        head = subprocess.run(
            ["git", "--no-optional-locks", "rev-parse", "--short", "HEAD"],
            cwd=base.ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        for plant, tree in jobs:
            base.make_tree(tree)
            apply(plant, tree)
        (arguments.scratch / arguments.group / "HEAD").write_text(head + "\n")
        if arguments.make:
            print("made", len(jobs), "trees at", head)
            return 0
    else:
        head = arguments.head or (
            (arguments.scratch / arguments.group / "HEAD").read_text().strip()
        )
    if arguments.group == "a-core":
        os.environ["CFD_CORE_REQUIRED"] = "1"
    with ThreadPoolExecutor(max_workers=base.WORKERS) as pool:
        results = list(pool.map(run_one, jobs))
    document = {"commit": head, "group": arguments.group, "runs": results}
    assert arguments.out is not None, "--out is needed to write the record"
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    for row in results:
        print(
            row["id"],
            row["tests"],
            "watched failed",
            row["failed_watched"],
            "met",
            row["met"],
            "others",
            len(row["others_failed"]),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

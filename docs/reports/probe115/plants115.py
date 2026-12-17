"""Prompt 115's preamble tests, each against a plant in the path it guards.

    python docs/reports/probe115/plants115.py SCRATCH [--only ID,ID] [--jobs 3]

Each run is a ``git archive`` copy of HEAD under SCRATCH, outside the
checkout, with one text replaced in one file, and the tests that guard it run
there with Node required, on the 80x30 trial the tests build. ``head`` is
HEAD with no change, the control. Each run's outcome per test is read from
its JUnit file; a plant is caught when a test it names fails, and the control
passes them all. The record is ``records/plants115.json``; ``tables115.py``
makes its table. The logical layer's checks carry their plants inside
``tests/test_sysml_tool.py`` (``TestLogicalLayer``, ``TestTheClassification``
and, under the kernel, ``test_the_logical_layers_plants_are_each_found``).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PAGE = "site/decision_tools/page.js"
CONVERTER = "scripts/page_data.py"
REFERENCE = "src/decision_reference.py"
PAGE_TESTS = "tests/test_decision_page.py"
REFERENCE_TESTS = "tests/test_decision_reference.py"
BOUND_TESTS = (
    "test_the_converter_reads_the_bound_from_its_configuration "
    "or test_the_page_states_the_bound_it_was_given"
)

# (id, item, what, file, old, new, test file, -k selector)
PLANTS = [
    (
        "a-old-default",
        "a",
        "the default before the rule restored: every point that is no configured sensor",
        REFERENCE,
        "        candidates = np.nonzero(records.point_usable)[0]",
        "        candidates = np.nonzero(~records.point_configured)[0]",
        REFERENCE_TESTS,
        "TestTheCandidateRule and not plant",
    ),
    (
        "a-silent-fallback",
        "a",
        "records with no rule fall back to the old default instead of refusing",
        REFERENCE,
        "        if records.point_usable is None:\n            raise ValueError(",
        "        if records.point_usable is None:\n            records = replace(records, point_usable=~records.point_configured)\n        if False:\n            raise ValueError(",
        REFERENCE_TESTS,
        "TestTheCandidateRule and not plant",
    ),
    (
        "a-bound-fixed",
        "a",
        "the rule at a fixed 0.5 m, page.yaml's bound not read",
        REFERENCE,
        "    usable[usable_candidates(records, stand_only, lowest_stand(page))] = True",
        "    usable[usable_candidates(records, stand_only, 0.5)] = True",
        REFERENCE_TESTS,
        "TestTheCandidateRule and not plant",
    ),
    (
        "b-converter-fixed",
        "b",
        "the converter's bound hard-coded at 0.5",
        CONVERTER,
        "        lowest_stand=dr.lowest_stand(path),",
        "        lowest_stand=0.5,",
        PAGE_TESTS,
        BOUND_TESTS,
    ),
    (
        "b-page-fixed",
        "b",
        "the page's candidates row hard-coded at 0.5 m",
        PAGE,
        "          `${R.meta.thinning.lowest_stand} m up: the ${R.meta.thinning.low_stands} stand points ` +",
        "          `0.5 m up: the ${R.meta.thinning.low_stands} stand points ` +",
        PAGE_TESTS,
        BOUND_TESTS,
    ),
]


def tree_of(scratch: Path, name: str) -> Path:
    tree = scratch / name
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    archive = scratch / f"{name}.tar"
    subprocess.run(
        ["git", "archive", "--format=tar", "-o", str(archive), "HEAD"],
        cwd=ROOT,
        check=True,
    )
    with tarfile.open(archive) as handle:
        handle.extractall(tree, filter="data")
    archive.unlink()
    return tree


def outcomes(junit: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        name = f"{case.get('classname')}::{case.get('name')}"
        if case.find("failure") is not None or case.find("error") is not None:
            found[name] = "failed"
        elif case.find("skipped") is not None:
            found[name] = "skipped"
        else:
            found[name] = "passed"
    return found


def run(scratch: Path, plant: tuple) -> dict:
    ident, item, what, path, old, new, tests, selector = plant
    tree = tree_of(scratch, ident)
    if path is not None:
        target = tree / path
        text = target.read_text(encoding="utf-8")
        assert text.count(old) == 1, (ident, text.count(old))
        target.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    junit = scratch / f"{ident}.xml"
    env = dict(
        os.environ,
        CFD_REQUIRE_NODE="1",
        CFD_DECISION_RECORDS=str(ROOT / "results" / "decision" / "release_records.h5"),
    )
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            tests,
            "-q",
            "-p",
            "no:cacheprovider",
            "-k",
            selector,
            f"--junitxml={junit}",
        ],
        cwd=tree,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    found = outcomes(junit)
    failed = sorted(n for n, o in found.items() if o == "failed")
    return {
        "id": ident,
        "item": item,
        "what": what,
        "file": path,
        "tests": tests,
        "selector": selector,
        "ran": len(found),
        "failed": failed,
        "caught": bool(failed) if path is not None else None,
        "clean": not failed if path is None else None,
        "exit": done.returncode,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--only")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    plants = PLANTS
    if args.only:
        wanted = set(args.only.split(","))
        plants = [p for p in PLANTS if p[0] in wanted]
    head = [
        ("head", "control", "HEAD, no change", None, None, None, t, s)
        for t, s in sorted({(p[6], p[7]) for p in plants})
    ]
    # A control a selector: named by its tests and selector, so a partial run's
    # control replaces only its own.
    head = [
        (f"head-{hashlib.sha256((h[6] + h[7]).encode()).hexdigest()[:8]}", *h[1:])
        for h in head
    ]
    args.scratch.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda p: run(args.scratch, p), head + plants))
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.strip()
    out = HERE / "records" / "plants115.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.only and out.is_file():
        # A partial run replaces its own rows in the record and keeps the rest.
        kept = json.loads(out.read_text(encoding="utf-8"))["runs"]
        ids = {r["id"] for r in rows}
        rows = [r for r in kept if r["id"] not in ids] + rows
    out.write_text(
        json.dumps({"commit": commit, "runs": rows}, indent=1) + "\n", encoding="utf-8"
    )
    for r in rows:
        print(
            r["id"],
            r["ran"],
            "caught" if r["caught"] else "CLEAN" if r["clean"] else "MISSED",
            len(r["failed"]),
        )


if __name__ == "__main__":
    main()

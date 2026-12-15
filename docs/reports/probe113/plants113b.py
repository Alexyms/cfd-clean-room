"""Prompt 113b's new tests against 7850f3d's page, and each plant against them.

    python docs/reports/probe113/plants113b.py SCRATCH [--only ID,ID] [--jobs 3]

Each run is a ``git archive`` copy of HEAD under SCRATCH, outside the
checkout, with one change: for ``base``, the page's four files as they were at
7850f3d (the round's starting point); for a plant, one text replaced in one
file of the fixed code. ``tests/test_decision_page.py`` then runs there on
both data sets, the 80x30 trial it builds and the product's records (read
from the checkout through ``CFD_DECISION_RECORDS``), with Node required. At
most ``--jobs`` pytest processes run at once (.claude/commands/cfd-test.md).
Each run's outcome per test is read from its JUnit file. The record is
``records/plants113b.json``; ``tables113.py`` makes table T8 from it.
"""

import argparse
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
BASE = "7850f3d"
PAGE_FILES = ["index.html", "decision.js", "page.js", "style.css"]
JS = "site/decision_tools/decision.js"
PAGE = "site/decision_tools/page.js"
HTML = "site/decision_tools/index.html"
CONVERTER = "scripts/page_data.py"
NEW = "TestWhatThePageShows or TestNoAnswerFromAnInputItCannotUse or TestSizesOutsideTheRecords"
PARITY = "TestParity or test_the_product_data_is_the_references"

# (id, finding, what, file, old, new, tests selected with -k)
PLANTS = [
    # Finding 1
    (
        "F1-hidden",
        1,
        "the message stays hidden",
        PAGE,
        "      status.hidden = false;",
        "      status.hidden = true;",
        NEW,
    ),
    (
        "F1-sentences",
        1,
        "the old sentences stay",
        PAGE,
        "      for (const key of ANSWERS) {\n        setText(`answer-${key}`, words);\n        setText(`lead-${key}`, words);\n      }\n",
        "",
        NEW,
    ),
    (
        "F1-maps",
        1,
        "the old map results stay",
        PAGE,
        "    writeSentences();\n    drawPlacement();\n    drawBacktrack();\n    drawClean();",
        "    writeSentences();\n    if (!page.result) return;\n    drawPlacement();\n    drawBacktrack();\n    drawClean();",
        NEW,
    ),
    (
        "F1-dropped",
        1,
        "a handler again drops a value it does not like",
        PAGE,
        '      $(id).addEventListener("change", (e) => update(key, { [key]: D.boxNumber(e.target.value) }));',
        '      $(id).addEventListener("change", (e) => {\n        const v = D.boxNumber(e.target.value);\n        if (Number.isFinite(v) && v > 0) update(key, { [key]: v });\n      });',
        NEW,
    ),
    (
        "F1-sticky",
        1,
        "a good value after a bad one does not bring the answers back",
        PAGE,
        "    page.problems = D.checkInputs(page.R, page.state);",
        "    page.problems = page.problems.length ? page.problems : D.checkInputs(page.R, page.state);",
        NEW,
    ),
    # Finding 2
    (
        "F2-size",
        2,
        "the size check removed",
        JS,
        "    const sized = insideSizes(R, state.size);",
        "    const sized = true;",
        NEW,
    ),
    (
        "F2-end",
        2,
        "an end of the range refused",
        JS,
        "    return R.sizeRange[0] <= size && size <= R.sizeRange[1];",
        "    return R.sizeRange[0] < size && size <= R.sizeRange[1];",
        NEW,
    ),
    (
        "F2-traced",
        2,
        "the traced-range check removed",
        JS,
        "    } else if (!(insideSizes(R, low) && insideSizes(R, high))) {",
        "    } else if (false) {",
        NEW,
    ),
    (
        "F2-clean",
        2,
        "the clean sentence still computed at a size outside the range",
        JS,
        "    if (!sized) {\n      // No clean time",
        "    if (false) {\n      // No clean time",
        NEW,
    ),
    (
        "F2-ladder",
        2,
        "the ladder branch removed",
        JS,
        "    } else if (level < R.levels[0]) {",
        "    } else if (false) {",
        NEW,
    ),
    # Finding 3
    (
        "F3-coverage",
        3,
        "coverage ignores the budget",
        JS,
        "detected[s] = Number.isFinite(time[s]) && (budget == null || time[s] <= budget) ? 1 : 0;",
        "detected[s] = Number.isFinite(time[s]) ? 1 : 0;",
        PARITY,
    ),
    (
        "F3-greedy",
        3,
        "greedy ignores the budget",
        JS,
        "if (Number.isFinite(t) && (budget == null || t <= budget)) hitList.push(R.pairSpot[n]);",
        "if (Number.isFinite(t)) hitList.push(R.pairSpot[n]);",
        PARITY,
    ),
    # Finding 4: decision.js
    (
        "F4-weights-budget",
        4,
        "weights and budget dropped from the coverage sentence",
        JS,
        "out.coverage = coverage(R, state.sensors, state.floor, state.size, weights, state.budget);",
        "out.coverage = coverage(R, state.sensors, state.floor, state.size, null, null);",
        NEW,
    ),
    (
        "F4-590",
        4,
        'a capped spot printed as "after 590 s"',
        JS,
        ": `only after ${capWords(R)}`) +",
        ": `after 590 s`) +",
        NEW,
    ),
    (
        "F4-missed",
        4,
        "detected spots counted as missed",
        JS,
        "if (!out.coverage.detected[s]) missed++;",
        "if (out.coverage.detected[s]) missed++;",
        NEW,
    ),
    (
        "F4-minutes",
        4,
        'wrong minutes in "longer than N minutes"',
        JS,
        "trimmed(R.cap / 60, 2)",
        "trimmed(R.cap / 600, 2)",
        NEW,
    ),
    (
        "F4-among",
        4,
        '"is among them" always',
        JS,
        '(out.backtrack.consistent[truth] ? "is among them." : "is not among them.")',
        '"is among them."',
        NEW,
    ),
    (
        "F4-median",
        4,
        "the median replaced by the maximum",
        JS,
        "return sorted[Math.floor((sorted.length - 1) / 2)];",
        "return sorted[sorted.length - 1];",
        NEW,
    ),
    (
        "F4-capped",
        4,
        "the capped count forced to 0",
        JS,
        "for (let s = 0; s < R.nSpots; s++) if (!Number.isFinite(out.clean[s])) capped++;",
        "capped = 0;",
        NEW,
    ),
    (
        "F4-size",
        4,
        "the demonstration's size chosen wrongly (the farthest)",
        JS,
        "if (d < gap) {\n        gap = d;\n        best = [k, s];",
        "if (best == null || d > gap) {\n        gap = d;\n        best = [k, s];",
        NEW,
    ),
    (
        "F4-spot",
        4,
        "the demonstration's release spot chosen wrongly (any spot, not an extra one)",
        JS,
        "      if (!R.extra[s]) continue;\n",
        "",
        NEW,
    ),
    # Finding 4: page.js and index.html
    (
        "F4-count",
        4,
        "the default count changed (page.js)",
        PAGE,
        "      count: 4,",
        "      count: 3,",
        NEW,
    ),
    (
        "F4-default-size",
        4,
        "the default size changed (page.js)",
        PAGE,
        "      size: 1,",
        "      size: 2,",
        NEW,
    ),
    (
        "F4-budget",
        4,
        "the default budget changed (index.html)",
        HTML,
        'type="number" min="1" step="any" value="60" disabled>',
        'type="number" min="1" step="any" value="30" disabled>',
        NEW,
    ),
    # Finding 4: the converter
    (
        "F4-floor",
        4,
        "the default noise floor doubled (converter)",
        CONVERTER,
        "    blob, table = _sections(arrays)",
        '    blob, table = _sections(arrays)\n    attrs["default_floor"] = 2.0 * attrs["default_floor"]',
        NEW,
    ),
    (
        "F4-cap",
        4,
        "the cap a tenth (converter)",
        CONVERTER,
        "    blob, table = _sections(arrays)",
        '    blob, table = _sections(arrays)\n    attrs["cap"] = attrs["cap"] / 10.0',
        NEW,
    ),
    (
        "F4-floor-air",
        4,
        "the floor-air region's width wrong (converter)",
        CONVERTER,
        '"box": [0.0, config.room_width, 0.0, spec.floor_air],',
        '"box": [0.0, config.room_height, 0.0, spec.floor_air],',
        NEW,
    ),
]


def tree_of(scratch: Path, name: str) -> Path:
    """A fresh ``git archive`` copy of HEAD."""
    tree = scratch / name
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    archive = scratch / f"{name}.tar"
    subprocess.run(
        ["git", "archive", f"--output={archive}", "HEAD"], cwd=ROOT, check=True
    )
    with tarfile.open(archive) as tar:
        tar.extractall(tree, filter="data")
    archive.unlink()
    return tree


def outcomes(junit: Path) -> dict[str, str]:
    """Each test's outcome: passed, failed or skipped."""
    found = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        name = f"{case.get('classname').split('.')[-1]}::{case.get('name')}"
        if case.find("failure") is not None or case.find("error") is not None:
            found[name] = "failed"
        elif case.find("skipped") is not None:
            found[name] = "skipped"
        else:
            found[name] = "passed"
    return found


def caught(failed: list[str]) -> tuple[bool, bool]:
    """Whether a failing test ran on the trial's data, and on the product's.

    The parametrized tests name their data set; TestParity runs on the trial
    alone and ``test_the_product_data_is_the_references`` on the product.
    """
    trial = any("[trial" in t or t.startswith("TestParity::") for t in failed)
    product = any(
        "[product" in t or t.endswith("test_the_product_data_is_the_references")
        for t in failed
    )
    return trial, product


def run(scratch: Path, plant: tuple) -> dict:
    """One run: the tree, its change, its tests' outcomes."""
    name, finding, what, path, old, new, select = plant
    tree = tree_of(scratch, name)
    if name == "base":
        for page in PAGE_FILES:
            shown = subprocess.run(
                ["git", "show", f"{BASE}:site/decision_tools/{page}"],
                cwd=ROOT,
                capture_output=True,
                check=True,
            ).stdout
            (tree / "site" / "decision_tools" / page).write_bytes(shown)
    elif name != "head":
        target = tree / path
        text = target.read_text(encoding="utf-8")
        assert text.count(old) == 1, (name, old)
        target.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    junit = scratch / f"{name}.xml"
    env = {
        **os.environ,
        "CFD_REQUIRE_NODE": "1",
        "CFD_DECISION_RECORDS": str(
            ROOT / "results" / "decision" / "release_records.h5"
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_decision_page.py",
            "-k",
            select,
            "-q",
            "-p",
            "no:cacheprovider",
            f"--junitxml={junit}",
        ],
        cwd=tree,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    found = outcomes(junit)
    failed = sorted(t for t, o in found.items() if o == "failed")
    shutil.rmtree(tree, ignore_errors=True)
    return {
        "id": name,
        "finding": finding,
        "what": what,
        "file": path,
        "exit": done.returncode,
        "tests": len(found),
        "failed": failed,
        "skipped": sorted(t for t, o in found.items() if o == "skipped"),
        "caught_trial": caught(failed)[0],
        "caught_product": caught(failed)[1],
        "tail": done.stdout.strip().splitlines()[-1]
        if done.stdout.strip()
        else done.stderr[-500:],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--only", default="")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--reclassify",
        action="store_true",
        help="recompute the caught flags of the record from its failing tests",
    )
    args = parser.parse_args()
    path = HERE / "records" / "plants113b.json"
    if args.reclassify:
        record = json.loads(path.read_text(encoding="utf-8"))
        for row in record["rows"]:
            row["caught_trial"], row["caught_product"] = caught(row["failed"])
        path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        return
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    plants = [
        (
            "base",
            0,
            f"the page's four files at {BASE}",
            "site/decision_tools/",
            "",
            "",
            NEW,
        ),
        *PLANTS,
    ]
    plants.insert(1, ("head", 0, "no plant", "", "", "", f"{NEW} or {PARITY}"))
    if args.only:
        wanted = set(args.only.split(","))
        plants = [p for p in plants if p[0] in wanted]
    args.scratch.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(lambda plant: run(args.scratch, plant), plants))
    old = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file() and args.only
        else {"rows": []}
    )
    kept = [r for r in old["rows"] if r["id"] not in {row["id"] for row in rows}]
    order = {p[0]: n for n, p in enumerate([("base",), ("head",), *PLANTS])}
    record = {
        "head": head,
        "base": BASE,
        "node_required": True,
        "rows": sorted(kept + rows, key=lambda r: order[r["id"]]),
    }
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    for row in rows:
        print(
            row["id"],
            row["exit"],
            len(row["failed"]),
            row["caught_trial"],
            row["caught_product"],
            row["tail"],
        )


if __name__ == "__main__":
    main()

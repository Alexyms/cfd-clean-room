"""Prompt 113c's tests against 8b13e92's page, and each plant against them.

    python docs/reports/probe113/plants113c.py SCRATCH [--only ID,ID] [--jobs 3]

Each run is a ``git archive`` copy under SCRATCH, outside the checkout, with
one change, and ``tests/test_decision_page.py``'s page tests run there on
both data sets, the 80x30 trial it builds and the product's records (read
from the checkout through ``CFD_DECISION_RECORDS``), with Node required:

- ``base``: HEAD with the page's four files as they were at 8b13e92, the
  round's starting point;
- ``head``: HEAD, no change, the parity tests included;
- a plant: HEAD with one text replaced in one file of the fixed code;
- ``<plant>@8b13e92`` (finding 2's plants only): 8b13e92 with the same
  text replaced, so its tests as they stood are shown passing it.

At most ``--jobs`` pytest processes run at once (.claude/commands/cfd-test.md).
Each run's outcome per test is read from its JUnit file. The record is
``records/plants113c.json``; ``tables113.py`` makes table T13 from it.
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
BASE = "8b13e92"
PAGE_FILES = ["index.html", "decision.js", "page.js", "style.css"]
JS = "site/decision_tools/decision.js"
PAGE = "site/decision_tools/page.js"
CONVERTER = "scripts/page_data.py"
OLD = (
    "TestWhatThePageShows or TestNoAnswerFromAnInputItCannotUse "
    "or TestSizesOutsideTheRecords"
)
NEW = f"{OLD} or TestTracingBelowTheRecords"
PARITY = "TestParity or test_the_product_data_is_the_references"
NO_SEARCH_END = "        `so these detections cannot be traced.`;\n"

# (id, finding, what, file, old, new)
PLANTS = [
    # Finding 1
    (
        "F1-demonstration-only",
        1,
        "the level rule back to the demonstration only",
        JS,
        "    } else if (sized && level < R.levels[0]) {\n      words = `For a release of this size",
        "    } else if (demonstration && sized && level < R.levels[0]) {\n      words = `For a release of this size",
    ),
    (
        "F1-outside-too",
        1,
        "the level rule applied to sizes outside the range too",
        JS,
        "    } else if (sized && level < R.levels[0]) {\n      words = `For a release of this size",
        "    } else if (level < R.levels[0]) {\n      words = `For a release of this size",
    ),
    (
        "F1-level-removed",
        1,
        "the level rule removed",
        JS,
        "    } else if (sized && level < R.levels[0]) {\n      words = `For a release of this size",
        "    } else if (false) {\n      words = `For a release of this size",
    ),
    (
        "F1-no-search-removed",
        1,
        "the no-search rule removed",
        JS,
        "    } else if (!demonstration && ladderSizes(R, state.floor, state.sizeRange).length === 0) {",
        "    } else if (false) {",
    ),
    (
        "F1-count-left",
        1,
        "the no-search refusal leaving the count",
        JS,
        NO_SEARCH_END,
        "        `so these detections cannot be traced; they fit 0 of ${R.nSpots} release spots.`;\n",
    ),
    (
        "F1-detail-left",
        1,
        "the no-search refusal leaving the detail line (page.js)",
        PAGE,
        '      res.refused.backtrack\n        ? ""',
        '      res.refused.backtrack && !res.sentences.backtrack.startsWith("No release size from")\n        ? ""',
    ),
    (
        "F1-ruled-out-left",
        1,
        "the no-search refusal leaving the ruled-out spots",
        JS,
        NO_SEARCH_END,
        NO_SEARCH_END
        + "      out.backtrack = backtrack(R, state.sensors, state.detections, state.floor, state.sizeRange, state.tolerance);\n",
    ),
    # Finding 2
    (
        "F2-fingerprint",
        2,
        "the fingerprint cut to 8 characters (page.js)",
        PAGE,
        "fingerprint ${a.flow_fingerprint.slice(0, 12)}",
        "fingerprint ${a.flow_fingerprint.slice(0, 8)}",
    ),
    (
        "F2-grid",
        2,
        "the grid written backwards (page.js)",
        PAGE,
        "on ${room.grid[0]} by ${room.grid[1]} cells",
        "on ${room.grid[1]} by ${room.grid[0]} cells",
    ),
    (
        "F2-class-limit",
        2,
        "the class limit a tenth (page.js)",
        PAGE,
        '${a.class_limit.toLocaleString("en-GB")}',
        '${(a.class_limit / 10).toLocaleString("en-GB")}',
    ),
    (
        "F2-counted-size",
        2,
        "the counted size a tenth (page.js)",
        PAGE,
        "particles of ${a.channel_diameter * 1e6} um",
        "particles of ${a.channel_diameter * 1e5} um",
    ),
    (
        "F2-unit",
        2,
        "size-default cut after the unit's fifth character (page.js)",
        PAGE,
        "`1 unit: ${R.meta.release.unit}`",
        "`1 unit: ${R.meta.release.unit.slice(0, 5)}`",
    ),
    (
        "F2-floor-air-tall",
        2,
        "the floor-air region twice as tall (converter)",
        CONVERTER,
        '"box": [0.0, config.room_width, 0.0, spec.floor_air],',
        '"box": [0.0, config.room_width, 0.0, 2.0 * spec.floor_air],',
    ),
    (
        "F2-floor-air-width",
        2,
        "the floor-air region's width wrong (converter)",
        CONVERTER,
        '"box": [0.0, config.room_width, 0.0, spec.floor_air],',
        '"box": [0.0, config.room_height, 0.0, spec.floor_air],',
    ),
]


def tree_of(scratch: Path, name: str, rev: str) -> Path:
    """A fresh ``git archive`` copy of ``rev``."""
    tree = scratch / name.replace("@", "_at_")
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    archive = scratch / f"{tree.name}.tar"
    subprocess.run(["git", "archive", f"--output={archive}", rev], cwd=ROOT, check=True)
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
    name, finding, what, path, old, new, rev, select = plant
    tree = tree_of(scratch, name, rev)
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
    junit = scratch / f"{tree.name}.xml"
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
        "tree": rev,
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


def runs() -> list[tuple]:
    """Every run in the record's order: base, head, the plants, finding 2's at 8b13e92."""
    out = [
        (
            "base",
            0,
            f"the page's four files at {BASE}",
            "site/decision_tools/",
            "",
            "",
            "HEAD",
            NEW,
        ),
        ("head", 0, "no plant", "", "", "", "HEAD", f"{NEW} or {PARITY}"),
    ]
    out += [(*plant, "HEAD", NEW) for plant in PLANTS]
    out += [
        (
            f"{name}@{BASE}",
            finding,
            f"{what}, tests as at {BASE}",
            path,
            old,
            new,
            BASE,
            OLD,
        )
        for name, finding, what, path, old, new in PLANTS
        if finding == 2
    ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--only", default="")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    path = HERE / "records" / "plants113c.json"
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    every = runs()
    plants = every
    if args.only:
        wanted = set(args.only.split(","))
        plants = [p for p in every if p[0] in wanted]
    args.scratch.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(lambda plant: run(args.scratch, plant), plants))
    old = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file() and args.only
        else {"rows": []}
    )
    kept = [r for r in old["rows"] if r["id"] not in {row["id"] for row in rows}]
    order = {p[0]: n for n, p in enumerate(every)}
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

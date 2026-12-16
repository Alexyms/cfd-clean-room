"""Prompt 114's tests, each against a plant in the path it guards.

    python docs/reports/probe114/plants114.py SCRATCH [--only ID,ID] [--jobs 3]

Each run is a ``git archive`` copy of HEAD under SCRATCH, outside the
checkout, with one text replaced in one file, and the tests that guard it run
there with Node required, on the two rooms' 80x30 trials the tests build and,
where they read them, the product's records (from the checkout through
``CFD_DECISION_RECORDS``). ``head`` is HEAD with no change, the control. Each
run's outcome per test is read from its JUnit file; a plant is caught when a
test it names fails, and the control passes them all. The record is
``records/plants114.json``; ``tables114.py`` makes its table.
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
JS = "site/decision_tools/decision.js"
PAGE = "site/decision_tools/page.js"
CONVERTER = "scripts/page_data.py"
REFERENCE = "src/decision_reference.py"
PAGE_TESTS = "tests/test_decision_page.py"

# (id, item, what, file, old, new, test file, -k selector)
PLANTS = [
    (
        "a-no-hold",
        "a",
        "the bound a run confirms taken as its end, the hold ignored",
        JS,
        "    return R.runEnd[s] - R.hold;",
        "    return R.runEnd[s];",
        PAGE_TESTS,
        "test_the_clean_time_of_a_capped_spot_and_of_a_clean_one or test_the_default_state",
    ),
    (
        "a-longer-than",
        "a",
        'the words back to "longer than" the cap',
        JS,
        "    return `not shown clean within the run, at least ${atLeast(seconds)}`;",
        "    return `longer than ${atLeast(seconds)}`;",
        PAGE_TESTS,
        "test_the_clean_time_of_a_capped_spot_and_of_a_clean_one",
    ),
    (
        "b-empty-as-zero",
        "b",
        "an empty time read as 0 s",
        PAGE,
        "          next.set(p, D.boxNumber(time.value));",
        "          next.set(p, Number.isFinite(D.boxNumber(time.value)) ? D.boxNumber(time.value) : 0);",
        PAGE_TESTS,
        "TestFiredSensorsNeedTimes",
    ),
    (
        "c-no-floor-bound",
        "c",
        "the floor's lower bound removed",
        JS,
        "    } else if (state.floor < R.lowestFloor) {",
        "    } else if (false) {",
        PAGE_TESTS,
        "test_a_floor_below_the_records_is_refused or test_a_usable_floor_after_a_refused_one",
    ),
    (
        "d-no-cap",
        "d",
        "the count's cap ignored",
        JS,
        "    return Math.min(R.maxCount, candidates);",
        "    return candidates;",
        PAGE_TESTS,
        "test_the_count_is_capped or test_each_bad_value_shows_no_answer_until_corrected",
    ),
    (
        "e-converter-keeps-low-stands",
        "e",
        "the converter keeps the stands below the bound",
        CONVERTER,
        "            & (centres[:, 1] < spec.lowest_stand)",
        "            & (centres[:, 1] < 0.0)",
        PAGE_TESTS,
        "TestTheLowestStand or TestTheConverter",
    ),
    (
        "e-reference-keeps-low-stands",
        "e",
        "the reference keeps the stands below the bound",
        REFERENCE,
        "    low = np.asarray(stand_only, dtype=bool) & (records.point_centre[:, 1] < lowest)",
        "    low = np.asarray(stand_only, dtype=bool) & (records.point_centre[:, 1] < 0.0)",
        PAGE_TESTS,
        "TestTheLowestStand",
    ),
    (
        "f-lowest-rung",
        "f",
        "the level rule refusing at the lowest rung",
        JS,
        "    } else if (sized && level < R.levels[0]) {\n      words = `For a release of this size",
        "    } else if (sized && level <= R.levels[0]) {\n      words = `For a release of this size",
        PAGE_TESTS,
        "TestTheEdgesOfTheRules",
    ),
    (
        "f-one-size",
        "f",
        "the no-search rule refusing one searched size",
        JS,
        "    } else if (!demonstration && ladderSizes(R, state.floor, state.sizeRange).length === 0) {",
        "    } else if (!demonstration && ladderSizes(R, state.floor, state.sizeRange).length <= 1) {",
        PAGE_TESTS,
        "TestTheEdgesOfTheRules",
    ),
    (
        "f-needs-detections",
        "f",
        "the no-search rule only where detections are held",
        JS,
        "    } else if (!demonstration && ladderSizes(R, state.floor, state.sizeRange).length === 0) {",
        "    } else if (!demonstration && state.detections.size && ladderSizes(R, state.floor, state.sizeRange).length === 0) {",
        PAGE_TESTS,
        "TestTheEdgesOfTheRules",
    ),
    (
        "f-floor-alone",
        "f",
        "the level rule reading the floor alone",
        JS,
        "    } else if (sized && level < R.levels[0]) {\n      words = `For a release of this size",
        "    } else if (sized && state.floor < R.levels[0]) {\n      words = `For a release of this size",
        PAGE_TESTS,
        "TestTheEdgesOfTheRules",
    ),
    (
        "f-standoff-clause-removed",
        "f",
        "the record checker's standoff clause removed",
        "tests/test_release_batch.py",
        "            assert nearest > standoff * (1.0 + 1e-9), (x0, y0, nearest)",
        "            pass",
        "tests/test_release_batch.py",
        "test_a_spot_within_the_standoff_fails_on_the_standoff_alone",
    ),
    (
        "rooms-state-lost",
        "page",
        "a room's state dropped when the reader leaves it",
        PAGE,
        "      left.state = page.state;",
        "      left.state = null;",
        PAGE_TESTS,
        "test_each_room_keeps_its_own_state",
    ),
    (
        "rooms-columns-swapped",
        "page",
        "the comparison's coverage rows with their rooms swapped",
        PAGE,
        '      row(coverage, [`${i + 1} sensor${i === 0 ? "" : "s"}`, D.percent(share), D.percent(b.shares[i])]);',
        '      row(coverage, [`${i + 1} sensor${i === 0 ? "" : "s"}`, D.percent(b.shares[i]), D.percent(share)]);',
        PAGE_TESTS,
        "test_the_comparison",
    ),
    (
        "rooms-never-swapped",
        "page",
        "the comparison's never-above row with its rooms swapped (equal in every data set)",
        PAGE,
        '    row(clean, ["Never above its class limit", D.percent(a.neverShare), D.percent(b.neverShare)]);',
        '    row(clean, ["Never above its class limit", D.percent(b.neverShare), D.percent(a.neverShare)]);',
        PAGE_TESTS,
        "test_the_comparison",
    ),
    (
        "room-velocity",
        "room",
        "the diffusers' velocity for 45 air changes, not 40",
        "configs/clean_room_adapted.yaml",
        "    velocity: 0.22222222222222222   # 0.1333... m^2/s over 0.6 m, downward",
        "    velocity: 0.25",
        "tests/test_adapted_room.py",
        "test_two_ceiling_diffusers_give_40_air_changes",
    ),
    (
        "room-iso-6",
        "room",
        "the class 6, not 7",
        "configs/clean_room_adapted.yaml",
        "  iso_class: 7",
        "  iso_class: 6",
        "tests/test_adapted_room.py",
        "test_the_class_is_iso_7_from_the_formula",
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
    out = HERE / "records" / "plants114.json"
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

"""Prompt 115, preamble a: the headline numbers under the candidate rule, and the page's own.

    python docs/reports/probe115/headline115.py SCRATCH

From the product records (``results/decision/release_records.h5``), at the
records' default floor and one unit: the configured four sensors' coverage,
the best four's, and the greedy coverage for 1 to 8 sensors, each with every
candidate allowed (the default before prompt 114's rule) and under the rule
(``decision_reference.with_candidate_rule`` at page.yaml's lowest stand, the
reference's default since prompt 115). The page's own answers for the same
state are read from the page run in ``tests/js/page.mjs`` on the page data
``scripts/page_data.py`` writes into SCRATCH: the default state's coverage and
placement sentences, and, with the count at 8, its placement detail, which
lists the best layout's share as each sensor is added. The record is
``records/headline.json``; ``tables115.py`` makes its table.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import page_data  # noqa: E402 -- scripts/ is not a package; path set above

from src import decision_reference as dr  # noqa: E402 -- follows sys.path.insert
from src import release_batch as rb  # noqa: E402 -- follows sys.path.insert
from src.mesh import Mesh  # noqa: E402 -- follows sys.path.insert

PAGE_CONFIG = ROOT / "configs" / "decision" / "page.yaml"
BATCH = ROOT / "configs" / "decision" / "release_batch.yaml"
RECORDS = ROOT / "results" / "decision" / "release_records.h5"
PAGE_DIR = ROOT / "site" / "decision_tools"
PAGE_JS = ROOT / "tests" / "js" / "page.mjs"
COUNT = 8
PERCENT = re.compile(r"(\d+(?:\.\d+)?)%")


def reference() -> dict:
    """The reference's numbers, every candidate and under the rule."""
    records = dr.read_records(RECORDS)
    config = rb.room_config(rb.load_spec(BATCH))
    with h5py.File(RECORDS, "r") as handle:
        cells = handle["point_cell"][()]
    stand_only = rb.stand_only(config, Mesh(config), cells)
    ruled = dr.with_candidate_rule(records, stand_only, PAGE_CONFIG)
    floor = records.default_floor
    configured = np.nonzero(records.point_configured)[0]
    every = np.nonzero(~records.point_configured)[0]
    before = dr.greedy(records, COUNT, floor, 1.0, candidates=every)
    after = dr.greedy(ruled, COUNT, floor, 1.0)
    heights = records.point_centre[:, 1]
    return {
        "floor": floor,
        "lowest_stand": dr.lowest_stand(PAGE_CONFIG),
        "candidates": int(every.size),
        "usable": int(ruled.point_usable.sum()),
        "configured_four": dr.coverage(records, configured, floor, 1.0).share,
        "every_candidate": {
            "greedy": list(before.shares),
            "best4_heights": [float(heights[p]) for p in before.sensors[:4]],
        },
        "rule": {
            "greedy": list(after.shares),
            "best4_heights": [float(heights[p]) for p in after.sensors[:4]],
        },
    }


def page(scratch: Path) -> dict:
    """The page's own answers on the product's page data, default state and count 8."""
    folder = scratch / "page"
    if folder.exists():
        shutil.rmtree(folder)
    meta, blob = page_data.build(RECORDS, page_data.load_page_spec(PAGE_CONFIG))
    page_data.write(folder, page_data.render(meta, blob))
    steps = [
        {"do": "snapshot", "name": "default"},
        {"do": "set", "id": "count", "value": str(COUNT)},
        {"do": "snapshot", "name": "eight"},
    ]
    (scratch / "steps.json").write_text(json.dumps(steps), encoding="utf-8")
    node = shutil.which("node")
    assert node is not None, "node is not on PATH"
    done = subprocess.run(
        [
            node,
            str(PAGE_JS),
            str(PAGE_DIR),
            str(folder / page_data.DATA_FILE),
            str(scratch / "steps.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["errors"] == [], out["errors"]
    default, eight = (s["texts"] for s in out["snapshots"])
    return {
        "coverage_sentence": default["answer-coverage"],
        "placement_sentence": default["answer-placement"],
        "detail_at_eight": eight["placement-detail"],
        "configured_four": float(PERCENT.findall(default["answer-coverage"])[0]),
        "best4": float(PERCENT.findall(default["answer-placement"])[0]),
        "greedy": [float(v) for v in PERCENT.findall(eight["placement-detail"])],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    record = {"commit": commit, "reference": reference(), "page": page(args.scratch)}
    (HERE / "records" / "headline.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

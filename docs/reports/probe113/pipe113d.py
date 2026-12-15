"""The harnesses' output through a pipe and into a file, before and after prompt 113d.

    python docs/reports/probe113/pipe113d.py SCRATCH [--product RECORDS]

Builds the 80x30 trial batch as ``tests/test_decision_page.py`` does, in
SCRATCH, and runs on its data:

- ``tests/js/page.mjs`` through the new test's steps (eight snapshots of the
  default state), as it is and as a copy in SCRATCH with ``process.exit(0)``
  restored, each once into a file and once through a pipe;
- ``tests/js/parity.mjs`` on the trial's states, and on the product's when
  RECORDS is given, the same two ways.

Each run is timed and given 120 s: one still running then is recorded as
not ending on its own. The new test is then run in a ``git archive`` copy of
HEAD in SCRATCH with ``process.exit(0)`` restored in its page.mjs. Whether
WSL has a ``node`` is read from ``wsl -e bash -lc "which node"``. The record
is ``records/pipe113d.json``; ``tables113.py`` makes table T16 from it.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import page_data  # noqa: E402 -- scripts/ is not a package; path set above

from tests import test_decision_page as t  # noqa: E402 -- follows sys.path.insert

PAGE_EXIT = (
    "process.exitCode = 0;\n",
    "process.exit(0);\n",
)
PARITY_EXIT = (
    "process.exitCode = summary.differences === 0 ? 0 : 1;\n",
    "process.exit(summary.differences === 0 ? 0 : 1);\n",
)
LIMIT_S = 120.0


def trial(folder: Path) -> tuple[Path, Path]:
    """The trial batch's file and its page data, made as the test's fixture makes them."""
    folder.mkdir(parents=True, exist_ok=True)
    spec_path, page_path = t.write_specs(folder)
    spec = t.rb.load_spec(spec_path)
    done = t.rb.setup(spec)
    flow_yaml = folder / "flow.yaml"
    flow_yaml.write_text(
        yaml.safe_dump(t.rb.spot_scenario(spec, done.spots, 0, spec.first_end)),
        encoding="utf-8",
    )
    flow = folder / "flow.h5"
    log = folder / "flow.log"
    assert t.rb.script_runner([str(flow_yaml), "--out", str(flow), "--quiet"], log) == 0
    space = t.rb.Workspace(folder / "batch")
    t.rb.run_batch(done, flow, space)
    records = folder / "records.h5"
    t.rb.write_batch(done, space, records, "test")
    data = t.converted(records, page_data.load_page_spec(page_path), folder / "data")
    return records, data


def parity_command(data: Path, records: Path, folder: Path, script: Path) -> list[str]:
    """The parity harness's command on ``data``, its inputs written as ``run_parity`` writes them."""
    meta, arrays = page_data.read(data)
    keep = arrays["point_record_index"].astype(np.int64)
    cases, expected = t.parity_cases(
        t.cut(t.dr.read_records(records), keep), meta, True
    )
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    expected.write(folder / "expected.bin")
    return [
        t.NODE,
        str(script),
        str(data),
        str(folder / "cases.json"),
        str(folder / "expected.bin"),
        # Named, so that a copy outside the checkout reads the checkout's.
        str(t.DECISION_JS),
    ]


def last_json(raw: bytes) -> dict | None:
    """The last line of ``raw`` as JSON, or None when it does not parse."""
    lines = raw.decode("utf-8", "replace").strip().splitlines()
    try:
        return json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:
        return None


def run(command: list[str], sink: str, folder: Path) -> dict:
    """One run into a file or through a pipe: bytes, parse, exit and time."""
    start = time.perf_counter()
    try:
        if sink == "file":
            target = folder / "written.out"
            with target.open("wb") as handle:
                done = subprocess.run(
                    command, stdout=handle, stderr=subprocess.PIPE, timeout=LIMIT_S
                )
            raw = target.read_bytes()
        else:
            done = subprocess.run(command, capture_output=True, timeout=LIMIT_S)
            raw = done.stdout
    except subprocess.TimeoutExpired:
        return {"sink": sink, "ended": False, "seconds": LIMIT_S}
    seconds = time.perf_counter() - start
    out = last_json(raw)
    return {
        "sink": sink,
        "ended": True,
        "seconds": round(seconds, 2),
        "bytes": len(raw),
        "parses": out is not None,
        "snapshots": len(out["snapshots"]) if out and "snapshots" in out else None,
        "errors": len(out["errors"]) if out and "errors" in out else None,
        "differences": out.get("differences") if out else None,
        "exit": done.returncode,
    }


def runs(name: str, command: list[str], folder: Path) -> list[dict]:
    """The command into a file and through a pipe."""
    folder.mkdir(parents=True, exist_ok=True)
    return [
        {"harness": name, **run(command, sink, folder)} for sink in ("file", "pipe")
    ]


def new_test_with_old_exit(scratch: Path) -> dict:
    """The new test in an archive of HEAD whose page.mjs ends with ``process.exit(0)``."""
    tree = scratch / "tree"
    archive = scratch / "head.tar"
    subprocess.run(
        ["git", "archive", "--format=tar", "-o", str(archive), "HEAD"],
        cwd=ROOT,
        check=True,
    )
    with tarfile.open(archive) as handle:
        handle.extractall(tree, filter="data")
    page = tree / "tests" / "js" / "page.mjs"
    text = page.read_text(encoding="utf-8")
    assert text.count(PAGE_EXIT[0]) == 1
    page.write_text(text.replace(*PAGE_EXIT), encoding="utf-8", newline="\n")
    env = {**os.environ, "CFD_REQUIRE_NODE": "1"}
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_decision_page.py",
            "-k",
            "pipe_buffer",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=tree,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = done.stdout.strip().splitlines()
    return {"exit": done.returncode, "summary": lines[-1] if lines else ""}


def wsl_node() -> dict:
    """What ``which node`` finds under WSL."""
    done = subprocess.run(
        ["wsl", "-e", "bash", "-lc", "which node"],
        capture_output=True,
        text=True,
        check=False,
    )
    return {"exit": done.returncode, "found": done.stdout.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--product", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "records" / "pipe113d.json")
    args = parser.parse_args()
    scratch = args.scratch
    scratch.mkdir(parents=True, exist_ok=True)
    records, data = trial(scratch / "trial")
    page_old = t.planted_copy(t.PAGE_JS, scratch / "page_old", *PAGE_EXIT)
    parity_old = t.planted_copy(t.PARITY, scratch / "parity_old", *PARITY_EXIT)
    steps = [t.snap(f"default {n}") for n in range(t.PIPE_SNAPSHOTS)]
    (scratch / "page_steps").mkdir(exist_ok=True)
    page_new = t.page_command(data, scratch / "page_steps", steps)
    page_planted = [page_new[0], str(page_old), *page_new[2:]]
    table = []
    table += runs("page.mjs", page_new, scratch / "r_page_new")
    table += runs("page.mjs, exit restored", page_planted, scratch / "r_page_old")
    parity_new = parity_command(data, records, scratch / "p_trial", t.PARITY)
    table += [
        {**r, "data": "trial"}
        for r in runs("parity.mjs", parity_new, scratch / "r_parity_new")
    ]
    parity_planted = [parity_new[0], str(parity_old), *parity_new[2:]]
    table += [
        {**r, "data": "trial"}
        for r in runs(
            "parity.mjs, exit restored", parity_planted, scratch / "r_parity_old"
        )
    ]
    for row in table:
        row.setdefault("data", "trial")
    if args.product:
        spec = page_data.load_page_spec(ROOT / "configs" / "decision" / "page.yaml")
        pdata = t.converted(args.product, spec, scratch / "product_data")
        command = parity_command(pdata, args.product, scratch / "p_product", t.PARITY)
        table += [
            {**r, "data": "product"}
            for r in runs("parity.mjs", command, scratch / "r_parity_product")
        ]
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    node = subprocess.run(
        [t.NODE, "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    record = {
        "head": head,
        "platform": f"{platform.system()} {platform.release()}",
        "node": node,
        "pipe_buffer": t.PIPE_BUFFER,
        "snapshots": t.PIPE_SNAPSHOTS,
        "limit_s": LIMIT_S,
        "runs": table,
        "new_test_with_old_exit": new_test_with_old_exit(scratch),
        "wsl_node": wsl_node(),
    }
    for row in table:
        print(row)
    print(record["new_test_with_old_exit"], record["wsl_node"])
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

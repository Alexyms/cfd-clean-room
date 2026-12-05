"""Prompt 106b: tables106.py --check shown to fail on an altered record (test 106, S3).

    python docs/reports/probe106/altered106b.py

Each alteration copies round 1's evidence record (``evidence.json``), changes
one fact the sorting rests on, and runs ``tables106.py --check`` against the copy
(``TABLES106_EVIDENCE``) in its own process. The unaltered copy runs first, with
``--sort-only`` (the sorting's conditions alone, since the tables it would compare
hold this record's own table, T16d), and must pass. Into
``results/builder106b/altered/check.json``, which T16d reads.

- ``barrier``: the march's synccheck run loses its dropped-records warnings, so
  its warps with lanes missing can no longer be read as dropped records.
- ``invalid``: one of memcheck's reads inside its allocation is moved to lie
  after it.
- ``unwritten``: one of initcheck's unwritten reads is moved to a line no one
  has read.
- ``plant``: the barrier plant's even-lane warps become whole warps, so the plant
  is no longer reported in its true form.
"""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SANITIZER = ROOT / "results" / "builder106b" / "sanitizer"
OUT = ROOT / "results" / "builder106b" / "altered"
MARCH = "results/builder106b/sanitizer/logs/DeviceMarch_synccheck.log"
CG = "results/builder106b/sanitizer/logs/DevicePressureConjugateGradient_memcheck.log"
FLOW = "results/builder106b/sanitizer/logs/DeviceFlowSolve_initcheck.log"
PLANT = (
    "results/builder106b/sanitizer/logs/"
    "CudaPlanted_TheGraphTheHostDrivenAndTheCpuSolvesAgreeBitForBit_synccheck_plant_sync_sweep.log"
)


def alter(name: str, ev: dict) -> dict:
    """The record with one fact changed."""
    ev = copy.deepcopy(ev)
    if name == "barrier":
        ev[MARCH]["records_dropped"] = 0
    elif name == "invalid":
        key = next(iter(ev[CG]["invalid_access"]))
        n = ev[CG]["invalid_access"].pop(key)
        ev[CG]["invalid_access"][key.replace("inside", "after")] = n
    elif name == "unwritten":
        key = next(iter(ev[FLOW]["unwritten_read"]))
        n = ev[FLOW]["unwritten_read"].pop(key)
        ev[FLOW]["unwritten_read"][key.split(":")[0] + ":1"] = n
    elif name == "plant":
        for row in ev[PLANT]["barrier"].values():
            row["warps_all_32"] += row["warps_part"]
            row["warps_part"] = 0
            row["warps_even_lanes"] = 0
            row["lanes_missing"] = 0
    return ev


def main() -> int:
    """Run --check on the unaltered copy and on each alteration."""
    OUT.mkdir(parents=True, exist_ok=True)
    ev = json.loads((SANITIZER / "evidence.json").read_text(encoding="utf-8"))
    record: dict = {}
    for name in ("unaltered", "barrier", "invalid", "unwritten", "plant"):
        path = OUT / f"evidence_{name}.json"
        path.write_text(
            json.dumps(ev if name == "unaltered" else alter(name, ev), indent=1) + "\n",
            encoding="utf-8",
        )
        env = dict(os.environ, TABLES106_EVIDENCE=str(path))
        flag = "--sort-only" if name == "unaltered" else "--check"
        done = subprocess.run(
            [sys.executable, str(HERE / "tables106.py"), flag],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        lines = [x.strip() for x in done.stdout.splitlines() if x.strip()]
        record[name] = {"flag": flag, "exit": done.returncode, "first_lines": lines[:2]}
        print(name, done.returncode, lines[:2], flush=True)
    (OUT / "check.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

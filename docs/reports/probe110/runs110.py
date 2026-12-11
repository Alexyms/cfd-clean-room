"""Run prompt 110's nine dust releases on the device, one at a time, the control first.

Usage, under WSL2 from the repository root (``results/builder110/py.sh``):

    python docs/reports/probe110/runs110.py all          # every run not yet made
    python docs/reports/probe110/runs110.py run NAME     # one run, made again
    python docs/reports/probe110/runs110.py control      # the control's comparison

Each run is ``scripts/run_scenario.py`` in its own process, on its copy in
``results/builder110/configs/`` (``configs110.py``), with ``--flows-from`` the
dust release of record, ``results/builder108/runs/cuda/dust_320x120.h5``: a
source changes no boundary, so every position shares its flow state. The run
file is written on the Linux file system (``~/scratch110/``) and copied into
``results/builder110/runs/`` when it ends (ADR-017 A), beside its log and a
record of its exit, wall time and environment.

A run given ``--flows-from`` is not resumed after an error 719, so a run that
dies with one is made again from the start, at most ``RERUNS`` times. Any other
non-zero exit stops ``all``. The control (the release at 3.8 m, the position
already run) is made first and compared with the file of record by
``compare_runs.file_differences``; ``all`` stops if a dataset differs, since
every other run rests on it. The tables check it again from the files.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))

import configs110  # noqa: E402 -- follows sys.path.insert
from compare_runs import file_differences  # noqa: E402

RESULTS = ROOT / "results" / "builder110"
CONFIGS = RESULTS / "configs"
RUNS = RESULTS / "runs"
LINUX = Path.home() / "scratch110"
PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
SCRIPT = ROOT / "scripts" / "run_scenario.py"
FLOWS_FROM = ROOT / "results" / "builder108" / "runs" / "cuda" / "dust_320x120.h5"
CONTROL = configs110.run_name(*configs110.CONTROL)
RERUNS = 2
# How a death of the device's context reads in a log (prompt 105b, prompt 107).
DEVICE_DEATH = ("719", "unspecified launch failure")
# The control's items that may differ from the file of record: the stored
# scenario file and its two hashes (the event's name), the event's name in the
# arrival record, and what a run measures (counted apart by file_differences).
CONTROL_DATASETS_ALLOWED = ("config/yaml",)
CONTROL_ATTRIBUTES_ALLOWED = (
    "arrival@event_names",
    "config@sha256",
    "config@restart_sha256",
)


def run_path(name: str) -> Path:
    """A run's file in the records."""
    return RUNS / f"{name}.h5"


def record_path(name: str) -> Path:
    """A run's record."""
    return RUNS / f"{name}.json"


def environment() -> dict:
    """The run's software and device, as prompt 108's records give them."""
    import numpy as np

    out: dict = {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "NPY_DISABLE_CPU_FEATURES": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
    }
    try:
        import _cfdcore

        out["cfdcore"] = _cfdcore.__file__
    except ImportError as exc:
        out["cfdcore"] = f"not importable: {exc}"
    head = (ROOT / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = ROOT / ".git" / head[5:]
        out["commit"] = ref.read_text().strip() if ref.exists() else head
    else:
        out["commit"] = head
    return out


def died_on_device(log: Path) -> bool:
    """Whether a run's log shows the device's context dying."""
    text = log.read_text(encoding="utf-8", errors="replace")
    return any(mark in text for mark in DEVICE_DEATH)


def run_one(name: str) -> int:
    """One run through the runner, made again from the start after an error 719."""
    config = CONFIGS / f"{name}.yaml"
    if not config.exists():
        raise SystemExit(f"{config} is absent: run configs110.py first")
    RUNS.mkdir(parents=True, exist_ok=True)
    LINUX.mkdir(parents=True, exist_ok=True)
    linux = LINUX / f"{name}.h5"
    log = RUNS / f"{name}.log"
    attempts: list[dict] = []
    for attempt in range(RERUNS + 1):
        for p in (linux, linux.with_name(f"{name}.checkpoint.h5")):
            if p.exists():
                p.unlink()
        args = [str(config), "--out", str(linux), "--flows-from", str(FLOWS_FROM)]
        started = time.perf_counter()
        with log.open("w", encoding="utf-8") as out:
            done = subprocess.run(
                [str(PYTHON), "-u", str(SCRIPT), *args],
                cwd=ROOT,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=False,
            )
        wall = time.perf_counter() - started
        attempts.append({"exit": done.returncode, "wall_seconds": wall})
        print(f"{name}: attempt {attempt + 1} exit {done.returncode} {wall:.1f} s")
        if done.returncode == 0 or not died_on_device(log):
            break
        shutil.copy2(log, RUNS / f"{name}.attempt{attempt + 1}.log")
    if done.returncode == 0:
        shutil.copy2(linux, run_path(name))
    record = {
        "name": name,
        "exit": done.returncode,
        "attempts": attempts,
        "wall_seconds": attempts[-1]["wall_seconds"],
        "flows_from": str(FLOWS_FROM.relative_to(ROOT)),
        "config": str(config.relative_to(ROOT)),
        "finished": datetime.now().isoformat(timespec="seconds"),
        **environment(),
    }
    record_path(name).write_text(json.dumps(record, indent=1) + "\n")
    return done.returncode


def control_differences() -> dict:
    """The control's file against the file of record, item by item."""
    found = file_differences(FLOWS_FROM, run_path(CONTROL))
    datasets = [d for d in found.datasets if d not in CONTROL_DATASETS_ALLOWED]
    attributes = [a for a in found.attributes if a not in CONTROL_ATTRIBUTES_ALLOWED]
    result = {
        "only_record": list(found.only_first),
        "only_control": list(found.only_second),
        "datasets_differing": list(found.datasets),
        "attributes_differing": list(found.attributes),
        "allowed": list(found.allowed),
        "measured": found.measured,
        "unexpected": [
            *found.only_first,
            *found.only_second,
            *datasets,
            *attributes,
        ],
    }
    (RESULTS / "control.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv: list[str]) -> int:
    """Dispatch the stage; return the exit status."""
    if not argv:
        print(__doc__)
        return 2
    stage = argv[0]
    if stage == "run" and len(argv) == 2:
        return run_one(argv[1])
    if stage == "control":
        result = control_differences()
        print(json.dumps(result, indent=1))
        return 1 if result["unexpected"] else 0
    if stage == "all":
        for name in configs110.names():
            record = record_path(name)
            if record.exists() and json.loads(record.read_text())["exit"] == 0:
                print(f"{name}: made, skipped")
            else:
                status = run_one(name)
                if status != 0:
                    print(f"{name}: exit {status}; stopping")
                    return status
            if name == CONTROL:
                result = control_differences()
                if result["unexpected"]:
                    print("the control differs from the file of record:")
                    print(json.dumps(result, indent=1))
                    return 1
                print("the control equals the file of record in every dataset")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

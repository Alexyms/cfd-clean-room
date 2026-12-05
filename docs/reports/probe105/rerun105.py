"""Round 1 of prompt 105 (105b): the runs made again at the round's head, and the run left open.

    python docs/reports/probe105/rerun105.py configs
    python docs/reports/probe105/rerun105.py runs
    python docs/reports/probe105/rerun105.py compare
    python docs/reports/probe105/rerun105.py end-to-end

Run under WSL2 (``results/builder105/py.sh``), with the installed ``_cfdcore`` of the
round's head. Round 1 changed code a ``cuda`` run executes (the device's barriers
and shuffles, the flow solve's departures, and the default form of the coarsest
pseudo-inverse, now the host's), and none a ``core`` run executes, so the ``cuda``
side of round 0's runs is made again and compared with round 0's ``core`` files.

- ``configs``: round 0's scenario files (``results/builder105/configs/``) copied to
  ``results/builder105b/configs/``, which prompt 102's probe reads here.
- ``runs``: the ten product scenarios under ``cuda`` through the script, one after
  another, then prompt 102's door leak restarted from a march checkpoint and
  prompt 105's from its first steady checkpoint; files on the Linux file system,
  copied into ``results/builder105b/runs/`` when each ends (ADR-017 A).
- ``compare``: each new ``cuda`` file against round 0's ``core`` file of the same
  scenario and against round 0's ``cuda`` file; each restarted file against the
  uninterrupted one; into ``rerun.json``.
- ``end-to-end``: the 320x120 dust release through the script under ``core`` and
  then ``cuda``, alone, the device held busy first and its clocks sampled into a
  file through both, the two files compared; into ``end_to_end.json``.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ROUND0 = ROOT / "results" / "builder105"
ROUND1 = ROOT / "results" / "builder105b"
LINUX = Path.home() / "scratch105b"
# Prompt 102's probe reads its configurations and writes its runs here.
os.environ["PROBE102_RESULTS"] = str(ROUND1)
os.environ["PROBE102_RUNS"] = str(LINUX / "runs")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe105"))

import probe105  # noqa: E402 -- the probes' paths are set first

probe102 = probe105.probe102
probe105.RESULTS = ROUND1
probe105.LINUX = LINUX


def configs() -> None:
    """Round 0's scenario files, where prompt 102's probe reads them."""
    target = ROUND1 / "configs"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(ROUND0 / "configs", target)
    print("copied", sorted(p.name for p in target.rglob("*.yaml")))


def runs() -> None:
    """The ten scenarios under cuda, then both restarts, one at a time."""
    for name in probe102.SCENARIOS:
        probe102.run_side("cuda", name)
    probe102.restart()
    probe105.restart_steady()


def _difference(new: Path, old: Path) -> dict:
    d = probe102.difference(new, old)
    return {
        k: d[k]
        for k in (
            "new",
            "old",
            "datasets",
            "only new",
            "only old",
            "differing datasets",
            "differing attributes",
        )
    }


def compare() -> None:
    """Each new cuda file against round 0's core and cuda files; each restart."""
    out: dict = {"scenarios": {}, "restarts": {}}
    for name in probe102.SCENARIOS:
        new = ROUND1 / "runs" / "cuda" / f"{name}.h5"
        out["scenarios"][name] = {
            "against round 0's core": _difference(
                new, ROUND0 / "runs" / "core" / f"{name}.h5"
            ),
            "against round 0's cuda": _difference(
                new, ROUND0 / "runs" / "cuda" / f"{name}.h5"
            ),
            "wall_seconds": json.loads(
                (ROUND1 / "runs" / "cuda" / f"{name}.json").read_text(encoding="utf-8")
            )["wall_seconds"],
        }
        print(
            name, out["scenarios"][name]["against round 0's core"]["differing datasets"]
        )
    restart = probe102.RESTART
    whole = ROUND1 / "runs" / "restart" / f"{restart}.h5"
    pairs = {
        "march checkpoint": ROUND1 / "runs" / "restart" / f"{restart}_restart.h5",
        "steady checkpoint": ROUND1
        / "runs"
        / "restart_steady"
        / f"{restart}_steady.h5",
    }
    for kind, path in pairs.items():
        out["restarts"][kind] = {
            "against the uninterrupted run": _difference(path, whole),
            "the uninterrupted run against round 0's": _difference(
                whole, ROUND0 / "runs" / "restart" / f"{restart}.h5"
            ),
        }
        print(
            kind,
            out["restarts"][kind]["against the uninterrupted run"][
                "differing datasets"
            ],
        )
    probe105.write("rerun.json", out)


def end_to_end() -> None:
    """The 320x120 dust release under core then cuda, alone, clocked, compared."""
    name = "dust320"
    out: dict = {"windows_before": probe105.probe90.windows_load(), "runs": {}}
    samples: list[dict] = []
    paths = {}
    with probe105.sampled_clocks(samples):
        probe105.hold_busy()
        for side in ("core", "cuda"):
            path = LINUX / "end_to_end" / side / f"{name}.h5"
            probe102.fresh(path)
            log = ROUND1 / "end_to_end" / f"{side}_{name}.log"
            start = time.time()
            code, wall = probe102.script(
                [str(probe102.config_path(side, name)), "--out", str(path)], log
            )
            out["runs"][side] = {
                "exit": code,
                "wall_seconds": wall,
                "window": [start, time.time()],
            }
            print(side, code, round(wall, 1), flush=True)
            copy_to = ROUND1 / "end_to_end" / side
            copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy_to / path.name)
            paths[side] = copy_to / path.name
    out["windows_after"] = probe105.probe90.windows_load()
    out["clock_samples"] = len(samples)
    probe105.attach_clocks(out, samples)
    out["cuda against core"] = _difference(paths["cuda"], paths["core"])
    out["core against round 0's core"] = _difference(
        paths["core"], ROUND0 / "runs" / "core" / f"{name}.h5"
    )
    probe105.write("end_to_end.json", out)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    commands = {
        "configs": configs,
        "runs": runs,
        "compare": compare,
        "end-to-end": end_to_end,
    }
    if command not in commands:
        raise SystemExit(f"usage: rerun105.py {'|'.join(commands)}")
    commands[command]()

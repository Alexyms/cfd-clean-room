"""Prompt 108's planted defects: each applied alone to a copy of the tree, its tests run.

    python docs/reports/probe108/plants108.py check
    python docs/reports/probe108/plants108.py run [--device | --no-device] [--only NAME ...]

Run under WSL2 with the Linux environment and the installed ``_cfdcore``.
``check`` applies every plant to the sources and reports one whose text is not
found exactly once. ``run`` unpacks the working tree's files
(``results/builder108/head.tar``, made on Windows by
``git ls-files -c -o --exclude-standard -z | tar --null -cf ... -T -``) to
``~/plants108/head``, and for each plant applies its edits to a fresh copy, runs
its tests with pytest and records whether they failed (the plant caught) into
``results/builder108/plants/<name>.json``. A plant's device tests (marked
``cuda``) run only with ``--device``, alone on the device.

Section 0's plants (prompt 108: the runner's interrupt and its child's end with
it) edit ``scripts/run_scenario.py``.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder108" / "plants"
HEAD_TAR = ROOT / "results" / "builder108" / "head.tar"
SCRATCH = Path.home() / "plants108"
PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
RUNNER = "scripts/run_scenario.py"
INTERRUPT = "tests/test_run_scenario_interrupt.py"


@dataclass(frozen=True)
class Plant:
    """A defect: its edits (file, old text, new text) and the tests that should fail."""

    name: str
    what: str
    edits: tuple[tuple[str, str, str], ...]
    tests: tuple[str, ...]
    device: bool = False


PLANTS: tuple[Plant, ...] = (
    Plant(
        "interrupt_not_passed_on",
        "the runner does not pass the interrupt to its child (it waits out the grace)",
        ((RUNNER, "    child.send_signal(signal.SIGINT)\n", "    pass\n"),),
        (
            f"{INTERRUPT}::TestTheInterrupt::test_an_interrupt_is_passed_on_and_the_child_ends_at_once",
        ),
    ),
    Plant(
        "interrupt_not_passed_on_device",
        "the same, read by the interrupted march on the device",
        ((RUNNER, "    child.send_signal(signal.SIGINT)\n", "    pass\n"),),
        (
            f"{INTERRUPT}::test_an_interrupt_mid_march_leaves_a_file_that_restarts_to_the_whole_run",
        ),
        device=True,
    ),
    Plant(
        "no_kill_after_grace",
        "the runner waits for its interrupted child with no time limit",
        (
            (
                RUNNER,
                "        child.wait(timeout=grace)\n",
                "        child.wait()\n",
            ),
        ),
        (
            f"{INTERRUPT}::TestTheInterrupt::test_a_child_that_ignores_the_interrupt_is_killed_after_the_grace_period",
        ),
    ),
    Plant(
        "no_grace",
        "the interrupted child is killed at once, with no grace period",
        (
            (
                RUNNER,
                "    child.send_signal(signal.SIGINT)\n",
                "    child.kill()\n",
            ),
        ),
        (
            f"{INTERRUPT}::TestTheInterrupt::test_a_child_that_ignores_the_interrupt_is_killed_after_the_grace_period",
        ),
    ),
    Plant(
        "grace_switch_not_read",
        "the grace period's test switch is not read (always GRACE_SECONDS)",
        (
            (
                RUNNER,
                "    text = os.environ.get(GRACE_ENV)\n    if text is None:\n",
                "    text = os.environ.get(GRACE_ENV)\n    if True:\n",
            ),
        ),
        (
            f"{INTERRUPT}::TestTheInterrupt::test_a_child_that_ignores_the_interrupt_is_killed_after_the_grace_period",
            f"{INTERRUPT}::test_the_grace_period_is_thirty_seconds_unless_switched",
        ),
    ),
    Plant(
        "second_interrupt_waits",
        "a second interrupt during the grace period is ignored (the wait goes on)",
        (
            (
                RUNNER,
                "    except KeyboardInterrupt:\n"
                '        say("interrupted again: the child is killed")\n'
                "        child.kill()\n"
                "        child.wait()\n"
                "        raise\n",
                "    except KeyboardInterrupt:\n        child.wait()\n        raise\n",
            ),
        ),
        (
            f"{INTERRUPT}::TestTheInterrupt::test_a_second_interrupt_kills_the_child_at_once",
        ),
    ),
    Plant(
        "no_death_signal",
        "the child does not ask to end with its parent",
        (
            (
                RUNNER,
                "    if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:\n",
                "    if 0 != 0:\n",
            ),
        ),
        (
            f"{INTERRUPT}::TestTheChildEndsWithItsParent::test_a_runner_killed_outright_leaves_no_child_and_frees_the_lock",
            f"{INTERRUPT}::TestTheChildEndsWithItsParent::test_a_child_of_a_living_runner_asks_and_runs_on",
        ),
    ),
    Plant(
        "death_signal_harmless",
        "the child asks for a signal that does not end it (SIGCHLD)",
        (
            (
                RUNNER,
                "    if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0) != 0:\n",
                "    if libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGCHLD), 0, 0, 0) != 0:\n",
            ),
        ),
        (
            f"{INTERRUPT}::TestTheChildEndsWithItsParent::test_a_runner_killed_outright_leaves_no_child_and_frees_the_lock",
        ),
    ),
    Plant(
        "no_parent_check",
        "the child does not check that its runner is still its parent",
        (
            (
                RUNNER,
                "    if os.getppid() != int(parent):\n",
                "    if False:\n",
            ),
        ),
        (
            f"{INTERRUPT}::TestTheChildEndsWithItsParent::test_a_child_whose_runner_died_before_the_request_ends_at_once",
        ),
    ),
    Plant(
        "parent_check_inverted",
        "the child ends where its runner lives",
        (
            (
                RUNNER,
                "    if os.getppid() != int(parent):\n",
                "    if os.getppid() == int(parent):\n",
            ),
        ),
        (
            f"{INTERRUPT}::TestTheChildEndsWithItsParent::test_a_child_of_a_living_runner_asks_and_runs_on",
        ),
    ),
    Plant(
        "request_in_any_process",
        "the request is made in any process that takes the child's path",
        (
            (
                RUNNER,
                '    if parent is None or not sys.platform.startswith("linux"):\n',
                '    if not sys.platform.startswith("linux"):\n',
            ),
        ),
        (f"{INTERRUPT}::test_a_child_not_started_by_the_runner_makes_no_request",),
    ),
    Plant(
        "negative_grace_accepted",
        "a negative grace period is accepted",
        (
            (
                RUNNER,
                "    if not math.isfinite(value) or value < 0.0:\n",
                "    if not math.isfinite(value):\n",
            ),
        ),
        (f"{INTERRUPT}::test_a_grace_period_that_is_not_a_time_is_refused",),
    ),
    Plant(
        "child_not_told_its_parent",
        "the runner does not name itself to its child (no check, no request)",
        (
            (
                RUNNER,
                "                PARENT_ENV: str(os.getpid()),\n",
                "",
            ),
        ),
        (
            f"{INTERRUPT}::TestTheChildEndsWithItsParent::test_a_runner_killed_outright_leaves_no_child_and_frees_the_lock",
        ),
    ),
)


def _tree() -> Path:
    """The working tree's files on the Linux file system, LF throughout."""
    base = SCRATCH / "head"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    with tarfile.open(HEAD_TAR) as tar:
        tar.extractall(base, filter="data")
    for path in base.rglob("*.py"):
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    return base


def _apply(tree: Path, plant: Plant) -> list[str]:
    """Apply PLANT's edits to TREE; the edits whose text is not there exactly once."""
    missing = []
    for rel, old, new in plant.edits:
        path = tree / rel
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            missing.append(f"{rel}: {text.count(old)} matches")
            continue
        path.write_text(text.replace(old, new), encoding="utf-8")
    return missing


def check() -> int:
    """Every plant applies to the checkout's sources exactly once."""
    bad = 0
    for plant in PLANTS:
        scratch = SCRATCH / "check"
        if scratch.exists():
            shutil.rmtree(scratch)
        for rel, _, _ in plant.edits:
            (scratch / rel).parent.mkdir(parents=True, exist_ok=True)
            source = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
            (scratch / rel).write_bytes(source)
        missing = _apply(scratch, plant)
        print(plant.name, "applies" if not missing else f"DOES NOT APPLY {missing}")
        bad += bool(missing)
    return 1 if bad else 0


def run(device: bool | None, only: list[str] | None) -> int:
    """Each plant alone on a fresh copy of the tree, its tests run."""
    head = _tree()
    RESULTS.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NPY_DISABLE_CPU_FEATURES": "X86_V4",
        "CFD_REQUIRE_CUDA": "1",
    }
    env.pop("PYTHONPATH", None)
    for plant in PLANTS:
        if only and plant.name not in only:
            continue
        if device is not None and plant.device != device:
            continue
        tree = SCRATCH / "tree"
        if tree.exists():
            shutil.rmtree(tree)
        shutil.copytree(head, tree)
        missing = _apply(tree, plant)
        record: dict = {"plant": plant.name, "what": plant.what, "missing": missing}
        if not missing:
            done = subprocess.run(
                [
                    str(PYTHON),
                    "-m",
                    "pytest",
                    *plant.tests,
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "--tb=line",
                ],
                cwd=tree,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            tail = done.stdout.strip().splitlines()[-12:]
            record.update(
                {
                    "tests": list(plant.tests),
                    "exit": done.returncode,
                    "caught": done.returncode == 1,
                    "summary": tail[-1] if tail else "",
                    "failures": [
                        x for x in tail if x.startswith(("E ", "/", "FAILED"))
                    ],
                }
            )
        (RESULTS / f"{plant.name}.json").write_text(
            json.dumps(record, indent=1) + "\n", encoding="utf-8"
        )
        print(
            plant.name, "caught" if record.get("caught") else "NOT CAUGHT", flush=True
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch ``check`` and ``run``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    p = sub.add_parser("run")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--device", dest="device", action="store_true", default=None)
    g.add_argument("--no-device", dest="device", action="store_false")
    p.add_argument("--only", nargs="*")
    args = parser.parse_args(argv)
    if args.command == "check":
        return check()
    return run(args.device, args.only)


if __name__ == "__main__":
    sys.exit(main())

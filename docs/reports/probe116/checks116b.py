"""Prompt 116b's counts and runs, written to ``records/round2_checks.json``.

    python docs/reports/probe116/checks116b.py collect --platform windows --scratch DIR
    python docs/reports/probe116/checks116b.py collect --platform wsl --scratch DIR
    python docs/reports/probe116/checks116b.py suites --scratch DIR

``collect`` counts the tests ``pytest tests --collect-only -q`` finds in the
base tree (``DIR/base_a58fcd0``, archived from the base commit when the
Windows run makes it; git runs from Windows only, so the WSL2 run needs the
tree to exist already) and in the checkout, and records the ids added and
removed. ``suites`` runs the six test files, ruff and the system-map check on
this platform and records each result. Both update the record in place.
"""

import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RECORD = HERE / "records" / "round2_checks.json"
BASE = "a58fcd0"
SUITE_FILES = [
    "tests/test_config.py",
    "tests/test_fixed_flow_outlet.py",
    "tests/test_boundary_registry.py",
    "tests/test_scenarios.py",
    "tests/test_system_map.py",
    "tests/test_ci_workflow.py",
]


def load() -> dict:
    """The record so far, or an empty one."""
    if RECORD.exists():
        return json.loads(RECORD.read_text(encoding="utf-8"))
    return {"collected": {}, "added": [], "removed": [], "runs": []}


def save(document: dict) -> None:
    """Write the record."""
    RECORD.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")


def collected(cwd: Path) -> list[str]:
    """The ids pytest collects under ``tests/`` in ``cwd``."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    ids = [line for line in done.stdout.splitlines() if "::" in line]
    assert ids, done.stdout[-2000:] + done.stderr[-2000:]
    return ids


def base_tree(scratch: Path) -> Path:
    """The base commit's tree under ``scratch``, archived on first use."""
    tree = scratch / f"base_{BASE}"
    if tree.exists():
        return tree
    tree.mkdir(parents=True)
    archive = scratch / f"base_{BASE}.tar"
    with archive.open("wb") as handle:
        subprocess.run(
            ["git", "--no-optional-locks", "archive", BASE],
            cwd=ROOT,
            stdout=handle,
            check=True,
        )
    with tarfile.open(archive) as tar:
        tar.extractall(tree, filter="data")
    archive.unlink()
    return tree


def collect(platform: str, scratch: Path) -> None:
    """Count the collected tests before and after on ``platform``."""
    before = collected(base_tree(scratch))
    after = collected(ROOT)
    document = load()
    document["collected"][f"{platform}_before"] = len(before)
    document["collected"][f"{platform}_after"] = len(after)
    document[f"added_{platform}"] = sorted(set(after) - set(before))
    document[f"removed_{platform}"] = sorted(set(before) - set(after))
    document.pop("added", None)
    document.pop("removed", None)
    save(document)
    print(document["collected"], len(document[f"added_{platform}"]))


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run ``command`` in the checkout and return the process."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )


def suites() -> None:
    """Run the six test files, ruff, the map check and the scope check; record each."""
    document = load()
    runs = []
    tests = run(
        [
            sys.executable,
            "-m",
            "pytest",
            *SUITE_FILES,
            "-q",
            "-p",
            "no:cacheprovider",
            "-W",
            "ignore",
        ]
    )
    runs.append(
        {
            "check": "the six test files named by the prompt, on Windows",
            "result": tests.stdout.strip().splitlines()[-1],
        }
    )
    for label, command in [
        (
            "ruff format --check .",
            [sys.executable, "-m", "ruff", "format", "--check", "."],
        ),
        ("ruff check .", [sys.executable, "-m", "ruff", "check", "."]),
        (
            "scripts/gen_system_map.py --check",
            [sys.executable, "scripts/gen_system_map.py", "--check"],
        ),
    ]:
        done = run(command)
        last = (done.stdout.strip() or done.stderr.strip()).splitlines()[-1]
        runs.append({"check": label, "result": f"exit {done.returncode}: {last}"})
    # Every path the branch changed since the base, committed or not, and the
    # new files the second commit will hold.
    changed = run(["git", "--no-optional-locks", "diff", "--name-only", BASE])
    new = run(
        ["git", "--no-optional-locks", "ls-files", "--others", "--exclude-standard"]
    )
    paths = sorted(set(changed.stdout.split()) | set(new.stdout.split()))
    runs.append(
        {
            "check": f"paths changed since {BASE}, committed or new",
            "result": "; ".join(paths),
        }
    )
    document["runs"] = runs
    save(document)
    for row in runs:
        print(row["check"], "->", row["result"])


def main() -> int:
    """Dispatch ``collect`` or ``suites``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "suites"])
    parser.add_argument("--platform", choices=["windows", "wsl"])
    parser.add_argument("--scratch", type=Path)
    arguments = parser.parse_args()
    if arguments.action == "collect":
        collect(arguments.platform, arguments.scratch)
    else:
        suites()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Prompt 112d's plants: each defect applied to a scratch copy, the tool's tests run.

    python docs/reports/probe112/plants112d.py --scratch DIR --out records/round3_plants.json

Run under WSL2 in the project's venv, as CI's test job runs the file: the
kernel class skips (``CFD_SYSML_ROOT`` is pointed at nothing, so the launcher
finds no environment) and no namespace variable is set. ``DIR`` is an empty
folder outside the checkout, on the Linux file system. The script archives
HEAD into one tree per plant (and one for the clean run), changes a few lines
of ``scripts/sysml_tool.py`` in a tree, runs ``tests/test_sysml_tool.py``
there, and records which tests failed. The checkout is never touched, so a
plant cannot be left behind in it.

P1's tree is also run with a failing ``unshare`` first on ``PATH`` on the test
CI failed (``test_a_model_holding_a_url_stops_every_command``), which shows
the plant brings back CI's failure.
"""

import argparse
import json
import os
import stat
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FILE = "tests/test_sysml_tool.py"
TOOL = "scripts/sysml_tool.py"
WORKERS = 3  # at most three pytest processes at a time (.claude/commands/cfd-test.md)
# The tests prompt 112d added or edited, by name without their cases.
NEW_TESTS = (
    "TestCommandLine::test_the_scan_comes_before_the_namespace",
    "TestKernelGuardInTheEnvironment::test_the_opt_out_off_actions_is_refused_by_the_rule",
    "TestKernelGuardInTheEnvironment::test_the_opt_out_off_actions_is_refused_before_any_kernel",
    "TestKernelGuardInTheEnvironment::test_the_opt_out_off_actions_is_refused_by_every_command",
    "TestKernelGuardInTheEnvironment::test_the_honoured_opt_out_is_announced_once",
    "TestKernelGuardInTheEnvironment::test_no_announcement_when_the_namespace_is_required",
    "TestKernelGuardInTheEnvironment::test_the_explicit_opt_out_runs_without_the_namespace",
)
CI_TEST = "TestCommandLine::test_a_model_holding_a_url_stops_every_command"
UNSHARE_LINE = "unshare: write failed /proc/self/uid_map: Operation not permitted"

SCAN = "        scan_local_only(model_files(paths.model_dir))\n"
PIN = (
    '        if args.command == "pin-address":\n'
    "            return pin_address(check_only=args.check)\n"
)
RERUN = (
    "        if (\n"
    "            starts_kernel\n"
    "            and namespace_required()\n"
    '            and sys.platform.startswith("linux")\n'
    '            and os.environ.get(NAMESPACE_MARK) != "1"\n'
    "        ):\n"
    "            # Run this command again inside a loopback-only network namespace, so\n"
    "            # the kernel and its client share a loopback and reach nothing else.\n"
    "            given = list(sys.argv[1:] if argv is None else argv)\n"
    "            return subprocess.run(\n"
    "                namespace_command(given),\n"
    '                env={**os.environ, NAMESPACE_MARK: "1"},\n'
    "                check=False,\n"
    "            ).returncode\n"
)
ACTIONS = '    if os.environ.get(CI_ENV, "").strip().lower() == "true":\n'
ANNOUNCE = (
    "        if not namespace_required():\n"
    "            print(NAMESPACE_OFF_NOTICE, file=sys.stderr)\n"
)

PLANTS = [
    {
        "id": "P1",
        "what": "the re-run in the namespace placed before the scan",
        "edits": [[RERUN, ""], [SCAN, RERUN + SCAN]],
    },
    {
        "id": "P2",
        "what": "the pin-address branch placed before the scan",
        "edits": [[PIN, ""], [SCAN, PIN + SCAN]],
    },
    {
        "id": "P3",
        "what": "the GITHUB_ACTIONS condition dropped: off honoured anywhere",
        "edits": [[ACTIONS + "        return False\n", "    return False\n"]],
    },
    {
        "id": "P4",
        "what": "GITHUB_ACTIONS read as present, not as true",
        "edits": [[ACTIONS, "    if CI_ENV in os.environ:\n"]],
    },
    {
        "id": "P5",
        "what": "the refusal in main alone; namespace_required honours off anywhere",
        "edits": [
            [ACTIONS + "        return False\n", "    return False\n"],
            [
                ANNOUNCE,
                '        if os.environ.get(NAMESPACE_ENV, "").strip().lower() == "off" and (\n'
                '            os.environ.get(CI_ENV, "").strip().lower() != "true"\n'
                "        ):\n"
                "            raise ToolError(\n"
                '                f"{NAMESPACE_ENV}=off is honoured only on GitHub Actions; "\n'
                '                "nothing was started."\n'
                "            )\n" + ANNOUNCE,
            ],
        ],
    },
    {
        "id": "P6",
        "what": "the announcement removed",
        "edits": [[ANNOUNCE, "        namespace_required()\n"]],
    },
    {
        "id": "P7",
        "what": "the announcement printed whenever the variable is set",
        "edits": [
            [
                ANNOUNCE,
                "        namespace_required()\n"
                "        if NAMESPACE_ENV in os.environ:\n"
                "            print(NAMESPACE_OFF_NOTICE, file=sys.stderr)\n",
            ]
        ],
    },
    {
        "id": "P8",
        "what": "the announcement only for a command that starts a kernel (builder's own)",
        "edits": [
            [
                ANNOUNCE,
                "        if not namespace_required() and starts_kernel:\n"
                "            print(NAMESPACE_OFF_NOTICE, file=sys.stderr)\n",
            ]
        ],
    },
]


def make_tree(destination: Path) -> None:
    """Archive HEAD into ``destination``."""
    destination.mkdir(parents=True)
    archive = destination.parent / f"{destination.name}.tar"
    with archive.open("wb") as handle:
        subprocess.run(
            ["git", "--no-optional-locks", "archive", "HEAD"],
            cwd=ROOT,
            stdout=handle,
            check=True,
        )
    with tarfile.open(archive) as tar:
        tar.extractall(destination, filter="data")
    archive.unlink()


def failing_unshare(directory: Path) -> Path:
    """A directory holding an ``unshare`` that fails as on CI's runner."""
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / "unshare"
    script.write_text(
        f'#!/bin/sh\necho "{UNSHARE_LINE}" >&2\nexit 1\n', encoding="utf-8"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return directory


def test_environment(path_first: Path | None = None) -> dict[str, str]:
    """CI's test job's view: no namespace variable, no toolchain environment."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CFD_SYSML_ROOT="/nonexistent")
    for name in (
        "CFD_SYSML_NETWORK_NAMESPACE",
        "CFD_SYSML_IN_NAMESPACE",
        "GITHUB_ACTIONS",
        "CFD_REQUIRE_SYSML",
        "MAMBA_EXE",
        "MAMBA_ROOT_PREFIX",
    ):
        env.pop(name, None)
    if path_first is not None:
        env["PATH"] = f"{path_first}{os.pathsep}{env['PATH']}"
    return env


def run_tests(
    tree: Path, label: str, selection: str = FILE, path_first: Path | None = None
) -> dict:
    """Run the selection in ``tree`` and return what failed, with each message."""
    junit = tree.parent / f"{label}.xml"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            selection,
            "-q",
            "-p",
            "no:cacheprovider",
            "-W",
            "ignore",
            f"--junitxml={junit}",
        ],
        cwd=tree,
        env=test_environment(path_first),
        capture_output=True,
        text=True,
    )
    failed: dict[str, str] = {}
    total = skipped = 0
    for case in ET.parse(junit).getroot().iter("testcase"):
        total += 1
        if case.find("skipped") is not None:
            skipped += 1
        bad = case.find("failure")
        bad = case.find("error") if bad is None else bad
        if bad is None:
            continue
        name = f"{case.get('classname').split('.')[-1]}::{case.get('name')}"
        # The first line of pytest's message names the assertion that failed.
        failed[name] = (bad.get("message") or "").splitlines()[0][:240]
    new = {k: v for k, v in failed.items() if k.split("[")[0] in NEW_TESTS}
    return {
        "exit": process.returncode,
        "tests": total,
        "skipped": skipped,
        "failed": len(failed),
        "new_failed": dict(sorted(new.items())),
        "others_failed": sorted(k for k in failed if k not in new),
    }


def one(args: tuple[dict | None, Path]) -> dict:
    """Apply a plant (None for the clean run) to its tree, run, and record."""
    plant, tree = args
    record = dict(plant or {"id": "clean", "what": "no plant", "edits": []})
    target = tree / TOOL
    text = target.read_text(encoding="utf-8")
    for old, new in record["edits"]:
        assert text.count(old) == 1, (record["id"], old)
        text = text.replace(old, new)
    target.write_text(text, encoding="utf-8", newline="\n")
    record.pop("edits")
    record.update(run_tests(tree, record["id"]))
    if record["id"] in ("clean", "P1"):
        # CI's own failure, with the failing unshare first on PATH.
        ci = run_tests(
            tree,
            f"{record['id']}_ci",
            f"{FILE}::{CI_TEST}",
            # One directory per run, so two runs never write one script.
            failing_unshare(tree.parent / f"fake_bin_{record['id']}"),
        )
        record["ci_test_with_failing_unshare"] = {
            "failed": ci["failed"],
            "message": _message(tree.parent / f"{record['id']}_ci.xml"),
        }
    return record


def _message(junit: Path) -> str | None:
    """The first line of the one test's failure message, None when it passed."""
    for case in ET.parse(junit).getroot().iter("testcase"):
        bad = case.find("failure")
        bad = case.find("error") if bad is None else bad
        if bad is not None:
            return (bad.get("message") or "").splitlines()[0]
    return None


def main() -> int:
    """Make the trees, run the plants three at a time, write the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.scratch.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(
        ["git", "--no-optional-locks", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    jobs = [(None, arguments.scratch / "clean")] + [
        (plant, arguments.scratch / plant["id"]) for plant in PLANTS
    ]
    for _, tree in jobs:
        make_tree(tree)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(one, jobs))
    document = {
        "commit": head,
        "file": FILE,
        "platform": sys.platform,
        "new_tests": list(NEW_TESTS),
        "runs": results,
    }
    arguments.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    for row in results:
        print(
            row["id"],
            row["tests"],
            "failed",
            row["failed"],
            "new",
            len(row["new_failed"]),
        )
        for name, message in row["new_failed"].items():
            print("   ", name, "|", message)
        if row["others_failed"]:
            print("    others:", row["others_failed"])
        if "ci_test_with_failing_unshare" in row:
            print("    CI test, failing unshare:", row["ci_test_with_failing_unshare"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

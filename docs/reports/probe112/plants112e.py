"""Plants for the two tests fixed after prompt 112d's test.

    python docs/reports/probe112/plants112e.py --scratch DIR --out records/round3_fix_plants.json

Run once on Windows and once under WSL2 with the project's venv; each run adds
its own platform's entry to the record. ``DIR`` is an empty folder outside the
checkout, with no ``.cache`` or ``generated`` folder above it (``model_files``
would find no model there), and under WSL2 on the Linux file system. The script
archives HEAD there, puts the checkout's ``tests/test_sysml_tool.py`` over the
archived one, and for each plant changes ``scripts/sysml_tool.py``, runs the
file, restores the tool and runs the file again. The checkout is never
changed, so a plant cannot be left behind in it.

The kernel class skips (``CFD_SYSML_ROOT`` is pointed at nothing). The file is
run with no namespace variable, as CI's test job had it in round 3, and with
the sysml job's two variables set.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FILE = "tests/test_sysml_tool.py"
TOOL = "scripts/sysml_tool.py"
GUARD = "TestKernelGuardInTheEnvironment::"
SETTINGS = {
    "no namespace variable": {},
    "sysml job variables": {
        "CFD_SYSML_NETWORK_NAMESPACE": "off",
        "GITHUB_ACTIONS": "true",
    },
}

STARTS = '    starts_kernel = not (args.command == "views" and args.check)\n'
PIN = (
    '        if args.command == "pin-address":\n'
    "            return pin_address(check_only=args.check)\n"
)
RULE = (
    "        if not namespace_required():\n"
    "            print(NAMESPACE_OFF_NOTICE, file=sys.stderr)\n"
)

PLANTS = [
    {
        "id": "R",
        "what": "views --check made to enter the namespace",
        "edits": [[STARTS, "    starts_kernel = True\n"]],
        "target": GUARD + "test_the_read_only_check_starts_no_namespace",
    },
    {
        "id": "A",
        "what": "the pin-address branch placed above the opt-out rule",
        "edits": [[PIN, ""], [RULE, PIN + RULE]],
        "target": GUARD + "test_the_opt_out_off_actions_is_refused_by_every_command",
    },
]


def make_tree(destination: Path) -> str:
    """Archive HEAD, overlay the checkout's test file, and return its blob id."""
    destination.mkdir(parents=True)
    archive = destination.parent / f"{destination.name}.tar"
    with archive.open("wb") as handle:
        subprocess.run(
            ["git", "-c", "safe.directory=*", "--no-optional-locks", "archive", "HEAD"],
            cwd=ROOT,
            stdout=handle,
            check=True,
        )
    with tarfile.open(archive) as tar:
        tar.extractall(destination, filter="data")
    archive.unlink()
    # Read as text so that both platforms test, and name, the same LF content.
    data = (ROOT / FILE).read_text(encoding="utf-8").encode("utf-8")
    (destination / FILE).write_bytes(data)
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def run_tests(tree: Path, label: str, setting: str) -> dict:
    """Run the test file in ``tree`` and return the counts and what failed."""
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
    env.update(SETTINGS[setting])
    junit = tree.parent / f"{label}.xml"
    junit.unlink(missing_ok=True)
    command = [sys.executable, "-m", "pytest", FILE, "-q", "-p", "no:cacheprovider"]
    subprocess.run(
        [*command, "-W", "ignore", f"--junitxml={junit}"],
        cwd=tree,
        env=env,
        capture_output=True,
        text=True,
    )
    failed: dict[str, str] = {}
    total = skipped = 0
    for case in ET.parse(junit).getroot().iter("testcase"):
        total += 1
        skipped += case.find("skipped") is not None
        bad = case.find("failure")
        bad = case.find("error") if bad is None else bad
        if bad is not None:
            name = f"{case.get('classname').split('.')[-1]}::{case.get('name')}"
            failed[name] = (bad.get("message") or "").splitlines()[0][:200]
    return {"tests": total, "skipped": skipped, "failed": failed}


def main() -> int:
    """Run the plants in one tree, one after another, and add to the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    tree = arguments.scratch / "tree"
    blob = make_tree(tree)
    tool = tree / TOOL
    original = tool.read_bytes()
    text = original.decode("utf-8").replace("\r\n", "\n")

    runs = []
    holds = True
    for plant in PLANTS:
        planted = text
        for old, new in plant["edits"]:
            assert planted.count(old) == 1, (plant["id"], old)
            planted = planted.replace(old, new)
        for setting in SETTINGS:
            tool.write_text(planted, encoding="utf-8", newline="\n")
            with_plant = run_tests(tree, f"{plant['id']}_planted", setting)
            tool.write_bytes(original)
            reverted = run_tests(tree, f"{plant['id']}_reverted", setting)
            caught = [
                name
                for name in with_plant["failed"]
                if name.split("[")[0] == plant["target"]
            ]
            holds &= bool(caught) and not reverted["failed"]
            runs.append(
                {
                    "id": plant["id"],
                    "what": plant["what"],
                    "setting": setting,
                    "target": plant["target"],
                    "planted": with_plant,
                    "reverted": reverted,
                }
            )
            print(
                f"{plant['id']} [{setting}] planted: {len(with_plant['failed'])} failed "
                f"({len(caught)} of the target); reverted: {len(reverted['failed'])} "
                f"failed of {reverted['tests']}, {reverted['skipped']} skipped"
            )
            for name, message in with_plant["failed"].items():
                print("   ", name, "|", message)

    head = subprocess.run(
        ["git", "-c", "safe.directory=*", "--no-optional-locks", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    record = (
        json.loads(arguments.out.read_text(encoding="utf-8"))
        if arguments.out.exists()
        else {}
    )
    record[sys.platform] = {
        "source_commit": head,
        "test_file_blob": blob,
        "file": FILE,
        "runs": runs,
    }
    arguments.out.write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return 0 if holds else 1


if __name__ == "__main__":
    sys.exit(main())

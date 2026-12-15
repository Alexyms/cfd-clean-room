"""Plants for preamble b's two tests (prompt 113): the notice on every command, and off Linux.

    python docs/reports/probe113/plants113.py SCRATCH

Each plant changes one line of ``scripts/sysml_tool.py`` in its own
``git archive`` copy of HEAD, and the tool's guard class runs there; the
checkout is never changed. The record is ``records/preamble_plants.json``.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
TOOL = "scripts/sysml_tool.py"
NOTICE = '        if not namespace_required() and sys.platform.startswith("linux"):\n'
PLANTS = [
    {"id": "clean", "what": "no plant", "new": None},
    {
        "id": "P8",
        "what": "the notice only for a command that starts a kernel (prompt 112d's survivor)",
        "new": '        if not namespace_required() and sys.platform.startswith("linux") and starts_kernel:\n',
    },
    {
        "id": "B2",
        "what": "the notice printed on every platform (the platform condition dropped)",
        "new": "        if not namespace_required():\n",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    rows = []
    for plant in PLANTS:
        tree = args.scratch / plant["id"]
        tree.mkdir(parents=True, exist_ok=True)
        archive = args.scratch / f"{plant['id']}.tar"
        subprocess.run(
            ["git", "archive", f"--output={archive}", "HEAD"], cwd=ROOT, check=True
        )
        with tarfile.open(archive) as tar:
            tar.extractall(tree, filter="data")
        archive.unlink()
        if plant["new"] is not None:
            target = tree / TOOL
            text = target.read_text(encoding="utf-8")
            assert text.count(NOTICE) == 1
            target.write_text(text.replace(NOTICE, plant["new"]), encoding="utf-8")
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/test_sysml_tool.py",
                "-q",
                "-p",
                "no:cacheprovider",
                "--tb=no",
                "-k",
                "TestKernelGuardInTheEnvironment",
            ],
            cwd=tree,
            capture_output=True,
            text=True,
            check=False,
            env=dict(
                os.environ, CFD_SYSML_ROOT="/nonexistent", PYTHONDONTWRITEBYTECODE="1"
            ),
        )
        failed = sorted(set(re.findall(r"FAILED (\S+)", done.stdout)))
        last = done.stdout.strip().splitlines()[-1]
        rows.append(
            {
                "id": plant["id"],
                "what": plant["what"],
                "summary": last,
                "failed": failed,
            }
        )
        print(plant["id"], last)
    (HERE / "records" / "preamble_plants.json").write_text(
        json.dumps({"head": head, "platform": sys.platform, "plants": rows}, indent=1)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

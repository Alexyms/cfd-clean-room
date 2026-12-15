"""The suite's collected counts before and after prompt 113, on this platform.

    python docs/reports/probe113/counts113.py SCRATCH --platform windows|wsl [--base REV --name NAME]

The base (``ee6f8e8``, main before the prompt, unless ``--base`` names
another: prompt 113b's round starts at ``7850f3d``) is archived into SCRATCH
and collected there; the head is collected in the checkout. Each count is the
"N tests collected" line of ``pytest --collect-only -q``. The record is
``records/<name>_<platform>.json`` (``counts`` unless ``--name`` says);
``tables113.py`` makes table T7 from prompt 113's and T12 from round 1's.
"""

import argparse
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = "ee6f8e8"


def collected(cwd: Path) -> int:
    """The number of tests pytest collects under ``tests/`` in ``cwd``."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    match = re.search(r"(\d+) tests? collected", done.stdout)
    assert match, done.stdout[-2000:] + done.stderr[-2000:]
    return int(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--name", default="counts")
    args = parser.parse_args()
    base = args.scratch / f"base_{args.base}_{args.platform}"
    if not base.exists():
        base.mkdir(parents=True)
        archive = args.scratch / f"base_{args.base}_{args.platform}.tar"
        subprocess.run(
            ["git", "archive", "--format=tar", f"--output={archive}", args.base],
            cwd=ROOT,
            check=True,
        )
        with tarfile.open(archive) as tar:
            tar.extractall(base, filter="data")
        archive.unlink()
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    record = {
        "platform": args.platform,
        "base": args.base,
        "head": head,
        "before": collected(base),
        "after": collected(ROOT),
    }
    record["added"] = record["after"] - record["before"]
    (HERE / "records" / f"{args.name}_{args.platform}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(record)


if __name__ == "__main__":
    main()

"""The suite's collected tests before and after prompt 114, on this platform.

    python docs/reports/probe114/counts114.py SCRATCH --platform windows|wsl [--base REV]

The base (``b184abe``, main before the prompt, unless ``--base`` names
another) is archived into SCRATCH and collected there; the head is collected
in the checkout. Each side's test ids come from ``pytest --collect-only -q``;
the record, ``records/counts_<platform>.json``, gives both counts and the ids
added and removed. ``tables114.py`` makes table T9 from it.
"""

import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = "b184abe"


def collected(cwd: Path) -> list[str]:
    """The ids pytest collects under ``tests/`` in ``cwd``."""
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
    ids = [line for line in done.stdout.splitlines() if "::" in line]
    assert ids, done.stdout[-2000:] + done.stderr[-2000:]
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--base", default=BASE)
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
    ).stdout.strip()
    before, after = collected(base), collected(ROOT)
    record = {
        "platform": args.platform,
        "base": args.base,
        "head": head,
        "before": len(before),
        "after": len(after),
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
    }
    (HERE / "records" / f"counts_{args.platform}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print({k: (len(v) if isinstance(v, list) else v) for k, v in record.items()})


if __name__ == "__main__":
    main()

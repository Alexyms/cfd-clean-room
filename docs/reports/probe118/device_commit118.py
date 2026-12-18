"""Which commit prompt 117's device run of record ran on, read from its run file (preamble b).

    python docs/reports/probe118/device_commit118.py --run RUN.h5 --tree TREE \
        --against ARCHIVE --commit HASH \
        --out docs/reports/probe118/records/device_commit.json

``RUN.h5`` is the run file the device run wrote (prompt 117's
``docs/reports/probe117/device117.py``), ``TREE`` the scratch tree it ran in,
and ``ARCHIVE`` a folder holding ``git archive HASH`` of the commit the
report names. The record holds the provenance the run file's ``/config``
stores, read with h5py and not through the run file's module, and, file by
file, whether the scratch tree's sources, configurations, validation cases
and core sources equal the archive's, line endings set aside (the archive is
made on Windows).
"""

import argparse
import json
import sys
from pathlib import Path

import h5py

# What a run reads: the Python sources, the configurations, the validation
# cases and the compiled core's sources.
FOLDERS = ("src", "configs", "validation", "core")
SUFFIXES = {".py", ".yaml", ".cpp", ".hpp", ".cu", ".cuh", ".txt", ".h"}


def provenance(run: Path) -> dict[str, str]:
    """The provenance attributes of the run file's ``/config``, as text."""
    with h5py.File(run, "r") as handle:
        attrs = handle["config"].attrs
        return {
            name: str(attrs[name])
            for name in ("commit", "started", "machine", "device_stages")
            if name in attrs
        }


def compared(tree: Path, against: Path) -> dict[str, object]:
    """Every file of ``FOLDERS`` the archive holds, against the tree's copy."""
    names = sorted(
        path.relative_to(against).as_posix()
        for folder in FOLDERS
        for path in (against / folder).rglob("*")
        if path.is_file() and path.suffix in SUFFIXES
    )
    missing, differ = [], []
    for name in names:
        mine = tree / name
        if not mine.is_file():
            missing.append(name)
        elif mine.read_bytes().replace(b"\r\n", b"\n") != (
            (against / name).read_bytes().replace(b"\r\n", b"\n")
        ):
            differ.append(name)
    return {"files": len(names), "missing": missing, "differ": differ}


def main() -> int:
    """Read the run file and compare the trees; write the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--against", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    document = {
        "run_file": provenance(arguments.run),
        "compared_with": arguments.commit,
        **compared(arguments.tree, arguments.against),
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=1))
    return 0 if not (document["missing"] or document["differ"]) else 1


if __name__ == "__main__":
    sys.exit(main())

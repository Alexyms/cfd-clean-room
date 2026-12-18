"""Prompt 118's tables, generated from the records and the committed files.

    python docs/reports/probe118/tables118.py          # write tables118.md
    python docs/reports/probe118/tables118.py --check  # exit 1 if it differs

T1 the preamble's plants (``records/plants_*.json``); T2 the device run's
provenance (``records/device_commit.json``); T3 what the model holds before
and after the slice, read from ``System-model/generated/RECONCILIATION.md`` at
the branch's base and at HEAD; T4 the ledger's coverage of the SYSTEM.md text
the slice covers, from SYSTEM.md at the base and the ledger's own rows; T5 the
counts and checks (``records/counts.json``).
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECORDS = HERE / "records"
OUT = HERE / "tables118.md"
BASE = "50dedcd"
LEDGER = ROOT / "docs" / "model_migration" / "ledger_operate.md"
RECONCILIATION = "System-model/generated/RECONCILIATION.md"
# The SYSTEM.md lines the slice covers (prompt 118): section 2.4's rows of
# REQ-A01 to REQ-A05 and REQ-A07, section 3.2's three rows, section 3.3,
# section 3.4's four rows and section 4's two blocks.
COVERED = (
    (85, 89),
    (91, 91),
    (208, 208),
    (213, 214),
    (218, 226),
    (243, 243),
    (246, 246),
    (252, 252),
    (256, 256),
    (1775, 1964),
)
PLANT_FILES = (
    ("a, the reference", "plants_a_reference.json"),
    ("a, the CPU core (WSL2)", "plants_a_core.json"),
    ("b", "plants_b.json"),
    ("c", "plants_c.json"),
)


def git_show(path: str, commit: str = BASE) -> str:
    """A file's text at a commit."""
    return subprocess.run(
        ["git", "--no-optional-locks", "show", f"{commit}:{path}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout


def short(node: str) -> str:
    """A test node without its file."""
    return node.split("::", 1)[1] if "::" in node else node


def plants() -> list[str]:
    """T1: each plant, what it must fail and what failed."""
    lines = [
        "## T1. The preamble's plants",
        "",
        "Each plant is one line changed in a scratch copy of the commit named "
        "(`plants118.py`), its tests run there. Watched tests are the ones this "
        "prompt adds or names; any other failure is listed beside them.",
        "",
        "| Group | Commit | Plant | File, line | Defect | Tests run | Must fail | "
        "Watched tests that fail | Met | Other tests that fail |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for group, name in PLANT_FILES:
        document = json.loads((RECORDS / name).read_text(encoding="utf-8"))
        for run in document["runs"]:
            where = "-" if run["file"] == "-" else f"`{run['file']}` {run['line']}"
            must = "<br>".join(f"`{short(n)}`" for n in run["must_fail"]) or "none"
            failed = (
                "<br>".join(f"`{short(n)}`" for n in run["failed_watched"]) or "none"
            )
            others = len(run["others_failed"])
            lines.append(
                f"| {group} | {document['commit']} | {run['id']} | {where} | "
                f"{run['what']} | {run['tests']} | {must} | {failed} | {run['met']} | "
                f"{others} |"
            )
    return lines


def device() -> list[str]:
    """T2: the device run's provenance and its sources."""
    document = json.loads((RECORDS / "device_commit.json").read_text(encoding="utf-8"))
    run = document["run_file"]
    return [
        "## T2. Prompt 117's device run: the commit it ran on",
        "",
        "`device_commit118.py`: the run file's `/config` read with h5py, and the "
        "scratch tree the run was made in compared file by file with "
        f"`git archive {document['compared_with']}`.",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| `/config` commit | `{run['commit']}` |",
        f"| `/config` started | {run['started']} |",
        f"| `/config` machine | {run['machine']} |",
        f"| `/config` device stages | {run['device_stages']} |",
        f"| Compared with | `{document['compared_with']}` |",
        f"| Files compared | {document['files']} |",
        f"| Missing from the tree | {len(document['missing'])} |",
        f"| Differing | {len(document['differ'])} |",
    ]


def holds(text: str) -> dict[str, str]:
    """The "What the model holds" table of a RECONCILIATION.md."""
    section = text.split("## What the model holds")[1].split("\n## ")[0]
    return {
        cells[0]: cells[1]
        for line in section.splitlines()
        if line.startswith("| ")
        and not line.startswith(("| Kind", "|---"))
        and (cells := [c.strip() for c in line.strip("|").split("|")])
    }


def model_counts() -> list[str]:
    """T3: what the model holds at the base and at HEAD."""
    before = holds(git_show(RECONCILIATION))
    after = holds((ROOT / RECONCILIATION).read_text(encoding="utf-8"))
    lines = [
        "## T3. What the model holds",
        "",
        f"`{RECONCILIATION}` at `{BASE}` and at HEAD.",
        "",
        f"| Kind | Before (`{BASE}`) | After |",
        "|---|---|---|",
    ]
    for kind, value in after.items():
        lines.append(f"| {kind} | {before.get(kind, '-')} | {value} |")
    return lines


def ledger_rows() -> list[tuple[int, int]]:
    """The line ranges of the ledger's rows of SYSTEM.md (not the last section's)."""
    text = LEDGER.read_text(encoding="utf-8").split("## The earlier ledgers' rows")[0]
    ranges = []
    for first, last in re.findall(r"^\| (\d+)(?: to (\d+))? \|", text, re.MULTILINE):
        ranges.append((int(first), int(last or first)))
    return ranges


def coverage() -> list[str]:
    """T4: every covered line of SYSTEM.md at the base in some row of the ledger."""
    system = git_show("docs/SYSTEM.md").splitlines()
    rows = ledger_rows()
    wanted, uncovered, skipped = 0, [], {"blank": 0, "fence": 0, "header": 0}
    for first, last in COVERED:
        for number in range(first, last + 1):
            line = system[number - 1]
            if not line.strip():
                skipped["blank"] += 1
                continue
            if line.startswith("```"):
                skipped["fence"] += 1
                continue
            if line.startswith(("| ID |", "|----", "### 3.3")):
                skipped["header"] += 1
                continue
            wanted += 1
            if not any(a <= number <= b for a, b in rows):
                uncovered.append(number)
    return [
        "## T4. The ledger's coverage",
        "",
        f"SYSTEM.md at `{BASE}`, the lines the slice covers, against the line ranges "
        "of `docs/model_migration/ledger_operate.md`'s rows.",
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| Rows of the ledger | {len(rows)} |",
        f"| Covered lines with text | {wanted} |",
        f"| Blank lines, code fences and the table and section headings left out | "
        f"{skipped['blank']}, {skipped['fence']}, {skipped['header']} |",
        f"| Lines with text in no row | {len(uncovered)} "
        f"{('(' + ', '.join(map(str, uncovered)) + ')') if uncovered else ''} |",
    ]


def counts() -> list[str]:
    """T5: the counts and checks of the records."""
    path = RECORDS / "counts.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    lines = ["## T5. Counts and checks", "", "| Check | Value |", "|---|---|"]
    for check, value in document.items():
        lines.append(f"| {check} | {value} |")
    return lines


def render() -> str:
    """The whole document."""
    parts = [
        "# Prompt 118's tables",
        "",
        "Generated by `docs/reports/probe118/tables118.py` from `records/` and the "
        "committed files. Do not edit by hand.",
        "",
    ]
    for block in (plants(), device(), model_counts(), coverage(), counts()):
        parts += [*block, ""]
    return "\n".join(parts)


def main() -> int:
    """Write the tables, or check them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    text = render()
    if arguments.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print("tables118.md differs from its records")
            return 1
        print("tables118.md matches its records")
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

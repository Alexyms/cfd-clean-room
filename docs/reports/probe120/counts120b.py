"""Prompt 120b: the results VC-U03-T and VC-U03-P read, before and after the fix.

Run from the repository root with the project's interpreter:

    python docs/reports/probe120/counts120b.py

For each set of JUnit files below (local, under ``results/``), it reads the
files with the head's ``read_junit`` and ``merge_results`` and counts the
results each case reads, summed over its named tests, by outcome: once with
``results_for`` from 3b2425f (``git show``) and once with the head's. The
cases' named tests are read from ``System-model/06_verification.sysml``. It
also compares the two ``results_for`` on every test any case names, and
lists each name whose results differ, so a change outside the two cases
shows. It writes ``records/counts120b.json``.
"""

import json
import re
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

import sysml_tool as head  # noqa: E402 -- follows sys.path.insert

BEFORE = "3b2425f"
RECORD = Path(__file__).with_name("records") / "counts120b.json"
MODEL = ROOT / "System-model"
CASES = ("VC-U03-T", "VC-U03-P")
SETS = {
    "builder120 CI-like pair": (
        "results/builder120/wsl/all-results.xml",
        "results/builder120/wsl/core-results.xml",
    ),
    "tester120 CI-like files": (
        "results/tester120/wsl/part0-results.xml",
        "results/tester120/wsl/part1-results.xml",
        "results/tester120/wsl/core-results.xml",
    ),
    "builder120b CI-like pair": (
        "results/builder120b/wsl/all-results.xml",
        "results/builder120b/wsl/core-results.xml",
    ),
    "builder120b machine of record, test_decision_page.py": (
        "results/builder120b/decision-product.xml",
    ),
}
OUTCOMES = (head.PASSED, head.FAILED, head.SKIPPED, head.NOT_RUN_HERE)


def tool_at(ref: str) -> types.ModuleType:
    """``scripts/sysml_tool.py`` at ``ref``, read from git and loaded as a module."""
    text = subprocess.run(
        ["git", "show", f"{ref}:scripts/sysml_tool.py"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
        encoding="utf-8",
    ).stdout
    module = types.ModuleType(f"sysml_tool_{ref}")
    # The tool finds the repository from its own path.
    module.__file__ = str(ROOT / "scripts" / "sysml_tool.py")
    sys.modules[module.__name__] = module
    exec(compile(text, module.__name__, "exec"), module.__dict__)
    return module


def named_tests() -> dict[str, tuple[str, ...]]:
    """Every case's named tests, by case id, read from the model's text.

    A case is ``verification def <'ID'>`` and its tests the quoted names in its
    ``tests = (...)``, up to the next case.
    """
    found: dict[str, tuple[str, ...]] = {}
    for path in sorted(MODEL.glob("*.sysml")):
        text = path.read_text(encoding="utf-8")
        heads = list(re.finditer(r"verification def <'([^']+)'>", text))
        for i, match in enumerate(heads):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
            body = text[match.end() : end]
            block = re.search(r"tests\s*=\s*\((.*?)\);", body, re.S)
            found[match.group(1)] = (
                tuple(re.findall(r'"([^"]+)"', block.group(1))) if block else ()
            )
    return found


def counts(found: list[head.TestResult]) -> dict[str, int]:
    """Results by outcome, with their total."""
    tally = {o: sum(r.outcome == o for r in found) for o in OUTCOMES}
    tally["total"] = len(found)
    return tally


def main() -> None:
    """Count both cases in every set of files and write the record."""
    old = tool_at(BEFORE)
    cases = named_tests()
    every = sorted({name for tests in cases.values() for name in tests})
    record: dict[str, object] = {"before": BEFORE, "sets": {}}
    for label, files in SETS.items():
        missing = [f for f in files if not (ROOT / f).is_file()]
        if missing:
            raise SystemExit(f"{label}: missing {missing}")
        results = head.merge_results([head.read_junit(ROOT / f) for f in files])
        entry: dict[str, object] = {"files": list(files), "results": len(results)}
        for case in CASES:
            before = [r for n in cases[case] for r in old.results_for(n, results)]
            after = [r for n in cases[case] for r in head.results_for(n, results)]
            added = sorted({r.node for r in after} - {r.node for r in before})
            dropped = sorted({r.node for r in before} - {r.node for r in after})
            entry[case] = {
                "before": counts(before),
                "after": counts(after),
                "added": added,
                "added_joined": sum("-" in head.split_parameter(n)[1] for n in added),
                "dropped": dropped,
            }
        changed = [
            name
            for name in every
            if [r.node for r in old.results_for(name, results)]
            != [r.node for r in head.results_for(name, results)]
        ]
        entry["names_changed"] = changed
        entry["names_changed_outside_cases"] = sorted(
            set(changed) - {n for c in CASES for n in cases[c]}
        )
        record["sets"][label] = entry
        print(
            label,
            {
                c: (entry[c]["before"]["total"], entry[c]["after"]["total"])
                for c in CASES
            },
            "outside the cases:",
            entry["names_changed_outside_cases"],
        )
    record["head"] = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout.strip()
    record["names"] = len(every)
    RECORD.parent.mkdir(exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

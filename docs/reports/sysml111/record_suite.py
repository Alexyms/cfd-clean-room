"""Record the suite's counts and the named tests' outcomes for the pilot's report.

    python docs/reports/sysml111/record_suite.py BEFORE.xml AFTER.xml WSL_BEFORE WSL_AFTER

BEFORE.xml and AFTER.xml are the JUnit files of the full Windows suite at the
base commit and on this branch; WSL_BEFORE and WSL_AFTER are the counts
``pytest --collect-only`` gave under WSL2 (the suite was not run there, since
its device tests would use the GPU). The named tests' outcomes are read from
AFTER.xml by the tool's own reader and check, against the exported model.
Writes suite_counts.json beside this file.
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

import sysml_tool as st  # noqa: E402 -- path set above

RECORD = Path(__file__).with_name("suite_counts.json")


def suite_counts(path: Path) -> dict[str, int]:
    """Collected, passed, failed and skipped of one JUnit file."""
    results = st.read_junit(path)
    suite = next(ElementTree.parse(path).getroot().iter("testsuite"))
    counts = {
        "collected": len(results),
        "passed": sum(r.outcome == st.PASSED for r in results),
        "failed": sum(r.outcome == st.FAILED for r in results),
        "skipped": sum(r.outcome == st.SKIPPED for r in results),
    }
    assert counts["collected"] == int(suite.get("tests", "-1")), path
    return counts


def main() -> int:
    """Read the four inputs and write the record."""
    before, after = Path(sys.argv[1]), Path(sys.argv[2])
    paths = st.Paths()
    facts = st.extract_facts(st.load_ast(paths, auto_validate=False))
    results = st.read_junit(after)
    named = sorted({test for case in facts.cases for test in case.tests})
    outcomes = {st.PASSED: 0, st.FAILED: 0, st.SKIPPED: 0}
    absent = 0
    for node in named:
        found = st.results_for(node, results)
        absent += not found
        for result in found:
            outcomes[result.outcome] += 1
    findings = st.reconcile(facts, paths, results=results)
    record = {
        "windows_before": suite_counts(before),
        "windows_after": suite_counts(after),
        "wsl_collected_before": int(sys.argv[3]),
        "wsl_collected_after": int(sys.argv[4]),
        "model_hash": facts.model_hash,
        "tests_named": len(named),
        "named_absent_from_the_run": absent,
        "named_results": outcomes,
        "reconcile_findings_with_the_run": [
            f"{f.check}: {f.message}" for f in findings
        ],
    }
    RECORD.write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(record, indent=1))
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())

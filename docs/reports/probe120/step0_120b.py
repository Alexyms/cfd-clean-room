"""Prompt 120b, Step 0: a failed joined id leaves VC-U03-T green.

Run from the repository root with the project's interpreter:

    python docs/reports/probe120/step0_120b.py [ref]

It loads ``scripts/sysml_tool.py`` at ``ref`` (default ``3b2425f``, the head
before the fix) from git, reads prompt 120's JUnit files (the builder's pair
and the tester's three files, local under ``results/``) with its
``read_junit`` and ``merge_results``, sets the outcome of one joined id to
failed in memory, and prints what ``results_for`` returns for each test
VC-U03-T names and what check 3 reports for the case. The case's named tests
are copied from ``System-model/06_verification.sysml``, VC-U03-T.
"""

import dataclasses
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAIRS = {
    "builder120": (
        "results/builder120/wsl/all-results.xml",
        "results/builder120/wsl/core-results.xml",
    ),
    "tester120": (
        "results/tester120/wsl/part0-results.xml",
        "results/tester120/wsl/part1-results.xml",
        "results/tester120/wsl/core-results.xml",
    ),
}
FAILED_NODE = (
    "tests/test_decision_page.py::TestNoAnswerFromAnInputItCannotUse::"
    "test_each_bad_value_shows_no_answer_until_corrected[trial-budget]"
)
VC_U03_T = (
    "tests/test_decision_page.py::TestWhatThePageShows[trial]",
    "tests/test_decision_page.py::TestSizesOutsideTheRecords[trial]",
    "tests/test_decision_page.py::TestNoAnswerFromAnInputItCannotUse[trial]",
    "tests/test_decision_page.py::TestTracingBelowTheRecords[trial]",
    "tests/test_decision_page.py::TestFiredSensorsNeedTimes[trial]",
    "tests/test_decision_page.py::TestTheEdgesOfTheRules[trial]",
    "tests/test_decision_page.py::TestTheWindow[trial]",
    "tests/test_decision_page.py::TestParity::test_every_answer_is_the_references",
)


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


def main() -> None:
    """Print, for each pair, the failed node's reading and check 3's findings."""
    ref = sys.argv[1] if len(sys.argv) > 1 else "3b2425f"
    st = tool_at(ref)
    case = st.CaseFact(
        id="VC-U03-T",
        name="VC_U03_LimitsTrial",
        qualified_name="CFD_Verification::VC_U03_LimitsTrial",
        doc="",
        method=st.METHOD_TEST,
        runs_on=st.RUNS_ON_CI,
        tests=VC_U03_T,
        records=(),
        verifies=("REQ-U03",),
    )
    facts = st.ModelFacts(
        model_hash="step0",
        files=(),
        parts=(),
        connections=(),
        items=(),
        port_definitions=(),
        interface_definitions=(),
        requirements=(),
        cases=(case,),
        pending_modules=(),
        qualified_names=frozenset(),
    )
    print(f"sysml_tool.py at {ref}")
    for label, files in PAIRS.items():
        merged = st.merge_results([st.read_junit(ROOT / f) for f in files])
        present = [r for r in merged if r.node == FAILED_NODE]
        results = [
            dataclasses.replace(r, outcome=st.FAILED) if r.node == FAILED_NODE else r
            for r in merged
        ]
        read = [r for node in VC_U03_T for r in st.results_for(node, results)]
        failed = [r.node for r in read if r.outcome == st.FAILED]
        findings = st.check_verification(facts, ROOT, results)
        print(
            f"{label}: {FAILED_NODE.split('::')[-1]} present "
            f"{[r.outcome for r in present]}, set failed; VC-U03-T reads "
            f"{len(read)} results, failed among them {len(failed)}; check 3 "
            f"findings {[f.message for f in findings]}"
        )


if __name__ == "__main__":
    main()

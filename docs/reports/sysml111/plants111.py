"""Plants for the tests of prompt 111 that read the repository's own files.

Most plants of the system model's checks are tests themselves
(tests/test_sysml_tool.py pairs each check with the defect that must fail it).
The tests below read committed files, so their plants cannot live in the
suite: each is run here against a planted copy, by pointing the test module's
path at the copy and calling the test. A plant is caught when the test fails.

    python docs/reports/sysml111/plants111.py

Writes plants111.json beside this file. Changes no tracked file.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import tests.test_ci_workflow as ci  # noqa: E402 -- path set above
import tests.test_sysml_tool as model  # noqa: E402 -- path set above

RECORD = Path(__file__).with_name("plants111.json")


def caught(test: Callable[[], None]) -> str:
    """Run a test; say whether it failed, and how."""
    try:
        test()
    except Exception as error:  # any exception fails a test, whatever its type
        return f"caught ({type(error).__name__})"
    return "MISSED"


def edited(path: Path, old: str, new: str, scratch: Path, count: int = 1) -> Path:
    """A copy of a file with one text replaced, which must be there to replace."""
    text = path.read_text(encoding="utf-8")
    assert text.count(old) >= 1, (path.name, old)
    copy = scratch / f"{len(list(scratch.iterdir()))}_{path.name}"
    copy.write_text(text.replace(old, new, count), encoding="utf-8")
    return copy


def workflow_plants(scratch: Path) -> list[dict[str, str]]:
    """The CI workflow with a step or a pin of the model's job changed."""
    original = ci.WORKFLOW
    text = original.read_text(encoding="utf-8")
    sysml_job = text[text.index("  sysml:") : text.index("  core:")]
    plants = [
        ("the whole sysml job removed", sysml_job, "", "all three"),
        (
            "the setup action pinned by a tag, not a commit",
            "setup-micromamba@f457c30a868e4760d3a6fcea5f25dc655b8edf39",
            "setup-micromamba@v3",
            "test_the_sysml_job_installs_the_environment_from_the_lock",
        ),
        (
            "another micromamba version than the setup script's",
            'micromamba-version: "2.10.0-0"',
            'micromamba-version: "latest"',
            "test_the_sysml_job_installs_the_environment_from_the_lock",
        ),
        (
            "the environment made from another file",
            "environment-file: tools/sysml/environment.lock",
            "environment-file: environment.yml",
            "test_the_sysml_job_installs_the_environment_from_the_lock",
        ),
        (
            "the validation step removed",
            "      - name: Validate the model in the Pilot kernel\n"
            "        run: bash scripts/sysml_wsl.sh validate\n",
            "",
            "test_the_sysml_job_validates_then_checks_against_this_runs_tests",
        ),
        (
            "the check run without the test job's JUnit file",
            "views --check --junit reports/all-results.xml",
            "views --check",
            "test_the_sysml_job_validates_then_checks_against_this_runs_tests",
        ),
        (
            "the job no longer waiting for the test job",
            "    runs-on: ubuntu-latest\n    needs: test\n    steps:\n      - uses: actions/checkout@v4\n\n"
            "      - name: Install the SysML",
            "    runs-on: ubuntu-latest\n    needs: lint\n    steps:\n      - uses: actions/checkout@v4\n\n"
            "      - name: Install the SysML",
            "test_the_sysml_job_validates_then_checks_against_this_runs_tests",
        ),
        (
            "the kernel tests run without the environment required",
            '          CFD_REQUIRE_SYSML: "1"',
            '          CFD_REQUIRE_SYSML: "0"',
            "test_the_sysml_job_runs_the_tools_tests_with_the_kernel_required",
        ),
    ]
    tests = [
        ci.test_the_sysml_job_installs_the_environment_from_the_lock,
        ci.test_the_sysml_job_validates_then_checks_against_this_runs_tests,
        ci.test_the_sysml_job_runs_the_tools_tests_with_the_kernel_required,
    ]
    rows = []
    try:
        for what, old, new, expected in plants:
            ci.WORKFLOW = edited(
                original,
                old.replace("\n", "\r\n") if "\r\n" in text else old,
                new.replace("\n", "\r\n") if "\r\n" in text else new,
                scratch,
            )
            results = {t.__name__: caught(t) for t in tests}
            failed = [name for name, result in results.items() if result != "MISSED"]
            if expected == "all three":
                verdict = "caught" if len(failed) == 3 else "MISSED"
            else:
                verdict = "caught" if expected in failed else "MISSED"
            rows.append(
                {
                    "file": "tests/test_ci_workflow.py",
                    "plant": what,
                    "result": verdict,
                    "failing": ", ".join(failed),
                }
            )
    finally:
        ci.WORKFLOW = original
    assert all(caught(t) == "MISSED" for t in tests), "the unplanted workflow must pass"
    return rows


def ledger_plants(scratch: Path) -> list[dict[str, str]]:
    """The ledger naming a docstring that is not there, and missing an obligation."""
    original = model.LEDGER
    suite = model.TestTheCommittedModel()
    plants = [
        (
            "a docstring destination renamed to a method that does not exist",
            "`TransportSolver.stable_dt`",
            "`TransportSolver.stable_step`",
            suite.test_every_docstring_the_ledger_names_exists,
        ),
        (
            "a docstring destination in a function that has no docstring",
            "docstring: `src/particles.py`, `ParticlePhysics`",
            "docstring: `src/particles.py`, `ParticlePhysics.__init__`",
            suite.test_every_docstring_the_ledger_names_exists,
        ),
        (
            "every row of one obligation removed",
            "OBL-T05-6 `",
            "an obligation `",
            suite.test_every_obligation_has_a_row_of_the_ledger,
        ),
        (
            "the row of one requirement removed",
            "REQ-T14 `CFD_Requirements::",
            "A requirement `CFD_Requirements::",
            suite.test_every_obligation_has_a_row_of_the_ledger,
        ),
    ]
    rows = []
    try:
        for what, old, new, test in plants:
            model.LEDGER = edited(original, old, new, scratch, count=-1)
            rows.append(
                {
                    "file": "tests/test_sysml_tool.py",
                    "plant": what,
                    "result": caught(test),
                    "failing": test.__name__,
                }
            )
    finally:
        model.LEDGER = original
    return rows


def model_plants(scratch: Path) -> list[dict[str, str]]:
    """The committed model edited without its views being generated again."""
    original = model.MODEL_DIR
    suite = model.TestTheCommittedModel()

    def planted(change: Callable[[Path], None]) -> Path:
        copy = scratch / f"model{len(list(scratch.iterdir()))}"
        shutil.copytree(original, copy, ignore=shutil.ignore_patterns(".cache"))
        change(copy)
        return copy

    def replace(name: str, old: str, new: str) -> Callable[[Path], None]:
        def change(copy: Path) -> None:
            path = copy / name
            text = path.read_text(encoding="utf-8")
            assert old in text, (name, old)
            path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")

        return change

    plants = [
        (
            "one word of a model file changed, the views not regenerated",
            replace(
                "03_architecture.sysml",
                "It discretises nothing.",
                "It discretises little.",
            ),
            suite.test_the_views_and_diagrams_were_generated_from_the_committed_model,
        ),
        (
            "one diagram replaced by one drawn from another model",
            replace(
                "generated/diagrams/interconnection.svg",
                "<!-- model hash ",
                "<!-- model hash 0",
            ),
            suite.test_the_views_and_diagrams_were_generated_from_the_committed_model,
        ),
        (
            "a URL written into a model file",
            replace(
                "04_behavior.sysml",
                "Behaviour is modelled",
                "See http://example.org; behaviour is modelled",
            ),
            suite.test_the_model_passes_the_local_only_scan,
        ),
        (
            "a named test renamed in a verification case",
            replace("06_verification.sysml", "::TestStableDt", "::TestStableStep"),
            suite.test_every_test_a_case_names_exists,
        ),
        (
            "one word of a requirement changed in the generated register",
            replace(
                "generated/REQUIREMENTS.md",
                "five discrete particle size classes",
                "six discrete particle size classes",
            ),
            suite.test_the_generated_register_equals_system_mds_rows,
        ),
        (
            "a requirement's row dropped from the generated register",
            lambda copy: (copy / "generated" / "REQUIREMENTS.md").write_text(
                re.sub(
                    r"(?m)^\| REQ-T14 \|.*\n",
                    "",
                    (copy / "generated" / "REQUIREMENTS.md").read_text("utf-8"),
                    count=1,
                ),
                encoding="utf-8",
                newline="\n",
            ),
            suite.test_the_generated_register_equals_system_mds_rows,
        ),
        (
            "a failed check written into the generated reconciliation",
            replace(
                "generated/RECONCILIATION.md",
                "| 1 structure | PASS | 0 |",
                "| 1 structure | **FAIL** | 1 |",
            ),
            suite.test_the_reconciliation_view_reports_every_check_passed,
        ),
    ]
    rows = []
    try:
        for what, change, test in plants:
            model.MODEL_DIR = planted(change)
            rows.append(
                {
                    "file": "tests/test_sysml_tool.py",
                    "plant": what,
                    "result": caught(test),
                    "failing": test.__name__,
                }
            )
    finally:
        model.MODEL_DIR = original
    return rows


def main() -> int:
    """Run every plant and write the record."""
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory)
        rows = workflow_plants(scratch) + ledger_plants(scratch) + model_plants(scratch)
    RECORD.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
    for row in rows:
        print(f"{row['result']:24s} {row['plant']}")
    missed = [row for row in rows if not row["result"].startswith("caught")]
    print(f"{len(rows) - len(missed)} of {len(rows)} plants caught")
    return 1 if missed else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CI's core job runs every parity module (prompt 96).

The parity modules skip where ``_cfdcore`` cannot be imported, so the main test
job passes without them; only the core job runs them, and it names each one. A
module marked ``parity`` that the job does not name would never run in CI.

The system model's job (prompt 111) is pinned the same way: the environment
comes from the lock through an action pinned by commit, the kernel validates
the model, and the views and the reconciliation are checked against the test
job's own JUnit XML. A step renamed or removed fails here, in the main test
job, where the kernel's own job cannot report that it never ran.
"""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def _parity_modules() -> set[str]:
    """Every test module that marks its tests ``parity``."""
    return {
        f"tests/{path.name}"
        for path in (ROOT / "tests").glob("test_*.py")
        if re.search(r"pytest\.mark\.parity\b", path.read_text(encoding="utf-8"))
    }


def _core_job_modules() -> set[str]:
    """The test modules the core job's parity step names."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["core"]["steps"]
    (step,) = [s for s in steps if s.get("name") == "Run the parity tests"]
    return set(re.findall(r"tests/test_\w+\.py", step["run"]))


@pytest.mark.unit
def test_the_core_job_names_every_parity_module() -> None:
    """The two sets are equal, and the backend's module is among them."""
    named = _core_job_modules()
    assert named == _parity_modules()
    assert "tests/test_core_backend.py" in named


# ---------------------------------------------------------------------------
# The system model's job (ADR-019 C and H.2, prompt 111)
# ---------------------------------------------------------------------------

SETUP_SCRIPT = ROOT / "scripts" / "setup_sysml.sh"
LOCK = "tools/sysml/environment.lock"


def _jobs() -> dict:
    """The workflow's jobs."""
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def _step(job: dict, name: str) -> dict:
    """The one step of a job with that name."""
    (step,) = [s for s in job["steps"] if s.get("name") == name]
    return step


@pytest.mark.unit
def test_the_sysml_job_installs_the_environment_from_the_lock() -> None:
    """The setup action is pinned by commit and micromamba by the script's version."""
    job = _jobs()["sysml"]
    step = _step(job, "Install the SysML environment from the lock")
    assert re.fullmatch(r"mamba-org/setup-micromamba@[0-9a-f]{40}", step["uses"])
    assert step["with"]["environment-file"] == LOCK
    assert (ROOT / LOCK).is_file()
    assert step["with"]["environment-name"] == "cfd-sysml"
    pinned = re.search(
        r"^MICROMAMBA_VERSION=(\S+)$",
        SETUP_SCRIPT.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert pinned is not None
    assert step["with"]["micromamba-version"] == pinned.group(1)


@pytest.mark.unit
def test_the_sysml_job_validates_then_checks_against_this_runs_tests() -> None:
    """Validation, then the views and the reconciliation on the test job's JUnit XML."""
    jobs = _jobs()
    job = jobs["sysml"]
    assert job["needs"] == "test"
    names = [s.get("name") for s in job["steps"]]
    validate = _step(job, "Validate the model in the Pilot kernel")
    check = _step(
        job, "Check the views and reconcile the model with the code and the test run"
    )
    assert validate["run"] == "bash scripts/sysml_wsl.sh validate"
    assert names.index(validate["name"]) < names.index(check["name"])

    # The file the check reads is the one the test job writes and uploads.
    written = re.search(
        r"--junitxml=(\S+)", _step(jobs["test"], "Run all tests with coverage")["run"]
    )
    upload = _step(jobs["test"], "Upload test reports")
    download = _step(job, "Download the test job's reports")
    assert written is not None
    assert download["with"]["name"] == upload["with"]["name"]
    assert upload["with"]["path"].rstrip("/") == download["with"]["path"] == "reports"
    assert (
        check["run"]
        == f"bash scripts/sysml_wsl.sh views --check --junit {written.group(1)}"
    )
    assert names.index(download["name"]) < names.index(check["name"])


@pytest.mark.unit
def test_the_reconciliation_reads_the_core_jobs_results() -> None:
    """Prompt 120, AUD-22 (3): the core job's JUnit is read beside the test job's.

    The parity tests skip in the test job, where the core is not built; only
    the core job runs them, so the reconciliation reads its JUnit too. The
    file the core job writes is the one it uploads, the sysml job downloads
    and the check reads, and the sysml job waits for both jobs.
    """
    jobs = _jobs()
    job = jobs["sysml"]
    assert sorted(job["needs"]) == ["core", "test"]
    test_written = re.search(
        r"--junitxml=(\S+)", _step(jobs["test"], "Run all tests with coverage")["run"]
    )
    core_written = re.search(
        r"--junitxml=(\S+)", _step(jobs["core"], "Run the parity tests")["run"]
    )
    assert test_written is not None and core_written is not None
    upload = _step(jobs["core"], "Upload the core's test reports")
    download = _step(job, "Download the core job's reports")
    assert upload["if"] == "always()"
    assert download["with"]["name"] == upload["with"]["name"]
    assert upload["with"]["path"].rstrip("/") == download["with"]["path"] == "reports"
    check = _step(
        job, "Check the views and reconcile the model with the code and the test run"
    )
    assert check["run"] == (
        "bash scripts/sysml_wsl.sh views --check "
        f"--junit {test_written.group(1)} --junit {core_written.group(1)}"
    )
    names = [s.get("name") for s in job["steps"]]
    assert names.index(download["name"]) < names.index(check["name"])


@pytest.mark.unit
def test_the_sysml_job_runs_the_tools_tests_with_the_kernel_required() -> None:
    """The kernel class skips in the main test job, so this job requires it."""
    step = _step(_jobs()["sysml"], "Run the model tool's tests through the kernel")
    assert step["env"]["CFD_REQUIRE_SYSML"] == "1"
    assert "tests/test_sysml_tool.py" in step["run"]
    text = (ROOT / "tests" / "test_sysml_tool.py").read_text(encoding="utf-8")
    assert 'os.environ.get("CFD_REQUIRE_SYSML") == "1"' in text


@pytest.mark.unit
def test_the_sysml_job_pins_the_kernels_address_before_any_kernel_starts() -> None:
    """Prompt 112, preamble c: the environment's setting is pinned before validation."""
    job = _jobs()["sysml"]
    names = [s.get("name") for s in job["steps"]]
    pin = _step(job, "Pin the kernel's address in the environment")
    assert pin["run"] == "bash scripts/sysml_wsl.sh pin-address"
    first_kernel = names.index("Validate the model in the Pilot kernel")
    assert names.index(pin["name"]) < first_kernel
    install = names.index("Install the SysML environment from the lock")
    assert install < names.index(pin["name"])


# ---------------------------------------------------------------------------
# The decision page's parity in Node (prompt 113)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_the_test_job_requires_node_for_the_pages_parity() -> None:
    """The step that runs the suite sets CFD_REQUIRE_NODE, so the parity cannot skip in CI."""
    step = _step(_jobs()["test"], "Run all tests with coverage")
    assert step["env"]["CFD_REQUIRE_NODE"] == "1"
    assert "pytest tests/" in step["run"]

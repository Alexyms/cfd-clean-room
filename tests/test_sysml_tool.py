"""The system model's checks, each shown failing on a planted defect (ADR-019 D).

``scripts/sysml_tool.py`` lifts the model's facts out of the kernel's export
and runs every check on those plain records, so the checks are tested here on
small models built as records, against source trees, test files, JUnit files
and drawings written in ``tmp_path``: no kernel, on every platform. A check
that passes on its small model is always paired with the plant that must make
it fail, since a check that reads nothing passes too.

The tests of the repository's own model read what is committed: the generated
register against the archived docs/SYSTEM.md's rows, the views' and diagrams' model hash
against the model files, and every test the verification cases name against
the test files.

The last class drives the tool through the Pilot kernel as CI's job does: the
slice validates with no error and no warning, ``views --check`` is clean, and
the plants fail through the real pipeline. It needs the toolchain's
environment (``scripts/setup_sysml.sh``), which lives under Linux; without it
the class is skipped, and under ``CFD_REQUIRE_SYSML=1`` that skip is a failure.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import types
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools" / "sysml"))

import netwatch  # noqa: E402 -- tools/sysml/ is not a package; path set above
import sysml_tool as st  # noqa: E402 -- scripts/ is not a package; path set above

MODEL_DIR = ROOT / "System-model"
# The migration ledgers, one per slice (ADR-019 G): the pilot's, the
# foundation's (prompt 116), the flow solve's (prompt 117), operating the
# room's (prompt 118) and the compiled core's with SYSTEM.md retired (prompt 119).
LEDGERS = (
    ROOT / "docs" / "model_migration" / "ledger_transport.md",
    ROOT / "docs" / "model_migration" / "ledger_foundation.md",
    ROOT / "docs" / "model_migration" / "ledger_flow.md",
    ROOT / "docs" / "model_migration" / "ledger_operate.md",
    ROOT / "docs" / "model_migration" / "ledger_core_retire.md",
)
PILOT_REQUIREMENTS = [f"REQ-T{n:02d}" for n in range(1, 15)] + ["REQ-A06", "REQ-N01"]
# Migration slice 1, the foundation (prompt 116): carried from SYSTEM.md's rows.
FOUNDATION_REQUIREMENTS = [
    "REQ-C01",
    "REQ-C02",
    "REQ-C03",
    "REQ-C04",
    "REQ-S07",
    "REQ-S11",
    "REQ-S12.1",
]
# Migration slice 2, the flow solve (prompt 117): carried from SYSTEM.md's rows.
FLOW_REQUIREMENTS = [
    *(f"REQ-S{n:02d}" for n in (1, 2, 3, 4, 5, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18)),
    "REQ-N04",
]
# Migration slice 3, operating the room (prompt 118): carried from SYSTEM.md's rows.
OPERATE_REQUIREMENTS = [f"REQ-A{n:02d}" for n in (1, 2, 3, 4, 5, 7)]
# Migration slice 4, the compiled core and the scripts (prompt 119): the design's
# five and REQ-N02, which the design's table leaves out and the register holds.
CORE_REQUIREMENTS = ["REQ-S06", "REQ-N03", "REQ-V01", "REQ-V02", "REQ-V03"]
GRID_CONVERGENCE_REQUIREMENTS = ["REQ-N02"]
# The requirements the model holds that SYSTEM.md's register had a row for.
SLICE_REQUIREMENTS = (
    PILOT_REQUIREMENTS
    + FOUNDATION_REQUIREMENTS
    + FLOW_REQUIREMENTS
    + OPERATE_REQUIREMENTS
    + CORE_REQUIREMENTS
    + GRID_CONVERGENCE_REQUIREMENTS
)
# Raised from the pilot's obligations by Alex, 2026-12-11 (prompt 112): the model
# is their only copy, and SYSTEM.md's register has no row for them.
RAISED_REQUIREMENTS = [f"REQ-T{n:02d}" for n in range(15, 25)] + ["REQ-A08"]
# The decision tools' requirements (Alex, 2026-12-11; prompt 112; REQ-D08
# 2026-12-15, prompt 114; REQ-D09 2026-12-30, prompt 126): the model alone.
DECISION_REQUIREMENTS = [f"REQ-D{n:02d}" for n in range(1, 10)]
# The page's usability requirements (Alex, 2026-12-14; prompt 113; REQ-U05
# 2027-01-01, prompt 128): the model alone.
USABILITY_REQUIREMENTS = [f"REQ-U{n:02d}" for n in range(1, 6)]
# Approved with the logical layer (Alex, 2026-12-16; prompt 115): the model alone.
RECORD_REQUIREMENTS = ["REQ-V04"]
MODEL_ONLY_REQUIREMENTS = (
    RAISED_REQUIREMENTS
    + DECISION_REQUIREMENTS
    + USABILITY_REQUIREMENTS
    + RECORD_REQUIREMENTS
)
# The requirements Alex amended after SYSTEM.md was archived, each with a phrase
# of its new text: their rows differ from the archive's (prompt 121: REQ-T09,
# deposition by Lai and Nazaroff's model, approved 2026-12-19).
AMENDED_AFTER_ARCHIVE = {"REQ-T09": "three-layer model of Lai and Nazaroff (2000)"}
# The design prompt 115 builds to: the functions and the classification.
LOGICAL_LAYER = ROOT / "docs" / "model_migration" / "logical_layer.md"
# The design prompt 116 builds to: the foundation's parts, requirements and links.
SLICE_FOUNDATION = ROOT / "docs" / "model_migration" / "slice_foundation.md"
# The design prompt 117 builds to: the flow solve's parts, items and requirements.
SLICE_FLOW = ROOT / "docs" / "model_migration" / "slice_flow.md"
# The design prompt 118 builds to: operating the room's parts, items and requirements.
SLICE_OPERATE = ROOT / "docs" / "model_migration" / "slice_operate.md"
# The design prompt 119 builds to: the compiled core's and the scripts' parts and
# requirements, and SYSTEM.md retired.
SLICE_CORE = ROOT / "docs" / "model_migration" / "slice_core_retire.md"


# Prompt 120 (AUD-24, its item 4e): satisfy links added after the designs' tables
# were written, each design constraint satisfied by the part the archived
# register linked it to. The tables are the strategy chat's and are not edited;
# the model's departure from them is stated here, and only here.
AUDIT_SATISFY: dict[str, frozenset[str]] = {
    "REQ-S10": frozenset({"config"}),
    "REQ-S06": frozenset({"march_records"}),
    "REQ-N03": frozenset({"march_records"}),
    "REQ-S07": frozenset({"momentum"}),
    "REQ-S15": frozenset({"solver_staggered"}),
}


def with_audit_links(
    rows: dict[str, tuple[str, frozenset[str]]],
) -> dict[str, tuple[str, frozenset[str]]]:
    """A design table's rows with prompt 120's satisfy links joined (``AUDIT_SATISFY``)."""
    return {
        i: (kind, by | AUDIT_SATISFY.get(i, frozenset()))
        for i, (kind, by) in rows.items()
    }


def ledger_text() -> str:
    """Every migration ledger's text, one after another."""
    return "\n".join(path.read_text(encoding="utf-8") for path in LEDGERS)


# ---------------------------------------------------------------------------
# A small model, as the records the checks read
# ---------------------------------------------------------------------------


def part(
    usage: str, role: str = st.ROLE_MODELLED, module: str | None = None
) -> st.PartFact:
    """A part allocated to ``src/<usage>.py`` unless another module is named."""
    return st.PartFact(
        usage=usage,
        definition=usage.title(),
        qualified_name=f"{st.SYSTEM_DEFINITION}::{usage}",
        module=f"src/{usage}.py" if module is None else module,
        role=role,
        doc=f"Does {usage}.",
        ports=(),
    )


def interface(source: str, target: str) -> st.ConnectionFact:
    """An interface from ``source`` (the provider) to ``target``."""
    return st.ConnectionFact(
        f"{source}To{target.title()}",
        st.KIND_INTERFACE,
        "Contract",
        source,
        "out",
        target,
        "in",
        "",
    )


def dependency(client: str, supplier: str) -> st.ConnectionFact:
    """A dependency of ``client`` on ``supplier``."""
    return st.ConnectionFact(
        f"{client}Uses{supplier.title()}",
        st.KIND_DEPENDENCY,
        "",
        supplier,
        "",
        client,
        "",
        "",
    )


def requirement(identifier: str, **changes: object) -> st.RequirementFact:
    """A requirement satisfied by ``solver`` and verified by the case ``VC-1``.

    A requirement of the register is a design constraint, as a part satisfies
    it; an obligation carries no kind of its own.
    """
    base = st.RequirementFact(
        id=identifier,
        name=identifier.replace("-", "_"),
        qualified_name=f"CFD_Requirements::{identifier.replace('-', '_')}",
        statement="The solver shall conserve mass.",
        status="accepted",
        rationale="Conservation is the method's point. Amended 2026-01-02: reworded.",
        verified_by_text="tests/test_solver.py",
        source="",
        pending_parents=(),
        decisions=(),
        derived_from=(),
        satisfied_by=("solver",),
        cases=("VC-1",),
        kind=""
        if identifier.startswith(st.OBLIGATION_PREFIX)
        else st.KIND_DESIGN_CONSTRAINT,
    )
    return replace(base, **changes)


def function(usage: str, *pending: str) -> st.FunctionFact:
    """A function of the logical layer, with the modules it waits on."""
    return st.FunctionFact(
        usage=usage,
        definition=usage[0].upper() + usage[1:],
        qualified_name=f"{st.LOGICAL_DEFINITION}::{usage}",
        doc="",
        pending_modules=tuple(pending),
    )


def allocation(part_usage: str, function_usage: str) -> st.AllocationFact:
    """``sim.<part>`` allocated to ``tool.<function>``."""
    return st.AllocationFact(
        allocated=f"{st.SYSTEM_INSTANCE}.{part_usage}",
        function=f"{st.LOGICAL_INSTANCE}.{function_usage}",
    )


def case(identifier: str = "VC-1", **changes: object) -> st.CaseFact:
    """A CI test case naming one test of ``tests/test_solver.py``."""
    base = st.CaseFact(
        id=identifier,
        name=identifier.replace("-", "_"),
        qualified_name=f"CFD_Verification::{identifier.replace('-', '_')}",
        doc="",
        method=st.METHOD_TEST,
        runs_on=st.RUNS_ON_CI,
        tests=("tests/test_solver.py::TestBudget::test_it_closes",),
        records=(),
        verifies=("REQ-T05",),
    )
    return replace(base, **changes)


def view(
    index: int,
    *connections: st.ConnectionFact,
    parts: tuple[st.ViewPartFact, ...] = (),
) -> st.ViewFact:
    """The view ``st.VIEWS[index]`` drawing ``parts`` and ``connections``."""
    qualified = st.VIEWS[index][1]
    return st.ViewFact(
        name=qualified.split("::")[-1],
        qualified_name=qualified,
        parts=parts,
        connections=connections,
    )


def small_views(*connections: st.ConnectionFact) -> tuple[st.ViewFact, ...]:
    """Every listed view, the first drawing the small model's parts and ``connections``."""
    shown = tuple(st.ViewPartFact(usage, "", ()) for usage in ("scheme", "solver"))
    return (
        view(0, *connections, parts=shown),
        *(view(i) for i in range(1, len(st.VIEWS))),
    )


def model(**changes: object) -> st.ModelFacts:
    """A two-part model: ``solver`` reads the ``scheme``, one requirement, one case.

    Its logical layer: one function, ``transport``, every part allocated to
    it unless the allocations are given. The interface carries one item, the
    scheme's ``field`` through ``Port`` (prompt 116: an interface carries an
    item).
    """
    base = st.ModelFacts(
        model_hash="0123456789abcdef",
        files=("00_model.sysml",),
        parts=(
            replace(part("solver"), ports=(st.PortFact("in", "Port", True),)),
            replace(part("scheme"), ports=(st.PortFact("out", "Port", False),)),
        ),
        connections=(interface("scheme", "solver"),),
        items=(),
        port_definitions=(
            st.PortDefinitionFact(
                "Port", "", (st.ItemFlow("field", "out", "Field", True),)
            ),
        ),
        interface_definitions=(),
        requirements=(requirement("REQ-T05"),),
        cases=(case(),),
        pending_modules=(),
        qualified_names=frozenset(
            {f"{st.SYSTEM_DEFINITION}::solver", f"{st.SYSTEM_DEFINITION}::scheme"}
        ),
        texts=("The solver shall conserve mass (REQ-T05).",),
        functions=(function("transport"),),
        allocations=(
            allocation("solver", "transport"),
            allocation("scheme", "transport"),
        ),
    )
    if "allocations" not in changes and "parts" in changes:
        parts = changes["parts"]
        assert isinstance(parts, tuple)
        changes = {
            **changes,
            "allocations": tuple(allocation(p.usage, "transport") for p in parts),
        }
    if "views" not in changes:
        connections = changes.get("connections", base.connections)
        changes = {**changes, "views": small_views(*connections)}
    return replace(base, **changes)


def graph(
    *edges: tuple[str, str], modules: tuple[str, ...] = ("solver", "scheme")
) -> st.SourceGraph:
    """A source graph of the named modules, ``(importer, imported)`` per edge."""
    return st.SourceGraph(
        modules=tuple(sorted(f"src/{m}.py" for m in modules)),
        edges=frozenset((f"src/{a}.py", f"src/{b}.py") for a, b in edges),
    )


KNOWN = st.KnownIdentifiers(
    validation=frozenset({"VAL-007"}),
    decisions=frozenset({"ADR-014"}),
)

TEST_FILE = '''\
"""A stand-in test file."""


class TestBudget:
    def test_it_closes(self):
        assert True

    def test_it_refuses(self):
        assert True


def test_at_module_level():
    assert True
'''


def repo(tmp_path: Path, test_text: str = TEST_FILE) -> Path:
    """A miniature checkout: one test file, a report and a harness row."""
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_solver.py").write_text(test_text, encoding="utf-8")
    (tmp_path / "docs" / "reports").mkdir(parents=True)
    (tmp_path / "docs" / "reports" / "budget.md").write_text(
        "# Budget\n", encoding="utf-8"
    )
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "results.jsonl").write_text(
        json.dumps({"case": "val007_64x36"}) + "\n", encoding="utf-8"
    )
    return tmp_path


def junit(path: Path, cases: list[tuple[str, str, str]]) -> Path:
    """Write a pytest-shaped JUnit file: (classname, name, outcome) per case."""
    body = []
    for classname, name, outcome in cases:
        child = {
            "passed": "",
            "failed": "<failure message='x'/>",
            "errored": "<error message='failed on setup'/>",
            "skipped": "<skipped/>",
        }[outcome]
        body.append(
            f'<testcase classname="{classname}" name="{name}">{child}</testcase>'
        )
    path.write_text(
        "<testsuites><testsuite name='pytest'>"
        + "".join(body)
        + "</testsuite></testsuites>",
        encoding="utf-8",
    )
    return path


def messages(findings: list[st.Finding], check: str) -> list[str]:
    """The messages of one check, having asserted no other check spoke."""
    assert {f.check for f in findings} <= {check}
    return [f.message for f in findings]


# ---------------------------------------------------------------------------
# Local only
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLocalOnly:
    """Nothing of the model is sent anywhere: the scan stops a file that could."""

    @pytest.mark.parametrize(
        "text",
        [
            "package P {}\n%publish P\n",
            "package P {}\n%PUBLISH P\n",
            "%load P\npackage Q {}\n",
            "%repo somewhere\npackage P {}\n",
            "%projects\npackage P {}\n",
            "package P { doc /* see https://example.org/api */ }\n",
            "package P { doc /* see HTTP://example.org */ }\n",
        ],
    )
    def test_a_repository_magic_or_a_url_is_refused(
        self, tmp_path: Path, text: str
    ) -> None:
        """Every repository magic of the kernel and any URL stops the scan."""
        path = tmp_path / "bad.sysml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(st.ToolError, match="LOCAL-ONLY"):
            st.scan_local_only([path])

    def test_a_model_without_either_passes(self, tmp_path: Path) -> None:
        """The control: the scan does not refuse everything."""
        path = tmp_path / "good.sysml"
        path.write_text(
            "package P { doc /* %viz is local; no address here */ }\n", "utf-8"
        )
        st.scan_local_only([path])

    def test_validation_refuses_before_any_kernel_starts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A model holding ``%publish`` never reaches ``start_kernel``."""
        (tmp_path / "00.sysml").write_text(
            "package P {}\n%publish P\n", encoding="utf-8"
        )

        def no_kernel() -> None:
            raise AssertionError("the kernel was started")

        monkeypatch.setattr(st, "start_kernel", no_kernel)
        with pytest.raises(st.ToolError, match="LOCAL-ONLY"):
            st.run_validate_and_export(st.Paths(repo_root=tmp_path, model_dir=tmp_path))

    def test_the_kernels_repository_address_is_this_machines(self) -> None:
        """The address the kernel is started with is a loopback one."""
        host = st.LOCAL_API_BASE_PATH.split("//", 1)[1].split(":", 1)[0]
        assert netwatch.classify_peer(f"{host}:9") == "local"


class StandInKernel:
    """A kernel manager that records what is done to it, with no kernel behind it.

    The process "reads" the environment its spec held when it was started, as a
    real kernel does, unless ``reported`` says what the process shows instead.
    """

    def __init__(
        self, reported: dict[str, str] | None, pid: int | None, installed: str | None
    ) -> None:
        self.reported = reported
        env = {} if installed is None else {st.API_BASE_PATH_KEY: installed}
        self.kernel_spec = type("Spec", (), {"env": env})()
        self.provisioner = type("Provisioner", (), {"pid": pid})()
        self.environment: dict[str, str] = {}
        self.events: list[str] = []

    def start_kernel(self) -> None:
        """Fix the process's environment at the spec's, as a start does."""
        self.events.append("start")
        self.environment = dict(self.kernel_spec.env)

    def client(self) -> object:
        """Hand out a client: the first step toward sending the kernel a file."""
        self.events.append("client")
        return type(
            "Client",
            (),
            {
                "start_channels": lambda _self: self.events.append("channels"),
                "wait_for_ready": lambda _self, timeout: self.events.append("ready"),
            },
        )()

    def shutdown_kernel(self, now: bool = False) -> None:
        """Record that the kernel was shut down, and how."""
        self.events.append(f"shutdown(now={now})")


def stand_in_kernel(
    monkeypatch: pytest.MonkeyPatch,
    reported: dict[str, str] | None = None,
    pid: int | None = 4242,
    installed: str | None = st.LOCAL_API_BASE_PATH,
    interfaces: dict[str, set[str]] | None = None,
) -> StandInKernel:
    """Make ``start_kernel`` build a stand-in manager; ``reported`` overrides its view.

    ``installed`` is the environment's own kernel setting, the local address
    by default as ``pin-address`` leaves it; ``interfaces`` what each process
    ("self", or the kernel's pid as text) sees, loopback alone by default.
    """
    seen = interfaces or {}
    monkeypatch.setattr(
        st, "network_interfaces", lambda pid="self": seen.get(str(pid), {"lo"})
    )
    monkeypatch.delenv(st.NAMESPACE_ENV, raising=False)
    manager = StandInKernel(reported, pid, installed)
    module = type(sys)("jupyter_client")
    module.KernelManager = lambda kernel_name: manager  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jupyter_client", module)
    monkeypatch.setattr(
        st,
        "kernel_environment",
        lambda _pid: (
            manager.reported if manager.reported is not None else manager.environment
        ),
    )
    return manager


@pytest.mark.unit
class TestKernelAddressGuard:
    """The kernel is started with this machine's address and refused if it shows another."""

    def test_the_kernel_is_started_with_the_local_address(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The control: the spec holds the local address when the kernel starts."""
        manager = stand_in_kernel(monkeypatch)
        returned, client = st.start_kernel()
        assert returned is manager
        assert manager.environment[st.API_BASE_PATH_KEY] == st.LOCAL_API_BASE_PATH
        assert manager.events == ["start", "client", "channels", "ready"]
        assert client is not None

    @pytest.mark.parametrize(
        "reported",
        [
            {st.API_BASE_PATH_KEY: "https://example.org"},
            {st.API_BASE_PATH_KEY: "http://127.0.0.1:8080"},
            {st.API_BASE_PATH_KEY: "http://localhost:9"},
            {st.API_BASE_PATH_KEY: ""},
            {"PATH": "/usr/bin"},
            {},
        ],
        ids=["public", "other_local_port", "other_name", "empty", "absent_key", "none"],
    )
    def test_a_kernel_showing_another_address_is_refused_before_any_file(
        self, monkeypatch: pytest.MonkeyPatch, reported: dict[str, str]
    ) -> None:
        """The refusal: no client, no channels, and the kernel is shut down at once."""
        manager = stand_in_kernel(monkeypatch, reported=reported)
        with pytest.raises(st.ToolError, match="nothing was sent to it"):
            st.start_kernel()
        assert manager.events == ["start", "shutdown(now=True)"]

    def test_a_kernel_whose_process_cannot_be_found_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No process id means no way to read the address, which is a refusal."""
        manager = stand_in_kernel(monkeypatch, pid=None)
        with pytest.raises(st.ToolError, match="nothing was sent to it"):
            st.start_kernel()
        assert manager.events == ["start", "shutdown(now=True)"]


@pytest.mark.unit
class TestKernelGuardInTheEnvironment:
    """The environment's own setting and the namespace (prompt 112, preamble c)."""

    @pytest.mark.parametrize(
        "installed",
        ["http://sysml2.intercax.com:9000", "", None],
        ids=["public_restored", "empty", "absent"],
    )
    def test_the_public_address_restored_in_the_environment_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, installed: str | None
    ) -> None:
        """The plant: the setting the package installs. Refused before any start."""
        manager = stand_in_kernel(monkeypatch, installed=installed)
        with pytest.raises(st.ToolError, match="pin-address"):
            st.start_kernel()
        assert manager.events == []

    def test_the_namespace_dropped_is_refused_before_the_kernel_starts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The plant: this process sees another interface."""
        manager = stand_in_kernel(monkeypatch, interfaces={"self": {"lo", "eth0"}})
        with pytest.raises(st.ToolError, match="loopback-only network namespace"):
            st.start_kernel()
        assert manager.events == []

    def test_a_kernel_outside_the_namespace_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The plant: the kernel process sees another interface; it is shut down."""
        manager = stand_in_kernel(monkeypatch, interfaces={"4242": {"lo", "eth0"}})
        with pytest.raises(st.ToolError, match="the kernel is not in"):
            st.start_kernel()
        assert manager.events == ["start", "shutdown(now=True)"]

    def test_the_explicit_opt_out_runs_without_the_namespace(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Where a machine forbids the namespace it is opted out by name, not by default.

        On GitHub Actions only (112d): without ``GITHUB_ACTIONS=true`` the
        opt-out is refused, which the tests below pin.
        """
        manager = stand_in_kernel(
            monkeypatch, interfaces={"self": {"lo", "eth0"}, "4242": {"lo", "eth0"}}
        )
        monkeypatch.setenv(st.NAMESPACE_ENV, "off")
        monkeypatch.setenv(st.CI_ENV, "true")
        st.start_kernel()
        assert manager.events == ["start", "client", "channels", "ready"]
        monkeypatch.setenv(st.NAMESPACE_ENV, "on")
        assert st.namespace_required() is True

    @staticmethod
    def _opt_out_elsewhere(
        monkeypatch: pytest.MonkeyPatch, actions: str | None
    ) -> None:
        """The opt-out set, ``GITHUB_ACTIONS`` absent or not ``true``."""
        monkeypatch.setenv(st.NAMESPACE_ENV, "off")
        if actions is None:
            monkeypatch.delenv(st.CI_ENV, raising=False)
        else:
            monkeypatch.setenv(st.CI_ENV, actions)

    REFUSED = f"{st.NAMESPACE_ENV}=off is honoured only on GitHub Actions"

    @pytest.mark.parametrize(
        "actions", [None, "", "false"], ids=["absent", "empty", "false"]
    )
    def test_the_opt_out_off_actions_is_refused_by_the_rule(
        self, monkeypatch: pytest.MonkeyPatch, actions: str | None
    ) -> None:
        """``namespace_required`` refuses it, naming the variable."""
        self._opt_out_elsewhere(monkeypatch, actions)
        with pytest.raises(st.ToolError, match=self.REFUSED):
            st.namespace_required()

    @pytest.mark.parametrize(
        "actions", [None, "", "false"], ids=["absent", "empty", "false"]
    )
    def test_the_opt_out_off_actions_is_refused_before_any_kernel(
        self, monkeypatch: pytest.MonkeyPatch, actions: str | None
    ) -> None:
        """``start_kernel`` refuses it on a route that does not come through ``main``."""
        manager = stand_in_kernel(
            monkeypatch, interfaces={"self": {"lo", "eth0"}, "4242": {"lo", "eth0"}}
        )
        self._opt_out_elsewhere(monkeypatch, actions)
        with pytest.raises(st.ToolError, match=self.REFUSED):
            st.start_kernel()
        assert manager.events == []

    @pytest.mark.parametrize(
        "command",
        [["validate"], ["views", "--check"], ["pin-address"]],
        ids=["validate", "views_check", "pin_address"],
    )
    @pytest.mark.parametrize(
        "actions", [None, "", "false"], ids=["absent", "empty", "false"]
    )
    def test_the_opt_out_off_actions_is_refused_by_every_command(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        actions: str | None,
        command: list[str],
    ) -> None:
        """``main`` exits 3 naming the variable, with no re-run and no kernel."""
        (tmp_path / "System-model").mkdir()
        (tmp_path / "System-model" / "00.sysml").write_text(
            "package P { }\n", encoding="utf-8"
        )
        self._opt_out_elsewhere(monkeypatch, actions)
        monkeypatch.delenv(st.NAMESPACE_MARK, raising=False)
        monkeypatch.setattr(st.sys, "platform", "linux")
        monkeypatch.setattr(
            st.subprocess, "run", lambda *a, **k: pytest.fail("re-run in a namespace")
        )
        monkeypatch.setattr(
            st, "start_kernel", lambda: pytest.fail("start_kernel called")
        )
        monkeypatch.setattr(
            st, "pin_address", lambda **k: pytest.fail("pin_address called")
        )
        assert st.main(["--repo-root", str(tmp_path), *command]) == 3
        assert self.REFUSED in capsys.readouterr().err

    @staticmethod
    def _honoured_opt_out(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
    ) -> None:
        """A model without a URL, the opt-out on GitHub Actions, every route stood in.

        The kernel, the cache read and the environment's kernel setting each
        refuse with one marker, so a command ends at its first work.
        """
        (tmp_path / "System-model").mkdir()
        (tmp_path / "System-model" / "00.sysml").write_text(
            "package P { }\n", encoding="utf-8"
        )
        monkeypatch.setenv(st.NAMESPACE_ENV, "off")
        monkeypatch.setenv(st.CI_ENV, "true")
        monkeypatch.delenv(st.NAMESPACE_MARK, raising=False)
        monkeypatch.setattr(st.sys, "platform", platform)
        monkeypatch.setattr(
            st.subprocess, "run", lambda *a, **k: pytest.fail("re-run in a namespace")
        )

        def refuse(*args: object, **kwargs: object) -> None:
            raise st.ToolError("STAND-IN REFUSED")

        for name in ("start_kernel", "load_ast", "pin_address"):
            monkeypatch.setattr(st, name, refuse)

    COMMANDS = pytest.mark.parametrize(
        "command",
        [["validate"], ["views", "--check"], ["pin-address"]],
        ids=["validate", "views_check", "pin_address"],
    )

    @COMMANDS
    def test_the_honoured_opt_out_is_announced_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        command: list[str],
    ) -> None:
        """One line on stderr, before the command's work, whatever the command; no re-run.

        ``views --check`` starts no kernel and ``pin-address`` only writes a
        setting: the rule is applied to every command, so each says it.
        """
        self._honoured_opt_out(tmp_path, monkeypatch, "linux")
        assert st.main(["--repo-root", str(tmp_path), *command]) == 3
        err = capsys.readouterr().err
        assert err.count(st.NAMESPACE_OFF_NOTICE) == 1
        assert err.index(st.NAMESPACE_OFF_NOTICE) < err.index("STAND-IN REFUSED")

    @COMMANDS
    def test_off_linux_the_honoured_opt_out_says_nothing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        command: list[str],
    ) -> None:
        """Off Linux the tool never makes a namespace, so there is nothing to announce."""
        self._honoured_opt_out(tmp_path, monkeypatch, "win32")
        assert st.main(["--repo-root", str(tmp_path), *command]) == 3
        err = capsys.readouterr().err
        assert "STAND-IN REFUSED" in err
        assert st.NAMESPACE_ENV not in err

    @pytest.mark.parametrize("value", ["on", None], ids=["on", "unset"])
    def test_no_announcement_when_the_namespace_is_required(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        value: str | None,
    ) -> None:
        """The control: in the namespace's child the command runs, and nothing is said."""
        (tmp_path / "System-model").mkdir()
        (tmp_path / "System-model" / "00.sysml").write_text(
            "package P { }\n", encoding="utf-8"
        )
        if value is None:
            monkeypatch.delenv(st.NAMESPACE_ENV, raising=False)
        else:
            monkeypatch.setenv(st.NAMESPACE_ENV, value)
        monkeypatch.setenv(st.CI_ENV, "true")
        monkeypatch.setenv(st.NAMESPACE_MARK, "1")
        monkeypatch.setattr(st.sys, "platform", "linux")

        def refuse() -> None:
            raise st.ToolError("STAND-IN KERNEL REFUSED")

        monkeypatch.setattr(st, "start_kernel", refuse)
        assert st.main(["--repo-root", str(tmp_path), "validate"]) == 3
        err = capsys.readouterr().err
        assert "STAND-IN KERNEL REFUSED" in err
        assert st.NAMESPACE_ENV not in err

    def test_the_interfaces_are_the_processes_own_namespaces(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``/proc/<pid>/net/dev`` is read: the header's two lines skipped."""
        text = "Inter-|   Receive\n face |bytes\n    lo: 1 2 3\n  eth0: 4 5 6\n"
        real = Path
        monkeypatch.setattr(
            st,
            "Path",
            lambda p: tmp_path / "dev" if str(p).endswith("net/dev") else real(p),
        )
        (tmp_path / "dev").write_text(text, encoding="utf-8")
        assert st.network_interfaces(7) == {"lo", "eth0"}

    def test_the_tool_reruns_itself_in_the_namespace(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A kernel command goes through ``unshare -r -n``; the read-only check does not."""
        calls: list[tuple[list[str], dict[str, str]]] = []

        def run(command: list[str], env: dict[str, str], check: bool) -> object:
            del check
            calls.append((command, env))
            return type("Done", (), {"returncode": 0})()

        monkeypatch.setattr(st.subprocess, "run", run)
        monkeypatch.setattr(st.sys, "platform", "linux")
        monkeypatch.delenv(st.NAMESPACE_ENV, raising=False)
        monkeypatch.delenv(st.NAMESPACE_MARK, raising=False)
        assert st.main(["validate"]) == 0
        command, env = calls[0]
        assert command[:3] == ["unshare", "-r", "-n"]
        assert command[-1] == "validate" and env[st.NAMESPACE_MARK] == "1"
        assert "ip link set lo up" in command[5]

    def test_the_read_only_check_starts_no_namespace(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """``views --check`` never starts a kernel and is not re-run."""
        # The model has to pass the scan, or main returns before it decides on the
        # re-run. It has no export, so NO EXPORT shows the command got past that.
        (tmp_path / "00.sysml").write_text("package P { }\n", encoding="utf-8")
        monkeypatch.setattr(
            st.subprocess, "run", lambda *a, **k: pytest.fail("re-run in a namespace")
        )
        monkeypatch.setattr(st.sys, "platform", "linux")
        # The sysml job sets the opt-out, under which nothing is re-run anyway.
        monkeypatch.delenv(st.NAMESPACE_ENV, raising=False)
        monkeypatch.delenv(st.NAMESPACE_MARK, raising=False)
        code = st.main(["--model-dir", str(tmp_path), "views", "--check"])
        assert code == 3
        assert "NO EXPORT" in capsys.readouterr().err

    @pytest.mark.parametrize("given", ["http://sysml2.intercax.com:9000", None])
    def test_pinning_writes_the_local_address_and_reads_it_back(
        self, tmp_path: Path, given: str | None
    ) -> None:
        """The setup's rewrite, on a copy of the package's own kernel.json."""
        spec = {
            "argv": ["java"],
            "env": {} if given is None else {st.API_BASE_PATH_KEY: given},
        }
        path = tmp_path / "kernel.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        assert st.pin_kernel_json(path, check_only=True) == given
        assert st.pin_kernel_json(path, check_only=False) == st.LOCAL_API_BASE_PATH
        assert json.loads(path.read_text(encoding="utf-8"))["argv"] == ["java"]


@pytest.mark.unit
class TestModelHash:
    """The hash names the model, not the checkout."""

    def _write(
        self, directory: Path, text: bytes, name: str = "00.sysml"
    ) -> list[Path]:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_bytes(text)
        return st.model_files(directory)

    def test_crlf_and_lf_checkouts_hash_alike(self, tmp_path: Path) -> None:
        """A Windows working tree and a Linux runner agree."""
        unix = self._write(tmp_path / "a", b"package P {\n}\n")
        windows = self._write(tmp_path / "b", b"package P {\r\n}\r\n")
        assert st.compute_model_hash(unix, tmp_path / "a") == st.compute_model_hash(
            windows, tmp_path / "b"
        )

    def test_a_changed_byte_and_a_renamed_file_change_it(self, tmp_path: Path) -> None:
        """The control for the test above: the hash is not constant."""
        base = st.compute_model_hash(
            self._write(tmp_path / "a", b"package P {}\n"), tmp_path / "a"
        )
        edited = st.compute_model_hash(
            self._write(tmp_path / "b", b"package Q {}\n"), tmp_path / "b"
        )
        renamed = st.compute_model_hash(
            self._write(tmp_path / "c", b"package P {}\n", "01.sysml"), tmp_path / "c"
        )
        assert len({base, edited, renamed}) == 3

    def test_a_stale_or_missing_export_stops_a_read_only_command(
        self, tmp_path: Path
    ) -> None:
        """``views --check`` never starts the kernel to repair its own input."""
        paths = st.Paths(repo_root=tmp_path, model_dir=tmp_path / "model")
        self._write(paths.model_dir, b"package P {}\n")
        with pytest.raises(st.ToolError, match="NO EXPORT"):
            st.load_ast(paths, auto_validate=False)
        paths.cache_ast.parent.mkdir()
        paths.cache_ast.write_text(
            json.dumps(
                {"model_hash": "0" * 16, "packages": [], "files": [], "elements": {}}
            ),
            encoding="utf-8",
        )
        with pytest.raises(st.ToolError, match="STALE EXPORT"):
            st.load_ast(paths, auto_validate=False)

    def test_a_current_export_is_returned_without_a_kernel(
        self, tmp_path: Path
    ) -> None:
        """The control: with the model's own hash the cache is read."""
        paths = st.Paths(repo_root=tmp_path, model_dir=tmp_path / "model")
        files = self._write(paths.model_dir, b"package P {}\n")
        payload = {
            "model_hash": st.compute_model_hash(files, paths.model_dir),
            "packages": ["P"],
            "files": ["00.sysml"],
            "elements": {},
        }
        paths.cache_ast.parent.mkdir()
        paths.cache_ast.write_text(json.dumps(payload), encoding="utf-8")
        assert st.load_ast(paths, auto_validate=False) == payload


# ---------------------------------------------------------------------------
# Check 1: structure
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestStructure:
    """Parts against modules, and imports against connections."""

    def test_a_connected_import_passes(self) -> None:
        """The small model: the solver imports the scheme, and an interface joins them."""
        assert st.check_structure(model(), graph(("solver", "scheme"))) == []

    def test_an_import_the_model_does_not_connect_fails(self) -> None:
        """The plant: the same import with the interface removed from the model."""
        found = messages(
            st.check_structure(model(connections=()), graph(("solver", "scheme"))),
            st.CHECK_STRUCTURE,
        )
        assert found == [
            "src/solver.py imports src/scheme.py, and the model connects solver and "
            "scheme by no interface or dependency"
        ]

    def test_an_interface_connects_an_import_in_either_direction(self) -> None:
        """A provider may import its consumer's record type: the pair is what counts."""
        assert st.check_structure(model(), graph(("scheme", "solver"))) == []

    def test_a_dependency_connects_only_its_client_to_its_supplier(self) -> None:
        """A dependency says who uses whom, so the reverse import is not covered."""
        uses = model(connections=(dependency("solver", "scheme"),))
        assert st.check_structure(uses, graph(("solver", "scheme"))) == []
        reverse = messages(
            st.check_structure(uses, graph(("scheme", "solver"))), st.CHECK_STRUCTURE
        )
        assert len(reverse) == 1 and "src/scheme.py imports src/solver.py" in reverse[0]

    def test_a_module_with_no_part_fails_unless_listed_as_pending(self) -> None:
        """A new module cannot appear without the model saying what it is."""
        modules = ("solver", "scheme", "newcomer")
        found = messages(
            st.check_structure(model(), graph(modules=modules)), st.CHECK_STRUCTURE
        )
        assert found == [
            "module src/newcomer.py has no part and is not listed as pending migration"
        ]
        listed = model(pending_modules=("src/newcomer.py",))
        assert st.check_structure(listed, graph(modules=modules)) == []

    def test_a_part_with_no_module_fails(self) -> None:
        """A part allocated to nothing, and one allocated to a file that is not there."""
        unallocated = model(parts=(part("solver"), part("scheme", module="")))
        found = messages(
            st.check_structure(unallocated, graph(modules=("solver",))),
            st.CHECK_STRUCTURE,
        )
        assert found == ["part scheme is allocated to no module"]
        gone = messages(
            st.check_structure(model(), graph(modules=("solver",))), st.CHECK_STRUCTURE
        )
        assert gone == [
            "part scheme names the module src/scheme.py, which is not under src/, "
            "a script of scripts/, a directory of core/ or a script of the pages "
            "under site/"
        ]

    def test_a_part_may_name_a_page_script(self) -> None:
        """The decision page's arithmetic is a browser script, not a module of src/."""
        page = part("page", module="site/tools/decision.js")
        facts = model(parts=(part("solver"), part("scheme"), page))
        scripts = replace(
            graph(("solver", "scheme")), pages=("site/tools/decision.js",)
        )
        assert st.check_structure(facts, scripts) == []
        found = messages(
            st.check_structure(facts, graph(("solver", "scheme"))), st.CHECK_STRUCTURE
        )
        assert found == [
            "part page names the module site/tools/decision.js, which is not under "
            "src/, a script of scripts/, a directory of core/ or a script of the "
            "pages under site/"
        ]

    def test_a_part_with_no_documentation_fails(self) -> None:
        """Prompt 119: the documentation is the components view's responsibility.

        In place of the annotations file's refusal of an empty responsibility.
        """
        bare = model(parts=(part("solver"), replace(part("scheme"), doc=" \n")))
        assert messages(st.check_structure(bare, graph()), st.CHECK_STRUCTURE) == [
            "part scheme has no documentation: its responsibility in the components "
            "view would be empty"
        ]
        assert st.check_structure(model(), graph()) == []

    def test_a_part_may_name_a_script_or_a_core_directory(self) -> None:
        """Prompt 119: the scenario runner is a script, the compiled core a directory."""
        runner = part("runner", module="scripts/run.py")
        core = part("core", module="core/")
        facts = model(parts=(part("solver"), part("scheme"), runner, core))
        known = replace(
            graph(("solver", "scheme")),
            scripts=("scripts/run.py",),
            directories=("core/", "core/cuda/"),
        )
        assert st.check_structure(facts, known) == []
        found = messages(
            st.check_structure(facts, graph(("solver", "scheme"))), st.CHECK_STRUCTURE
        )
        assert found == [
            f"part {usage} names the module {module}, which is not under src/, a "
            "script of scripts/, a directory of core/ or a script of the pages under "
            "site/"
            for usage, module in (("runner", "scripts/run.py"), ("core", "core/"))
        ]

    def test_a_script_needs_no_part_and_its_imports_of_parts_are_checked(self) -> None:
        """A tooling script has no part; a script part's import of a part is a connection."""
        tooling = replace(
            graph(("solver", "scheme")),
            scripts=("scripts/bench.py", "scripts/run.py"),
            edges=frozenset(
                {
                    ("src/solver.py", "src/scheme.py"),
                    ("scripts/bench.py", "src/solver.py"),
                    ("scripts/run.py", "src/solver.py"),
                }
            ),
        )
        runner = part("runner", module="scripts/run.py")
        facts = model(parts=(part("solver"), part("scheme"), runner))
        assert messages(st.check_structure(facts, tooling), st.CHECK_STRUCTURE) == [
            "scripts/run.py imports src/solver.py, and the model connects runner and "
            "solver by no interface or dependency"
        ]
        assert st.unconnected_imports(facts, tooling) == []
        connected = replace(
            facts, connections=(*facts.connections, dependency("runner", "solver"))
        )
        assert st.check_structure(connected, tooling) == []

    def test_the_graph_reads_the_scripts_imports_and_the_core(
        self, tmp_path: Path
    ) -> None:
        """A script's import of src/ and of another script, dotted or bare (prompt 119)."""
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "solver.py").write_text('"""Solver."""\n', encoding="utf-8")
        (tmp_path / "scripts").mkdir()
        (tmp_path / "scripts" / "frames.py").write_text(
            "from src.solver import x\n", encoding="utf-8"
        )
        (tmp_path / "scripts" / "draw.py").write_text(
            "import frames\nraise RuntimeError('never imported')\n", encoding="utf-8"
        )
        (tmp_path / "scripts" / "other.py").write_text(
            "from scripts.frames import y\n", encoding="utf-8"
        )
        (tmp_path / "core" / "cuda").mkdir(parents=True)
        source = st.SourceGraph.read(tmp_path / "src", tmp_path)
        assert source.scripts == (
            "scripts/draw.py",
            "scripts/frames.py",
            "scripts/other.py",
        )
        assert source.edges == {
            ("scripts/frames.py", "src/solver.py"),
            ("scripts/draw.py", "scripts/frames.py"),
            ("scripts/other.py", "scripts/frames.py"),
        }
        assert source.directories == ("core/", "core/cuda/")
        assert source.modules == ("src/solver.py",)

    def test_the_graph_reads_the_pages_scripts(self, tmp_path: Path) -> None:
        """Every .js file under site/, as a path from the repository's root."""
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "solver.py").write_text('"""Solver."""\n', encoding="utf-8")
        (tmp_path / "site" / "tools").mkdir(parents=True)
        (tmp_path / "site" / "tools" / "decision.js").write_text("", encoding="utf-8")
        (tmp_path / "site" / "tools" / "index.html").write_text("", encoding="utf-8")
        source = st.SourceGraph.read(tmp_path / "src", tmp_path)
        assert source.pages == ("site/tools/decision.js",)

    def test_a_stale_pending_entry_fails(self) -> None:
        """A module listed as pending that has a part, or that is not there."""
        has_part = model(pending_modules=("src/scheme.py",))
        assert messages(st.check_structure(has_part, graph()), st.CHECK_STRUCTURE) == [
            "module src/scheme.py is listed as pending and has a part"
        ]
        gone = model(pending_modules=("src/ghost.py",))
        assert messages(st.check_structure(gone, graph()), st.CHECK_STRUCTURE) == [
            "pending module src/ghost.py is not under src/"
        ]

    def test_an_import_between_two_external_parts_is_outside_the_slice(self) -> None:
        """Neither end is modelled, so the slice's model says nothing of it."""
        outside = model(
            parts=(part("solver", st.ROLE_EXTERNAL), part("scheme", st.ROLE_EXTERNAL)),
            connections=(),
        )
        assert st.check_structure(outside, graph(("solver", "scheme"))) == []
        one_inside = model(
            parts=(part("solver"), part("scheme", st.ROLE_EXTERNAL)), connections=()
        )
        assert len(st.check_structure(one_inside, graph(("solver", "scheme")))) == 1

    def test_an_import_of_a_pending_module_is_listed_and_not_failed(self) -> None:
        """The edge of the model is visible in the dependency view."""
        modules = ("solver", "scheme", "later")
        facts = model(pending_modules=("src/later.py",))
        source = graph(("solver", "scheme"), ("solver", "later"), modules=modules)
        assert st.check_structure(facts, source) == []
        assert st.unconnected_imports(facts, source) == [
            ("src/solver.py", "src/later.py")
        ]

    def test_the_source_graph_is_gen_system_maps(self, tmp_path: Path) -> None:
        """The import graph is read by the generator's own functions, from text."""
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "__init__.py").write_text("", encoding="utf-8")
        (tmp_path / "src" / "solver.py").write_text(
            "from src.scheme import step\nraise RuntimeError('never imported')\n",
            "utf-8",
        )
        (tmp_path / "src" / "scheme.py").write_text(
            "def step():\n    return 1\n", "utf-8"
        )
        source = st.SourceGraph.read(tmp_path / "src", tmp_path)
        assert source.modules == ("src/scheme.py", "src/solver.py")
        assert source.edges == {("src/solver.py", "src/scheme.py")}


# ---------------------------------------------------------------------------
# Check 2: traceability
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTraceability:
    """Every requirement satisfied and verified, every identifier defined."""

    def test_the_small_model_traces(self) -> None:
        """One requirement, satisfied by a part, verified by a case naming its file."""
        assert st.check_traceability(model(), KNOWN) == []

    def test_a_requirement_with_no_satisfying_part_fails(self) -> None:
        """The plant: the satisfy link removed."""
        facts = model(requirements=(requirement("REQ-T05", satisfied_by=()),))
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "REQ-T05 is satisfied by no part"
        ]

    def test_a_requirement_satisfied_by_something_that_is_no_part_fails(self) -> None:
        """A satisfy link to an element the architecture does not hold."""
        facts = model(
            requirements=(requirement("REQ-T05", satisfied_by=("sim.ghost",)),)
        )
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "REQ-T05 is satisfied by sim.ghost, which is not a part of sim or a "
            "function of tool"
        ]

    def test_a_requirement_with_no_verification_case_fails(self) -> None:
        """The plant: no case verifies it, and the case then verifies nothing."""
        facts = model(
            requirements=(requirement("REQ-T05", cases=(), verified_by_text=""),),
            cases=(case(verifies=()),),
        )
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "REQ-T05 has no verification case",
            "case VC-1 verifies no requirement",
        ]

    def test_an_identifier_cited_and_not_defined_fails(self) -> None:
        """One of each kind, cited in the model's text and defined nowhere."""
        facts = model(
            texts=(
                "See REQ-T99, OBL-T05-9, VAL-999, ADR-099 and ECR-099; and REQ-S04.",
            )
        )
        # REQ-S04 is not the small model's: since prompt 119 no register beside
        # the model defines a requirement.
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "ADR-099 is cited and nothing defines it",
            "ECR-099 is cited and nothing defines it",
            "OBL-T05-9 is cited and nothing defines it",
            "REQ-S04 is cited and nothing defines it",
            "REQ-T99 is cited and nothing defines it",
            "VAL-999 is cited and nothing defines it",
        ]

    def test_identifiers_the_records_define_may_be_cited(self) -> None:
        """The control: the model's, the plan's and the decisions' identifiers pass."""
        facts = model(texts=("REQ-T05 bounds it (ADR-014; VAL-007).",))
        assert st.check_traceability(facts, KNOWN) == []

    def test_an_obligation_needs_a_parent(self) -> None:
        """Derived from a requirement of the model, or resting on a decision.

        A pending parent no longer places one: the model is the register since
        prompt 119 (``test_a_parent_that_nothing_defines_fails``).
        """
        orphan = requirement("OBL-T05-1", status="")
        facts = model(requirements=(requirement("REQ-T05"), orphan))
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "OBL-T05-1 is derived from no parent"
        ]
        for parent in (
            {"derived_from": ("REQ-T05",)},
            {"decisions": ("ADR-014",)},
        ):
            placed = model(
                requirements=(requirement("REQ-T05"), replace(orphan, **parent))
            )
            assert st.check_traceability(placed, KNOWN) == []

    def test_a_parent_that_nothing_defines_fails(self) -> None:
        """A pending parent the model does not hold, and a decision with no record."""
        pending = requirement("OBL-S99-1", status="", pending_parents=("REQ-S99",))
        facts = model(requirements=(requirement("REQ-T05"), pending))
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "OBL-S99-1 cites the parent REQ-S99, which nothing defines"
        ]
        decided = requirement("OBL-D99-1", status="", decisions=("ADR-099",))
        facts = model(requirements=(requirement("REQ-T05"), decided))
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "OBL-D99-1 rests on ADR-099, which nothing defines"
        ]

    def test_a_pending_parent_the_model_now_holds_fails(self) -> None:
        """When a slice lands, an obligation waiting on its requirement must be linked."""
        waiting = requirement("OBL-T05-1", status="", pending_parents=("REQ-T05",))
        facts = model(requirements=(requirement("REQ-T05"), waiting))
        found = messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY)
        assert found == [
            "OBL-T05-1 lists REQ-T05 as a pending parent, and the model defines it: "
            "derive from it instead"
        ]

    def test_a_test_file_the_register_names_and_no_case_does_fails(self) -> None:
        """The register's own account of what verifies a requirement binds the cases."""
        facts = model(
            requirements=(
                requirement(
                    "REQ-T05",
                    verified_by_text="tests/test_solver.py; tests/test_other.py",
                ),
            )
        )
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "REQ-T05's register text names tests/test_other.py, and none of its cases "
            "names a test in it"
        ]

    def test_a_requirement_of_the_register_needs_a_status(self) -> None:
        """A requirement keeps its status on migration (ADR-019 H.3)."""
        facts = model(requirements=(requirement("REQ-T05", status=""),))
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "REQ-T05 has no status"
        ]


# ---------------------------------------------------------------------------
# The logical layer (prompt 115)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestLogicalLayer:
    """Prompt 115: the logical layer's rules, each shown failing on its plant.

    A capability is satisfied only by functions of ``tool``, a design
    constraint only by parts of ``sim``; every requirement has a kind; every
    part is allocated to a function, and every function has a part allocated
    or names the modules it waits on.
    """

    def _capability(self, **changes: object) -> st.RequirementFact:
        return requirement(
            "REQ-T05",
            **{"kind": st.KIND_CAPABILITY, "satisfied_by": ("transport",), **changes},
        )

    def test_the_small_model_and_a_capability_on_a_function_pass(self) -> None:
        """The controls: a part, a design constraint and a capability, each where it belongs."""
        assert st.check_structure(model(), graph(("solver", "scheme"))) == []
        assert st.check_traceability(model(), KNOWN) == []
        facts = model(requirements=(self._capability(),))
        assert st.check_traceability(facts, KNOWN) == []

    def test_a_capability_satisfied_by_a_physical_part_fails(self) -> None:
        """The plant: a capability's satisfy link pointed at the part, not the function."""
        facts = model(requirements=(self._capability(satisfied_by=("sim.solver",)),))
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "REQ-T05 is a capability and is satisfied by the physical part sim.solver: "
            "a capability is satisfied only by functions of tool"
        ]

    def test_a_design_constraint_satisfied_by_a_function_fails(self) -> None:
        """The plant: a design constraint's satisfy link pointed at a function."""
        facts = model(
            requirements=(requirement("REQ-T05", satisfied_by=("tool.transport",)),)
        )
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "REQ-T05 is a design constraint and is satisfied by the function "
            "tool.transport: a design constraint is satisfied only by parts of sim"
        ]

    def test_a_requirement_with_no_kind_fails(self) -> None:
        """The plant: the kind left out of a requirement's metadata."""
        facts = model(requirements=(requirement("REQ-T05", kind=""),))
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "REQ-T05 has no kind"
        ]

    def test_an_obligation_is_held_to_its_parents_kind(self) -> None:
        """An obligation of a capability on a part fails; on the function it passes."""
        child = requirement(
            "OBL-T05-1", status="", derived_from=("REQ-T05",), satisfied_by=("solver",)
        )
        facts = model(requirements=(self._capability(), child))
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "OBL-T05-1 is a capability and is satisfied by the physical part solver: "
            "a capability is satisfied only by functions of tool"
        ]
        placed = replace(child, satisfied_by=("transport",))
        assert (
            st.check_traceability(
                model(requirements=(self._capability(), placed)), KNOWN
            )
            == []
        )
        # Under a design constraint the same obligation belongs on the part.
        assert (
            st.check_traceability(
                model(requirements=(requirement("REQ-T05"), child)), KNOWN
            )
            == []
        )

    def test_an_obligation_whose_parent_is_pending_lies_in_one_layer(self) -> None:
        """Its kind is not in the model yet: satisfied by both layers it fails."""
        waiting = requirement(
            "OBL-S04-1",
            status="",
            pending_parents=("REQ-S04",),
            satisfied_by=("solver", "transport"),
        )
        facts = model(requirements=(requirement("REQ-T05"), waiting))
        # Read through check_kinds: the pending parent itself is a finding of
        # check 2 since prompt 119.
        assert messages(st.check_kinds(facts), st.CHECK_TRACEABILITY) == [
            "OBL-S04-1 has no kind the model holds and is satisfied by both functions "
            "and parts"
        ]
        for layer in (("solver",), ("transport",)):
            one = model(
                requirements=(
                    requirement("REQ-T05"),
                    replace(waiting, satisfied_by=layer),
                )
            )
            assert st.check_kinds(one) == []

    def test_a_part_allocated_to_nothing_fails(self) -> None:
        """The plant: the scheme's allocation removed."""
        facts = model(allocations=(allocation("solver", "transport"),))
        found = messages(
            st.check_structure(facts, graph(("solver", "scheme"))), st.CHECK_STRUCTURE
        )
        assert found == ["part scheme is allocated to no function of tool"]

    def test_a_function_with_nothing_allocated_fails_unless_it_names_its_modules(
        self,
    ) -> None:
        """The plant: a second function given no part; naming its pending modules passes."""
        idle = function("deciding")
        facts = model(functions=(function("transport"), idle))
        found = messages(
            st.check_structure(facts, graph(("solver", "scheme"))), st.CHECK_STRUCTURE
        )
        assert found == [
            "function deciding has no part allocated to it and names no pending module"
        ]
        waiting = model(
            functions=(function("transport"), function("deciding", "src/x.py"))
        )
        assert st.check_allocation(waiting) == []

    def test_an_allocation_that_is_not_part_to_function_fails(self) -> None:
        """An end that is no part of sim, or no function of tool, is named."""
        for wrong in (
            st.AllocationFact("sim.ghost", "tool.transport"),
            st.AllocationFact("sim.solver", "tool.ghost"),
            st.AllocationFact("tool.transport", "sim.solver"),
        ):
            facts = model(allocations=(*model().allocations, wrong))
            assert messages(st.check_allocation(facts), st.CHECK_STRUCTURE) == [
                f"the allocation of {wrong.allocated} to {wrong.function} is not of a "
                "part of sim to a function of tool"
            ]

    def test_a_function_is_a_satisfier_and_an_unknown_name_is_not(self) -> None:
        """The satisfier rule reads both layers: a function passes, a ghost fails."""
        facts = model(requirements=(self._capability(satisfied_by=("tool.ghost",)),))
        assert messages(st.check_traceability(facts, KNOWN), st.CHECK_TRACEABILITY) == [
            "REQ-T05 is satisfied by tool.ghost, which is not a part of sim or a "
            "function of tool"
        ]

    def test_the_allocation_view_marks_each_part_under_its_function(self) -> None:
        """ALLOCATION.md: the matrix's marks are the allocations, no more."""
        facts = model(
            functions=(function("transport"), function("deciding", "src/x.py")),
            allocations=(
                allocation("solver", "transport"),
                allocation("scheme", "transport"),
                allocation("scheme", "deciding"),
            ),
            function_links=(
                st.FunctionLinkFact(
                    "decidingFromTransport", "deciding", "transport", "x"
                ),
            ),
            requirements=(self._capability(),),
        )
        text = st.render_allocation(facts)
        assert "| Part | Module | transport | deciding |" in text
        assert "| solver | `src/solver.py` | X |  |" in text
        assert "| scheme | `src/scheme.py` | X | X |" in text
        assert "| deciding | scheme | `src/x.py` | transport | - |" in text
        assert "| transport | scheme, solver | - | - | REQ-T05 |" in text
        assert "| `decidingFromTransport` | deciding | transport | x |" in text
        assert text.splitlines()[0].startswith("<!-- GENERATED")
        assert "ALLOCATION.md" in st.VIEW_NAMES


@pytest.mark.unit
class TestFoundationRules:
    """Prompt 116's two rules, each shown failing on its plant.

    An interface carries an item, and the functions' links are directed
    dependencies between functions of the tool.
    """

    def test_the_small_model_carries_its_item(self) -> None:
        """The control: the scheme's port carries one item."""
        assert st.check_interfaces_carry_items(model()) == []

    def test_an_interface_whose_item_is_removed_fails(self) -> None:
        """The plant: the port definition the provider's port names carries nothing."""
        emptied = model(port_definitions=(st.PortDefinitionFact("Port", "", ()),))
        assert messages(st.check_interfaces_carry_items(emptied), st.CHECK_RULES) == [
            "interface schemeToSolver carries no item (Port defines none): a connection "
            "no item flows across is a dependency"
        ]
        assert st.check_interfaces_carry_items(emptied)[0] in st.check_model_rules(
            emptied
        )

    def test_an_interface_from_a_port_its_provider_lacks_fails(self) -> None:
        """The plant of the rule's other arm (prompt 117, d): the provider has no such port.

        The scheme keeps its port definition, which carries the field, but
        the interface leaves the scheme from a port the part does not have,
        so no item can be found to flow across it.
        """
        unknown = model(
            parts=(
                replace(part("solver"), ports=(st.PortFact("in", "Port", True),)),
                replace(part("scheme"), ports=(st.PortFact("spare", "Port", False),)),
            )
        )
        assert messages(st.check_interfaces_carry_items(unknown), st.CHECK_RULES) == [
            "interface schemeToSolver carries no item (an unknown port defines none): a "
            "connection no item flows across is a dependency"
        ]

    def test_a_dependency_needs_no_item(self) -> None:
        """A use with no item between the two parts is a dependency, not a finding."""
        used = model(
            connections=(dependency("solver", "scheme"),),
            port_definitions=(st.PortDefinitionFact("Port", "", ()),),
        )
        assert st.check_interfaces_carry_items(used) == []

    def test_a_link_between_two_functions_passes(self) -> None:
        """The control: a directed link from one function to another."""
        facts = model(
            functions=(function("transport"), function("deciding")),
            allocations=(
                allocation("solver", "transport"),
                allocation("scheme", "deciding"),
            ),
            function_links=(
                st.FunctionLinkFact(
                    "decidingFromTransport", "deciding", "transport", ""
                ),
            ),
        )
        assert messages(st.check_allocation(facts), st.CHECK_STRUCTURE) == []

    def test_an_undirected_connection_or_a_link_off_the_tool_fails(self) -> None:
        """The plants: a connect left from prompt 115, and a link to no function."""
        facts = model(
            function_connections=(("transport", "deciding"),),
            function_links=(
                st.FunctionLinkFact("transportFromGhost", "transport", "ghost", ""),
            ),
        )
        assert messages(st.check_allocation(facts), st.CHECK_STRUCTURE) == [
            "the functions transport and deciding are connected with no direction: a "
            "link is a dependency from the function that receives to the one that "
            "provides (prompt 116)",
            "the link transportFromGhost names ghost, which is not a function of tool",
        ]

    def test_a_link_whose_receiver_is_off_the_tool_fails(self) -> None:
        """The plant of the link check's other end (prompt 117, d): a ghost receives.

        The control above links two functions, and the plant before this one
        names a ghost as the provider; here the ghost is the receiver and the
        provider a function of the tool.
        """
        facts = model(
            function_links=(
                st.FunctionLinkFact("ghostFromTransport", "ghost", "transport", ""),
            ),
        )
        assert messages(st.check_allocation(facts), st.CHECK_STRUCTURE) == [
            "the link ghostFromTransport names ghost, which is not a function of tool",
        ]


# ---------------------------------------------------------------------------
# Check 3: verification
# ---------------------------------------------------------------------------


PASSING = [
    ("tests.test_solver.TestBudget", "test_it_closes", "passed"),
    ("tests.test_solver.TestBudget", "test_it_refuses", "passed"),
    ("tests.test_solver", "test_at_module_level", "passed"),
]


@pytest.mark.unit
class TestVerification:
    """A case names tests; whether they passed is the test run's to say."""

    def test_named_tests_that_exist_pass_without_a_test_run(
        self, tmp_path: Path
    ) -> None:
        """Existence is all a generated view may depend on."""
        assert st.check_verification(model(), repo(tmp_path), None) == []

    def test_a_renamed_test_fails(self, tmp_path: Path) -> None:
        """The plant: the test a case names is renamed in the test file."""
        renamed = TEST_FILE.replace("def test_it_closes", "def test_it_balances")
        found = messages(
            st.check_verification(model(), repo(tmp_path, renamed), None),
            st.CHECK_VERIFICATION,
        )
        assert found == [
            "case VC-1: tests/test_solver.py defines no TestBudget::test_it_closes"
        ]

    @pytest.mark.parametrize(
        ("node", "reason"),
        [
            ("tests/test_gone.py::test_x", "tests/test_gone.py does not exist"),
            (
                "tests/test_solver.py::TestGone",
                "tests/test_solver.py defines no TestGone",
            ),
            (
                "tests/test_solver.py::test_gone",
                "tests/test_solver.py defines no test_gone",
            ),
            (
                "scripts/tool.py::test_x",
                "scripts/tool.py::test_x is not a test under tests/",
            ),
        ],
    )
    def test_a_test_that_does_not_exist_fails(
        self, tmp_path: Path, node: str, reason: str
    ) -> None:
        """A missing file, class or function, and a path outside ``tests/``."""
        facts = model(cases=(case(tests=(node,)),))
        found = messages(
            st.check_verification(facts, repo(tmp_path), None), st.CHECK_VERIFICATION
        )
        assert found == [f"case VC-1: {reason}"]

    @pytest.mark.parametrize(
        "node",
        [
            "tests/test_solver.py",
            "tests/test_solver.py::TestBudget",
            "tests/test_solver.py::TestBudget::test_it_refuses",
            "tests/test_solver.py::test_at_module_level",
        ],
    )
    def test_a_file_a_class_and_a_function_may_each_be_named(
        self, tmp_path: Path, node: str
    ) -> None:
        """The control for the refusals above, with a passing test run."""
        facts = model(cases=(case(tests=(node,)),))
        results = st.read_junit(junit(tmp_path / "junit.xml", PASSING))
        assert st.check_verification(facts, repo(tmp_path), results) == []

    def test_a_junit_file_reporting_a_named_test_failed_fails(
        self, tmp_path: Path
    ) -> None:
        """The plant: the test run says the named test failed."""
        cases = [
            ("tests.test_solver.TestBudget", "test_it_closes", "failed"),
            *PASSING[1:],
        ]
        results = st.read_junit(junit(tmp_path / "junit.xml", cases))
        found = messages(
            st.check_verification(model(), repo(tmp_path), results),
            st.CHECK_VERIFICATION,
        )
        assert found == [
            "case VC-1: 1 failed, the first tests/test_solver.py::TestBudget::test_it_closes"
        ]

    def test_a_junit_file_reporting_a_named_test_errored_fails(
        self, tmp_path: Path
    ) -> None:
        """The plant: pytest wrote ``<error>``, as for a fixture that failed in setup."""
        cases = [
            ("tests.test_solver.TestBudget", "test_it_closes", "errored"),
            *PASSING[1:],
        ]
        results = st.read_junit(junit(tmp_path / "junit.xml", cases))
        assert [r.outcome for r in results[:1]] == [st.FAILED]
        found = messages(
            st.check_verification(model(), repo(tmp_path), results),
            st.CHECK_VERIFICATION,
        )
        assert found == [
            "case VC-1: 1 failed, the first tests/test_solver.py::TestBudget::test_it_closes"
        ]

    def test_a_failure_of_a_test_no_case_names_is_not_the_models(
        self, tmp_path: Path
    ) -> None:
        """The control: only the named tests are read."""
        cases = [
            PASSING[0],
            ("tests.test_solver.TestBudget", "test_it_refuses", "failed"),
        ]
        results = st.read_junit(junit(tmp_path / "junit.xml", cases))
        assert st.check_verification(model(), repo(tmp_path), results) == []

    def test_one_failed_parameter_of_a_named_test_fails(self, tmp_path: Path) -> None:
        """A parametrised test is its parameters: one failing is a failure."""
        cases = [
            ("tests.test_solver.TestBudget", "test_it_closes[coarse]", "passed"),
            ("tests.test_solver.TestBudget", "test_it_closes[fine]", "failed"),
        ]
        results = st.read_junit(junit(tmp_path / "junit.xml", cases))
        found = st.check_verification(model(), repo(tmp_path), results)
        assert [f.message for f in found] == [
            "case VC-1: 1 failed, the first "
            "tests/test_solver.py::TestBudget::test_it_closes[fine]"
        ]

    def test_a_named_test_absent_from_the_run_fails(self, tmp_path: Path) -> None:
        """Existing in the source is not being collected."""
        results = st.read_junit(junit(tmp_path / "junit.xml", PASSING[1:]))
        found = messages(
            st.check_verification(model(), repo(tmp_path), results),
            st.CHECK_VERIFICATION,
        )
        assert found == [
            "case VC-1: tests/test_solver.py::TestBudget::test_it_closes is not in the "
            "test run (not collected)"
        ]

    def test_a_skip_fails_a_ci_case_and_not_one_run_on_the_machine_of_record(
        self, tmp_path: Path
    ) -> None:
        """A test that does not run in CI is marked so, with its report."""
        cases = [("tests.test_solver.TestBudget", "test_it_closes", "skipped")]
        results = st.read_junit(junit(tmp_path / "junit.xml", cases))
        found = messages(
            st.check_verification(model(), repo(tmp_path), results),
            st.CHECK_VERIFICATION,
        )
        assert len(found) == 1 and "did not run in this test run" in found[0]
        recorded = model(
            cases=(
                case(runs_on=st.RUNS_ON_RECORD, records=("docs/reports/budget.md",)),
            )
        )
        assert st.check_verification(recorded, tmp_path, results) == []

    def test_a_platform_skip_is_not_run_here_and_fails_no_case(
        self, tmp_path: Path
    ) -> None:
        """A skip whose reason names the platform is neither a pass nor a failure.

        The control of the plant below: the two lock tests that run on Linux
        alone skip on Windows with such a reason (prompt 119), and a CI case
        naming them reads them as not run here. The case names a second test
        that ran: a case none of whose tests ran fails (prompt 120,
        ``TestNoneRan``).
        """
        path = tmp_path / "junit.xml"
        path.write_text(
            "<testsuites><testsuite><testcase classname='tests.test_solver.TestBudget' "
            "name='test_it_closes'><skipped type='pytest.skip' "
            f"message='{st.PLATFORM_SKIP_PREFIX}on Linux only'/></testcase>"
            "<testcase classname='tests.test_solver.TestBudget' name='test_it_refuses'/>"
            "</testsuite></testsuites>",
            encoding="utf-8",
        )
        results = st.read_junit(path)
        assert results == [
            st.TestResult(
                "tests/test_solver.py::TestBudget::test_it_closes", st.NOT_RUN_HERE
            ),
            st.TestResult(
                "tests/test_solver.py::TestBudget::test_it_refuses", st.PASSED
            ),
        ]
        facts = model(
            cases=(
                case(
                    tests=(
                        "tests/test_solver.py::TestBudget::test_it_closes",
                        "tests/test_solver.py::TestBudget::test_it_refuses",
                    )
                ),
            )
        )
        assert st.check_verification(facts, repo(tmp_path), results) == []
        assert st.not_run_here(facts, results) == [
            ("VC-1", "tests/test_solver.py::TestBudget::test_it_closes")
        ]
        record = st.render_verification(facts, results, "junit.xml")
        assert (
            "| VC-1 | ci | `tests/test_solver.py::TestBudget::test_it_closes` | 0 | 0 | 0 | 1 |"
            in record
        )

    @pytest.mark.parametrize(
        "message",
        ["the core is not built", "on Linux only; platform: later", "Platform: Linux"],
    )
    def test_a_skip_for_another_reason_still_fails_a_ci_case(
        self, tmp_path: Path, message: str
    ) -> None:
        """The plant: a skip whose reason does not open with the platform's prefix."""
        path = tmp_path / "junit.xml"
        path.write_text(
            "<testsuites><testsuite><testcase classname='tests.test_solver.TestBudget' "
            f"name='test_it_closes'><skipped type='pytest.skip' message='{message}'/>"
            "</testcase></testsuite></testsuites>",
            encoding="utf-8",
        )
        results = st.read_junit(path)
        assert [r.outcome for r in results] == [st.SKIPPED]
        found = messages(
            st.check_verification(model(), repo(tmp_path), results),
            st.CHECK_VERIFICATION,
        )
        assert len(found) == 1 and "did not run in this test run" in found[0]
        assert st.not_run_here(model(), results) == []

    def test_a_module_skipped_whole_counts_as_its_tests_skipped(
        self, tmp_path: Path
    ) -> None:
        """pytest reports a module skipped at import as one case named after it."""
        (tmp_path / "junit.xml").write_text(
            "<testsuites><testsuite><testcase classname='' name='tests.test_solver'>"
            "<skipped/></testcase></testsuite></testsuites>",
            encoding="utf-8",
        )
        results = st.read_junit(tmp_path / "junit.xml")
        assert results == [st.TestResult("tests/test_solver.py", st.SKIPPED)]
        whole_file = model(cases=(case(tests=("tests/test_solver.py",)),))
        found = st.check_verification(whole_file, repo(tmp_path), results)
        assert len(found) == 1 and "did not run" in found[0].message

    def test_a_case_run_on_the_machine_of_record_names_a_record_that_exists(
        self, tmp_path: Path
    ) -> None:
        """No record, a report that is not there, and a harness row that is not."""
        root = repo(tmp_path)
        none = model(cases=(case(runs_on=st.RUNS_ON_RECORD),))
        assert "names no record" in st.check_verification(none, root, None)[0].message
        for record, phrase in (
            ("docs/reports/gone.md", "which does not exist"),
            ("benchmarks/results.jsonl#val007_gone", "does not hold"),
        ):
            facts = model(cases=(case(runs_on=st.RUNS_ON_RECORD, records=(record,)),))
            found = st.check_verification(facts, root, None)
            assert len(found) == 1 and phrase in found[0].message
        good = model(
            cases=(
                case(
                    runs_on=st.RUNS_ON_RECORD,
                    records=(
                        "docs/reports/budget.md",
                        "benchmarks/results.jsonl#val007_64x36",
                    ),
                ),
            )
        )
        assert st.check_verification(good, root, None) == []

    def test_an_inspection_is_settled_at_review_and_a_test_is_not(
        self, tmp_path: Path
    ) -> None:
        """The method and where it runs must agree, and a test case names a test."""
        root = repo(tmp_path)
        inspection = case(
            method="Inspection",
            runs_on=st.RUNS_ON_REVIEW,
            tests=(),
            records=("docs/reports/budget.md",),
        )
        assert st.check_verification(model(cases=(inspection,)), root, None) == []
        wrong = replace(inspection, runs_on=st.RUNS_ON_CI)
        assert "settled at review" in (
            st.check_verification(model(cases=(wrong,)), root, None)[0].message
        )
        empty = case(tests=())
        assert st.check_verification(model(cases=(empty,)), root, None)[0].message == (
            "case VC-1 names no test"
        )

    def test_the_junit_reader_names_nodes_as_pytest_does(self, tmp_path: Path) -> None:
        """Classes, nested classes, module-level tests and parameters."""
        cases = [
            ("tests.test_solver.TestBudget", "test_it_closes", "passed"),
            ("tests.test_solver.TestBudget.TestInner", "test_deep[a-1]", "failed"),
            ("tests.test_solver", "test_at_module_level", "skipped"),
        ]
        assert st.read_junit(junit(tmp_path / "junit.xml", cases)) == [
            st.TestResult(
                "tests/test_solver.py::TestBudget::test_it_closes", st.PASSED
            ),
            st.TestResult(
                "tests/test_solver.py::TestBudget::TestInner::test_deep[a-1]", st.FAILED
            ),
            st.TestResult("tests/test_solver.py::test_at_module_level", st.SKIPPED),
        ]

    def test_a_name_that_only_starts_like_the_named_test_is_not_it(self) -> None:
        """``test_it_closes`` does not cover ``test_it_closes_again``."""
        results = [
            st.TestResult(
                "tests/test_solver.py::TestBudget::test_it_closes_again", st.FAILED
            )
        ]
        assert (
            st.results_for("tests/test_solver.py::TestBudget::test_it_closes", results)
            == []
        )

    def test_the_test_names_are_read_from_text_and_never_imported(
        self, tmp_path: Path
    ) -> None:
        """A test file that raises on import is still read."""
        path = tmp_path / "test_x.py"
        path.write_text(
            "raise RuntimeError('never imported')\n\n\nclass TestA:\n"
            "    class TestB:\n        def test_deep(self):\n            pass\n\n"
            "    async def test_async(self):\n        pass\n\n    def helper(self):\n"
            "        pass\n\n\ndef test_top():\n    pass\n",
            encoding="utf-8",
        )
        assert st.test_names(path) == {
            "TestA",
            "TestA::TestB",
            "TestA::TestB::test_deep",
            "TestA::test_async",
            "test_top",
        }


# ---------------------------------------------------------------------------
# Check 4: the hand-drawn diagrams
# ---------------------------------------------------------------------------


def drawing(elements: Sequence[str], connections: list[list[str]]) -> str:
    """A hand-drawn SVG carrying the list of what it shows."""
    listed = json.dumps({"elements": list(elements), "connections": connections})
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="80">'
        f'<metadata id="{st.DRAWING_METADATA_ID}">{listed}</metadata>'
        '<rect x="10" y="10" width="60" height="40"/><rect x="120" y="10" width="60" '
        'height="40"/><line x1="70" y1="30" x2="120" y2="30" stroke="black"/></svg>'
    )


def reasoned_junit(path: Path, *cases: tuple[str, str, str]) -> Path:
    """A JUnit file of ``(classname, name, outcome)`` cases: passed, or a skip's reason."""
    body = []
    for classname, name, outcome in cases:
        inner = "" if outcome == "passed" else f"<skipped message='{outcome}'/>"
        body.append(
            f"<testcase classname='{classname}' name='{name}'>{inner}</testcase>"
        )
    path.write_text(
        f"<testsuites><testsuite>{''.join(body)}</testsuite></testsuites>",
        encoding="utf-8",
    )
    return path


@pytest.mark.unit
class TestNoneRan:
    """Prompt 120, AUD-22 (3): a CI case none of whose tests ran is not green."""

    def test_a_ci_case_whose_every_test_was_not_run_here_fails(
        self, tmp_path: Path
    ) -> None:
        """Every test of the case skipped for its platform, in every run read."""
        results = st.read_junit(
            reasoned_junit(
                tmp_path / "junit.xml",
                (
                    "tests.test_solver.TestBudget",
                    "test_it_closes",
                    f"{st.PLATFORM_SKIP_PREFIX}on Linux only",
                ),
            )
        )
        found = messages(
            st.check_verification(model(), repo(tmp_path), results),
            st.CHECK_VERIFICATION,
        )
        assert len(found) == 1 and "none of its tests ran" in found[0], found


@pytest.mark.unit
class TestRunsReadTogether:
    """Prompt 120, AUD-22 (3): CI's test and core jobs' runs read as one."""

    NODE = "tests/test_solver.py::TestBudget::test_it_closes"

    def test_a_test_skipped_in_one_run_and_passed_in_another_ran(
        self, tmp_path: Path
    ) -> None:
        skipped = st.read_junit(
            junit(
                tmp_path / "a.xml",
                [("tests.test_solver.TestBudget", "test_it_closes", "skipped")],
            )
        )
        passed = st.read_junit(
            junit(
                tmp_path / "b.xml",
                [("tests.test_solver.TestBudget", "test_it_closes", "passed")],
            )
        )
        merged = st.merge_results([skipped, passed])
        assert merged == [st.TestResult(self.NODE, st.PASSED)]
        root = repo(tmp_path)
        assert st.check_verification(model(), root, merged) == []
        # Read alone, the first run fails the case.
        assert st.check_verification(model(), root, skipped)

    def test_a_failure_in_any_run_is_a_failure(self, tmp_path: Path) -> None:
        runs = [
            [st.TestResult(self.NODE, st.PASSED)],
            [st.TestResult(self.NODE, st.FAILED)],
        ]
        assert st.merge_results(runs) == [st.TestResult(self.NODE, st.FAILED)]

    def test_the_plant_the_last_run_wins_fails(self) -> None:
        """The plant: a merge that keeps the last run's outcome reads a pass as a skip."""
        runs = [
            [st.TestResult(self.NODE, st.PASSED)],
            [st.TestResult(self.NODE, st.SKIPPED)],
        ]
        last = {r.node: r for results in runs for r in results}
        assert list(last.values()) != st.merge_results(runs)


@pytest.mark.unit
class TestAParameterNamed:
    """Prompt 120 (VC-U03 split): a test named with a parameter's id covers that id alone."""

    def test_a_class_named_with_an_id_covers_its_tests_of_that_id(self) -> None:
        results = [
            st.TestResult(
                "tests/test_solver.py::TestBudget::test_it_closes[trial]", st.PASSED
            ),
            st.TestResult(
                "tests/test_solver.py::TestBudget::test_it_closes[product]", st.SKIPPED
            ),
            st.TestResult(
                "tests/test_solver.py::TestBudget::test_it_refuses[trial]", st.PASSED
            ),
        ]
        found = st.results_for("tests/test_solver.py::TestBudget[trial]", results)
        assert [r.node for r in found] == [
            "tests/test_solver.py::TestBudget::test_it_closes[trial]",
            "tests/test_solver.py::TestBudget::test_it_refuses[trial]",
        ]
        assert [
            r.outcome
            for r in st.results_for(
                "tests/test_solver.py::TestBudget[product]", results
            )
        ] == [st.SKIPPED]

    def test_an_id_is_a_whole_part_of_a_joined_id(self) -> None:
        """Prompt 120b: a test parametrised again runs under a joined id, ``[trial-budget]``.

        The label is a whole part of the id, the parts joined by ``-``, in
        either place, since pytest orders the parts by the fixtures' scopes.
        An id that only holds the label's letters is not covered.
        """
        under = "tests/test_solver.py::TestBudget::"
        results = [
            st.TestResult(f"{under}test_it_closes[trial-budget]", st.FAILED),
            st.TestResult(f"{under}test_it_closes[budget-trial]", st.PASSED),
            st.TestResult(f"{under}test_it_closes[trials]", st.PASSED),
            st.TestResult(f"{under}test_it_closes[pretrial-budget]", st.PASSED),
            st.TestResult(f"{under}test_it_closes[product-trial_budget]", st.PASSED),
            st.TestResult(f"{under}test_it_refuses[product-budget]", st.SKIPPED),
        ]
        found = st.results_for("tests/test_solver.py::TestBudget[trial]", results)
        assert [(r.node, r.outcome) for r in found] == [
            (f"{under}test_it_closes[trial-budget]", st.FAILED),
            (f"{under}test_it_closes[budget-trial]", st.PASSED),
        ]
        found = st.results_for("tests/test_solver.py::TestBudget[product]", results)
        assert [(r.node, r.outcome) for r in found] == [
            (f"{under}test_it_closes[product-trial_budget]", st.PASSED),
            (f"{under}test_it_refuses[product-budget]", st.SKIPPED),
        ]
        found = st.results_for(f"{under}test_it_closes[trial]", results)
        assert [(r.node, r.outcome) for r in found] == [
            (f"{under}test_it_closes[trial-budget]", st.FAILED),
            (f"{under}test_it_closes[budget-trial]", st.PASSED),
        ]
        # A label holding a "-" is a run of whole parts, in its own order.
        found = st.results_for(f"{under}test_it_closes[trial-budget]", results)
        assert [r.node for r in found] == [f"{under}test_it_closes[trial-budget]"]
        found = st.results_for(
            "tests/test_solver.py::TestBudget[trial-budget]",
            [
                st.TestResult(f"{under}test_it_closes[low-trial-budget]", st.PASSED),
                st.TestResult(f"{under}test_it_closes[trial-budgets]", st.PASSED),
            ],
        )
        assert [r.node for r in found] == [f"{under}test_it_closes[low-trial-budget]"]

    def test_a_name_with_an_id_exists_when_its_test_does(self, tmp_path: Path) -> None:
        root = repo(tmp_path)
        assert st.missing_test("tests/test_solver.py::TestBudget[trial]", root) is None
        assert (
            st.missing_test("tests/test_solver.py::TestNone[trial]", root) is not None
        )


@pytest.mark.unit
class TestArchivedLinks:
    """Prompt 120, AUD-24 (1): the archived register's links reached by the model.

    The small model's ``solver`` satisfies REQ-T05 (a design constraint) and
    is allocated to the function ``transport``; an archived link is reached
    by a satisfy link of the part, by a function it is allocated to that
    satisfies the requirement, or through an obligation derived from it.
    """

    def archive(self, tmp_path: Path, serves: dict[str, list[str]]) -> Path:
        path = tmp_path / st.ARCHIVED_LINKS
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(
                f'[modules."src/{module}.py"]\nserves = {json.dumps(found)}\n\n'
                for module, found in serves.items()
            ),
            encoding="utf-8",
        )
        return tmp_path

    def test_a_link_reached_three_ways_and_one_reached_by_none(
        self, tmp_path: Path
    ) -> None:
        capability = requirement(
            "REQ-A01", satisfied_by=("tool.transport",), kind=st.KIND_CAPABILITY
        )
        derived = requirement(
            "OBL-B01-1", satisfied_by=("sim.solver",), derived_from=("REQ-B01",)
        )
        orphan = requirement("REQ-B01", satisfied_by=("sim.scheme",))
        lone = requirement("REQ-C09", satisfied_by=("sim.scheme",))
        facts = model(
            requirements=(requirement("REQ-T05"), capability, derived, orphan, lone)
        )
        root = self.archive(
            tmp_path, {"solver": ["REQ-T05", "REQ-A01", "REQ-B01", "REQ-C09"]}
        )
        assert st.link_route(facts, "src/solver.py", "REQ-T05") is not None
        assert "allocated" in st.link_route(facts, "src/solver.py", "REQ-A01")
        assert st.link_route(facts, "src/solver.py", "REQ-B01").startswith("OBL-B01-1")
        found = messages(st.check_archived_links(facts, root), st.CHECK_TRACEABILITY)
        assert found == [
            "src/solver.py served REQ-C09 in the archived register, and neither a "
            "satisfy link of its part nor an allocation of it to a function that "
            "satisfies it reaches it"
        ]

    def test_a_link_awaiting_feedback_that_is_reached_is_a_finding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            st, "AWAITING_MODEL_FEEDBACK", {("src/solver.py", "REQ-T05"): "waits"}
        )
        root = self.archive(tmp_path, {"solver": ["REQ-T05"]})
        found = messages(st.check_archived_links(model(), root), st.CHECK_TRACEABILITY)
        assert found == [
            "src/solver.py reaches REQ-T05 (REQ-T05 satisfied by the part): remove it "
            "from AWAITING_MODEL_FEEDBACK"
        ]

    def test_the_plant_the_allocation_route_dropped_fails(self, tmp_path: Path) -> None:
        """The plant: only the part's own satisfy links counted, in a copy of the tool."""
        source = Path(st.__file__).read_text(encoding="utf-8")
        old = "        if functions & satisfiers:"
        assert source.count(old) == 1
        planted = types.ModuleType("planted_tool")
        planted.__file__ = st.__file__
        sys.modules["planted_tool"] = planted
        exec(
            compile(source.replace(old, "        if False:"), "planted_tool", "exec"),
            planted.__dict__,
        )
        namespace = planted.__dict__
        capability = requirement(
            "REQ-A01", satisfied_by=("tool.transport",), kind=st.KIND_CAPABILITY
        )
        facts = model(requirements=(requirement("REQ-T05"), capability))
        root = self.archive(tmp_path, {"solver": ["REQ-A01"]})
        assert st.check_archived_links(facts, root) == []
        assert namespace["check_archived_links"](facts, root) != []


@pytest.mark.unit
class TestPendingShown:
    """Prompt 120, AUD-22 (4): a pending case, and an accepted requirement it leaves unverified."""

    def facts(self) -> st.ModelFacts:
        pending = case(tests=(), pending_on="a second room (Phase 8, in 3D)")
        return model(cases=(pending,))

    def test_the_rtm_names_what_a_case_waits_on(self) -> None:
        text = st.render_traceability(self.facts())
        # In the matrix's row, its own column, not only in the section below.
        assert (
            "| REQ-T05 | solver | VC-1 | Test | ci | a second room (Phase 8, in 3D) | - | - |"
            in text.split("## Requirements accepted and unverified")[0]
        )
        assert "REQ-T05" in text.split("## Requirements accepted and unverified")[1]

    def test_the_reconciliation_names_it_and_does_not_call_it_verified(self) -> None:
        text = st.render_reconciliation(self.facts(), [])
        assert "a second room (Phase 8, in 3D)" in text
        assert "| REQ-T05 | accepted | VC-1 | a second room (Phase 8, in 3D) |" in text
        assert "UNVERIFIED" in text


@pytest.mark.unit
class TestDeferred:
    """Prompt 128: a requirement deferred to a later phase says so, and waits whole."""

    WHEN = "Phase 8: a second room whose flow settles"

    def facts(self, case_waits: bool = True, **changes: object) -> st.ModelFacts:
        """One deferred requirement, its one case pending unless told otherwise."""
        waiting = {"tests": (), "pending_on": "a second room"} if case_waits else {}
        fields = {"status": st.STATUS_DEFERRED, "deferred_to": self.WHEN, **changes}
        return model(
            requirements=(requirement("REQ-T05", **fields),), cases=(case(**waiting),)
        )

    def found(self, facts: st.ModelFacts) -> list[str]:
        return [f.message for f in st.check_deferred(facts)]

    def test_a_deferred_requirement_that_says_to_when_passes(self) -> None:
        """And an accepted one that says nothing, its case pending or not."""
        assert self.found(self.facts()) == []
        for waits in (True, False):
            plain = self.facts(waits, status=st.STATUS_ACCEPTED, deferred_to="")
            assert self.found(plain) == []

    @pytest.mark.parametrize("said", ["", "  "])
    def test_deferred_without_saying_to_when_is_found(self, said: str) -> None:
        """The plant: the status alone."""
        (message,) = self.found(self.facts(deferred_to=said))
        assert message == "REQ-T05 is deferred and does not say to which phase"

    def test_saying_to_when_without_being_deferred_is_found(self) -> None:
        """The plant: the phase filled on an accepted requirement."""
        (message,) = self.found(self.facts(status=st.STATUS_ACCEPTED))
        assert message == (
            "REQ-T05 says what it is deferred to, and its status is accepted"
        )

    def test_a_case_that_does_not_wait_is_found(self) -> None:
        """The plant: one of a deferred requirement's two cases names a test."""
        facts = self.facts()
        settled = replace(case("VC-2"), pending_on="")
        both = replace(
            facts,
            requirements=(replace(facts.requirements[0], cases=("VC-1", "VC-2")),),
            cases=(*facts.cases, settled),
        )
        (message,) = self.found(both)
        assert message == "REQ-T05 is deferred, and its case VC-2 is not pending"

    def test_the_traceability_check_runs_it(self, tmp_path: Path) -> None:
        known = st.KnownIdentifiers(frozenset(), frozenset())
        facts = self.facts(deferred_to="")
        messages = [f.message for f in st.check_traceability(facts, known)]
        assert "REQ-T05 is deferred and does not say to which phase" in messages

    def test_the_views_show_it_with_its_reason(self) -> None:
        """In the register and the matrix; and it is not counted as accepted and unverified."""
        facts = self.facts()
        row = f"| REQ-T05 | deferred | {self.WHEN} | VC-1 |"
        for text in (
            st.render_requirements(facts),
            st.render_traceability(facts),
            st.render_reconciliation(facts, []),
        ):
            assert row in text.split("## Requirements deferred")[1]
        assert st.unverified_requirements(facts) == []
        plain = self.facts(status=st.STATUS_ACCEPTED, deferred_to="")
        after = st.render_requirements(plain).split("## Requirements deferred")[1]
        assert after.split("## Obligations")[0].strip().endswith("None.")


@pytest.mark.unit
class TestDrawings:
    """A stale drawing fails instead of being published."""

    ELEMENTS = (f"{st.SYSTEM_DEFINITION}::solver", f"{st.SYSTEM_DEFINITION}::scheme")

    def _drawings(self, tmp_path: Path, svg: str) -> Path:
        directory = tmp_path / "drawings"
        directory.mkdir()
        (directory / "march.svg").write_text(svg, encoding="utf-8")
        return directory

    def test_a_drawing_of_what_the_model_holds_passes(self, tmp_path: Path) -> None:
        """Both parts exist and the model connects them."""
        directory = self._drawings(
            tmp_path, drawing(self.ELEMENTS, [["scheme", "solver"]])
        )
        assert st.check_drawings(model(), directory) == []

    def test_an_element_removed_from_under_a_drawing_fails(
        self, tmp_path: Path
    ) -> None:
        """The plant: the model loses a part the drawing still shows."""
        directory = self._drawings(tmp_path, drawing(self.ELEMENTS, []))
        without = model(qualified_names=frozenset({f"{st.SYSTEM_DEFINITION}::solver"}))
        assert messages(st.check_drawings(without, directory), st.CHECK_DRAWINGS) == [
            f"march.svg shows {st.SYSTEM_DEFINITION}::scheme, which the model does not hold"
        ]

    def test_a_connection_the_model_no_longer_has_fails(self, tmp_path: Path) -> None:
        """The drawing joins two parts the model has stopped connecting."""
        directory = self._drawings(
            tmp_path, drawing(self.ELEMENTS, [["solver", "scheme"]])
        )
        assert messages(
            st.check_drawings(model(connections=()), directory), st.CHECK_DRAWINGS
        ) == [
            "march.svg draws solver connected to scheme, and the model does not connect them"
        ]

    def test_a_drawing_with_no_list_fails(self, tmp_path: Path) -> None:
        """A drawing that says nothing of what it shows cannot be checked, so it fails."""
        directory = self._drawings(
            tmp_path, '<svg xmlns="http://www.w3.org/2000/svg"/>'
        )
        assert messages(st.check_drawings(model(), directory), st.CHECK_DRAWINGS) == [
            "march.svg carries no list of the elements it shows"
        ]

    def test_no_drawings_is_no_finding(self, tmp_path: Path) -> None:
        """The repository holds no hand-drawn diagram until the website has one."""
        assert st.check_drawings(model(), tmp_path / "absent") == []


# ---------------------------------------------------------------------------
# The register's text, and the model's own rules
# ---------------------------------------------------------------------------


# One register row in the register's form, as docs/SYSTEM.md section 2 held
# them: the small model's REQ-T05 with its whitespace run (prompt 119 dropped the
# register-text check with the document; the view keeps the form).
REGISTER_DOCUMENT = (
    "## 2. Requirements\n\n| ID | Requirement | Rationale | Verified By |\n|--|--|--|--|\n"
    "| REQ-T05 | The solver shall   conserve mass. | Conservation is the method's "
    "point. Amended 2026-01-02: reworded. | tests/test_solver.py |\n"
    "| REQ-S04 | Another. | Because. | Unit test |\n\n## 3. Map\n"
)


def array_item(name: str, **changes: object) -> st.ItemFact:
    """A concrete array item with a shape, a dtype and an SI unit."""
    base = st.ItemFact(
        name=name,
        qualified_name=f"CFD_Interfaces::{name}",
        doc="",
        specializes=("CellField",),
        is_abstract=False,
        dims="grid.ny, grid.nx",
        dtype="float64",
        layout="rowMajorContiguous",
        unit="m/s",
        unit_package="SI",
        members=(),
        constraints=(),
    )
    return replace(base, **changes)


@pytest.mark.unit
class TestModelRules:
    """SYSTEM.md 3.3's concerns, where the kernel leaves them to the tool."""

    def test_an_array_with_a_shape_a_dtype_and_an_si_unit_passes(self) -> None:
        """The control."""
        assert st.check_model_rules(model(items=(array_item("Speed"),))) == []

    @pytest.mark.parametrize(
        ("change", "phrase"),
        [
            ({"unit": "ft/s", "unit_package": "USCustomaryUnits"}, "SI throughout"),
            ({"unit": "m/ft", "unit_package": "SI,USCustomaryUnits"}, "SI throughout"),
            ({"unit": "", "unit_package": ""}, "states no unit"),
            ({"dtype": ""}, "states no dtype"),
            ({"dims": ""}, "states no shape"),
        ],
    )
    def test_an_array_that_breaks_a_concern_fails(
        self, change: dict[str, str], phrase: str
    ) -> None:
        """A unit outside SI, and a shape, dtype or unit left unstated."""
        found = messages(
            st.check_model_rules(model(items=(array_item("Speed", **change),))),
            st.CHECK_RULES,
        )
        assert len(found) == 1 and phrase in found[0] and "Speed" in found[0]

    def test_an_abstract_base_and_a_record_that_is_no_array_are_not_arrays(
        self,
    ) -> None:
        """The base states no unit by design, and a record has no layout."""
        base = array_item("FieldArray", is_abstract=True, dims="", dtype="", unit="")
        record = array_item(
            "Budget", layout="", dims="", dtype="", unit="lb", unit_package="US"
        )
        assert st.check_model_rules(model(items=(base, record))) == []


def ported_model() -> st.ModelFacts:
    """The small model with ports: ``scheme.out`` (Port) feeds ``solver.in`` (~Port)."""
    scheme = replace(part("scheme"), ports=(st.PortFact("out", "Port", False),))
    solver = replace(
        part("solver"),
        ports=(st.PortFact("in", "Port", True), st.PortFact("spare", "Other", False)),
    )
    return model(parts=(solver, scheme))


def shown(usage: str, *ports: st.PortFact, definition: str = "") -> st.ViewPartFact:
    """A part as a view draws it."""
    return st.ViewPartFact(usage, definition, tuple(ports))


@pytest.mark.unit
class TestViewRules:
    """Each view draws the system's own structure, and the views draw all of it (prompt 112)."""

    def _with(self, first: st.ViewFact) -> st.ModelFacts:
        return replace(
            ported_model(),
            views=(first, *(view(i) for i in range(1, len(st.VIEWS)))),
        )

    def _first(self, *connections: st.ConnectionFact, **parts: object) -> st.ViewFact:
        scheme = parts.get("scheme", shown("scheme", st.PortFact("out", "Port", False)))
        solver = parts.get("solver", shown("solver", st.PortFact("in", "Port", True)))
        return view(
            0,
            *(connections or (interface("scheme", "solver"),)),
            parts=tuple(p for p in (scheme, solver) if p is not None),
        )

    def test_a_view_of_part_of_the_system_passes(self) -> None:
        """The control: a part shown with one of its ports, and the system's connection."""
        assert st.check_views(self._with(self._first())) == []

    def test_a_typed_part_of_the_right_definition_passes(self) -> None:
        """A view may type its part, by the system part's own definition."""
        typed = shown("solver", st.PortFact("in", "Port", True), definition="Solver")
        assert st.check_views(self._with(self._first(solver=typed))) == []

    @pytest.mark.parametrize(
        ("plant", "phrase"),
        [
            ({"solver": shown("solvent")}, "the part solvent, which the system"),
            (
                {"solver": shown("solver", definition="Scheme")},
                "types solver by Scheme",
            ),
            (
                {"solver": shown("solver", st.PortFact("in", "Port", False))},
                "the port solver.in (Port)",
            ),
            (
                {"solver": shown("solver", st.PortFact("in", "Other", True))},
                "the port solver.in (~Other)",
            ),
            (
                {"solver": shown("solver", st.PortFact("extra", "Port", True))},
                "the port solver.extra",
            ),
        ],
        ids=[
            "unknown_part",
            "other_definition",
            "direction",
            "definition",
            "no_such_port",
        ],
    )
    def test_a_part_or_port_the_system_does_not_have_fails(
        self, plant: dict[str, st.ViewPartFact], phrase: str
    ) -> None:
        """The plants: each changes one thing a view's part shows."""
        found = messages(
            st.check_views(self._with(self._first(**plant))), st.CHECK_RULES
        )
        assert any(phrase in message for message in found), found

    def test_a_connection_that_is_not_the_systems_fails(self) -> None:
        """A drawn interface with one end moved, and the system's left undrawn."""
        moved = replace(interface("scheme", "solver"), target_port="spare")
        found = messages(st.check_views(self._with(self._first(moved))), st.CHECK_RULES)
        assert any("which is not the system's" in m for m in found), found
        assert any("schemeToSolver is drawn by no view" in m for m in found), found

    def test_a_connection_of_the_system_drawn_by_no_view_fails(self) -> None:
        """The system gains a dependency that no view draws."""
        facts = self._with(self._first())
        facts = replace(
            facts, connections=(*facts.connections, dependency("solver", "scheme"))
        )
        found = messages(st.check_views(facts), st.CHECK_RULES)
        assert found == ["the system's dependency solverUsesScheme is drawn by no view"]

    def test_a_listed_view_missing_or_an_undrawn_view_fails(self) -> None:
        """The model's views and the diagrams the tool draws are the same set."""
        extra = st.ViewFact("Spare", f"{st.VIEWS_PACKAGE}::Spare", (), ())
        facts = replace(
            ported_model(),
            views=(self._first(), extra, *(view(i) for i in range(2, len(st.VIEWS)))),
        )
        found = messages(st.check_views(facts), st.CHECK_RULES)
        assert f"the view {st.VIEWS[1][1]} is drawn and not in the model" in found
        assert (
            f"the view {st.VIEWS_PACKAGE}::Spare is in the model and drawn by no diagram"
            in found
        )

    def test_the_rule_is_one_of_the_models_rules(self) -> None:
        """Validation reads it: ``check_model_rules`` holds its findings."""
        facts = replace(self._with(self._first()), views=())
        assert st.check_views(facts)
        assert set(st.check_views(facts)) <= set(st.check_model_rules(facts))


BANNER_SVG = (
    "<svg><title>EXCEEDS THE LIMIT!!!\nSince it exceeds the maximum number of model "
    "elements to be processed,\n the visualization result may be incomplete.</title></svg>"
)


@pytest.mark.unit
class TestIncompleteDiagrams:
    """A diagram the renderer cut short is refused, naming its view (prompt 112, preamble b)."""

    def test_a_whole_drawing_passes(self) -> None:
        """The control."""
        assert (
            st.incomplete_diagram(st.VIEWS[0][0], "<svg><text>x</text></svg>") is None
        )

    def test_the_banner_is_refused_naming_the_view(self) -> None:
        """The message names the file and the view it draws."""
        filename, view_name = st.VIEWS[1]
        message = st.incomplete_diagram(filename, BANNER_SVG)
        assert message is not None
        assert filename in message and view_name in message

    def _client(self, monkeypatch: pytest.MonkeyPatch, banner_on: str | None) -> None:
        def cell(_client: object, code: str, timeout: int = 180) -> list:
            del timeout
            svg = BANNER_SVG if banner_on and code.endswith(banner_on) else "<svg/>"
            return [("display", {"image/svg+xml": svg})]

        monkeypatch.setattr(st, "exec_cell", cell)

    def test_every_view_is_drawn_and_stamped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The control of the render: one stamped diagram per view."""
        self._client(monkeypatch, None)
        diagrams = st.render_diagrams(object(), "0123456789abcdef")
        assert sorted(diagrams) == sorted(f for f, _ in st.VIEWS + st.LOGICAL_VIEWS)
        assert all("model hash 0123456789abcdef" in svg for svg in diagrams.values())

    def test_an_oversized_view_stops_the_render(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The plant: the renderer marks one view incomplete; no diagram comes back."""
        filename, view_name = st.VIEWS[-1]
        self._client(monkeypatch, view_name)
        with pytest.raises(st.ToolError, match=re.escape(filename)):
            st.render_diagrams(object(), "0123456789abcdef")

    def test_a_committed_diagram_with_the_banner_fails_the_check(
        self, tmp_path: Path
    ) -> None:
        """``views --check`` reads the committed drawing, not only its stamp."""
        paths = workspace(tmp_path)
        assert st.write_views(model(), paths) is True
        target = paths.diag_dir / st.VIEWS[0][0]
        target.write_text(st.stamp_svg(BANNER_SVG, model().model_hash), "utf-8")
        assert st.write_views(model(), paths, check_only=True) is False

    def test_a_diagram_no_view_draws_fails_the_check(self, tmp_path: Path) -> None:
        """A drawing left from before the split (the whole system's) is stale."""
        paths = workspace(tmp_path)
        assert st.write_views(model(), paths) is True
        (paths.diag_dir / "interconnection.svg").write_text(
            st.stamp_svg("<svg/>", model().model_hash), "utf-8"
        )
        assert st.write_views(model(), paths, check_only=True) is False


@pytest.mark.unit
class TestPlannedAndPending:
    """A part named before it is built, and a case whose tests come with it (prompt 112)."""

    def _planned(self, **changes: object) -> st.PartFact:
        base = replace(
            part("page", role=st.ROLE_PLANNED, module=""), planned_in="prompt 113"
        )
        return replace(base, **changes)

    def test_a_planned_part_with_no_module_passes(self) -> None:
        """The control: named, no module yet, the prompt that builds it said."""
        facts = model(parts=(part("solver"), part("scheme"), self._planned()))
        assert st.check_structure(facts, graph(("solver", "scheme"))) == []

    @pytest.mark.parametrize(
        ("changes", "phrase"),
        [
            ({"planned_in": ""}, "names no prompt that builds it"),
            (
                {"module": "src/solver.py"},
                "a part that is built is modelled or external",
            ),
        ],
        ids=["no_prompt", "built"],
    )
    def test_a_planned_part_without_its_prompt_or_with_a_module_fails(
        self, changes: dict, phrase: str
    ) -> None:
        facts = model(parts=(part("solver"), part("scheme"), self._planned(**changes)))
        found = messages(
            st.check_structure(facts, graph(("solver", "scheme"))), st.CHECK_STRUCTURE
        )
        assert any(phrase in message for message in found), found

    def test_a_pending_case_may_name_no_test(self, tmp_path: Path) -> None:
        """The control: pending on the prompt that builds its tests."""
        root = repo(tmp_path)
        facts = model(cases=(case(tests=(), pending_on="prompt 113"),))
        assert st.check_verification(facts, root, None) == []

    def test_a_case_naming_no_test_and_not_pending_fails(self, tmp_path: Path) -> None:
        root = repo(tmp_path)
        facts = model(cases=(case(tests=()),))
        assert messages(
            st.check_verification(facts, root, None), st.CHECK_VERIFICATION
        ) == ["case VC-1 names no test"]

    def test_a_pending_case_that_names_tests_fails(self, tmp_path: Path) -> None:
        """Once its tests exist the case is no longer pending: the mark must go."""
        root = repo(tmp_path)
        facts = model(cases=(case(pending_on="prompt 113"),))
        found = messages(
            st.check_verification(facts, root, None), st.CHECK_VERIFICATION
        )
        assert found == [
            "case VC-1 is pending on prompt 113 and names tests: a case whose tests "
            "exist is not pending"
        ]

    def test_a_pending_review_case_may_name_no_record(self, tmp_path: Path) -> None:
        """The control: an inspection pending on the prompt that builds what it inspects."""
        root = repo(tmp_path)
        pending = case(
            method="Inspection",
            runs_on=st.RUNS_ON_REVIEW,
            tests=(),
            pending_on="prompt 113",
        )
        assert st.check_verification(model(cases=(pending,)), root, None) == []
        settled = replace(pending, pending_on="")
        assert messages(
            st.check_verification(model(cases=(settled,)), root, None),
            st.CHECK_VERIFICATION,
        ) == [
            "case VC-1 names no record: a case not settled by a CI test names the "
            "report that holds its result"
        ]

    def test_a_pending_case_that_names_records_fails(self, tmp_path: Path) -> None:
        """Once its record exists the case is no longer pending: the mark must go."""
        root = repo(tmp_path)
        (root / "docs").mkdir(exist_ok=True)
        (root / "docs" / "report.md").write_text("x\n", encoding="utf-8")
        facts = model(
            cases=(
                case(
                    method="Inspection",
                    runs_on=st.RUNS_ON_REVIEW,
                    tests=(),
                    records=("docs/report.md",),
                    pending_on="prompt 113",
                ),
            )
        )
        assert messages(
            st.check_verification(facts, root, None), st.CHECK_VERIFICATION
        ) == [
            "case VC-1 is pending on prompt 113 and names records: a case whose "
            "record exists is not pending"
        ]


@pytest.mark.unit
class TestRecordsView:
    """RECORDS.json: a record item's datasets, attributes and rules, from the model."""

    def _record(self) -> tuple[st.ItemFact, ...]:
        levels = array_item("LadderLevels", dims="levels", unit="m^-3")
        times = array_item(
            "ReachTimes", dims="spots, points, levels", dtype="float32", unit="s"
        )
        record = st.ItemFact(
            name="ReleaseRecord",
            qualified_name="CFD_Interfaces::ReleaseRecord",
            doc="The batch file.",
            specializes=(),
            is_abstract=False,
            dims="",
            dtype="",
            layout="",
            unit="",
            unit_package="",
            members=(
                st.MemberFact("format", "String", "attribute", "", ""),
                st.MemberFact("size_range", "Real", "attribute", "", "", "[2]"),
                st.MemberFact("levels", "LadderLevels", "item", "", ""),
                st.MemberFact("first_reach", "ReachTimes", "item", "", ""),
            ),
            constraints=(st.ConstraintFact("levelsRise", "", "levels rise."),),
        )
        return (levels, times, record)

    def test_the_contract_is_written_with_the_model_hash_first(self) -> None:
        text = st.render_records(model(items=self._record()))
        assert "model hash 0123456789abcdef" in text.splitlines()[0]
        stated = json.loads(text)["ReleaseRecord"]
        assert stated["datasets"] == [
            {
                "name": "levels",
                "item": "LadderLevels",
                "dims": ["levels"],
                "dtype": "float64",
                "unit": "m^-3",
                "doc": "",
            },
            {
                "name": "first_reach",
                "item": "ReachTimes",
                "dims": ["spots", "points", "levels"],
                "dtype": "float32",
                "unit": "s",
                "doc": "",
            },
        ]
        assert [a["name"] for a in stated["attributes"]] == ["format", "size_range"]
        assert stated["attributes"][1]["multiplicity"] == "[2]"
        assert stated["constraints"] == [{"name": "levelsRise", "doc": "levels rise."}]

    def test_a_model_without_the_record_writes_none(self) -> None:
        assert json.loads(st.render_records(model())).keys() == {"generated"}


# ---------------------------------------------------------------------------
# The views
# ---------------------------------------------------------------------------


def workspace(tmp_path: Path) -> st.Paths:
    """A checkout with the small model's two modules, its test file and a register."""
    repo(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "solver.py").write_text("import src.scheme\n", encoding="utf-8")
    (tmp_path / "src" / "scheme.py").write_text("STEP = 1\n", encoding="utf-8")
    (tmp_path / "docs" / "ADR").mkdir()
    (tmp_path / "docs" / "ADR" / "ADR-014-scenarios.md").write_text(
        "# ADR-014: Scenarios and Time Integration\n\n## Status\nAccepted.\n",
        encoding="utf-8",
    )
    paths = st.Paths(repo_root=tmp_path, model_dir=tmp_path / "System-model")
    paths.diag_dir.mkdir(parents=True)
    for filename, _ in st.VIZ_SPECS:
        (paths.diag_dir / filename).write_text(
            st.stamp_svg("<svg/>", model().model_hash), encoding="utf-8"
        )
    return paths


@pytest.mark.unit
class TestViews:
    """Generated, never edited by hand, and checked."""

    def test_written_views_pass_the_check(self, tmp_path: Path) -> None:
        """Write, then check: current views and a passing reconciliation."""
        paths = workspace(tmp_path)
        assert st.write_views(model(), paths) is True
        assert sorted(p.name for p in paths.gen_dir.glob("*.*")) == sorted(
            st.VIEW_NAMES
        )
        assert (tmp_path / st.DECISION_INDEX).is_file()
        assert st.write_views(model(), paths, check_only=True) is True

    def test_a_stale_components_table_fails_the_check(self, tmp_path: Path) -> None:
        """The plant (prompt 119): a module gains a line after the views were written."""
        paths = workspace(tmp_path)
        st.write_views(model(), paths)
        before = (paths.gen_dir / "COMPONENTS.md").read_text(encoding="utf-8")
        assert "| `solver` | `src/solver.py` | 1 | Does solver. |" in before
        solver = tmp_path / "src" / "solver.py"
        solver.write_text(solver.read_text(encoding="utf-8") + "STEP = 2\n", "utf-8")
        assert st.write_views(model(), paths, check_only=True) is False
        st.write_views(model(), paths)
        after = (paths.gen_dir / "COMPONENTS.md").read_text(encoding="utf-8")
        assert "| `solver` | `src/solver.py` | 2 | Does solver. |" in after

    def test_a_stale_fingerprint_fails_the_check(self, tmp_path: Path) -> None:
        """The plant (prompt 119): a change that keeps every line count moves the digest alone."""
        paths = workspace(tmp_path)
        st.write_views(model(), paths)
        before = (paths.gen_dir / "COMPONENTS.md").read_text(encoding="utf-8")
        (tmp_path / "src" / "scheme.py").write_text("STEP = 2\n", encoding="utf-8")
        assert st.write_views(model(), paths, check_only=True) is False
        after = st.render_components(model(), paths)
        changed = [
            (old, new)
            for old, new in zip(before.splitlines(), after.splitlines(), strict=True)
            if old != new
        ]
        assert len(changed) == 1 and changed[0][0].startswith("| Digest | `sha256:")

    def test_a_stale_decision_index_fails_the_check(self, tmp_path: Path) -> None:
        """The plant (prompt 119): a record added after the index was written."""
        paths = workspace(tmp_path)
        st.write_views(model(), paths)
        (tmp_path / "docs" / "ECR").mkdir()
        (tmp_path / "docs" / "ECR" / "ECR-004-a-change.md").write_text(
            "# ECR-004: A Change\n", encoding="utf-8"
        )
        assert st.write_views(model(), paths, check_only=True) is False
        st.write_views(model(), paths)
        index = (tmp_path / st.DECISION_INDEX).read_text(encoding="utf-8")
        assert "| ECR-004 | A Change | `ECR/ECR-004-a-change.md` |" in index

    def test_the_decision_index_reads_each_records_file(self, tmp_path: Path) -> None:
        """Identifier from the name, title from the first heading; other files left out."""
        adr = tmp_path / "docs" / "ADR"
        adr.mkdir(parents=True)
        (adr / "ADR-010-grid.md").write_text(
            "Preamble\n# ADR-010: Staggered | Grid\n## Status\n", encoding="utf-8"
        )
        (adr / "ADR-002-two-d.md").write_text("# ADR-002: 2D\n", encoding="utf-8")
        (adr / "INDEX.md").write_text("# Decision records\n", encoding="utf-8")
        (adr / "ADR-020-untitled.md").write_text("no heading\n", encoding="utf-8")
        rows = [
            line
            for line in st.render_decision_index(tmp_path).splitlines()
            if line.startswith("| ADR")
        ]
        assert rows == [
            "| ADR-002 | 2D | `ADR/ADR-002-two-d.md` |",
            "| ADR-010 | Staggered \\| Grid | `ADR/ADR-010-grid.md` |",
            "| ADR-020 | **no title** | `ADR/ADR-020-untitled.md` |",
        ]

    def test_a_core_directorys_lines_leave_out_another_parts_directory(
        self, tmp_path: Path
    ) -> None:
        """The CPU core's ``core/`` counts its sources less ``core/cuda/``, the device's."""
        (tmp_path / "core" / "src").mkdir(parents=True)
        (tmp_path / "core" / "cuda").mkdir()
        (tmp_path / "core" / "src" / "a.cpp").write_text("1\r\n2\r\n", "utf-8")
        (tmp_path / "core" / "CMakeLists.txt").write_text("x\n", "utf-8")
        (tmp_path / "core" / "cuda" / "b.cu").write_text("1\n2\n3\n", "utf-8")
        cpu = part("cpu", module="core/")
        device = part("device", module="core/cuda/")
        facts = model(parts=(cpu, device))
        assert [p.name for p in st.part_files(cpu, facts, tmp_path)] == ["a.cpp"]
        assert [p.name for p in st.part_files(device, facts, tmp_path)] == ["b.cu"]
        assert st.count_lines((tmp_path / "core" / "src" / "a.cpp").read_bytes()) == 2

    def test_the_check_writes_nothing(self, tmp_path: Path) -> None:
        """``views --check`` is read-only, also when it fails."""
        paths = workspace(tmp_path)
        assert st.write_views(model(), paths, check_only=True) is False
        assert list(paths.gen_dir.glob("*.md")) == []

    def test_a_view_edited_by_hand_is_stale(self, tmp_path: Path) -> None:
        """The plant: one character of one view."""
        paths = workspace(tmp_path)
        st.write_views(model(), paths)
        view = paths.gen_dir / "RTM.md"
        view.write_text(view.read_text(encoding="utf-8") + "x", encoding="utf-8")
        assert st.write_views(model(), paths, check_only=True) is False

    def test_a_model_change_makes_every_view_stale(self, tmp_path: Path) -> None:
        """Each view carries the model's hash."""
        paths = workspace(tmp_path)
        st.write_views(model(), paths)
        moved = model(model_hash="f" * 16)
        for filename, _ in st.VIZ_SPECS:
            (paths.diag_dir / filename).write_text(
                st.stamp_svg("<svg/>", "f" * 16), "utf-8"
            )
        assert st.write_views(moved, paths, check_only=True) is False
        for name in st.VIEW_NAMES:
            assert model().model_hash in (paths.gen_dir / name).read_text(
                encoding="utf-8"
            )

    @pytest.mark.parametrize("fault", ["missing", "empty", "other model", "no stamp"])
    def test_a_missing_empty_or_stale_diagram_fails(
        self, tmp_path: Path, fault: str
    ) -> None:
        """A diagram drawn from another model is stale though it is there."""
        paths = workspace(tmp_path)
        st.write_views(model(), paths)
        target = paths.diag_dir / st.VIZ_SPECS[0][0]
        if fault == "missing":
            target.unlink()
        elif fault == "empty":
            target.write_text("", encoding="utf-8")
        elif fault == "other model":
            target.write_text(st.stamp_svg("<svg/>", "f" * 16), encoding="utf-8")
        else:
            target.write_text("<svg/>", encoding="utf-8")
        assert st.write_views(model(), paths, check_only=True) is False

    def test_a_failed_reconciliation_fails_the_check_though_the_views_are_current(
        self, tmp_path: Path
    ) -> None:
        """The views of a model that breaks a check are written, and the gate fails."""
        paths = workspace(tmp_path)
        broken = model(connections=())
        assert st.write_views(broken, paths) is False
        assert st.write_views(broken, paths, check_only=True) is False
        report = (paths.gen_dir / "RECONCILIATION.md").read_text(encoding="utf-8")
        assert "| 1 structure | **FAIL** | 1 |" in report
        assert "src/solver.py imports src/scheme.py" in report

    def test_a_failed_test_run_fails_the_check_and_changes_no_view(
        self, tmp_path: Path
    ) -> None:
        """A result is read from the run and never reaches a committed view."""
        paths = workspace(tmp_path)
        st.write_views(model(), paths)
        before = {n: (paths.gen_dir / n).read_bytes() for n in st.VIEW_NAMES}
        failed = [("tests.test_solver.TestBudget", "test_it_closes", "failed")]
        results = st.read_junit(junit(tmp_path / "junit.xml", failed))
        assert st.write_views(model(), paths, check_only=True, results=results) is False
        assert st.write_views(model(), paths, results=results) is False
        assert {n: (paths.gen_dir / n).read_bytes() for n in st.VIEW_NAMES} == before

    def test_the_register_view_reproduces_the_documents_row(
        self, tmp_path: Path
    ) -> None:
        """The generated row is the register's form, whitespace aside."""
        paths = workspace(tmp_path)
        st.write_views(model(), paths)
        generated = st.document_rows(
            (paths.gen_dir / "REQUIREMENTS.md").read_text("utf-8")
        )
        document = st.document_rows(REGISTER_DOCUMENT)
        assert st.squeeze(generated["REQ-T05"]) == st.squeeze(document["REQ-T05"])

    def test_the_cascade_follows_each_items_direction(self) -> None:
        """A service port puts each end in the other's row; a plain one does not."""
        flows = (
            st.ItemFlow("request", "in", "Inputs", True),
            st.ItemFlow("answer", "out", "Result", False),
        )
        facts = model(
            parts=(
                replace(part("scheme"), ports=(st.PortFact("out", "Service", False),)),
                replace(part("solver"), ports=(st.PortFact("in", "Service", True),)),
            ),
            port_definitions=(st.PortDefinitionFact("Service", "", flows),),
        )
        found = st.cascade(facts)
        assert found["scheme"] == {"solver": {"Result"}}
        assert found["solver"] == {"scheme": {"Inputs"}}


@pytest.mark.unit
class TestCommandLine:
    """The exit codes a CI job reads."""

    def test_a_missing_model_is_a_structural_fault(self, tmp_path: Path) -> None:
        """Exit 3, as ``gen_system_map.py`` exits for a structural problem."""
        assert st.main(["--repo-root", str(tmp_path), "views", "--check"]) == 3

    def test_a_model_holding_a_url_stops_every_command(self, tmp_path: Path) -> None:
        """The scan runs before the cache is read, not only before the kernel."""
        (tmp_path / "System-model").mkdir()
        (tmp_path / "System-model" / "00.sysml").write_text(
            "package P { doc /* http://x.example */ }\n", encoding="utf-8"
        )
        assert st.main(["--repo-root", str(tmp_path), "views", "--check"]) == 3
        assert st.main(["--repo-root", str(tmp_path), "query", "parts"]) == 3

    @pytest.mark.parametrize(
        ("command", "url"),
        [
            (["validate"], True),
            (["viz"], True),
            (["views"], True),
            (["views", "--check"], True),
            (["reconcile"], True),
            (["all"], True),
            (["query", "parts"], True),
            (["pin-address"], True),
            (["validate"], False),
        ],
        ids=[
            "validate",
            "viz",
            "views",
            "views_check",
            "reconcile",
            "all",
            "query",
            "pin_address",
            "control_clean_validate",
        ],
    )
    def test_the_scan_comes_before_the_namespace(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        command: list[str],
        url: bool,
    ) -> None:
        """A URL stops every command where unshare fails, as on CI's runner (112d).

        The re-run in the namespace is reachable: the control, a model without
        a URL, goes through ``unshare -r -n`` and returns its exit.
        """
        model_dir = tmp_path / "System-model"
        model_dir.mkdir()
        doc = "doc /* http://x.example */ " if url else ""
        (model_dir / "00.sysml").write_text(f"package P {{ {doc}}}\n", encoding="utf-8")
        monkeypatch.setattr(st.sys, "platform", "linux")
        for name in (st.NAMESPACE_ENV, st.NAMESPACE_MARK, "GITHUB_ACTIONS"):
            monkeypatch.delenv(name, raising=False)
        calls: list[list[str]] = []

        def failing_unshare(
            arguments: list[str], env: dict[str, str], check: bool
        ) -> object:
            del env, check
            calls.append(arguments)
            print(
                "unshare: write failed /proc/self/uid_map: Operation not permitted",
                file=sys.stderr,
            )
            return type("Done", (), {"returncode": 1})()

        monkeypatch.setattr(st.subprocess, "run", failing_unshare)
        for name in ("start_kernel", "load_ast", "run_validate_and_export"):
            monkeypatch.setattr(
                st, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} called")
            )
        monkeypatch.setattr(
            st, "pin_address", lambda *a, **k: pytest.fail("pin_address called")
        )

        code = st.main(["--repo-root", str(tmp_path), *command])

        if url:
            assert code == 3
            assert "LOCAL-ONLY RULE" in capsys.readouterr().err
            assert calls == []
        else:
            assert code == 1
            assert len(calls) == 1 and calls[0][:3] == ["unshare", "-r", "-n"]
        assert not (model_dir / ".cache").exists()


# ---------------------------------------------------------------------------
# The socket recorder of the offline measurement
# ---------------------------------------------------------------------------


SS_OUTPUT = """\
udp UNCONN 0 0 127.0.0.53%lo:53 0.0.0.0:*
tcp LISTEN 0 50 [::ffff:127.0.0.1]:40001 *:* users:(("java",pid=31,fd=7))
tcp ESTAB 0 0 [::ffff:127.0.0.1]:40001 [::ffff:127.0.0.1]:51002 users:(("java",pid=31,fd=9))
tcp ESTAB 0 0 127.0.0.1:51002 127.0.0.1:40001 users:(("python",pid=30,fd=12))
tcp ESTAB 0 0 [::1]:323 [::1]:40444
tcp ESTAB 0 0 172.24.48.61:51658 104.19.144.37:443 users:(("micromamba",pid=42,fd=8),("x",pid=43,fd=3))
udp ESTAB 0 0 10.255.255.254:48058 10.255.255.254:53 users:(("curl",pid=44,fd=7))
udp ESTAB 0 0 127.0.0.1:40500 127.0.0.53:53 users:(("python",pid=30,fd=14))
"""


@pytest.mark.unit
class TestSocketRecorder:
    """What counts as leaving the machine is decided here, so it is pinned."""

    def test_each_peer_is_classified(self) -> None:
        """Wildcards have no peer; 127.0.0.1 and ::1 are local; all else is other."""
        sockets = netwatch.parse_ss(SS_OUTPUT)
        assert [netwatch.classify_peer(s.peer) for s in sockets] == [
            "none",
            "none",
            "local",
            "local",
            "local",
            "other",
            "other",
            "other",
        ]

    def test_a_resolver_stub_on_loopback_is_not_local(self) -> None:
        """A query to 127.0.0.53 is a lookup that leaves the machine."""
        assert netwatch.classify_peer("127.0.0.53:53") == "other"
        assert netwatch.classify_peer("127.0.0.1:53") == "local"

    def test_text_that_is_no_address_is_not_called_local(self) -> None:
        """The recorder fails towards reporting."""
        assert netwatch.classify_peer("garbage:1") == "other"

    def test_the_processes_of_a_socket_are_read(self) -> None:
        """Every pid of the process column, and none where ss gives no process."""
        sockets = netwatch.parse_ss(SS_OUTPUT)
        assert sockets[5].pids == (42, 43)
        assert sockets[4].pids == ()
        assert sockets[1].local == "[::ffff:127.0.0.1]:40001"

    def test_an_endpoint_splits_at_its_last_colon(self) -> None:
        """Brackets and an interface scope are dropped."""
        assert netwatch.split_endpoint("127.0.0.53%lo:53") == ("127.0.0.53", "53")
        assert netwatch.split_endpoint("[::ffff:127.0.0.1]:40001") == (
            "::ffff:127.0.0.1",
            "40001",
        )
        assert netwatch.split_endpoint("*:*") == ("*", "*")


# ---------------------------------------------------------------------------
# The repository's own model, as committed
# ---------------------------------------------------------------------------


def _view(name: str) -> str:
    return (MODEL_DIR / "generated" / name).read_text(encoding="utf-8")


def render_components_from(view: str) -> str:
    """COMPONENTS.md rendered again from the parts a committed copy of it lists."""
    model_hash = re.search(r"model hash ([0-9a-f]+)\)", view)
    files = re.search(r"^- Model: `System-model/` \((.*)\)$", view, re.MULTILINE)
    assert model_hash is not None and files is not None
    table = view.split("## Components")[1].split("\n## ")[0]
    parts = tuple(
        replace(
            part(cells[0].strip("`"), module=cells[1].strip("`")),
            doc=cells[3].replace("\\|", "|"),
        )
        for line in table.splitlines()
        if line.startswith("| `") and (cells := _cells(line))
    )
    facts = replace(
        model(parts=parts),
        model_hash=model_hash.group(1),
        files=tuple(files.group(1).split(", ")),
    )
    return st.render_components(facts, st.Paths(repo_root=ROOT, model_dir=MODEL_DIR))


@pytest.mark.unit
class TestTheCommittedModel:
    """Read from what is committed: no kernel, so it runs in every test job."""

    def test_the_generated_register_equals_system_mds_rows(self) -> None:
        """ADR-019 F.2: every row SYSTEM.md's register held, exactly, whitespace aside.

        Read from the archived copy (prompt 119); the requirements the model
        alone holds have no row there. A requirement Alex amends after the
        archive leaves its row behind, and is listed here when that happens.
        """
        generated = st.document_rows(_view("REQUIREMENTS.md"))
        document = st.document_rows(
            (ROOT / "docs" / "archive" / "SYSTEM_2026-12-18.md").read_text(
                encoding="utf-8"
            )
        )
        assert sorted(generated) == sorted(SLICE_REQUIREMENTS + MODEL_ONLY_REQUIREMENTS)
        assert [i for i in MODEL_ONLY_REQUIREMENTS if i in document] == []
        for identifier in SLICE_REQUIREMENTS:
            if identifier in AMENDED_AFTER_ARCHIVE:
                continue
            assert st.squeeze(generated[identifier]) == st.squeeze(
                document[identifier]
            ), identifier
        for identifier, phrase in AMENDED_AFTER_ARCHIVE.items():
            assert identifier in SLICE_REQUIREMENTS, identifier
            assert st.squeeze(generated[identifier]) != st.squeeze(
                document[identifier]
            ), identifier
            assert st.squeeze(phrase) in st.squeeze(generated[identifier]), identifier

    def test_the_comparison_can_fail(self) -> None:
        """The control: one word of one generated row changed."""
        generated = st.document_rows(_view("REQUIREMENTS.md"))
        document = st.document_rows(
            (ROOT / "docs" / "archive" / "SYSTEM_2026-12-18.md").read_text(
                encoding="utf-8"
            )
        )
        planted = generated["REQ-T05"].replace("0.01%", "0.1%", 1)
        assert planted != generated["REQ-T05"]
        assert st.squeeze(planted) != st.squeeze(document["REQ-T05"])

    def test_the_views_and_diagrams_were_generated_from_the_committed_model(
        self,
    ) -> None:
        """A model edited without regenerating fails here, before CI's kernel job."""
        files = st.model_files(MODEL_DIR)
        current = st.compute_model_hash(files, MODEL_DIR)
        for name in st.VIEW_NAMES:
            assert f"model hash {current}" in _view(name).splitlines()[0], name
        for filename, _ in st.VIZ_SPECS:
            assert (
                st.svg_model_hash(MODEL_DIR / "generated" / "diagrams" / filename)
                == current
            )

    def test_the_components_view_matches_the_source(self) -> None:
        """COMPONENTS.md against the source tree, with no kernel (prompt 119).

        In place of the system map's check in this job: the parts' modules and
        documentation are read back from the committed view, and the view is
        rendered again from the source tree; the line counts, the import map,
        the runtime edges and the fingerprint must be the committed ones.
        """
        committed = _view("COMPONENTS.md")
        assert render_components_from(committed) == committed

    def test_the_components_comparison_can_fail(self) -> None:
        """The control: one part's line count changed in the committed view."""
        committed = _view("COMPONENTS.md")
        planted = re.sub(
            r"^(\| `constants` \| `src/constants\.py` \| )(\d+)",
            lambda m: f"{m.group(1)}{int(m.group(2)) + 1}",
            committed,
            count=1,
            flags=re.MULTILINE,
        )
        assert planted != committed
        assert render_components_from(planted) != planted

    def test_the_model_passes_the_local_only_scan(self) -> None:
        """No repository magic and no URL in any model file."""
        st.scan_local_only(st.model_files(MODEL_DIR))

    def test_every_test_a_case_names_exists(self) -> None:
        """ADR-019 F.4, first half: read from the model's text and the test files."""
        text = (MODEL_DIR / "06_verification.sysml").read_text(encoding="utf-8")
        named = sorted(set(re.findall(r'"(tests/[^"]+)"', text)))
        assert len(named) > 100
        assert [
            reason for node in named if (reason := st.missing_test(node, ROOT))
        ] == []

    def test_the_reconciliation_view_reports_every_check_passed(self) -> None:
        """The committed report is of a model that reconciles."""
        report = _view("RECONCILIATION.md")
        for check in st.ALL_CHECKS:
            assert f"| {check} | PASS | 0 |" in report, check

    def test_every_module_is_a_part_or_pending(self) -> None:
        """Check 1's first half, from the committed views and the source tree."""
        source = st.SourceGraph.read(ROOT / "src", ROOT)
        view = _view("ICD.md") + _view("DSM.md")
        assert [m for m in source.modules if f"`{m}`" not in view] == []

    def test_every_docstring_the_ledger_names_exists(self) -> None:
        """ADR-019 G: a destination that is a docstring is one the source holds."""
        named: set[tuple[str, str]] = set()
        ledger = ledger_text()
        for module, symbols in re.findall(
            r"docstring: `src/(\w+)\.py`, ([^<|]*)", ledger
        ):
            if "the module's" in symbols:
                named.add((module, ""))
            named.update(
                (module, symbol)
                for symbol in re.findall(r"`([A-Za-z_][\w.]*)`", symbols)
            )
        assert len(named) > 100
        missing = []
        for module, symbol in sorted(named):
            source = (ROOT / "src" / f"{module}.py").read_text(encoding="utf-8")
            node: ast.AST | None = ast.parse(source)
            for name in filter(None, symbol.split(".")):
                node = next(
                    (
                        child
                        for child in getattr(node, "body", [])
                        if isinstance(child, ast.ClassDef | ast.FunctionDef)
                        and child.name == name
                    ),
                    None,
                )
                if node is None:
                    break
            if node is None or not ast.get_docstring(node):
                missing.append(f"{module}.{symbol}")
        assert missing == []

    def test_every_obligation_has_a_row_of_the_ledger(self) -> None:
        """Each obligation traces to the SYSTEM.md text it was stated in."""
        model_text = (MODEL_DIR / "05_requirements.sysml").read_text(encoding="utf-8")
        obligations = set(st.OBLIGATION_RE.findall(model_text))
        # 44 in the pilot, 11 raised on 2026-12-11, 31 of the foundation (prompt
        # 116), 33 of the flow solve (prompt 117), 16 of operating the room
        # (prompt 118), 16 of the compiled core and the scripts (prompt 119)
        assert len(obligations) > 125
        ledger = ledger_text()
        assert sorted(o for o in obligations if f"{o} `" not in ledger) == []
        for identifier in SLICE_REQUIREMENTS + RAISED_REQUIREMENTS:
            assert f"{identifier} `CFD_Requirements::" in ledger, identifier

    def test_the_raised_requirements_retire_their_obligations(self) -> None:
        """Preamble d: no OBL-D14, OBL-D15 or OBL-D18 identifier is left anywhere."""
        texts = [p.read_text(encoding="utf-8") for p in MODEL_DIR.glob("*.sysml")]
        texts.append(ledger_text())
        for text in texts:
            assert re.findall(r"OBL-D1[458]-\d", text) == []
        register = _view("REQUIREMENTS.md")
        for identifier in RAISED_REQUIREMENTS:
            row = st.document_rows(register)[identifier]
            assert "Added 2026-12-11 (Alex)" in row, identifier
            assert f"| {identifier} | accepted |" in register, identifier

    def test_req_t02_names_its_two_tests(self) -> None:
        """Preamble e: the register's Verified By names the tests of the pilot's finding 3."""
        row = st.document_rows(_view("REQUIREMENTS.md"))["REQ-T02"]
        named = re.findall(r"tests/\w+\.py::[\w:]+", row.rsplit("|", 2)[1])
        assert named == [
            "tests/test_particles.py::TestParticlePhysicsUnit::test_n_classes",
            "tests/test_config.py::TestSimConfigValid::test_particle_attributes",
        ]
        assert [st.missing_test(node, ROOT) for node in named] == [None, None]

    def test_the_lock_names_every_package_by_url_and_sha256(self) -> None:
        """One host, one hash each, no package twice."""
        lines = [
            line
            for line in (ROOT / "tools" / "sysml" / "environment.lock")
            .read_text(encoding="utf-8")
            .splitlines()
            if line and not line.startswith(("#", "@"))
        ]
        pattern = re.compile(
            r"https://conda\.anaconda\.org/conda-forge/(linux-64|noarch)/"
            r"[A-Za-z0-9_.+\-]+\.(conda|tar\.bz2)#sha256:[0-9a-f]{64}"
        )
        assert len(lines) > 100
        assert [line for line in lines if not pattern.fullmatch(line)] == []
        assert len({line.split("#")[0] for line in lines}) == len(lines)
        assert any("/jupyter-sysml-kernel-" in line for line in lines)


# ---------------------------------------------------------------------------
# The classification of prompt 115, against the model
# ---------------------------------------------------------------------------


KINDS = {"C": st.KIND_CAPABILITY, "DC": st.KIND_DESIGN_CONSTRAINT}


def classification(
    text: str,
) -> tuple[dict[str, tuple[str, frozenset[str]]], frozenset[str]]:
    """The design's classification table and its functions, read from its text.

    Returns each requirement's kind and the names that satisfy it, a range
    (``REQ-D01 to REQ-D06``) read as its members, with REQ-V04 from the
    paragraph that approves it; and the functions' names.
    """
    rows: dict[str, tuple[str, frozenset[str]]] = {}
    row = re.compile(
        r"^\| (REQ-[A-Z]\d{2}(?:\.\d+)?)(?: to (REQ-[A-Z]\d{2}))? \| (C|DC) \| ([^|]+) \|",
        re.MULTILINE,
    )
    for first, last, kind, names in row.findall(text):
        members = [first]
        if last:
            letter = first[4]
            members = [
                f"REQ-{letter}{n:02d}"
                for n in range(int(first[5:7]), int(last[5:7]) + 1)
            ]
        by = frozenset(name.strip() for name in names.split(","))
        for identifier in members:
            rows[identifier] = (KINDS[kind], by)
    approved = re.search(
        r"\*\*(REQ-V04)\b.*?Kind: (capability|design constraint), (\w+)\.", text, re.S
    )
    assert approved is not None
    rows[approved.group(1)] = (st.KIND_CAPABILITY, frozenset({approved.group(3)}))
    section = text.split("## The functions")[1].split("\n## ")[0]
    functions = frozenset(
        _cells(line)[0]
        for line in section.splitlines()
        if line.startswith("| ") and not line.startswith("| Function |")
    )
    return rows, functions


def classification_differences(
    rows: dict[str, tuple[str, frozenset[str]]],
    functions: frozenset[str],
    register: dict[str, tuple[str, frozenset[str]]],
    obligations: dict[str, tuple[str, frozenset[str]]],
    deferred: dict[str, frozenset[str]] | None = None,
) -> list[str]:
    """Where the model's kinds and satisfy links depart from the classification.

    ``register`` maps each requirement of the model to its kind and the names
    satisfying it; ``obligations`` each obligation to its parent and the
    names satisfying it. A requirement must carry the table's kind and be
    satisfied by exactly the table's names, less those a slice's design
    defers to a later slice (``deferred``; none since the flow slice landed,
    prompt 117, with REQ-S07's solver_staggered, which the foundation's
    deferred); an obligation by functions alone when its parent is a
    capability, by parts alone when a design constraint.
    """
    deferred = deferred if deferred is not None else {}
    found: list[str] = []
    for identifier, (kind, by) in sorted(register.items()):
        if identifier not in rows:
            found.append(f"{identifier} is not in the table")
            continue
        expected_kind, expected_by = rows[identifier]
        expected_by = expected_by - deferred.get(identifier, frozenset())
        if kind != expected_kind:
            found.append(
                f"{identifier} is {kind or 'of no kind'}, the table says {expected_kind}"
            )
        if by != expected_by:
            found.append(
                f"{identifier} is satisfied by {sorted(by)}, the table says {sorted(expected_by)}"
            )
    for identifier, (parent, by) in sorted(obligations.items()):
        if parent not in rows:
            found.append(f"{identifier}'s parent {parent} is not in the table")
            continue
        capability = rows[parent][0] == st.KIND_CAPABILITY
        layer = {name in functions for name in by}
        if not by or layer != {capability}:
            found.append(
                f"{identifier} is satisfied by {sorted(by)}; its parent {parent} is a "
                f"{rows[parent][0]}"
            )
    return found


# The table's "the core" (prompt 115), as slice 4's design names its parts:
# REQ-S06 by the two solvers and the core's two parts, REQ-N03 by the core's two.
THE_CORE = frozenset({"cpu_core", "device_core"})


def the_core_as_its_parts(
    rows: dict[str, tuple[str, frozenset[str]]],
) -> dict[str, tuple[str, frozenset[str]]]:
    """The classification with "the core" read as the compiled core's two parts."""
    return {
        identifier: (
            kind,
            by - {"the core"} | THE_CORE if "the core" in by else by,
        )
        for identifier, (kind, by) in rows.items()
    }


def _cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]


def foundation_design(
    text: str | None = None,
) -> tuple[dict[str, tuple[str, frozenset[str]]], dict[str, frozenset[str]]]:
    """The foundation slice's requirements table (prompt 116), read from its text.

    Returns each requirement's kind and satisfiers, and the satisfiers the
    design defers to a later slice, read from a cell's "(X joins when ...)".
    """
    if text is None:
        text = SLICE_FOUNDATION.read_text(encoding="utf-8")
    rows: dict[str, tuple[str, frozenset[str]]] = {}
    deferred: dict[str, frozenset[str]] = {}
    section = text.split("## Requirements carried")[1].split("\n## ")[0]
    for line in section.splitlines():
        if not line.startswith("| REQ-"):
            continue
        identifier, kind, satisfied = _cells(line)
        later = re.findall(r"\((\w+) joins when", satisfied)
        by = re.sub(r"\s*\(.*?\)", "", satisfied)
        rows[identifier] = (kind, frozenset(n.strip() for n in by.split(",")))
        if later:
            deferred[identifier] = frozenset(later)
    return rows, deferred


def foundation_links(text: str | None = None) -> list[tuple[str, str, str, str]]:
    """The design's directed links (prompt 116): name, receiver, provider, what flows."""
    if text is None:
        text = SLICE_FOUNDATION.read_text(encoding="utf-8")
    section = text.split("## The logical layer: directed links")[1]
    return [
        (cells[0], cells[1], cells[2], cells[3])
        for line in section.splitlines()
        if line.startswith("| ")
        and not line.startswith(("| Name |", "|---"))
        and (cells := _cells(line))
    ]


def view_links(
    text: str,
) -> tuple[
    dict[str, tuple[str, frozenset[str]]], dict[str, tuple[str, frozenset[str]]]
]:
    """The kinds and satisfy links REQUIREMENTS.md shows, register and obligations."""
    status = text.split("## Status and links")[1].split("## Obligations")[0]
    register = {
        cells[0]: (cells[2], frozenset(cells[3].split(", ")))
        for line in status.splitlines()
        if line.startswith("| REQ-") and (cells := _cells(line))
    }
    tail = text.split("## Obligations")[1]
    obligations = {
        cells[0]: (cells[2].split(" ")[0], frozenset(cells[4].split(", ")))
        for line in tail.splitlines()
        if line.startswith("| OBL-") and (cells := _cells(line))
    }
    return register, obligations


@pytest.mark.unit
class TestTheClassification:
    """Every model requirement's kind and satisfy links as the design's table says (prompt 115)."""

    def test_the_tables_counts_are_its_own(self) -> None:
        """The table as read: 75 rows, 56 capabilities and 19 design constraints, and REQ-V04."""
        rows, functions = classification(LOGICAL_LAYER.read_text(encoding="utf-8"))
        kinds = [
            kind for identifier, (kind, _) in rows.items() if identifier != "REQ-V04"
        ]
        assert (len(kinds), kinds.count(st.KIND_CAPABILITY)) == (75, 56)
        assert rows["REQ-V04"] == (st.KIND_CAPABILITY, frozenset({"recordAndPresent"}))
        assert functions == {
            "defineTheRoom",
            "representTheRoomOnAGrid",
            "solveTheAirflow",
            "carryTheParticles",
            "runAScenario",
            "watchTheSensors",
            "supportDecisions",
            "recordAndPresent",
        }

    def test_the_committed_model_is_the_table(self) -> None:
        """REQUIREMENTS.md, generated from the committed model, against the table.

        The table's "the core" is the compiled core's two parts, as slice 4's
        design names them (prompt 119).
        """
        rows, functions = classification(LOGICAL_LAYER.read_text(encoding="utf-8"))
        rows = with_audit_links(the_core_as_its_parts(rows))
        register, obligations = view_links(_view("REQUIREMENTS.md"))
        assert sorted(register) == sorted(SLICE_REQUIREMENTS + MODEL_ONLY_REQUIREMENTS)
        # 33 before prompt 116, 31 of the foundation, 33 of the flow solve (prompt
        # 117), 16 of operating the room (prompt 118), 16 of the compiled core
        # and the scripts (prompt 119)
        assert len(obligations) == 129
        assert classification_differences(rows, functions, register, obligations) == []

    @pytest.mark.parametrize(
        ("identifier", "change", "phrase"),
        [
            ("REQ-T06", {"kind": st.KIND_CAPABILITY}, "REQ-T06 is capability"),
            (
                "REQ-T16",
                {"by": frozenset({"carryTheParticles"})},
                "REQ-T16 is satisfied by",
            ),
            (
                "REQ-D07",
                {"by": frozenset({"decision_page", "decision_reference"})},
                "REQ-D07",
            ),
            (
                "OBL-T05-7",
                {"by": frozenset({"io_manager"})},
                "OBL-T05-7 is satisfied by",
            ),
            (
                "OBL-N01-1",
                {"by": frozenset({"runAScenario"})},
                "OBL-N01-1 is satisfied by",
            ),
        ],
        ids=[
            "kind",
            "function",
            "part",
            "obligation_on_a_part",
            "obligation_on_a_function",
        ],
    )
    def test_the_comparison_can_fail(
        self, identifier: str, change: dict, phrase: str
    ) -> None:
        """The controls: one kind or one satisfy link of the committed model changed."""
        rows, functions = classification(LOGICAL_LAYER.read_text(encoding="utf-8"))
        rows = with_audit_links(the_core_as_its_parts(rows))
        register, obligations = view_links(_view("REQUIREMENTS.md"))
        target = obligations if identifier.startswith("OBL-") else register
        first, by = target[identifier]
        if "kind" in change:
            target[identifier] = (change["kind"], by)
        else:
            target[identifier] = (first, change["by"])
        found = classification_differences(rows, functions, register, obligations)
        assert len(found) == 1 and found[0].startswith(phrase), found


FOUNDATION_MODULES = (
    "src/config.py",
    "src/constants.py",
    "src/boundary_registry.py",
    "src/mesh.py",
    "src/staggered.py",
)


@pytest.mark.unit
class TestTheFoundationSlice:
    """Prompt 116's design against the committed model's generated views.

    The parts, the seven requirements' kinds and satisfiers, and the
    functions' directed links, each read from the design file and from the
    views, with a control that one changed entry is found.
    """

    def test_the_parts_are_the_designs(self) -> None:
        """Each part of the design's table: its definition, module, role and function."""
        section = (
            SLICE_FOUNDATION.read_text(encoding="utf-8")
            .split("## Physical parts")[1]
            .split("\n## ")[0]
        )
        rows = [
            _cells(line)
            for line in section.splitlines()
            if line.startswith("| ") and not line.startswith(("| Usage", "|---"))
        ]
        assert len(rows) == 5
        icd, allocation = _view("ICD.md"), _view("ALLOCATION.md")
        functions = allocation.split("## Functions by physical part")[1].splitlines()[2]
        names = _cells(functions)[2:]
        for usage, _definition, module, _role, function_name in rows:
            assert f"| `{usage}` | `{module}` | modelled |" in icd, usage
            line = next(
                line
                for line in allocation.splitlines()
                if line.startswith(f"| {usage} |")
            )
            marks = _cells(line)[2:]
            assert [n for n, m in zip(names, marks, strict=True) if m] == [
                function_name
            ], usage

    def test_the_seven_are_the_designs_table(self) -> None:
        """Their kinds and satisfiers as the design's table says, the deferred one joined.

        REQ-S07's solver_staggered, deferred to the flow slice, joined when it
        landed (prompt 117).
        """
        rows, deferred = foundation_design()
        assert sorted(rows) == sorted(FOUNDATION_REQUIREMENTS)
        assert deferred == {"REQ-S07": frozenset({"solver_staggered"})}
        register, _ = view_links(_view("REQUIREMENTS.md"))
        joined = with_audit_links(
            {
                i: (kind, by | deferred.get(i, frozenset()))
                for i, (kind, by) in rows.items()
            }
        )
        assert {i: register[i] for i in rows} == joined

    def test_the_seven_comparison_can_fail(self) -> None:
        """The control: one satisfier of the design's table changed."""
        rows, _ = foundation_design(
            SLICE_FOUNDATION.read_text(encoding="utf-8").replace(
                "| REQ-S11 | designConstraint | mesh |",
                "| REQ-S11 | designConstraint | staggered |",
            )
        )
        register, _ = view_links(_view("REQUIREMENTS.md"))
        assert {i: register[i] for i in rows} != rows

    def test_the_deferral_is_resolved_and_with_it_s07_differs(self) -> None:
        """REQ-S07 holds the classification's two satisfiers since the flow slice.

        With the foundation's deferral still applied, REQ-S07 is one
        satisfier past what the table would then expect: the control that
        the deferral was read and is no longer needed (prompt 117). The
        table's "the core" is read as its two parts (prompt 119).
        """
        rows, functions = classification(LOGICAL_LAYER.read_text(encoding="utf-8"))
        rows = with_audit_links(the_core_as_its_parts(rows))
        register, obligations = view_links(_view("REQUIREMENTS.md"))
        assert classification_differences(rows, functions, register, obligations) == []
        assert classification_differences(
            rows, functions, register, obligations, deferred=foundation_design()[1]
        ) == [
            "REQ-S07 is satisfied by ['momentum', 'solver_staggered', 'staggered'], the "
            "table says ['momentum', 'staggered']"
        ]

    def test_the_links_are_the_designs_table(self) -> None:
        """The sixteen links, each its name, receiver, provider and what flows."""
        design = foundation_links()
        assert len(design) == 16
        table = _view("ALLOCATION.md").split("## The links between the functions")[1]
        held = sorted(
            (cells[0].strip("`"), cells[1], cells[2], cells[3])
            for line in table.split("\n## ")[0].splitlines()
            if line.startswith("| `") and (cells := _cells(line))
        )
        assert held == sorted(design)

    def test_the_links_comparison_can_fail(self) -> None:
        """The control: one link's direction turned round in the design read."""
        text = SLICE_FOUNDATION.read_text(encoding="utf-8").replace(
            "| gridFromRoom | representTheRoomOnAGrid | defineTheRoom |",
            "| gridFromRoom | defineTheRoom | representTheRoomOnAGrid |",
        )
        table = _view("ALLOCATION.md").split("## The links between the functions")[1]
        held = sorted(
            (cells[0].strip("`"), cells[1], cells[2], cells[3])
            for line in table.split("\n## ")[0].splitlines()
            if line.startswith("| `") and (cells := _cells(line))
        )
        assert held != sorted(foundation_links(text))

    def test_every_import_of_the_foundation_is_connected(self) -> None:
        """Every import touching the five modules, where both ends have parts, is connected.

        Read from DSM.md's import table beside the source graph: each such
        import is in the table, and none is NOT CONNECTED or unchecked.
        """
        source = st.SourceGraph.read(ROOT / "src", ROOT)
        table = _view("DSM.md").split("## The source's import graph beside the model")[
            1
        ]
        rows = {
            (cells[0].strip("`"), cells[1].strip("`")): cells[2]
            for line in table.split("\n## ")[0].splitlines()
            if line.startswith("| `") and (cells := _cells(line))
        }
        touching = sorted(
            edge
            for edge in source.edges
            if set(edge) & set(FOUNDATION_MODULES) and edge in rows
        )
        assert len(touching) >= 20  # 27 at prompt 116
        assert [edge for edge in touching if not rows[edge].startswith("`")] == []

    def test_the_functions_diagram_is_drawn_whole_from_the_links(self) -> None:
        """view_functions.svg: drawn from the committed model, not cut short, a link per arrow.

        The renderer labels each dependency it draws, and draws no name: the
        diagram holds one labelled arrow per link of the design and nothing
        else between the functions. That the committed model holds exactly the
        design's links is ``test_the_facts_are_the_models``'s, on the export.
        """
        path = MODEL_DIR / "generated" / "diagrams" / "view_functions.svg"
        svg = path.read_text(encoding="utf-8")
        current = st.compute_model_hash(st.model_files(MODEL_DIR), MODEL_DIR)
        assert st.svg_model_hash(path) == current
        assert st.incomplete_diagram("view_functions.svg", svg) is None
        assert svg.count("\u00abdepend\u00bb") == len(foundation_links()) == 16


FLOW_MODULES = (
    "src/boundary_staggered.py",
    "src/boundary_vents.py",
    "src/momentum.py",
    "src/pressure.py",
    "src/multigrid.py",
    "src/solver_staggered.py",
    "src/stopping.py",
    "src/turbulence.py",
    "src/forces.py",
)
FLOW_ITEMS = (
    "FlowState",
    "ConvergenceRecord",
    "VelocityConditions",
    "TurbulenceState",
    "ObstacleForceSeries",
)


def flow_design(text: str | None = None) -> dict[str, tuple[str, frozenset[str]]]:
    """The flow slice's requirements table (prompt 117), read from its text.

    A row names several requirements, the first in full and the rest by
    their short form (``REQ-S01, S02``), and its satisfiers separated by
    commas. Returns each requirement's kind and satisfiers.
    """
    if text is None:
        text = SLICE_FLOW.read_text(encoding="utf-8")
    section = text.split("## Requirements carried")[1].split("\n## ")[0]
    rows: dict[str, tuple[str, frozenset[str]]] = {}
    for line in section.splitlines():
        if not line.startswith("| REQ-"):
            continue
        identifiers, kind, satisfied = _cells(line)
        by = frozenset(n.strip() for n in satisfied.split(","))
        for short in identifiers.split(","):
            short = short.strip()
            identifier = short if short.startswith("REQ-") else f"REQ-{short}"
            rows[identifier] = (kind, by)
    return rows


@pytest.mark.unit
class TestTheFlowSlice:
    """Prompt 117's design against the committed model's generated views.

    The nine parts and their allocation, the sixteen requirements' kinds and
    satisfiers, REQ-S07's added satisfier, the waiting obligations derived,
    the design's items and every import of the nine modules connected, each
    read from the design file and the views, with a control that one
    changed entry is found.
    """

    def test_the_parts_are_the_designs_and_allocated_to_the_airflow(self) -> None:
        """Each part of the design's table modelled on its module, under solveTheAirflow.

        scalar_scheme keeps its allocation to carryTheParticles and gains
        solveTheAirflow's.
        """
        section = (
            SLICE_FLOW.read_text(encoding="utf-8")
            .split("## Physical parts")[1]
            .split("\n## ")[0]
        )
        rows = [
            _cells(line)
            for line in section.splitlines()
            if line.startswith("| ") and not line.startswith(("| Usage", "|---"))
        ]
        assert len(rows) == 9
        assert sorted(r[2] for r in rows) == sorted(FLOW_MODULES)
        icd, allocation = _view("ICD.md"), _view("ALLOCATION.md")
        functions = allocation.split("## Functions by physical part")[1].splitlines()[2]
        names = _cells(functions)[2:]

        def allocated(usage: str) -> list[str]:
            line = next(
                line
                for line in allocation.splitlines()
                if line.startswith(f"| {usage} |")
            )
            return [n for n, m in zip(names, _cells(line)[2:], strict=True) if m]

        for usage, _definition, module, _role in rows:
            assert f"| `{usage}` | `{module}` | modelled |" in icd, usage
            assert allocated(usage) == ["solveTheAirflow"], usage
        assert allocated("scalar_scheme") == ["carryTheParticles", "solveTheAirflow"]

    def test_the_sixteen_are_the_designs_table(self) -> None:
        """Their kinds and satisfiers as the design's table says; REQ-S07 joined."""
        rows = flow_design()
        assert sorted(rows) == sorted(FLOW_REQUIREMENTS)
        register, _ = view_links(_view("REQUIREMENTS.md"))
        assert {i: register[i] for i in rows} == with_audit_links(rows)
        assert register["REQ-S07"][1] == frozenset(
            {"staggered", "solver_staggered", "momentum"}
        )

    def test_the_sixteen_comparison_can_fail(self) -> None:
        """The control: one satisfier of the design's table changed."""
        rows = flow_design(
            SLICE_FLOW.read_text(encoding="utf-8").replace(
                "| REQ-S08 | designConstraint | pressure, multigrid |",
                "| REQ-S08 | designConstraint | pressure |",
            )
        )
        register, _ = view_links(_view("REQUIREMENTS.md"))
        assert {i: register[i] for i in rows} != rows

    def test_the_waiting_obligations_are_derived(self) -> None:
        """OBL-S13-1, OBL-S15-1 and OBL-S16-1 now derive from requirements the model holds."""
        tail = _view("REQUIREMENTS.md").split("## Obligations")[1]
        parents = {
            cells[0]: cells[2]
            for line in tail.splitlines()
            if line.startswith("| OBL-") and (cells := _cells(line))
        }
        assert parents["OBL-S13-1"] == "REQ-S13"
        assert parents["OBL-S15-1"] == "REQ-S15"
        assert parents["OBL-S16-1"] == "REQ-S16"
        model_text = (MODEL_DIR / "05_requirements.sysml").read_text(encoding="utf-8")
        assert (
            "pendingParent"
            not in model_text.split("REQ-S12.1 --- */")[-1].split("OBL-A01-1")[0]
        )

    def test_the_items_are_the_designs_and_the_port_carries_the_state(self) -> None:
        """The design's five items described; FlowStatePort carries FlowState and its record."""
        icd = _view("ICD.md")
        described = icd.split("## What each item is")[1].split("\n## ")[0]
        for item in FLOW_ITEMS:
            assert f"- `{item}`: " in described, item
        port = next(
            line for line in icd.splitlines() if line.startswith("| `FlowStatePort` |")
        )
        assert "out `solved: FlowState`" in port
        assert "out `convergence: ConvergenceRecord[0..1]`" in port
        assert "eddyViscosity" not in port

    def test_every_import_of_the_flow_slice_is_connected(self) -> None:
        """Every import touching the nine modules, where both ends have parts, is connected.

        Read from DSM.md's import table beside the source graph: each such
        import is in the table, and none is NOT CONNECTED or unchecked.
        """
        source = st.SourceGraph.read(ROOT / "src", ROOT)
        table = _view("DSM.md").split("## The source's import graph beside the model")[
            1
        ]
        rows = {
            (cells[0].strip("`"), cells[1].strip("`")): cells[2]
            for line in table.split("\n## ")[0].splitlines()
            if line.startswith("| `") and (cells := _cells(line))
        }
        touching = sorted(
            edge
            for edge in source.edges
            if set(edge) & set(FLOW_MODULES) and edge in rows
        )
        assert len(touching) >= 40  # 42 at prompt 117
        assert [edge for edge in touching if not rows[edge].startswith("`")] == []


OPERATE_MODULES = (
    "src/scenarios.py",
    "src/placement.py",
    "src/march_records.py",
    "src/device_lock.py",
)
OPERATE_ITEMS = (
    "ScenarioTimeline",
    "SensorLayout",
    "LayoutScore",
    "ClearScore",
    "DeviceClaim",
)
# Every import touching the four modules whose other end had a part at prompt
# 118, as (importer, imported): the scenario manager's six imports and its three
# importers, placement's six further imports and its one importer, the march's
# records' two imports and the march's import of them (prompt 119, review 118's
# S7: each edge checked, not a count).
OPERATE_EDGES = (
    *(
        ("src/scenarios.py", f"src/{m}.py")
        for m in (
            "boundary_concentration",
            "boundary_registry",
            "boundary_vents",
            "config",
            "mesh",
            "particles",
        )
    ),
    ("src/placement.py", "src/scenarios.py"),
    ("src/release_batch.py", "src/scenarios.py"),
    ("src/time_integration.py", "src/scenarios.py"),
    *(
        ("src/placement.py", f"src/{m}.py")
        for m in (
            "boundary_registry",
            "config",
            "io_manager",
            "mesh",
            "monitor",
            "staggered",
        )
    ),
    ("src/release_batch.py", "src/placement.py"),
    ("src/march_records.py", "src/monitor.py"),
    ("src/march_records.py", "src/solver_transport.py"),
    ("src/time_integration.py", "src/march_records.py"),
)
# The pilot's obligations that waited on REQ-A01 to REQ-A04 (prompt 118).
OPERATE_WAITING = {
    "OBL-A01-1": "REQ-A01",
    "OBL-A01-2": "REQ-A01",
    "OBL-A02-1": "REQ-A02",
    "OBL-A03-1": "REQ-A03",
    "OBL-A03-2": "REQ-A03",
    "OBL-A04-1": "REQ-A04",
    "OBL-A04-2": "REQ-A04",
    "OBL-A04-3": "REQ-A04",
}


def import_rows(dsm: str) -> dict[tuple[str, str], str]:
    """DSM.md's import table: each (importer, imported) and what connects it."""
    table = dsm.split("## The source's import graph beside the model")[1]
    return {
        (cells[0].strip("`"), cells[1].strip("`")): cells[2]
        for line in table.split("\n## ")[0].splitlines()
        if line.startswith("| `") and (cells := _cells(line))
    }


def unconnected_edges(
    dsm: str, edges: Sequence[tuple[str, str]], source: st.SourceGraph
) -> list[str]:
    """Each listed import that the source lacks, the table lacks, or the model leaves open."""
    rows = import_rows(dsm)
    problems: list[str] = []
    for edge in edges:
        if edge not in source.edges:
            problems.append(f"{edge}: not an import of the source")
        elif edge not in rows:
            problems.append(f"{edge}: not in DSM.md's import table")
        elif not rows[edge].startswith("`"):
            problems.append(f"{edge}: {rows[edge]}")
    return problems


def obligation_parents(requirements: str) -> dict[str, str]:
    """Each obligation's parent cell in REQUIREMENTS.md."""
    tail = requirements.split("## Obligations")[1]
    return {
        cells[0]: cells[2]
        for line in tail.splitlines()
        if line.startswith("| OBL-") and (cells := _cells(line))
    }


def item_problems(icd: str) -> list[str]:
    """The design's items the interface view does not describe, and the interval port's faults."""
    described = icd.split("## What each item is")[1].split("\n## ")[0]
    problems = [item for item in OPERATE_ITEMS if f"- `{item}`: " not in described]
    port = next(
        line for line in icd.splitlines() if line.startswith("| `IntervalPlanPort` |")
    )
    if "out `plan: IntervalPlan[1..*]`" not in port:
        problems.append("IntervalPlanPort carries no intervals")
    # Prompt 119 (review 118's S4): the march reads no timeline.
    if "ScenarioTimeline" in port:
        problems.append("IntervalPlanPort carries the timeline")
    return problems


def operate_parts(
    text: str | None = None,
) -> dict[str, tuple[str, str, frozenset[str]]]:
    """The operate slice's parts table (prompt 118): definition, module and functions.

    A functions cell names each function with what of the part it carries in
    parentheses (``defineTheRoom (the events)``); the names alone are read.
    """
    if text is None:
        text = SLICE_OPERATE.read_text(encoding="utf-8")
    section = text.split("## Physical parts")[1].split("\n## ")[0]
    rows: dict[str, tuple[str, str, frozenset[str]]] = {}
    for line in section.splitlines():
        if not line.startswith("| ") or line.startswith(("| Usage", "|---")):
            continue
        usage, definition, module, _role, functions = _cells(line)
        names = re.findall(r"(\w+)(?:\s*\([^)]*\))?", functions)
        rows[usage] = (definition, module, frozenset(names))
    return rows


@pytest.mark.unit
class TestTheOperateSlice:
    """Prompt 118's design against the committed model's generated views.

    The four parts and their allocations (the scenario manager to two
    functions), the six requirements' kinds and satisfiers, the pilot's
    waiting obligations derived, the design's items and every import of the
    four modules connected, each read from the design file and the views,
    with a control that one changed entry is found.
    """

    @staticmethod
    def _allocated() -> Callable[[str], frozenset[str]]:
        allocation = _view("ALLOCATION.md")
        functions = allocation.split("## Functions by physical part")[1].splitlines()[2]
        names = _cells(functions)[2:]

        def allocated(usage: str) -> frozenset[str]:
            line = next(
                line
                for line in allocation.splitlines()
                if line.startswith(f"| {usage} |")
            )
            return frozenset(
                n for n, m in zip(names, _cells(line)[2:], strict=True) if m
            )

        return allocated

    def test_the_parts_are_the_designs_and_allocated_as_it_says(self) -> None:
        """Each part of the design's table modelled on its module, under its functions."""
        rows = operate_parts()
        assert sorted(module for _, module, _ in rows.values()) == sorted(
            OPERATE_MODULES
        )
        assert rows["scenarios"][2] == {"defineTheRoom", "runAScenario"}
        icd = _view("ICD.md")
        allocated = self._allocated()
        for usage, (_definition, module, functions) in rows.items():
            assert f"| `{usage}` | `{module}` | modelled |" in icd, usage
            assert allocated(usage) == functions, usage

    def test_the_parts_comparison_can_fail(self) -> None:
        """The control: one function of the design's table changed."""
        rows = operate_parts(
            SLICE_OPERATE.read_text(encoding="utf-8").replace(
                "| device_lock | DeviceLock | src/device_lock.py | modelled (new) | "
                "runAScenario |",
                "| device_lock | DeviceLock | src/device_lock.py | modelled (new) | "
                "recordAndPresent |",
            )
        )
        allocated = self._allocated()
        assert allocated("device_lock") != rows["device_lock"][2]

    def test_the_six_are_the_designs_table(self) -> None:
        """Their kinds and satisfiers as the design's table says."""
        rows = flow_design(SLICE_OPERATE.read_text(encoding="utf-8"))
        assert sorted(rows) == sorted(OPERATE_REQUIREMENTS)
        register, _ = view_links(_view("REQUIREMENTS.md"))
        assert {i: register[i] for i in rows} == rows

    def test_the_six_comparison_can_fail(self) -> None:
        """The control: one satisfier of the design's table changed."""
        rows = flow_design(
            SLICE_OPERATE.read_text(encoding="utf-8").replace(
                "| REQ-A05, A07 | capability | supportDecisions |",
                "| REQ-A05, A07 | capability | watchTheSensors |",
            )
        )
        register, _ = view_links(_view("REQUIREMENTS.md"))
        assert {i: register[i] for i in rows} != rows

    def test_the_pilots_waiting_obligations_are_derived(self) -> None:
        """OBL-A01-1 to OBL-A04-3 derive from REQ-A01 to REQ-A04; none waits on one."""
        parents = obligation_parents(_view("REQUIREMENTS.md"))
        assert {o: parents[o] for o in OPERATE_WAITING} == OPERATE_WAITING
        model_text = (MODEL_DIR / "05_requirements.sysml").read_text(encoding="utf-8")
        pending = set(re.findall(r'pendingParent = "(REQ-[^"]+)";', model_text))
        held = set(re.findall(r"requirement def <'(REQ-[^']+)'>", model_text))
        # Since prompt 119 no obligation waits on a parent at all.
        assert pending & held == set()

    def test_the_waiting_comparison_can_fail(self) -> None:
        """The control: one obligation still waiting on its parent (prompt 119)."""
        view = _view("REQUIREMENTS.md")
        planted = re.sub(
            r"^(\| OBL-A02-1 \|.*?\| )REQ-A02( \|)",
            r"\1REQ-A02 (pending)\2",
            view,
            count=1,
            flags=re.MULTILINE,
        )
        assert planted != view
        parents = obligation_parents(planted)
        assert {o: parents[o] for o in OPERATE_WAITING} != OPERATE_WAITING

    def test_the_items_are_the_designs(self) -> None:
        """The design's five items described in the interface view."""
        assert item_problems(_view("ICD.md")) == []

    def test_the_items_comparison_can_fail(self) -> None:
        """The controls: an item's description gone, the timeline back on the port."""
        icd = _view("ICD.md")
        gone = icd.replace("- `ClearScore`: ", "- `ClearScores`: ", 1)
        assert item_problems(gone) == ["ClearScore"]
        port = next(
            line
            for line in icd.splitlines()
            if line.startswith("| `IntervalPlanPort` |")
        )
        back = icd.replace(
            port,
            port.replace(
                "out `plan:",
                "out `timeline: ScenarioTimeline` (read-only)<br>out `plan:",
            ),
        )
        assert item_problems(back) == ["IntervalPlanPort carries the timeline"]

    def test_every_import_of_the_operate_slice_is_connected(self) -> None:
        """Each of the nineteen imports listed is the source's and connected in DSM.md.

        Read from DSM.md's import table beside the source graph: each listed
        import is in the table with the connection that answers it, and none
        is NOT CONNECTED or unchecked.
        """
        source = st.SourceGraph.read(ROOT / "src", ROOT)
        assert len(set(OPERATE_EDGES)) == 19
        assert unconnected_edges(_view("DSM.md"), OPERATE_EDGES, source) == []

    def test_the_imports_comparison_can_fail(self) -> None:
        """The controls: a listed import's row dropped, one left unconnected (prompt 119)."""
        source = st.SourceGraph.read(ROOT / "src", ROOT)
        dsm = _view("DSM.md")
        row = next(
            line
            for line in dsm.splitlines()
            if line.startswith("| `src/march_records.py` | `src/monitor.py` |")
        )
        dropped = dsm.replace(row + "\n", "")
        assert unconnected_edges(dropped, OPERATE_EDGES, source) == [
            "('src/march_records.py', 'src/monitor.py'): not in DSM.md's import table"
        ]
        loose = dsm.replace(
            row, "| `src/march_records.py` | `src/monitor.py` | **NOT CONNECTED** |"
        )
        assert unconnected_edges(loose, OPERATE_EDGES, source) == [
            "('src/march_records.py', 'src/monitor.py'): **NOT CONNECTED**"
        ]
        assert unconnected_edges(
            dsm, (("src/monitor.py", "src/march_records.py"),), source
        ) == ["('src/monitor.py', 'src/march_records.py'): not an import of the source"]


CORE_PYTHON_MODULES = (
    "src/core_backend.py",
    "scripts/run_scenario.py",
    "scripts/run_release_batch.py",
    "scripts/page_data.py",
    "scripts/visual_frames.py",
    "scripts/visualize.py",
)
# Every import of the slice's Python parts, and the march's import of the
# backend, as (importer, imported): each is a connection of the model (prompt
# 119). The binding has no import and is not here.
CORE_EDGES = (
    *(
        ("src/core_backend.py", f"src/{m}.py")
        for m in (
            "boundary_concentration",
            "boundary_registry",
            "boundary_staggered",
            "config",
            "io_manager",
            "march_records",
            "mesh",
            "monitor",
            "multigrid",
            "particles",
            "pressure",
            "scenarios",
            "solver_staggered",
            "solver_transport",
            "staggered",
            "stopping",
            "turbulence",
        )
    ),
    ("src/time_integration.py", "src/core_backend.py"),
    *(
        ("scripts/run_scenario.py", f"src/{m}.py")
        for m in (
            "config",
            "core_backend",
            "device_lock",
            "io_manager",
            "monitor",
            "solver_staggered",
            "solver_transport",
            "time_integration",
        )
    ),
    ("scripts/run_release_batch.py", "src/release_batch.py"),
    *(
        ("scripts/page_data.py", f"src/{m}.py")
        for m in ("config", "decision_reference", "mesh", "placement", "release_batch")
    ),
    *(
        ("scripts/visual_frames.py", f"src/{m}.py")
        for m in (
            "config",
            "io_manager",
            "mesh",
            "monitor",
            "placement",
            "scenarios",
            "solver_transport",
        )
    ),
    ("scripts/visualize.py", "scripts/visual_frames.py"),
)


def core_parts(
    text: str | None = None,
) -> dict[str, tuple[str, frozenset[str]]]:
    """Slice 4's two parts tables (prompt 119): each usage's module and functions.

    The core's table gives a usage, its definition, its module (the first
    word of the cell), its role and its functions; the scripts' table a usage,
    its module and its functions.
    """
    if text is None:
        text = SLICE_CORE.read_text(encoding="utf-8")
    rows: dict[str, tuple[str, frozenset[str]]] = {}
    for heading in ("## 1. The compiled core", "## 2. The system boundary"):
        section = text.split(heading)[1].split("\n## ")[0]
        for line in section.splitlines():
            if not line.startswith("| ") or line.startswith(("| Usage", "|---")):
                continue
            cells = _cells(line)
            usage, functions = cells[0], cells[-1]
            module = (cells[2] if len(cells) == 5 else cells[1]).split()[0]
            rows[usage] = (module, frozenset(re.findall(r"\w+", functions)))
    return rows


def core_design(text: str | None = None) -> dict[str, tuple[str, frozenset[str]]]:
    """Slice 4's requirements table (prompt 119): each requirement's kind and satisfiers."""
    if text is None:
        text = SLICE_CORE.read_text(encoding="utf-8")
    section = text.split("## 3. Requirements carried")[1].split("\n## ")[0]
    rows: dict[str, tuple[str, frozenset[str]]] = {}
    for line in section.splitlines():
        if not line.startswith("| REQ-"):
            continue
        ids, kind, by = _cells(line)
        first, *rest = [i.strip() for i in ids.split(",")]
        satisfiers = frozenset(s.strip() for s in by.split(","))
        for identifier in [first, *(f"REQ-{r}" for r in rest)]:
            rows[identifier] = (kind, satisfiers)
    return rows


def register_ids(document: str) -> list[str]:
    """The requirement rows of a SYSTEM.md text's section 2, in order."""
    return list(st.document_rows(document.split("\n## 3.")[0]))


@pytest.mark.unit
class TestTheCoreSlice:
    """Prompt 119's design against the committed model's generated views.

    The eight parts and their allocations, the requirements' kinds and
    satisfiers, no obligation left waiting on a parent, every requirement
    of SYSTEM.md's register held by the model, and every import of the
    slice's Python parts connected, each with a control that one changed
    entry is found.
    """

    def test_the_parts_are_the_designs_and_allocated_as_it_says(self) -> None:
        """Each part of the design's two tables modelled on its module, under its functions."""
        rows = core_parts()
        assert len(rows) == 8
        icd = _view("ICD.md")
        allocated = TestTheOperateSlice._allocated()
        for usage, (module, functions) in rows.items():
            assert f"| `{usage}` | `{module}` | modelled |" in icd, usage
            assert allocated(usage) == functions, usage

    def test_the_parts_comparison_can_fail(self) -> None:
        """The control: one function of the design's table changed."""
        rows = core_parts(
            SLICE_CORE.read_text(encoding="utf-8").replace(
                "| visualize | scripts/visualize.py | recordAndPresent |",
                "| visualize | scripts/visualize.py | supportDecisions |",
            )
        )
        allocated = TestTheOperateSlice._allocated()
        assert allocated("visualize") != rows["visualize"][1]

    def test_the_requirements_are_the_designs_table(self) -> None:
        """Their kinds and satisfiers as the design's table says; REQ-N02 as prompt 115's."""
        rows = core_design()
        assert sorted(rows) == sorted(CORE_REQUIREMENTS)
        register, _ = view_links(_view("REQUIREMENTS.md"))
        assert {i: register[i] for i in rows} == with_audit_links(rows)
        assert register["REQ-N02"] == (
            st.KIND_CAPABILITY,
            frozenset({"carryTheParticles"}),
        )

    def test_the_requirements_comparison_can_fail(self) -> None:
        """The control: one satisfier of the design's table changed."""
        rows = core_design(
            SLICE_CORE.read_text(encoding="utf-8").replace(
                "| REQ-N03 | designConstraint | cpu_core, device_core |",
                "| REQ-N03 | designConstraint | cpu_core |",
            )
        )
        register, _ = view_links(_view("REQUIREMENTS.md"))
        assert {i: register[i] for i in rows} != rows

    def test_no_obligation_waits_on_a_parent(self) -> None:
        """Every obligation derives from a requirement the model holds, or a decision."""
        parents = obligation_parents(_view("REQUIREMENTS.md"))
        assert len(parents) == 129
        assert [o for o, cell in parents.items() if "(pending)" in cell] == []
        assert parents["OBL-S06-1"] == "REQ-S06"
        assert parents["OBL-V01-1"] == "REQ-V01"
        model_text = (MODEL_DIR / "05_requirements.sysml").read_text(encoding="utf-8")
        assert "pendingParent" not in model_text

    def test_the_waiting_check_can_fail(self) -> None:
        """The control: one obligation's parent marked pending again."""
        view = _view("REQUIREMENTS.md")
        planted = re.sub(
            r"^(\| OBL-S06-1 \|.*?\| )REQ-S06( \|)",
            r"\1REQ-S06 (pending)\2",
            view,
            count=1,
            flags=re.MULTILINE,
        )
        assert planted != view
        parents = obligation_parents(planted)
        assert [o for o, cell in parents.items() if "(pending)" in cell] == [
            "OBL-S06-1"
        ]

    def test_the_model_holds_every_requirement_of_the_register(self) -> None:
        """The archived SYSTEM.md's register, every row, against the model's."""
        document = (ROOT / "docs" / "archive" / "SYSTEM_2026-12-18.md").read_text(
            encoding="utf-8"
        )
        held = set(st.document_rows(_view("REQUIREMENTS.md")))
        ids = register_ids(document)
        assert len(ids) == 51
        assert [i for i in ids if i not in held] == []

    def test_the_holding_check_can_fail(self) -> None:
        """The control: a requirement of the register the model does not hold."""
        document = (ROOT / "docs" / "archive" / "SYSTEM_2026-12-18.md").read_text(
            encoding="utf-8"
        )
        held = set(st.document_rows(_view("REQUIREMENTS.md"))) - {"REQ-N02"}
        assert [i for i in register_ids(document) if i not in held] == ["REQ-N02"]

    def test_every_import_of_the_slice_is_connected(self) -> None:
        """Each of the forty listed imports is the source's and connected in DSM.md."""
        source = st.SourceGraph.read(ROOT / "src", ROOT)
        assert len(set(CORE_EDGES)) == 40
        # The tooling outside the boundary (benchmark.py, say) imports the
        # backend too; it has no part, so its imports are not connections.
        tooling = set(source.scripts) - set(CORE_PYTHON_MODULES)
        touching = {
            edge
            for edge in source.edges
            if set(edge) & set(CORE_PYTHON_MODULES) and edge[0] not in tooling
        }
        assert touching == set(CORE_EDGES)
        assert unconnected_edges(_view("DSM.md"), CORE_EDGES, source) == []

    def test_the_imports_comparison_can_fail(self) -> None:
        """The control: a listed import's row dropped from DSM.md's import table."""
        source = st.SourceGraph.read(ROOT / "src", ROOT)
        dsm = _view("DSM.md")
        row = next(
            line
            for line in dsm.splitlines()
            if line.startswith(
                "| `scripts/visualize.py` | `scripts/visual_frames.py` |"
            )
        )
        assert unconnected_edges(dsm.replace(row + "\n", ""), CORE_EDGES, source) == [
            "('scripts/visualize.py', 'scripts/visual_frames.py'): not in DSM.md's "
            "import table"
        ]


@pytest.mark.unit
@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="the script is run by bash on Linux (WSL2 and CI)",
)
class TestSetupScript:
    """``scripts/setup_sysml.sh`` against stand-ins, with nothing fetched."""

    def _run(
        self, tmp_path: Path, uid: str, lock: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        (bin_dir / "id").write_text(
            f"#!/usr/bin/env bash\necho {uid}\n", encoding="utf-8"
        )
        (bin_dir / "curl").write_text(
            '#!/usr/bin/env bash\necho "curl $*" >> "$STUB_LOG"\nexit 22\n',
            encoding="utf-8",
        )
        for stub in ("id", "curl"):
            (bin_dir / stub).chmod(0o755)
        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
        env["CFD_SYSML_ROOT"] = str(tmp_path / "root")
        env["STUB_LOG"] = str(tmp_path / "stub.log")
        if lock is not None:
            env["CFD_SYSML_LOCK"] = str(lock)
        return subprocess.run(
            ["bash", str(ROOT / "scripts" / "setup_sysml.sh")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_it_refuses_to_run_as_root(self, tmp_path: Path) -> None:
        """Exit 2 before anything is made or fetched."""
        result = self._run(tmp_path, "0")
        assert result.returncode == 2
        assert "refusing to run as root" in result.stderr
        assert not (tmp_path / "root").exists()
        assert not (tmp_path / "stub.log").exists()

    def test_a_missing_lock_stops_it(self, tmp_path: Path) -> None:
        """The control for the test above: as a user it gets further, and stops here."""
        result = self._run(tmp_path, "1000", lock=tmp_path / "absent.lock")
        assert result.returncode == 2
        assert "lock file" in result.stderr
        assert not (tmp_path / "stub.log").exists()

    def test_a_failed_fetch_installs_nothing(self, tmp_path: Path) -> None:
        """The pinned release is asked for, and a failed download leaves no binary."""
        result = self._run(tmp_path, "1000")
        assert result.returncode != 0
        log = (tmp_path / "stub.log").read_text(encoding="utf-8")
        assert (
            "micromamba-releases/releases/download/2.10.0-0/micromamba-linux-64" in log
        )
        assert not (tmp_path / "root" / "bin" / "micromamba").exists()


# ---------------------------------------------------------------------------
# Through the kernel
# ---------------------------------------------------------------------------


def _launcher() -> list[str] | None:
    """The command that runs the tool under the toolchain's environment, or None."""
    if sys.platform == "win32" or shutil.which("bash") is None:
        return None
    script = ROOT / "scripts" / "sysml_wsl.sh"
    probe = subprocess.run(
        ["bash", str(script), "--help"], capture_output=True, text=True, check=False
    )
    return ["bash", str(script)] if probe.returncode == 0 else None


LAUNCHER = _launcher()
REQUIRED = os.environ.get("CFD_REQUIRE_SYSML") == "1"


def _tool(
    repo_root: Path,
    model_dir: Path,
    *arguments: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    assert LAUNCHER is not None
    return subprocess.run(
        [
            *LAUNCHER,
            "--repo-root",
            str(repo_root),
            "--model-dir",
            str(model_dir),
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def _copy_model(target: Path) -> Path:
    """The committed model and its views in a scratch directory, with no cache."""
    shutil.copytree(MODEL_DIR, target, ignore=shutil.ignore_patterns(".cache"))
    return target


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (path.name, old)
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


SMALL_MODEL = """\
package Small {
    private import ScalarValues::*;
    private import ISQ::*;
    private import SI::*;
    private import MeasurementReferences::*;
    enum def DType { enum float64; }
    enum def Layout { enum rowMajorContiguous; enum columnMajor; }
    abstract item def FieldArray {
        attribute dims : Natural[1..*] ordered nonunique;
        attribute dtype : DType;
        attribute layout : Layout = Layout::rowMajorContiguous;
        attribute unit : MeasurementUnit;
    }
    item def Speed :> FieldArray {
        attribute nx : Natural;
        attribute :>> dims = nx;
        attribute :>> dtype = DType::float64;
        PLANT
    }
}
"""


@pytest.fixture(scope="class")
def validated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The committed model validated once in a scratch copy."""
    if LAUNCHER is None:
        pytest.skip("no environment")
    model_dir = _copy_model(tmp_path_factory.mktemp("model") / "System-model")
    result = _tool(ROOT, model_dir, "validate")
    assert result.returncode == 0, result.stderr[-2000:]
    assert "0 errors, 0 warnings" in result.stdout
    return model_dir


@pytest.mark.integration
class TestThroughTheKernel:
    """The tool as CI's job runs it, on the committed model and on plants."""

    @pytest.fixture(autouse=True)
    def _environment(self) -> None:
        if LAUNCHER is None:
            reason = (
                "the SysML toolchain's environment is not here (bash scripts/setup_sysml.sh, "
                "under Linux: WSL2 or CI)"
            )
            if REQUIRED:
                pytest.fail(f"CFD_REQUIRE_SYSML=1 and {reason}")
            pytest.skip(reason)

    def test_the_slice_validates_and_its_views_are_current(
        self, validated: Path
    ) -> None:
        """ADR-019 F.1 and the read-only gate, on the model as committed."""
        result = _tool(ROOT, validated, "views", "--check")
        assert result.returncode == 0, result.stderr[-2000:]
        assert (
            "Views and diagrams are current and the reconciliation passes."
            in result.stdout
        )

    def test_the_environments_kernel_setting_reads_the_local_address(self) -> None:
        """Preamble c: the setting read back from the environment, as setup leaves it."""
        result = _tool(ROOT, MODEL_DIR, "pin-address", "--check")
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"{st.API_BASE_PATH_KEY}={st.LOCAL_API_BASE_PATH}" in result.stdout

    def test_the_public_address_restored_in_the_environment_is_refused(
        self, tmp_path: Path
    ) -> None:
        """The plant: a kernelspec with the package's own address, found first."""
        found = _tool(ROOT, MODEL_DIR, "pin-address", "--check")
        installed = Path(found.stdout.split(":", 1)[0].strip())
        spec = json.loads(installed.read_text(encoding="utf-8"))
        spec["env"][st.API_BASE_PATH_KEY] = "http://sysml2.intercax.com:9000"
        planted = tmp_path / "kernels" / "sysml"
        planted.mkdir(parents=True)
        (planted / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
        result = _tool(
            ROOT,
            _copy_model(tmp_path / "System-model"),
            "validate",
            env={**os.environ, "JUPYTER_PATH": str(tmp_path)},
        )
        assert result.returncode == 3, result.stdout + result.stderr
        assert "run scripts/sysml_wsl.sh pin-address" in result.stderr

    def test_the_namespace_dropped_is_refused(self, tmp_path: Path) -> None:
        """The plant: the tool told it is in the namespace when it is not."""
        env = {
            key: value for key, value in os.environ.items() if key != st.NAMESPACE_ENV
        }
        env[st.NAMESPACE_MARK] = "1"
        result = _tool(
            ROOT, _copy_model(tmp_path / "System-model"), "validate", env=env
        )
        assert result.returncode == 3, result.stdout + result.stderr
        assert "is not in a loopback-only network namespace" in result.stderr

    def test_an_oversized_view_is_refused_and_no_diagram_written(
        self, tmp_path: Path
    ) -> None:
        """Preamble b's plant: a view's part typed by its definition draws every port.

        The view still holds to the system (the rule allows a part typed by the
        system part's own definition), so validation passes and the renderer
        alone cuts the drawing short.
        """
        model_dir = _copy_model(tmp_path / "System-model")
        _edit(
            model_dir / "07_views.sysml",
            "part solver_transport { port budgetOut : BudgetPort; }",
            "part solver_transport : CFD_Architecture::TransportSolver;",
        )
        shutil.rmtree(model_dir / "generated" / "diagrams")
        result = _tool(ROOT, model_dir, "viz")
        assert result.returncode == 3, result.stdout + result.stderr
        assert "view_run_file.svg (CFD_Views::RunFileView) is marked incomplete" in (
            result.stderr
        )
        assert not (model_dir / "generated" / "diagrams").exists()

    def test_the_facts_are_the_models(self, validated: Path) -> None:
        """What the export is read into: the slice's parts, requirements and links."""
        paths = st.Paths(repo_root=ROOT, model_dir=validated)
        facts = st.extract_facts(
            json.loads(paths.cache_ast.read_text(encoding="utf-8"))
        )
        modelled = sorted(p.usage for p in facts.parts if p.role == st.ROLE_MODELLED)
        assert modelled == [
            "boundary_concentration",
            "boundary_registry",
            "boundary_staggered",
            "boundary_vents",
            "config",
            "constants",
            "core_backend",
            "cpu_core",
            "decision_page",
            "decision_reference",
            "device_core",
            "device_lock",
            "forces",
            "io_manager",
            "march_records",
            "mesh",
            "momentum",
            "monitor",
            "multigrid",
            "page_data",
            "particles",
            "placement",
            "pressure",
            "quick_estimate",
            "release_batch",
            "release_batch_runner",
            "room_states",
            "run_scenario",
            "scalar_scheme",
            "scenarios",
            "site_data",
            "site_figures",
            "solver_staggered",
            "solver_transport",
            "staggered",
            "stopping",
            "time_integration",
            "turbulence",
            "visual_frames",
            "visualize",
        ]
        # Every part the architecture names is modelled since prompt 118, the
        # compiled core, its backend and the scripts since prompt 119.
        assert [p.usage for p in facts.parts if p.role == st.ROLE_EXTERNAL] == []
        # The page was planned in prompt 112 and built in prompt 113: no part
        # is planned. One case is pending: REQ-D08's, on a second room (Alex,
        # 2026-12-16, prompt 114); REQ-V04's was built with the flow slice
        # (prompt 117).
        assert [p.usage for p in facts.parts if p.role == st.ROLE_PLANNED] == []
        assert facts.part("decision_page").module == "site/decision_tools/decision.js"
        assert [(c.id, c.pending_on) for c in facts.cases if c.pending_on] == [
            ("VC-D08", "a second room (Phase 8, in 3D)"),
        ]
        # Its requirement is the one deferred (Alex, 2027-01-01; prompt 128).
        assert [
            (r.id, r.deferred_to)
            for r in facts.requirements
            if r.status == st.STATUS_DEFERRED or r.deferred_to
        ] == [
            (
                "REQ-D08",
                "Phase 8: comparing two rooms waits for a second room whose flow "
                "settles",
            )
        ]
        # The logical layer (prompt 115): eight functions, every part allocated
        # once, scalar_scheme twice since the flow slice (prompt 117: the
        # turbulence model shares it), scenarios twice since prompt 118 (its
        # events and its intervals) and the core's three parts three times
        # since prompt 119, and the kinds and satisfy links the export carries
        # are the table's, "the core" read as its two parts.
        assert len(facts.functions) == 8
        assert sorted(a.allocated for a in facts.allocations) == sorted(
            [f"sim.{p.usage}" for p in facts.parts]
            + ["sim.scalar_scheme", "sim.scenarios"]
            + [f"sim.{u}" for u in ("cpu_core", "device_core", "core_backend") * 2]
        )
        # The links are directed since prompt 116: sixteen dependencies, the
        # design's, and no undirected connection left.
        assert facts.function_connections == ()
        assert sorted(
            (link.name, link.receiver, link.provider, link.doc)
            for link in facts.function_links
        ) == sorted(foundation_links())
        rows, functions = classification(LOGICAL_LAYER.read_text(encoding="utf-8"))
        rows = with_audit_links(the_core_as_its_parts(rows))
        assert {f.usage for f in facts.functions} == functions
        register = {
            r.id: (r.kind, frozenset(s.split(".")[-1] for s in r.satisfied_by))
            for r in facts.requirements
            if not r.is_obligation
        }
        obligations = {
            r.id: (
                (r.derived_from + r.pending_parents)[0],
                frozenset(s.split(".")[-1] for s in r.satisfied_by),
            )
            for r in facts.requirements
            if r.is_obligation
        }
        assert classification_differences(rows, functions, register, obligations) == []
        page_case = next(c for c in facts.cases if c.id == "VC-D07")
        assert page_case.tests == (
            "tests/test_decision_page.py::TestParity",
            "tests/test_decision_page.py::TestNoNetwork",
        )
        register = [r.id for r in facts.requirements if not r.is_obligation]
        assert sorted(register) == sorted(SLICE_REQUIREMENTS + MODEL_ONLY_REQUIREMENTS)
        scheme = next(c for c in facts.connections if c.name == "schemeToTransport")
        assert (scheme.source_part, scheme.target_part) == (
            "scalar_scheme",
            "solver_transport",
        )
        faces = next(i for i in facts.items if i.name == "UFaceSpeed")
        assert (faces.dims, faces.dtype, faces.layout, faces.unit) == (
            "grid.ny, grid.nx + 1",
            "float64",
            "rowMajorContiguous",
            "m/s",
        )
        observed = next(
            p for p in facts.port_definitions if p.name == "ObservedFieldsPort"
        )
        assert [(f.item, f.read_only) for f in observed.flows] == [("ClassField", True)]
        t05 = facts.requirement("REQ-T05")
        assert (
            t05 is not None
            and "0.01%" in t05.statement
            and "2026-11-12" in t05.rationale
        )

    def test_every_model_element_the_ledger_names_exists(self, validated: Path) -> None:
        """ADR-019 G: a destination that is a model element is one the model holds."""
        paths = st.Paths(repo_root=ROOT, model_dir=validated)
        facts = st.extract_facts(
            json.loads(paths.cache_ast.read_text(encoding="utf-8"))
        )
        named = set(re.findall(r"`(CFD_\w+::[\w:]+)`", ledger_text()))
        assert len(named) > 100
        assert sorted(named - facts.qualified_names) == []
        # The control: a name the model does not hold is told apart.
        assert "CFD_Interfaces::Ionizer" not in facts.qualified_names

    def test_a_failed_named_test_fails_the_gate(
        self, validated: Path, tmp_path: Path
    ) -> None:
        """The plant of check 3, on the real model: its JUnit says a named test failed."""
        named = "tests.test_solver_transport.TestStableDt"
        passing = junit(
            tmp_path / "pass.xml",
            [
                (
                    named,
                    "test_it_scales_with_cfl_number_and_is_infinite_at_rest",
                    "passed",
                )
            ],
        )
        failing = junit(
            tmp_path / "fail.xml",
            [
                (
                    named,
                    "test_it_scales_with_cfl_number_and_is_infinite_at_rest",
                    "failed",
                )
            ],
        )
        result = _tool(ROOT, validated, "views", "--check", "--junit", str(failing))
        assert result.returncode == 1
        assert "case VC-N01: 1 failed" in result.stderr
        # The control: the same file with the test passed fails only on the
        # tests it leaves out, never on the one it reports.
        result = _tool(ROOT, validated, "views", "--check", "--junit", str(passing))
        assert "case VC-N01: 1 failed" not in result.stderr

    def test_an_element_removed_from_under_a_drawing_fails_the_gate(
        self, validated: Path
    ) -> None:
        """The plant of check 4, on the real model: a drawing of a part it never had."""
        drawings = validated / "drawings"
        drawings.mkdir()
        shown = [
            f"{st.SYSTEM_DEFINITION}::solver_transport",
            f"{st.SYSTEM_DEFINITION}::ionizer",
        ]
        try:
            (drawings / "march.svg").write_text(
                drawing(shown[:1], []), encoding="utf-8"
            )
            assert _tool(ROOT, validated, "views", "--check").returncode == 0
            (drawings / "march.svg").write_text(drawing(shown, []), encoding="utf-8")
            result = _tool(ROOT, validated, "views", "--check")
            assert result.returncode == 1
            assert (
                "march.svg shows CFD_Architecture::CleanRoomSimulation::ionizer"
                in result.stderr
            )
        finally:
            shutil.rmtree(drawings)

    def test_three_plants_in_the_model_are_each_found(self, tmp_path: Path) -> None:
        """Checks 1, 2 and 3, each on a defect planted in the model.

        One validation of one planted copy: an interface between two slice
        modules removed, a named test renamed in a case, and an obligation
        given a pending parent the model holds (prompt 119; until then the
        third plant was one word of a requirement's statement, which the
        register-text check against docs/SYSTEM.md found and which the
        archive's comparison in ``TestTheCommittedModel`` finds now). The copy
        still validates in the kernel, which is the point: only the
        reconciliation can see them.
        """
        model_dir = _copy_model(tmp_path / "System-model")
        for name in ("03_architecture.sysml", "07_views.sysml"):
            # The system's interface, and its copy in the view that draws it.
            _edit(
                model_dir / name,
                "        interface schemeToTransport : ScalarSchemeContract\n"
                "            connect scalar_scheme.scheme to solver_transport.schemeClient;\n",
                "",
            )
        _edit(
            model_dir / "06_verification.sysml",
            '"tests/test_solver_transport.py::TestArgumentChecks::test_a_step_above_stable_dt_raises"',
            '"tests/test_solver_transport.py::TestArgumentChecks::test_a_step_above_stable_dt_is_fine"',
        )
        _edit(
            model_dir / "05_requirements.sysml",
            '            source = "SYSTEM.md 4 time_integration.py (run; plan_interval; '
            'IntervalPlan); 3.2 time_integration.py";\n',
            '            source = "SYSTEM.md 4 time_integration.py (run; plan_interval; '
            'IntervalPlan); 3.2 time_integration.py";\n'
            '            pendingParent = "REQ-N01";\n',
        )
        result = _tool(ROOT, model_dir, "validate")
        assert result.returncode == 0, result.stderr[-2000:]
        result = _tool(ROOT, model_dir, "reconcile")
        assert result.returncode == 1
        report = result.stdout
        assert (
            "src/solver_transport.py imports src/scalar_scheme.py, and the model connects "
            "solver_transport and scalar_scheme by no interface or dependency" in report
        )
        assert (
            "case VC-N01: tests/test_solver_transport.py defines no "
            "TestArgumentChecks::test_a_step_above_stable_dt_is_fine" in report
        )
        assert (
            "OBL-N01-1 lists REQ-N01 as a pending parent, and the model defines it: "
            "derive from it instead" in report
        )
        assert "| 1 structure | **FAIL** | 1 |" in report
        assert "| 3 verification | **FAIL** | 1 |" in report
        assert "| 2 traceability | **FAIL** | 1 |" in report
        assert "register text" not in report

    def test_the_logical_layers_plants_are_each_found(self, tmp_path: Path) -> None:
        """Prompt 115's five rules, each on a defect planted in the real model.

        One validation of one planted copy: a capability's satisfy link moved
        to a physical part, a design constraint's to a function, one
        requirement's kind left out, one part's allocation removed, and one
        function's only part allocated elsewhere. The copy validates in the
        kernel; only the reconciliation sees them.
        """
        model_dir = _copy_model(tmp_path / "System-model")
        requirements = model_dir / "05_requirements.sysml"
        _edit(
            requirements,
            "satisfy requirement t02 : REQ_T02 by tool.carryTheParticles;",
            "satisfy requirement t02 : REQ_T02 by sim.particles;",
        )
        _edit(
            requirements,
            "satisfy requirement t06 : REQ_T06 by sim.solver_transport;",
            "satisfy requirement t06 : REQ_T06 by tool.carryTheParticles;",
        )
        _edit(
            requirements,
            "(docs/model_migration/logical_layer.md).\n         */\n"
            "        @ReqMeta { status = RequirementStatus::accepted; "
            "kind = RequirementKind::capability; }",
            "(docs/model_migration/logical_layer.md).\n         */\n"
            "        @ReqMeta { status = RequirementStatus::accepted; }",
        )
        logical = model_dir / "03_logical.sysml"
        _edit(
            logical,
            "    allocate CFD_Architecture::sim.scenarios to tool.defineTheRoom;\n",
            "",
        )
        _edit(
            logical,
            "    allocate CFD_Architecture::sim.scenarios to tool.runAScenario;\n",
            "",
        )
        _edit(
            logical,
            "allocate CFD_Architecture::sim.mesh to tool.representTheRoomOnAGrid;",
            "allocate CFD_Architecture::sim.mesh to tool.solveTheAirflow;",
        )
        _edit(
            logical,
            "allocate CFD_Architecture::sim.staggered to tool.representTheRoomOnAGrid;",
            "allocate CFD_Architecture::sim.staggered to tool.solveTheAirflow;",
        )
        result = _tool(ROOT, model_dir, "validate")
        assert result.returncode == 0, result.stderr[-2000:]
        result = _tool(ROOT, model_dir, "reconcile")
        assert result.returncode == 1
        report = result.stdout
        for phrase in (
            "REQ-T02 is a capability and is satisfied by the physical part particles",
            "REQ-T06 is a design constraint and is satisfied by the function "
            "carryTheParticles",
            "REQ-V04 has no kind",
            "part scenarios is allocated to no function of tool",
            "function representTheRoomOnAGrid has no part allocated to it and names "
            "no pending module",
        ):
            assert phrase in report, phrase
        assert "| 1 structure | **FAIL** | 2 |" in report
        assert "| 2 traceability | **FAIL** | 3 |" in report

    def test_the_foundations_plants_are_each_found(self, tmp_path: Path) -> None:
        """Prompt 116's new connection kinds and links, each on a plant in the real model.

        Two planted copies. In the first, an import the model no longer
        connects (the registry's coverage to the concentration boundary, taken
        out of the system and its view) and an undirected connection left
        among the functions: the copy validates in the kernel and only the
        reconciliation sees them. In the second, an interface whose item is
        removed (the layout port's two items): the model's own rules run at
        validation, so the validation itself refuses it, naming each of the
        port's four interfaces.
        """
        model_dir = _copy_model(tmp_path / "unconnected" / "System-model")
        for name in ("03_architecture.sysml", "07_views.sysml"):
            _edit(
                model_dir / name,
                "        interface coverageToBoundary : CoverageContract\n"
                "            connect boundary_registry.coverageOut to "
                "boundary_concentration.coverageIn;\n",
                "",
            )
        _edit(
            model_dir / "03_logical.sysml",
            "        dependency gridFromRoom from representTheRoomOnAGrid to defineTheRoom {",
            "        connect defineTheRoom to representTheRoomOnAGrid;\n"
            "        dependency gridFromRoom from representTheRoomOnAGrid to defineTheRoom {",
        )
        result = _tool(ROOT, model_dir, "validate")
        assert result.returncode == 0, result.stderr[-2000:]
        result = _tool(ROOT, model_dir, "reconcile")
        assert result.returncode == 1
        report = result.stdout
        for phrase in (
            "src/boundary_concentration.py imports src/boundary_registry.py, and the "
            "model connects boundary_concentration and boundary_registry by no "
            "interface or dependency",
            "the functions defineTheRoom and representTheRoomOnAGrid are connected "
            "with no direction",
        ):
            assert phrase in report, phrase
        assert "| 1 structure | **FAIL** | 2 |" in report
        assert "| model rules | PASS | 0 |" in report
        assert "| 2 traceability | PASS | 0 |" in report

        model_dir = _copy_model(tmp_path / "emptied" / "System-model")
        _edit(
            model_dir / "02_interfaces.sysml",
            "        out constant item layout : StaggeredLayout;\n"
            "        out constant item edgeCells : EdgeCellInputs[0..*];\n",
            "",
        )
        result = _tool(ROOT, model_dir, "validate")
        assert result.returncode == 3, result.stdout[-2000:]
        assert "the model breaks its own rules" in result.stderr
        # The foundation's four, since prompt 117 the flow slice's five, since
        # prompt 118 placement's and since prompt 119 the core's backend's.
        layout_interfaces = (
            "layoutToBoundary",
            "layoutToTransport",
            "layoutToMarch",
            "layoutToFlowSolver",
            "layoutToVelocityBoundary",
            "layoutToVents",
            "layoutToMomentum",
            "layoutToPressure",
            "layoutToTurbulence",
            "layoutToPlacement",
            "layoutToCoreBackend",
        )
        for interface_name in layout_interfaces:
            assert (
                f"interface {interface_name} carries no item (LayoutPort defines none)"
                in result.stderr
            ), interface_name
        assert result.stderr.count("carries no item") == len(layout_interfaces)

    @pytest.mark.parametrize(
        ("plant", "phrase"),
        [
            ("attribute :>> unit : SpeedUnit = SI::'m/s';", ""),
            (
                "attribute :>> unit : SpeedUnit = SI::kg;",
                "Bound features should have conforming types",
            ),
            (
                "attribute :>> unit : SpeedUnit = SI::'m/s';\n"
                "        attribute :>> layout = Layout::columnMajor;",
                "Cannot override a binding feature value",
            ),
            ("attribute :>> unit = USCustomaryUnits::ft;", "SI throughout"),
            (
                "attribute :>> unit : SpeedUnit = SI::'m/s';\n        attribute x : Missing;",
                "ERROR",
            ),
        ],
        ids=[
            "clean",
            "unit of another kind",
            "layout overridden",
            "unit outside SI",
            "error",
        ],
    )
    def test_a_field_item_that_breaks_a_cross_cutting_concern_fails_validation(
        self, tmp_path: Path, plant: str, phrase: str
    ) -> None:
        """ADR-019 B: SYSTEM.md 3.3 as constraints a field item cannot break.

        The kernel refuses an overridden layout and warns of a unit of the
        wrong kind, and a warning stops the validation as an error does; a
        unit outside SI is the tool's own rule. The first case is the control.
        """
        model_dir = tmp_path / "System-model"
        model_dir.mkdir()
        (model_dir / "00_small.sysml").write_text(
            SMALL_MODEL.replace("PLANT", plant),
            encoding="utf-8",
            newline="\n",
        )
        result = _tool(tmp_path, model_dir, "validate")
        if not phrase:
            assert result.returncode == 0, result.stderr[-2000:]
            return
        assert result.returncode == 3
        assert "validation failed" in result.stderr and phrase in result.stderr
        assert not (model_dir / ".cache" / "ast.json").exists()

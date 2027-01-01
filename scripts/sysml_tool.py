#!/usr/bin/env python3
"""Validate the SysML v2 system model, generate its views and check it against the code.

PROVENANCE. Ported from the mtb-suspension-twin repository
(C:/Users/tomat/Projects/mtb-suspension-twin on the machine of record), file
tools/sysml_tool.py, taken at commit 46096ef7127b1d1808a5fdba8f293a0064cd808e.
Carried across unchanged in what they do: the local-only scan of the model
files, the content hash of the model, the kernel driver (start, one cell per
file, errors and warnings both fatal, ``%export`` of each package merged by
element id, ``%viz`` to SVG), the cache keyed by the hash, the resolution of a
connection's ends by port conjugation and not by their order, the reading of
metadata, satisfy links and verification memberships out of the exported
syntax tree, the generated views with their hash header, and ``views --check``
as a read-only gate. What differs from the origin:

- The MATLAB reconciler (the scan of ``src/+pkg`` call sites, the layer ranks,
  the ``spikes/`` rule and the model's implementation status) is replaced by
  ADR-019 D's four checks: structure against the import graph that
  ``scripts/gen_system_map.py`` derives (its functions imported, not copied),
  traceability, verification, and the hand-drawn diagrams.
- A verification result is never read from the model. A case names tests, and
  whether they passed is read from a pytest JUnit XML file given on the
  command line (ADR-019 D.3). The origin's ``VerificationResult`` gate is gone.
- The model's facts are first lifted out of the syntax tree into plain records
  (``ModelFacts``), and every check and view works on those, so the checks are
  tested without a kernel.
- The model hash normalises line endings, so a Windows checkout and a Linux
  runner hash the same model; a diagram carries the hash it was drawn from,
  so a stale one fails ``views --check`` and not only a missing one.
- The kernel is started with its repository address set to the machine's own
  discard port, and the tool refuses to send it a file unless the running
  kernel's environment shows that address; every repository magic is refused
  by the scan, not ``%publish`` alone.
- The guideline and exception registers, the behaviour allocations and the
  stakeholder needs have no counterpart here and are dropped; the register
  view keeps the form of docs/SYSTEM.md section 2's rows. Since prompt 119
  that document is archived (docs/archive/SYSTEM_2026-12-18.md) and the tool
  reads it nowhere: the model is the register, and the decision records are
  the files of docs/ADR/ and docs/ECR/.
- The logical layer (prompt 115, ``CFD_Logical``): a capability is satisfied
  by functions of ``tool`` and a design constraint by parts of ``sim``, every
  requirement carries its kind, and every part is allocated to a function
  (``check_kinds``, ``check_allocation``); ``ALLOCATION.md`` and the functions'
  diagram are generated views. Since prompt 116 the functions' links are
  directed dependencies from the function that receives to the one that
  provides, each saying what flows, and an interface between two parts must
  carry an item (``check_interfaces_carry_items``).

When a defect is fixed in one copy, diff against that commit to decide whether
the fix transfers.

Run, under the toolchain's environment (``scripts/sysml.ps1`` on Windows,
``scripts/sysml_wsl.sh`` under WSL2 or in CI):

    sysml_tool.py validate             # compile every file, export the model
    sysml_tool.py viz                  # validate and render the diagrams
    sysml_tool.py views                # write the generated views
    sysml_tool.py views --check        # read-only: stale export, view or diagram,
                                       # or a failed reconciliation, exits 1
    sysml_tool.py reconcile --junit F  # the four checks, with F's test results
    sysml_tool.py all                  # validate, diagrams, views, reconcile
    sysml_tool.py query TOPIC          # parts, interfaces, items, reqs, cases, orphans

Invariants:

- Local and offline. A model file holding a repository magic or a URL stops
  the run before a kernel is started.
- Every generated view is a function of the exported model, the source tree
  and the tests' source, never of a test run, so a view is the same on every
  machine and ``views --check`` can compare it byte for byte. The decision
  index (``docs/ADR/INDEX.md``, prompt 119) is a function of the ADR and ECR
  files alone, and is compared the same way.
- ``views --check`` never starts the kernel and never writes.
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_system_map

REPO_ROOT = Path(__file__).resolve().parent.parent

SYSTEM_DEFINITION = "CFD_Architecture::CleanRoomSimulation"
# The logical layer (prompt 115; docs/model_migration/logical_layer.md): the
# system as its functions. A capability is satisfied by a function of its
# instance, a design constraint by a part of the system's; every part is
# allocated to a function.
LOGICAL_DEFINITION = "CFD_Logical::CleanRoomTool"
SYSTEM_INSTANCE = "sim"
LOGICAL_INSTANCE = "tool"
KIND_CAPABILITY = "capability"
KIND_DESIGN_CONSTRAINT = "designConstraint"
STATUS_ACCEPTED = "accepted"
STATUS_DEFERRED = "deferred"
INTERFACES_PACKAGE = "CFD_Interfaces"
VERIFICATION_PACKAGE = "CFD_Verification"
REQUIREMENT_PREFIX = "REQ-"
OBLIGATION_PREFIX = "OBL-"

# The repository magics of the Pilot kernel, each of which sends or fetches
# model text, and any URL. One list, so the scan and its test read the same.
FORBIDDEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"%(publish|load|repo|projects)\b", re.IGNORECASE),
        "a repository magic (%publish, %load, %repo, %projects)",
    ),
    (re.compile(r"https?://", re.IGNORECASE), "a URL"),
)

# The kernel's repository address. The kernelspec the package installs names a
# public server; nothing here uses the repository, and this makes that a
# property of the process and not of what the model files happen to hold.
API_BASE_PATH_KEY = "ISYSML_API_BASE_PATH"
LOCAL_API_BASE_PATH = "http://127.0.0.1:9"
# The kernel runs in a loopback-only network namespace (prompt 112, preamble c);
# the tool re-runs itself inside one and marks that it has with NAMESPACE_MARK.
# NAMESPACE_ENV reading "off" opts out, honoured only where CI_ENV reads "true"
# (GitHub Actions, whose hosted runner refuses the namespace) and announced on
# stderr on Linux; anywhere else it is refused (Alex, 2026-12-12, prompt 112d).
NAMESPACE_ENV = "CFD_SYSML_NETWORK_NAMESPACE"
NAMESPACE_MARK = "CFD_SYSML_IN_NAMESPACE"
CI_ENV = "GITHUB_ACTIONS"
NAMESPACE_OFF_NOTICE = (
    f"sysml_tool: {NAMESPACE_ENV}=off on GitHub Actions: the kernel runs without "
    "the loopback-only network namespace; the address guards still hold."
)

# The diagrams, one per view of one concern (prompt 112): the system's own
# definition drawn whole passes the renderer's limit of a thousand model
# elements, and the renderer then marks the drawing as incomplete. Each view is
# a part definition of CFD_Views whose parts show only the ports its concern
# uses; check_views holds each to the system's structure.
VIEWS_PACKAGE = "CFD_Views"
VIEWS: tuple[tuple[str, str], ...] = (
    ("view_inputs.svg", f"{VIEWS_PACKAGE}::InputsView"),
    ("view_march.svg", f"{VIEWS_PACKAGE}::MarchView"),
    ("view_step.svg", f"{VIEWS_PACKAGE}::StepView"),
    ("view_scheme.svg", f"{VIEWS_PACKAGE}::SchemeView"),
    ("view_records.svg", f"{VIEWS_PACKAGE}::RecordsView"),
    ("view_run_file.svg", f"{VIEWS_PACKAGE}::RunFileView"),
    ("view_decision.svg", f"{VIEWS_PACKAGE}::DecisionView"),
    ("view_decision_inputs.svg", f"{VIEWS_PACKAGE}::DecisionInputsView"),
    ("view_foundation.svg", f"{VIEWS_PACKAGE}::FoundationView"),
    ("view_outside_inputs.svg", f"{VIEWS_PACKAGE}::OutsideInputsView"),
    ("view_flow_config.svg", f"{VIEWS_PACKAGE}::FlowConfigView"),
    ("view_flow_grid.svg", f"{VIEWS_PACKAGE}::FlowGridView"),
    ("view_flow_layout.svg", f"{VIEWS_PACKAGE}::FlowLayoutView"),
    ("view_flow_conditions.svg", f"{VIEWS_PACKAGE}::FlowConditionsView"),
    ("view_flow_loop.svg", f"{VIEWS_PACKAGE}::FlowLoopView"),
    ("view_flow_state.svg", f"{VIEWS_PACKAGE}::FlowStateView"),
    ("view_flow_records.svg", f"{VIEWS_PACKAGE}::FlowRecordsView"),
    # Migration slice 4 (prompt 119): the compiled core and the product scripts.
    ("view_core.svg", f"{VIEWS_PACKAGE}::CoreView"),
    ("view_core_inputs.svg", f"{VIEWS_PACKAGE}::CoreInputsView"),
    ("view_scripts.svg", f"{VIEWS_PACKAGE}::ScriptsView"),
    ("view_script_inputs.svg", f"{VIEWS_PACKAGE}::ScriptInputsView"),
    ("view_page_data.svg", f"{VIEWS_PACKAGE}::PageDataView"),
    # Prompt 124: the script of the website's figures.
    ("view_site_figures.svg", f"{VIEWS_PACKAGE}::SiteFiguresView"),
    ("view_site_figures_inputs.svg", f"{VIEWS_PACKAGE}::SiteFiguresInputsView"),
    ("view_site_figures_record.svg", f"{VIEWS_PACKAGE}::SiteFiguresRecordView"),
    # Prompt 126: the script of the website's rooms.
    ("view_site_data.svg", f"{VIEWS_PACKAGE}::SiteDataView"),
    ("view_site_data_inputs.svg", f"{VIEWS_PACKAGE}::SiteDataInputsView"),
    ("view_site_data_record.svg", f"{VIEWS_PACKAGE}::SiteDataRecordView"),
    ("view_quick_estimate.svg", f"{VIEWS_PACKAGE}::QuickEstimateView"),
    ("view_quick_estimate_inputs.svg", f"{VIEWS_PACKAGE}::QuickEstimateInputsView"),
    ("view_room_states.svg", f"{VIEWS_PACKAGE}::RoomStatesView"),
    ("view_room_states_inputs.svg", f"{VIEWS_PACKAGE}::RoomStatesInputsView"),
)
# The functions and their links (prompt 115; directed since prompt 116): the
# logical layer's own definition, drawn whole. It holds eight parts with no
# ports and sixteen dependencies, far below the renderer's limit, so it needs
# no view of its own; like every drawing it is refused if the renderer marks
# it incomplete.
LOGICAL_VIEWS: tuple[tuple[str, str], ...] = (
    ("view_functions.svg", "CFD_Logical::CleanRoomTool"),
)
VIZ_SPECS: tuple[tuple[str, str], ...] = tuple(
    (
        filename,
        f"%viz --view=INTERCONNECTION --style=STDCOLOR --style=ORTHOLINE {view}",
    )
    for filename, view in VIEWS + LOGICAL_VIEWS
)
# The title the Pilot's PlantUML writer gives a drawing it stopped short of
# (SysML2PlantUMLText, MAX_VISITS 1000): "EXCEEDS THE LIMIT!!! ... the
# visualization result may be incomplete."
INCOMPLETE_MARK = "EXCEEDS THE LIMIT"

ROLE_MODELLED = "modelled"
# The browser pages' folder: a part's module may be one of its scripts
# (prompt 113: the decision page's arithmetic, site/decision_tools/decision.js).
PAGES_DIR = "site"
# Migration slice 4 (prompt 119): a part's module may also be a script of
# scripts/ (the scenario runner, the batch's runner, the page's data and the
# renderer) or a directory of core/ (the compiled core and its CUDA port, whose
# sources are verified module by module by the parity tests and not modelled
# one by one). The scripts' imports are read as src/'s are.
SCRIPTS_DIR = "scripts"
CORE_DIR = "core"
ROLE_EXTERNAL = "external"
# A part named before it is built (prompt 112: the decision page of prompt 113):
# it has no module yet, and names the prompt that builds it.
ROLE_PLANNED = "planned"
RUNS_ON_CI = "ci"
RUNS_ON_RECORD = "machineOfRecord"
RUNS_ON_REVIEW = "review"
METHOD_TEST = "Test"
KIND_INTERFACE = "interface"
KIND_DEPENDENCY = "dependency"

OBLIGATION_RE = re.compile(r"OBL-[A-Z]\d{2}(?:\.\d+)?-\d+")
VAL_RE = re.compile(r"VAL-\d{3}")
ADR_RE = re.compile(r"ADR-\d{3}")
ECR_RE = re.compile(r"ECR-\d{3}")
HARNESS_PREFIX = "benchmarks/results.jsonl#"
DRAWING_METADATA_ID = "sysml-elements"


class ToolError(Exception):
    """A structural problem the tool cannot work past: no model, a stale cache."""


@dataclass(frozen=True)
class Paths:
    """Where the model, the code and the records are, for one invocation.

    Parameters
    ----------
    repo_root : Path
        The checkout. ``src/``, ``tests/``, ``docs/`` and ``benchmarks/`` are
        read under it.
    model_dir : Path
        The directory of ``*.sysml`` files; its ``.cache/`` and ``generated/``
        hold the export and the views.
    """

    repo_root: Path = REPO_ROOT
    model_dir: Path = REPO_ROOT / "System-model"

    @property
    def cache_ast(self) -> Path:
        """The exported syntax tree, keyed by the model's hash."""
        return self.model_dir / ".cache" / "ast.json"

    @property
    def gen_dir(self) -> Path:
        """The generated views."""
        return self.model_dir / "generated"

    @property
    def diag_dir(self) -> Path:
        """The Pilot's diagrams."""
        return self.gen_dir / "diagrams"

    @property
    def drawings_dir(self) -> Path:
        """The hand-drawn diagrams check 4 reads."""
        return self.model_dir / "drawings"

    @property
    def source_root(self) -> Path:
        """The package the structure check reads."""
        return self.repo_root / "src"

    def relative(self, path: Path) -> str:
        """``path`` relative to the checkout, with forward slashes."""
        try:
            return path.resolve().relative_to(self.repo_root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()


# ---------------------------------------------------------------------------
# The model files: discovery, hash, local-only scan
# ---------------------------------------------------------------------------


def model_files(model_dir: Path) -> list[Path]:
    """The model's ``*.sysml`` files in name order, outside the cache and the views."""
    files = sorted(
        f
        for f in model_dir.rglob("*.sysml")
        if ".cache" not in f.parts and "generated" not in f.parts
    )
    if not files:
        raise ToolError(f"no .sysml files found in {model_dir}")
    return files


def compute_model_hash(files: Sequence[Path], base_dir: Path) -> str:
    """Sixteen hex digits of the SHA-256 over the files' names and contents.

    Line endings are normalised to LF first, so the hash is the model's and
    not the checkout's: Windows writes CRLF into the working tree and a Linux
    runner does not.
    """
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(base_dir).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def scan_local_only(files: Sequence[Path]) -> None:
    """Refuse a model file that holds a repository magic or a URL.

    Raises
    ------
    ToolError
        Naming the file and what it holds. Raised before any kernel starts.
    """
    for path in files:
        text = path.read_text(encoding="utf-8")
        for pattern, what in FORBIDDEN_PATTERNS:
            if pattern.search(text):
                raise ToolError(
                    f"LOCAL-ONLY RULE: {path.name} holds {what}. The model is validated "
                    "on this machine and nothing of it is sent anywhere (ADR-019 C)."
                )


def extract_package_names(files: Sequence[Path]) -> list[str]:
    """The top-level package each file declares, in file order."""
    packages: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        match = re.search(r"^\s*package\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.MULTILINE)
        if match is None:
            raise ToolError(f"{path.name}: no top-level `package` declaration")
        packages.append(match.group(1))
    return packages


# ---------------------------------------------------------------------------
# The kernel
# ---------------------------------------------------------------------------


def kernel_environment(pid: int) -> dict[str, str]:
    """The environment of a running process, read from ``/proc``."""
    raw = Path(f"/proc/{pid}/environ").read_bytes()
    pairs = (entry.split(b"=", 1) for entry in raw.split(b"\0") if b"=" in entry)
    return {key.decode(): value.decode(errors="replace") for key, value in pairs}


def network_interfaces(pid: int | str = "self") -> set[str]:
    """The network interfaces a process sees, from its namespace's ``/proc/<pid>/net/dev``.

    ``/proc/<pid>/net`` is the process's own network namespace's, unlike
    ``/sys/class/net``, which shows the namespace sysfs was mounted in.
    """
    lines = Path(f"/proc/{pid}/net/dev").read_text(encoding="utf-8").splitlines()
    return {line.split(":", 1)[0].strip() for line in lines[2:] if ":" in line}


def namespace_required() -> bool:
    """Whether the kernel must run in a loopback-only network namespace.

    It must unless ``NAMESPACE_ENV`` says ``off`` on GitHub Actions
    (``CI_ENV`` reads ``true``), whose hosted runner refuses an unprivileged
    user namespace; the address guards hold either way (Alex, 2026-12-12,
    prompt 112d).

    Raises
    ------
    ToolError
        Naming ``NAMESPACE_ENV``, when it says ``off`` anywhere but on GitHub
        Actions. ``start_kernel`` reads this through ``require_isolation``, so
        the refusal holds on every route to a kernel.
    """
    if os.environ.get(NAMESPACE_ENV, "").strip().lower() != "off":
        return True
    if os.environ.get(CI_ENV, "").strip().lower() == "true":
        return False
    raise ToolError(
        f"{NAMESPACE_ENV}=off is honoured only on GitHub Actions ({CI_ENV}=true), "
        "whose runner refuses an unprivileged user namespace; here the kernel runs "
        f"in a loopback-only network namespace. Unset {NAMESPACE_ENV}. Nothing was "
        "started."
    )


def namespace_command(arguments: Sequence[str]) -> list[str]:
    """This tool's command line again, inside a network namespace holding only loopback.

    ``tools/sysml/netwatch.py --no-network``'s method: ``unshare -r -n`` makes a
    user and a network namespace for the one process tree, with no root and no
    change to the machine's networking, and the namespace's loopback interface
    is brought up. The kernel and its client then share that loopback and
    nothing else.
    """
    script = 'ip link set lo up && exec "$@"'
    return [
        "unshare",
        "-r",
        "-n",
        "bash",
        "-c",
        script,
        "sysml_tool",
        sys.executable,
        str(Path(__file__).resolve()),
        *arguments,
    ]


def require_isolation(pid: int | str, who: str) -> None:
    """Refuse unless the process sees the loopback interface and nothing else.

    Raises
    ------
    ToolError
        Naming the interfaces seen, when the namespace is required and absent.
    """
    if not namespace_required():
        return
    seen = network_interfaces(pid)
    if seen != {"lo"}:
        raise ToolError(
            f"{who} is not in a loopback-only network namespace (it sees "
            f"{', '.join(sorted(seen)) or 'no interface'}); run the tool as "
            "scripts/sysml_wsl.sh runs it. Nothing was sent to a kernel."
        )


def start_kernel() -> tuple[Any, Any]:
    """Start the Pilot kernel with its repository address set to this machine.

    Three guards, each before any model text is sent: the environment's own
    kernel setting names the local discard address (``setup_sysml.sh``
    writes it, ``pin-address``), this process runs in a loopback-only
    network namespace unless the namespace is opted out on GitHub Actions
    (``namespace_required``; an opt-out anywhere else is refused), and the
    running kernel's environment shows the local address and, with the
    namespace, the kernel sees no interface but loopback.

    Returns
    -------
    tuple
        The kernel manager and a client with its channels started.

    Raises
    ------
    ToolError
        If the environment's setting is not the local address, the namespace
        is opted out off GitHub Actions, the namespace is required and absent,
        or the running kernel's environment does not
        show the local address: no model text is sent to a kernel that could
        publish it.
    """
    import jupyter_client

    manager = jupyter_client.KernelManager(kernel_name="sysml")
    installed = manager.kernel_spec.env.get(API_BASE_PATH_KEY)
    if installed != LOCAL_API_BASE_PATH:
        raise ToolError(
            f"the environment's kernel setting {API_BASE_PATH_KEY} reads "
            f"{installed!r}, not {LOCAL_API_BASE_PATH!r}; run "
            "scripts/sysml_wsl.sh pin-address. No kernel was started."
        )
    require_isolation("self", "this process")
    manager.kernel_spec.env[API_BASE_PATH_KEY] = LOCAL_API_BASE_PATH
    manager.start_kernel()
    try:
        pid = getattr(manager.provisioner, "pid", None)
        seen = kernel_environment(int(pid)).get(API_BASE_PATH_KEY) if pid else None
        if seen != LOCAL_API_BASE_PATH:
            raise ToolError(
                f"the kernel's {API_BASE_PATH_KEY} reads {seen!r}, not "
                f"{LOCAL_API_BASE_PATH!r}; nothing was sent to it."
            )
        require_isolation(int(pid), "the kernel")
        client = manager.client()
        client.start_channels()
        client.wait_for_ready(timeout=180)
    except BaseException:
        manager.shutdown_kernel(now=True)
        raise
    return manager, client


def pin_kernel_json(path: Path, check_only: bool) -> str | None:
    """Write the local address into a kernelspec's ``kernel.json`` and read it back.

    Parameters
    ----------
    path : Path
        The kernelspec's ``kernel.json``.
    check_only : bool
        Read it only.

    Returns
    -------
    str or None
        The value the file holds afterwards, None when it holds none.
    """
    if not check_only:
        document = json.loads(path.read_text(encoding="utf-8"))
        document.setdefault("env", {})[API_BASE_PATH_KEY] = LOCAL_API_BASE_PATH
        path.write_text(json.dumps(document, indent=4) + "\n", encoding="utf-8")
    environment = json.loads(path.read_text(encoding="utf-8")).get("env", {})
    return environment.get(API_BASE_PATH_KEY)


def pin_address(check_only: bool) -> int:
    """Pin the local address in the installed kernel setting, or check that it is.

    The Pilot's package installs its kernel with a public server's address in
    ``kernel.json``; a notebook, or any route that starts the kernel outside
    this tool, would carry it. This rewrites the value in the kernelspec that
    ``jupyter_client`` finds first (``pin_kernel_json``) and reads it back.

    Returns
    -------
    int
        0 when the setting reads the local address afterwards (or, with
        ``check_only``, already), 1 otherwise.
    """
    from jupyter_client.kernelspec import KernelSpecManager

    spec = KernelSpecManager().get_kernel_spec("sysml")
    path = Path(spec.resource_dir) / "kernel.json"
    seen = pin_kernel_json(path, check_only)
    print(f"{path}: {API_BASE_PATH_KEY}={seen}")
    return 0 if seen == LOCAL_API_BASE_PATH else 1


def exec_cell(client: Any, code: str, timeout: int = 180) -> list[tuple[str, Any]]:
    """Run one cell and collect what the kernel publishes until it is idle."""
    message_id = client.execute(code)
    outputs: list[tuple[str, Any]] = []
    while True:
        message = client.get_iopub_msg(timeout=timeout)
        if message["parent_header"].get("msg_id") != message_id:
            continue
        kind = message["msg_type"]
        content = message["content"]
        if kind == "stream":
            outputs.append(("stream", (content["name"], content["text"])))
        elif kind == "display_data":
            outputs.append(("display", content["data"]))
        elif kind == "execute_result":
            outputs.append(("result", content["data"]))
        elif kind == "error":
            outputs.append(("error", (content["ename"], content["evalue"])))
        elif kind == "status" and content["execution_state"] == "idle":
            break
    return outputs


def diagnostics(
    name: str, outputs: Iterable[tuple[str, Any]]
) -> tuple[list[str], list[str]]:
    """Sort a cell's outputs into errors and warnings, each prefixed by ``name``.

    Anything on the kernel's error stream is an error, as is a line holding
    ``ERROR:``; a line holding ``WARNING:`` is a warning. Both stop a
    validation: the slice validates with neither (ADR-019 F.1).
    """
    errors: list[str] = []
    warnings: list[str] = []
    for kind, data in outputs:
        if kind == "error":
            errors.append(f"{name}: {data[0]}: {data[1]}")
        elif kind == "stream":
            stream, text = data
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                if stream == "stderr" or "ERROR:" in line:
                    errors.append(f"{name}: {line}")
                elif "WARNING:" in line:
                    warnings.append(f"{name}: {line}")
        elif kind == "result":
            plain = data.get("text/plain", "")
            if "ERROR:" in plain:
                errors.append(f"{name}: {plain.strip()}")
    return errors, warnings


def incomplete_diagram(filename: str, svg: str) -> str | None:
    """Why a diagram is refused when the renderer marked it incomplete, else None.

    Parameters
    ----------
    filename : str
        The diagram's file, one of ``VIEWS``.
    svg : str
        Its text.

    Returns
    -------
    str or None
        A message naming the file and the view it draws, or None when the
        drawing carries no mark of being cut short.
    """
    if INCOMPLETE_MARK not in svg:
        return None
    view = dict(VIEWS + LOGICAL_VIEWS).get(filename, "an unlisted view")
    return (
        f"{filename} ({view}) is marked incomplete by the renderer "
        f"('{INCOMPLETE_MARK}'): split the view so it draws whole"
    )


def stamp_svg(svg: str, model_hash: str) -> str:
    """Append the model hash to a diagram as a comment, so a stale one can be told."""
    return svg.rstrip() + f"\n<!-- model hash {model_hash} -->\n"


def svg_model_hash(path: Path) -> str | None:
    """The model hash a diagram was drawn from, or None when it carries none."""
    match = re.search(
        r"<!-- model hash ([0-9a-f]{16}) -->\s*$", path.read_text(encoding="utf-8")
    )
    return match.group(1) if match else None


def render_diagrams(client: Any, model_hash: str) -> dict[str, str]:
    """Draw every view of ``VIZ_SPECS`` in a kernel that holds the model.

    Parameters
    ----------
    client : Any
        A client of the kernel the model files were run in.
    model_hash : str
        The model's hash, stamped on each diagram.

    Returns
    -------
    dict[str, str]
        File name to its stamped SVG, every view's, or nothing: a view the
        renderer cut short stops the whole set before any file is written.

    Raises
    ------
    ToolError
        When a view returns no SVG, or one the renderer marks incomplete
        (``incomplete_diagram``), naming the view.
    """
    diagrams: dict[str, str] = {}
    for filename, command in VIZ_SPECS:
        svg = None
        for kind, data in exec_cell(client, command, timeout=300):
            if kind in ("result", "display") and "image/svg+xml" in data:
                svg = data["image/svg+xml"]
                break
        if not svg:
            raise ToolError(f"{command} returned no SVG")
        refusal = incomplete_diagram(filename, svg)
        if refusal is not None:
            raise ToolError(f"no diagram written: {refusal}")
        diagrams[filename] = stamp_svg(svg, model_hash)
    return diagrams


def run_validate_and_export(paths: Paths, render_viz: bool = False) -> dict[str, Any]:
    """Compile every model file in the kernel, export the model and cache it.

    Parameters
    ----------
    paths : Paths
        Where the model is.
    render_viz : bool
        Also render ``VIZ_SPECS`` into the diagrams directory.

    Returns
    -------
    dict
        The cache's payload: the model hash, the packages, the files and
        every exported element by its id.

    Raises
    ------
    ToolError
        On any error or warning the kernel reports, an export that returns no
        tree, a diagram that returns no SVG, or a model rule broken.
    """
    files = model_files(paths.model_dir)
    scan_local_only(files)
    packages = extract_package_names(files)
    model_hash = compute_model_hash(files, paths.model_dir)

    manager, client = start_kernel()
    elements: dict[str, dict[str, Any]] = {}
    diagrams: dict[str, str] = {}
    try:
        errors: list[str] = []
        warnings: list[str] = []
        for path in files:
            found = diagnostics(
                path.name, exec_cell(client, path.read_text(encoding="utf-8"))
            )
            errors += found[0]
            warnings += found[1]
        if errors or warnings:
            lines = [f"  {line}" for line in errors + warnings]
            raise ToolError(
                f"validation failed: {len(errors)} error(s), {len(warnings)} warning(s)\n"
                + "\n".join(lines)
            )

        for package in packages:
            exported = False
            for kind, data in exec_cell(client, f"%export {package}", timeout=300):
                if kind == "result" and "text/html" in data:
                    match = re.search(r"base64,([A-Za-z0-9+/=]+)", data["text/html"])
                    if match:
                        tree = json.loads(
                            base64.b64decode(match.group(1)).decode("utf-8")
                        )
                        for entry in tree:
                            payload = entry.get("payload", {})
                            if "@id" in payload:
                                elements[payload["@id"]] = payload
                        exported = True
            if not exported:
                raise ToolError(f"%export {package} returned no syntax tree")

        if render_viz:
            diagrams = render_diagrams(client, model_hash)
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)

    payload = {
        "model_hash": model_hash,
        "packages": packages,
        "files": [f.relative_to(paths.model_dir).as_posix() for f in files],
        "elements": elements,
    }
    broken = check_model_rules(extract_facts(payload))
    if broken:
        raise ToolError(
            "validation failed: the model breaks its own rules\n"
            + "\n".join(f"  {finding.message}" for finding in broken)
        )

    paths.cache_ast.parent.mkdir(parents=True, exist_ok=True)
    paths.cache_ast.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    print(
        f"Validated {len(files)} files ({', '.join(packages)}): 0 errors, 0 warnings."
    )
    print(
        f"Exported {len(elements)} elements to {paths.relative(paths.cache_ast)} "
        f"(model hash {model_hash})."
    )
    if diagrams:
        paths.diag_dir.mkdir(parents=True, exist_ok=True)
        for filename, svg in diagrams.items():
            (paths.diag_dir / filename).write_text(svg, encoding="utf-8", newline="\n")
        print(f"Rendered {len(diagrams)} diagrams to {paths.relative(paths.diag_dir)}.")
    return payload


def load_ast(paths: Paths, auto_validate: bool = True) -> dict[str, Any]:
    """The exported model from the cache, or from the kernel when it is stale.

    Raises
    ------
    ToolError
        With ``auto_validate`` False, when the cache is absent or was exported
        from other model text: a read-only command never starts the kernel.
    """
    files = model_files(paths.model_dir)
    scan_local_only(files)
    current = compute_model_hash(files, paths.model_dir)
    if paths.cache_ast.exists():
        data = json.loads(paths.cache_ast.read_text(encoding="utf-8"))
        if data.get("model_hash") == current:
            return data
        if not auto_validate:
            raise ToolError(
                f"STALE EXPORT: the model's hash is {current}, the export's is "
                f"{data.get('model_hash')}. Run `validate` first."
            )
    elif not auto_validate:
        raise ToolError("NO EXPORT: run `validate` first.")
    return run_validate_and_export(paths, render_viz=False)


# ---------------------------------------------------------------------------
# The model's facts, lifted out of the exported syntax tree
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ItemFlow:
    """One item a port definition carries."""

    name: str
    direction: str
    item: str
    read_only: bool
    multiplicity: str = ""


@dataclass(frozen=True)
class PortFact:
    """One port of a part."""

    name: str
    definition: str
    conjugated: bool


@dataclass(frozen=True)
class PartFact:
    """One part of the system, tied to its module."""

    usage: str
    definition: str
    qualified_name: str
    module: str
    role: str
    doc: str
    ports: tuple[PortFact, ...]
    planned_in: str = ""


@dataclass(frozen=True)
class ConnectionFact:
    """An interface between two parts' ports, or a dependency between two parts."""

    name: str
    kind: str
    contract: str
    source_part: str
    source_port: str
    target_part: str
    target_port: str
    doc: str


@dataclass(frozen=True)
class ViewPartFact:
    """One part as a view draws it: the system part's name, its definition if typed, its ports."""

    usage: str
    definition: str
    ports: tuple[PortFact, ...]


@dataclass(frozen=True)
class ViewFact:
    """A view of one concern (``CFD_Views``): the parts and connections it draws."""

    name: str
    qualified_name: str
    parts: tuple[ViewPartFact, ...]
    connections: tuple[ConnectionFact, ...]


@dataclass(frozen=True)
class ConstraintFact:
    """A named constraint an item asserts."""

    name: str
    definition: str
    doc: str


@dataclass(frozen=True)
class MemberFact:
    """An attribute or a nested item of an item definition."""

    name: str
    type: str
    kind: str
    value: str
    doc: str
    multiplicity: str = ""


@dataclass(frozen=True)
class ItemFact:
    """One item definition: the data contract of something that crosses a boundary."""

    name: str
    qualified_name: str
    doc: str
    specializes: tuple[str, ...]
    is_abstract: bool
    dims: str
    dtype: str
    layout: str
    unit: str
    unit_package: str
    members: tuple[MemberFact, ...]
    constraints: tuple[ConstraintFact, ...]


@dataclass(frozen=True)
class PortDefinitionFact:
    """A port definition and the items it carries."""

    name: str
    doc: str
    flows: tuple[ItemFlow, ...]


@dataclass(frozen=True)
class InterfaceDefinitionFact:
    """An interface definition and its two ends."""

    name: str
    doc: str
    ends: tuple[str, ...]


@dataclass(frozen=True)
class RequirementFact:
    """A requirement of the register, or an obligation derived under one."""

    id: str
    name: str
    qualified_name: str
    statement: str
    status: str
    rationale: str
    verified_by_text: str
    source: str
    pending_parents: tuple[str, ...]
    decisions: tuple[str, ...]
    derived_from: tuple[str, ...]
    satisfied_by: tuple[str, ...]
    cases: tuple[str, ...]
    kind: str = ""
    deferred_to: str = ""

    @property
    def is_obligation(self) -> bool:
        """Whether this is an obligation and not a row of the register."""
        return self.id.startswith(OBLIGATION_PREFIX)


@dataclass(frozen=True)
class FunctionFact:
    """A logical function: a part of ``CFD_Logical::CleanRoomTool`` (prompt 115).

    ``pending_modules`` are the modules its definition names as allocated to it
    when their slice lands, read from a ``PendingModules`` annotation; a
    function that has no part allocated yet must name them.
    """

    usage: str
    definition: str
    qualified_name: str
    doc: str
    pending_modules: tuple[str, ...] = ()


@dataclass(frozen=True)
class FunctionLinkFact:
    """One link of the logical layer: what ``receiver`` takes from ``provider``.

    A dependency of ``LOGICAL_DEFINITION`` from the function that receives to
    the function that provides (prompt 116), its documentation saying what
    flows, so the functions read as data flow.
    """

    name: str
    receiver: str
    provider: str
    doc: str


@dataclass(frozen=True)
class AllocationFact:
    """One allocation: ``allocated`` (a feature chain, ``sim.config``) to ``function``.

    Each end as the dotted chain the model writes, so an end that is not a
    part of the system or not a function of the tool can be named.
    """

    allocated: str
    function: str


@dataclass(frozen=True)
class CaseFact:
    """A verification case: the tests it names, and where they run."""

    id: str
    name: str
    qualified_name: str
    doc: str
    method: str
    runs_on: str
    tests: tuple[str, ...]
    records: tuple[str, ...]
    verifies: tuple[str, ...]
    pending_on: str = ""


@dataclass(frozen=True)
class ModelFacts:
    """Everything the checks and the views read of the model."""

    model_hash: str
    files: tuple[str, ...]
    parts: tuple[PartFact, ...]
    connections: tuple[ConnectionFact, ...]
    items: tuple[ItemFact, ...]
    port_definitions: tuple[PortDefinitionFact, ...]
    interface_definitions: tuple[InterfaceDefinitionFact, ...]
    requirements: tuple[RequirementFact, ...]
    cases: tuple[CaseFact, ...]
    pending_modules: tuple[str, ...]
    qualified_names: frozenset[str]
    texts: tuple[str, ...] = field(default_factory=tuple)
    views: tuple[ViewFact, ...] = field(default_factory=tuple)
    functions: tuple[FunctionFact, ...] = field(default_factory=tuple)
    allocations: tuple[AllocationFact, ...] = field(default_factory=tuple)
    function_connections: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    function_links: tuple[FunctionLinkFact, ...] = field(default_factory=tuple)

    def part(self, usage: str) -> PartFact | None:
        """The part of that usage name, or None."""
        return next((p for p in self.parts if p.usage == usage), None)

    def requirement(self, identifier: str) -> RequirementFact | None:
        """The requirement or obligation of that identifier, or None."""
        return next((r for r in self.requirements if r.id == identifier), None)


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class SyntaxTree:
    """The exported syntax tree, with the readers the facts are built from.

    Parameters
    ----------
    payload : dict
        The cache's payload, as ``run_validate_and_export`` returns it.
    """

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.model_hash: str = payload["model_hash"]
        self.files: list[str] = list(payload["files"])
        self.by_id: dict[str, dict[str, Any]] = payload["elements"]

    # -- element access ----------------------------------------------------

    def get(self, ref: Any) -> dict[str, Any]:
        """The element a reference names, or an empty mapping."""
        if isinstance(ref, dict):
            return self.by_id.get(ref.get("@id", ""), {})
        if isinstance(ref, str):
            return self.by_id.get(ref, {})
        return {}

    def name(self, ref: Any) -> str:
        """An element's declared name, else its name, else its qualified name."""
        element = self.get(ref)
        return (
            element.get("declaredName")
            or element.get("name")
            or element.get("qualifiedName")
            or ""
        )

    @staticmethod
    def refs(value: Any) -> list[dict[str, Any]]:
        """A reference or a list of them, as a list."""
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return [value]
        return []

    def of_type(self, kind: str) -> list[dict[str, Any]]:
        """Every element of one metatype."""
        return [e for e in self.by_id.values() if e.get("@type") == kind]

    def first_type(self, element: Mapping[str, Any]) -> dict[str, Any]:
        """The first type of a usage."""
        types = self.refs(element.get("type"))
        return self.get(types[0]) if types else {}

    # -- documentation -----------------------------------------------------

    def documentation(self, element: Mapping[str, Any]) -> dict[str, str]:
        """An element's documentation bodies by name, the unnamed one under ``""``."""
        docs: dict[str, str] = {}
        for ref in self.refs(element.get("documentation")):
            doc = self.get(ref)
            body = doc.get("body")
            if body is not None:
                docs[doc.get("declaredName") or ""] = _one_line(body)
        return docs

    def doc(self, element: Mapping[str, Any]) -> str:
        """An element's unnamed documentation, on one line."""
        return self.documentation(element).get("", "")

    # -- expressions and values --------------------------------------------

    def render(self, ref: Any) -> str:
        """An expression as the text a reader would write for it.

        Covers what the model uses: literals, references to features and
        enumeration literals, feature chains, binary operators and sequences.
        """
        node = self.get(ref)
        kind = node.get("@type", "")
        if kind.startswith("Literal"):
            if kind == "LiteralInfinity":
                return "*"
            value = node.get("value", "")
            return str(value).lower() if isinstance(value, bool) else str(value)
        if kind == "FeatureReferenceExpression":
            referent = self.get(node.get("referent"))
            if referent.get("isLibraryElement") and referent.get("declaredShortName"):
                return str(referent["declaredShortName"])
            return self.name(referent)
        if kind == "FeatureChainExpression":
            arguments = self.refs(node.get("argument"))
            head = self.render(arguments[0]) if arguments else ""
            target = self.get(node.get("targetFeature"))
            chain = self.refs(target.get("chainingFeature"))
            tail = ".".join(self.name(c) for c in chain) if chain else self.name(target)
            return f"{head}.{tail}" if head else tail
        if kind == "OperatorExpression":
            operator = node.get("operator", "")
            arguments = [self.render(a) for a in self.refs(node.get("argument"))]
            if operator == ",":
                return ", ".join(arguments)
            if len(arguments) == 2:
                if operator in ("^", "**", "/"):
                    return f"{arguments[0]}{operator}{arguments[1]}"
                return f"{arguments[0]} {operator} {arguments[1]}"
            if len(arguments) == 1:
                return f"{operator}{arguments[0]}"
        return self.name(node)

    def sequence(self, ref: Any) -> list[str]:
        """A sequence expression's members, each rendered; a single value is one."""
        node = self.get(ref)
        if node.get("@type") == "OperatorExpression" and node.get("operator") == ",":
            members: list[str] = []
            for argument in self.refs(node.get("argument")):
                members += self.sequence(argument)
            return members
        if node.get("@type") == "NullExpression" or not node:
            return []
        return [self.render(node)]

    def multiplicity(self, feature: Mapping[str, Any]) -> str:
        """A feature's stated multiplicity as ``[0..1]``; empty when it states none."""
        ranges = self.get(feature.get("multiplicity"))
        if ranges.get("@type") != "MultiplicityRange":
            return ""
        upper = self.render(ranges.get("upperBound"))
        lower = (
            self.render(ranges.get("lowerBound")) if ranges.get("lowerBound") else ""
        )
        if not lower or lower == upper:
            return f"[{upper}]"
        return f"[{lower}..{upper}]"

    def value_node(self, feature: Mapping[str, Any]) -> dict[str, Any]:
        """The expression a feature is bound to, or an empty mapping."""
        for ref in self.refs(feature.get("ownedRelationship")):
            relationship = self.get(ref)
            if relationship.get("@type") == "FeatureValue":
                return self.get(relationship.get("value"))
        return {}

    def feature_key(self, feature: Mapping[str, Any]) -> str:
        """A feature's own name, or the name of the feature it redefines."""
        if feature.get("declaredName"):
            return str(feature["declaredName"])
        for ref in self.refs(feature.get("ownedRedefinition")):
            name = self.name(self.get(ref).get("redefinedFeature"))
            if name:
                return name
        return str(feature.get("name") or "")

    def metadata(
        self, element: Mapping[str, Any], definition: str
    ) -> dict[str, list[str]] | None:
        """The values of one metadata annotation on an element, each as a list.

        Returns None when the element carries no annotation of that
        definition, which a caller must not read as an annotation left empty.
        """
        seen: set[str] = set()
        for ref in self.refs(element.get("ownedMetadata")) + self.refs(
            element.get("ownedMember")
        ):
            identifier = ref.get("@id", "") if isinstance(ref, dict) else ""
            if not identifier or identifier in seen:
                continue
            seen.add(identifier)
            usage = self.get(ref)
            if usage.get("@type") != "MetadataUsage":
                continue
            if definition not in [self.name(t) for t in self.refs(usage.get("type"))]:
                continue
            values: dict[str, list[str]] = {}
            for feature_ref in self.refs(usage.get("ownedFeature")):
                feature = self.get(feature_ref)
                key = self.feature_key(feature)
                if key:
                    values[key] = self.sequence(self.value_node(feature))
            return values
        return None

    # -- structure ---------------------------------------------------------

    def system(self) -> dict[str, Any]:
        """The system's part definition."""
        for element in self.of_type("PartDefinition"):
            if element.get("qualifiedName") == SYSTEM_DEFINITION:
                return element
        return {}

    def _port_definition(self, port: Mapping[str, Any]) -> tuple[str, bool]:
        port_type = self.first_type(port)
        if port_type.get("@type") == "ConjugatedPortDefinition":
            return self.name(port_type.get("originalPortDefinition")), True
        return self.name(port_type), False

    def _ports(self, owner: Mapping[str, Any]) -> list[PortFact]:
        """The ports an element owns, each with its definition and direction."""
        ports = []
        for port_ref in self.refs(owner.get("ownedPort")):
            port = self.get(port_ref)
            port_definition, conjugated = self._port_definition(port)
            ports.append(
                PortFact(
                    name=port.get("declaredName", ""),
                    definition=port_definition,
                    conjugated=conjugated,
                )
            )
        return sorted(ports, key=lambda p: p.name)

    def _part_usages(
        self, owner: Mapping[str, Any]
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """An owner's part usages, each with its definition (empty when untyped)."""
        found = []
        for ref in self.refs(owner.get("ownedPart")):
            usage = self.get(ref)
            if usage.get("@type") != "PartUsage":
                continue
            definitions = [
                d
                for d in self.refs(usage.get("partDefinition"))
                or self.refs(usage.get("type"))
                if self.get(d) and not self.get(d).get("isLibraryElement")
            ]
            definition = self.get(definitions[0]) if definitions else {}
            found.append((usage, definition))
        return found

    def parts(self) -> list[PartFact]:
        """The system's parts, each with its module allocation and ports."""
        found: list[PartFact] = []
        for usage, definition in self._part_usages(self.system()):
            allocation = self.metadata(definition, "ModuleAllocation") or {}
            ports = self._ports(definition)
            found.append(
                PartFact(
                    usage=usage.get("declaredName", ""),
                    definition=definition.get("declaredName", ""),
                    qualified_name=usage.get("qualifiedName", ""),
                    module="".join(allocation.get("module", [])),
                    role="".join(allocation.get("role", [])),
                    doc=self.doc(definition),
                    ports=tuple(ports),
                    planned_in="".join(allocation.get("plannedIn", [])),
                )
            )
        return sorted(found, key=lambda p: p.usage)

    def views(self) -> list[ViewFact]:
        """The views of ``CFD_Views``: each part definition there, as it is drawn.

        A view's part that is typed shows its definition's ports; one that is
        not shows the ports it declares itself.
        """
        found: list[ViewFact] = []
        prefix = VIEWS_PACKAGE + "::"
        for definition in self.of_type("PartDefinition"):
            qualified = str(definition.get("qualifiedName", ""))
            if not qualified.startswith(prefix) or qualified.count("::") != 1:
                continue
            parts = [
                ViewPartFact(
                    usage=usage.get("declaredName", ""),
                    definition=typed.get("declaredName", ""),
                    ports=tuple(self._ports(typed if typed else usage)),
                )
                for usage, typed in self._part_usages(definition)
            ]
            found.append(
                ViewFact(
                    name=definition.get("declaredName", ""),
                    qualified_name=qualified,
                    parts=tuple(sorted(parts, key=lambda p: p.usage)),
                    connections=tuple(self._connections_under(qualified)),
                )
            )
        return sorted(found, key=lambda v: v.qualified_name)

    def _end_chain(self, end: Mapping[str, Any]) -> tuple[list[str], dict[str, Any]]:
        for key, target_key in (
            ("ownedReferenceSubsetting", "referencedFeature"),
            ("ownedSubsetting", "subsettedFeature"),
        ):
            for ref in self.refs(end.get(key)):
                target = self.get(self.get(ref).get(target_key))
                chain = self.refs(target.get("chainingFeature"))
                if chain:
                    return [self.name(c) for c in chain], self.get(chain[-1])
                name = self.name(target)
                if name:
                    return [name], target
        return [], {}

    def connections(self) -> list[ConnectionFact]:
        """The system's interfaces and dependencies between its parts.

        An interface's provider is the end whose port is not conjugated,
        whichever end was written first.
        """
        return self._connections_under(SYSTEM_DEFINITION)

    def _connections_under(self, owner: str) -> list[ConnectionFact]:
        """The interfaces and dependencies an owner's qualified name holds."""
        found: list[ConnectionFact] = []
        prefix = owner + "::"
        for usage in self.of_type("InterfaceUsage"):
            if not str(usage.get("qualifiedName", "")).startswith(prefix):
                continue
            ends = [
                self._end_chain(self.get(e))
                for e in self.refs(usage.get("connectorEnd"))
            ]
            if len(ends) == 2 and all(len(chain) >= 2 for chain, _ in ends):
                (first, first_port), (second, second_port) = ends
                first_conjugated = self._port_definition(first_port)[1]
                second_conjugated = self._port_definition(second_port)[1]
                if first_conjugated and not second_conjugated:
                    source, target = second, first
                else:
                    source, target = first, second
                endpoints = (source[0], source[1], target[0], target[1])
            else:
                endpoints = ("?", "?", "?", "?")
            found.append(
                ConnectionFact(
                    usage.get("declaredName", ""),
                    KIND_INTERFACE,
                    self.name(self.first_type(usage)),
                    *endpoints,
                    doc=self.doc(usage),
                )
            )
        for dependency in self.of_type("Dependency"):
            if not str(dependency.get("qualifiedName", "")).startswith(prefix):
                continue
            clients = [self.name(c) for c in self.refs(dependency.get("client"))]
            suppliers = [self.name(s) for s in self.refs(dependency.get("supplier"))]
            for client in clients:
                for supplier in suppliers:
                    found.append(
                        ConnectionFact(
                            dependency.get("declaredName", ""),
                            KIND_DEPENDENCY,
                            "",
                            supplier,
                            "",
                            client,
                            "",
                            doc=self.doc(dependency),
                        )
                    )
        return sorted(found, key=lambda c: (c.source_part, c.target_part, c.name))

    # -- the logical layer (prompt 115) -------------------------------------

    def _logical(self) -> dict[str, Any]:
        """The logical layer's part definition, or an empty mapping."""
        for element in self.of_type("PartDefinition"):
            if element.get("qualifiedName") == LOGICAL_DEFINITION:
                return element
        return {}

    def functions(self) -> list[FunctionFact]:
        """The functions: the parts of ``LOGICAL_DEFINITION``, each with its pending modules."""
        found: list[FunctionFact] = []
        for usage, definition in self._part_usages(self._logical()):
            pending = self.metadata(definition, "PendingModules") or {}
            found.append(
                FunctionFact(
                    usage=usage.get("declaredName", ""),
                    definition=definition.get("declaredName", ""),
                    qualified_name=usage.get("qualifiedName", ""),
                    doc=self.doc(definition),
                    pending_modules=tuple(sorted(pending.get("modules", []))),
                )
            )
        return sorted(found, key=lambda f: f.usage)

    def allocations(self) -> list[AllocationFact]:
        """Every allocation of the model, its two ends as the dotted chains written."""
        found: list[AllocationFact] = []
        for usage in self.of_type("AllocationUsage"):
            if usage.get("isLibraryElement"):
                continue
            ends = [
                ".".join(self._end_chain(self.get(e))[0])
                for e in self.refs(usage.get("connectorEnd"))
            ]
            if len(ends) == 2:
                found.append(AllocationFact(allocated=ends[0], function=ends[1]))
            else:
                found.append(AllocationFact(allocated="?", function="?"))
        return sorted(found, key=lambda a: (a.allocated, a.function))

    def function_connections(self) -> list[tuple[str, str]]:
        """The undirected connections between functions ``LOGICAL_DEFINITION`` holds.

        The links of prompt 115, replaced by directed dependencies in prompt
        116 (``function_links``); one left behind is a finding.
        """
        found: set[tuple[str, str]] = set()
        for usage in self.of_type("ConnectionUsage"):
            owner = self.get(usage.get("owningNamespace")).get("qualifiedName")
            if owner != LOGICAL_DEFINITION:
                continue
            ends = [
                ".".join(self._end_chain(self.get(e))[0])
                for e in self.refs(usage.get("connectorEnd"))
            ]
            if len(ends) == 2:
                found.add((ends[0], ends[1]))
        return sorted(found)

    def function_links(self) -> list[FunctionLinkFact]:
        """The dependencies ``LOGICAL_DEFINITION`` holds, each from receiver to provider."""
        found: list[FunctionLinkFact] = []
        prefix = LOGICAL_DEFINITION + "::"
        for dependency in self.of_type("Dependency"):
            if not str(dependency.get("qualifiedName", "")).startswith(prefix):
                continue
            clients = [self.name(c) for c in self.refs(dependency.get("client"))]
            suppliers = [self.name(s) for s in self.refs(dependency.get("supplier"))]
            for client in clients:
                for supplier in suppliers:
                    found.append(
                        FunctionLinkFact(
                            name=dependency.get("declaredName", ""),
                            receiver=client,
                            provider=supplier,
                            doc=self.doc(dependency),
                        )
                    )
        return sorted(found, key=lambda link: (link.receiver, link.provider, link.name))

    # -- items, ports and interfaces ---------------------------------------

    def _supertypes(self, definition: Mapping[str, Any]) -> list[dict[str, Any]]:
        supertypes = []
        for ref in self.refs(definition.get("ownedSubclassification")):
            supertype = self.get(self.get(ref).get("superclassifier"))
            if supertype:
                supertypes.append(supertype)
        return supertypes

    def _bound(
        self, definition: Mapping[str, Any], key: str, depth: int = 0
    ) -> dict[str, Any]:
        """The expression the nearest definition up the chain binds ``key`` to."""
        if depth > 16:
            return {}
        for ref in self.refs(definition.get("ownedFeature")):
            feature = self.get(ref)
            if self.feature_key(feature) == key:
                node = self.value_node(feature)
                if node:
                    return node
        for supertype in self._supertypes(definition):
            node = self._bound(supertype, key, depth + 1)
            if node:
                return node
        return {}

    def _referents(self, node: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Every feature an expression refers to."""
        if not node:
            return []
        if node.get("@type") == "FeatureReferenceExpression":
            return [self.get(node.get("referent"))]
        found: list[dict[str, Any]] = []
        for argument in self.refs(node.get("argument")):
            found += self._referents(self.get(argument))
        return found

    def items(self) -> list[ItemFact]:
        """The model's item definitions, whichever of its packages holds them.

        Not the interfaces package alone: the model's rules apply to every
        array item, and one defined elsewhere must not escape them.
        """
        found: list[ItemFact] = []
        for definition in self.of_type("ItemDefinition"):
            qualified = str(definition.get("qualifiedName", ""))
            if definition.get("isLibraryElement") or not qualified:
                continue
            members: list[MemberFact] = []
            constraints: list[ConstraintFact] = []
            for ref in self.refs(definition.get("ownedFeature")):
                feature = self.get(ref)
                kind = feature.get("@type", "")
                key = self.feature_key(feature)
                if kind in ("AssertConstraintUsage", "ConstraintUsage"):
                    constraints.append(
                        ConstraintFact(
                            name=key,
                            definition=self.name(self.first_type(feature)),
                            doc=self.doc(feature) or self.doc(self.first_type(feature)),
                        )
                    )
                elif kind in ("AttributeUsage", "ItemUsage", "ReferenceUsage"):
                    if key in ("dims", "dtype", "layout", "unit"):
                        continue
                    members.append(
                        MemberFact(
                            name=key,
                            type=self.name(self.first_type(feature)),
                            kind="item" if kind == "ItemUsage" else "attribute",
                            value=self.render(self.value_node(feature)),
                            doc=self.doc(feature),
                            multiplicity=self.multiplicity(feature),
                        )
                    )
            unit_node = self._bound(definition, "unit")
            packages = sorted(
                {
                    str(r.get("qualifiedName", "")).split("::", 1)[0]
                    for r in self._referents(unit_node)
                    if r.get("qualifiedName")
                }
            )
            found.append(
                ItemFact(
                    name=definition.get("declaredName", ""),
                    qualified_name=qualified,
                    doc=self.doc(definition),
                    specializes=tuple(
                        self.name(s) for s in self._supertypes(definition)
                    ),
                    is_abstract=bool(definition.get("isAbstract")),
                    dims=self.render(self._bound(definition, "dims")),
                    dtype=self.render(self._bound(definition, "dtype")),
                    layout=self.render(self._bound(definition, "layout")),
                    unit=self.render(unit_node),
                    unit_package=",".join(packages),
                    members=tuple(members),
                    constraints=tuple(constraints),
                )
            )
        return sorted(found, key=lambda i: i.name)

    def port_definitions(self) -> list[PortDefinitionFact]:
        """The port definitions of the interfaces package, with their items."""
        found: list[PortDefinitionFact] = []
        prefix = INTERFACES_PACKAGE + "::"
        for definition in self.of_type("PortDefinition"):
            if not str(definition.get("qualifiedName", "")).startswith(prefix):
                continue
            flows = []
            for ref in self.refs(definition.get("ownedFeature")):
                feature = self.get(ref)
                if feature.get("@type") not in (
                    "ItemUsage",
                    "AttributeUsage",
                    "ReferenceUsage",
                ):
                    continue
                flows.append(
                    ItemFlow(
                        name=feature.get("declaredName", ""),
                        direction=feature.get("direction") or "",
                        item=self.name(self.first_type(feature)),
                        read_only=bool(feature.get("isConstant")),
                        multiplicity=self.multiplicity(feature),
                    )
                )
            found.append(
                PortDefinitionFact(
                    name=definition.get("declaredName", ""),
                    doc=self.doc(definition),
                    flows=tuple(flows),
                )
            )
        return sorted(found, key=lambda p: p.name)

    def interface_definitions(self) -> list[InterfaceDefinitionFact]:
        """The interface definitions of the interfaces package."""
        found: list[InterfaceDefinitionFact] = []
        prefix = INTERFACES_PACKAGE + "::"
        for definition in self.of_type("InterfaceDefinition"):
            if not str(definition.get("qualifiedName", "")).startswith(prefix):
                continue
            ends = []
            for ref in self.refs(definition.get("interfaceEnd")) or self.refs(
                definition.get("ownedEndFeature")
            ):
                end = self.get(ref)
                port_definition, conjugated = self._port_definition(end)
                tilde = "~" if conjugated else ""
                ends.append(f"{end.get('declaredName', '')}: {tilde}{port_definition}")
            found.append(
                InterfaceDefinitionFact(
                    name=definition.get("declaredName", ""),
                    doc=self.doc(definition),
                    ends=tuple(ends),
                )
            )
        return sorted(found, key=lambda i: i.name)

    # -- requirements and verification -------------------------------------

    def requirements_and_cases(self) -> tuple[list[RequirementFact], list[CaseFact]]:
        """The register's requirements, the obligations and the verification cases."""
        definitions: dict[str, dict[str, Any]] = {}
        for element in self.of_type("RequirementDefinition"):
            identifier = element.get("reqId") or element.get("declaredShortName") or ""
            if identifier.startswith((REQUIREMENT_PREFIX, OBLIGATION_PREFIX)):
                docs = self.documentation(element)
                requirement = self.metadata(element, "ReqMeta") or {}
                obligation = self.metadata(element, "ObligationMeta") or {}
                definitions[element["@id"]] = {
                    "id": identifier,
                    "name": element.get("declaredName", ""),
                    "qualified_name": element.get("qualifiedName", ""),
                    "statement": docs.get("", ""),
                    "status": "".join(requirement.get("status", [])),
                    "kind": "".join(requirement.get("kind", [])),
                    "deferred_to": "".join(requirement.get("deferredTo", [])),
                    "rationale": docs.get("rationale", ""),
                    "verified_by_text": docs.get("verifiedBy", ""),
                    "source": " ".join(obligation.get("source", [])),
                    "pending_parents": tuple(obligation.get("pendingParent", [])),
                    "decisions": tuple(obligation.get("decision", [])),
                    "derived_from": [],
                    "satisfied_by": [],
                    "cases": [],
                }

        usage_ids: dict[str, str] = {}
        for element in self.by_id.values():
            kind = element.get("@type")
            if kind == "SatisfyRequirementUsage":
                definition = element.get("constraintDefinition") or {}
                identifier = (
                    definition.get("@id", "") if isinstance(definition, dict) else ""
                )
                if identifier in definitions:
                    usage_ids[element["@id"]] = definitions[identifier]["id"]
                    satisfier = self.get(element.get("satisfyingFeature"))
                    chain = [
                        self.name(c)
                        for c in self.refs(satisfier.get("chainingFeature"))
                    ]
                    target = ".".join(chain) if chain else self.name(satisfier)
                    if target and target not in definitions[identifier]["satisfied_by"]:
                        definitions[identifier]["satisfied_by"].append(target)
            elif kind == "RequirementUsage":
                definition = element.get("requirementDefinition") or {}
                identifier = (
                    definition.get("@id", "") if isinstance(definition, dict) else ""
                )
                if identifier in definitions:
                    usage_ids[element["@id"]] = definitions[identifier]["id"]

        by_identifier = {d["id"]: d for d in definitions.values()}
        cases: dict[str, dict[str, Any]] = {}
        prefix = VERIFICATION_PACKAGE + "::"
        for element in self.of_type("VerificationCaseDefinition"):
            if not str(element.get("qualifiedName", "")).startswith(prefix):
                continue
            meta = self.metadata(element, "VerifyMeta") or {}
            cases[element["@id"]] = {
                "id": element.get("declaredShortName")
                or element.get("declaredName", ""),
                "name": element.get("declaredName", ""),
                "qualified_name": element.get("qualifiedName", ""),
                "doc": self.doc(element),
                "method": "".join(meta.get("method", [])),
                "runs_on": "".join(meta.get("runsOn", [])),
                "tests": tuple(meta.get("tests", [])),
                "records": tuple(meta.get("records", [])),
                "verifies": [],
                "pending_on": "".join(meta.get("pendingOn", [])),
            }

        for membership in self.of_type("RequirementVerificationMembership"):
            verified = self.get(membership.get("verifiedRequirement"))
            identifier = ""
            for ref in self.refs(verified.get("ownedSubsetting")) + self.refs(
                verified.get("ownedReferenceSubsetting")
            ):
                subsetting = self.get(ref)
                target = subsetting.get("subsettedFeature") or subsetting.get(
                    "referencedFeature"
                )
                target_id = target.get("@id", "") if isinstance(target, dict) else ""
                if target_id in usage_ids:
                    identifier = usage_ids[target_id]
                    break
            if not identifier:
                definition = verified.get("requirementDefinition") or {}
                definition_id = (
                    definition.get("@id", "") if isinstance(definition, dict) else ""
                )
                if definition_id in definitions:
                    identifier = definitions[definition_id]["id"]
            objective = self.get(membership.get("owningRelatedElement"))
            case = cases.get(self.get(objective.get("owningType")).get("@id", ""))
            if case is None or identifier not in by_identifier:
                continue
            if identifier not in case["verifies"]:
                case["verifies"].append(identifier)
            if case["id"] not in by_identifier[identifier]["cases"]:
                by_identifier[identifier]["cases"].append(case["id"])

        for connection in self.of_type("ConnectionUsage"):
            originals: list[str] = []
            derived: list[str] = []
            for ref in self.refs(connection.get("connectorEnd")):
                end = self.get(ref)
                marks = [
                    self.name(self.first_type(self.get(m)))
                    for m in self.refs(end.get("ownedMetadata"))
                    + self.refs(end.get("ownedMember"))
                    if self.get(m).get("@type") == "MetadataUsage"
                ]
                identifier = ""
                for sub in self.refs(end.get("ownedReferenceSubsetting")):
                    target = self.get(sub).get("referencedFeature") or {}
                    target_id = (
                        target.get("@id", "") if isinstance(target, dict) else ""
                    )
                    if target_id in usage_ids:
                        identifier = usage_ids[target_id]
                        break
                if not identifier:
                    continue
                if any("Original" in mark for mark in marks):
                    originals.append(identifier)
                elif any("Derive" in mark for mark in marks):
                    derived.append(identifier)
            for original in originals:
                for child in derived:
                    if original not in by_identifier[child]["derived_from"]:
                        by_identifier[child]["derived_from"].append(original)

        requirements = [
            RequirementFact(
                **{
                    **d,
                    "derived_from": tuple(sorted(d["derived_from"])),
                    "satisfied_by": tuple(sorted(d["satisfied_by"])),
                    "cases": tuple(sorted(d["cases"])),
                }
            )
            for d in definitions.values()
        ]
        case_facts = [
            CaseFact(**{**c, "verifies": tuple(sorted(c["verifies"]))})
            for c in cases.values()
        ]
        return (
            sorted(requirements, key=lambda r: requirement_sort_key(r.id)),
            sorted(case_facts, key=lambda c: c.id),
        )

    def pending_modules(self) -> list[str]:
        """The modules the model names as not yet migrated (ADR-019 G)."""
        modules: list[str] = []
        for element in self.of_type("Package") + self.of_type("PartDefinition"):
            pending = self.metadata(element, "PendingModules")
            if pending:
                modules += pending.get("modules", [])
        return sorted(modules)

    def texts(self) -> list[str]:
        """Every documentation body and string literal of the model's own elements."""
        found: list[str] = []
        for element in self.by_id.values():
            if element.get("isLibraryElement"):
                continue
            if element.get("@type") == "Documentation" and element.get("body"):
                found.append(str(element["body"]))
            elif element.get("@type") == "LiteralString":
                found.append(str(element.get("value", "")))
        return found


def requirement_sort_key(identifier: str) -> tuple[int, str, int, int, int]:
    """Order requirements by subsystem and number, obligations after the register."""
    match = re.search(r"([A-Z])(\d{2})(?:\.(\d+))?(?:-(\d+))?$", identifier)
    if match is None:
        return (2, identifier, 0, 0, 0)
    letter, number, sub, ordinal = match.groups()
    return (
        1 if identifier.startswith(OBLIGATION_PREFIX) else 0,
        letter,
        int(number),
        int(sub or 0),
        int(ordinal or 0),
    )


def extract_facts(payload: Mapping[str, Any]) -> ModelFacts:
    """Lift the model's facts out of an exported syntax tree.

    Parameters
    ----------
    payload : Mapping
        The cache's payload.

    Returns
    -------
    ModelFacts
        The parts, connections, items, requirements and cases, each sorted, so
        every view rendered from them is deterministic.
    """
    tree = SyntaxTree(payload)
    requirements, cases = tree.requirements_and_cases()
    names = frozenset(
        str(e["qualifiedName"])
        for e in tree.by_id.values()
        if e.get("qualifiedName") and not e.get("isLibraryElement")
    )
    return ModelFacts(
        model_hash=tree.model_hash,
        files=tuple(tree.files),
        parts=tuple(tree.parts()),
        connections=tuple(tree.connections()),
        items=tuple(tree.items()),
        port_definitions=tuple(tree.port_definitions()),
        interface_definitions=tuple(tree.interface_definitions()),
        requirements=tuple(requirements),
        cases=tuple(cases),
        pending_modules=tuple(tree.pending_modules()),
        qualified_names=names,
        texts=tuple(tree.texts()),
        views=tuple(tree.views()),
        functions=tuple(tree.functions()),
        allocations=tuple(tree.allocations()),
        function_connections=tuple(tree.function_connections()),
        function_links=tuple(tree.function_links()),
    )


# ---------------------------------------------------------------------------
# The checks (ADR-019 D)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    """One thing a check found wrong."""

    check: str
    message: str


CHECK_RULES = "model rules"
CHECK_STRUCTURE = "1 structure"
CHECK_TRACEABILITY = "2 traceability"
CHECK_VERIFICATION = "3 verification"
CHECK_DRAWINGS = "4 drawings"
ALL_CHECKS = (
    CHECK_RULES,
    CHECK_STRUCTURE,
    CHECK_TRACEABILITY,
    CHECK_VERIFICATION,
    CHECK_DRAWINGS,
)


def check_model_rules(facts: ModelFacts) -> list[Finding]:
    """The cross-cutting rules the kernel does not enforce by itself.

    The layout rule (FieldArray, from SYSTEM.md 3.3) is a bound value on the
    base array item, which the kernel refuses to see overridden, and a dtype
    or unit of the wrong type is a kernel warning. What is left for the tool: every array item states its
    shape, dtype and unit, and its unit is built from the SI library alone.
    """
    findings: list[Finding] = []
    for item in facts.items:
        if item.is_abstract or not item.layout:
            continue
        for label, value in (
            ("shape", item.dims),
            ("dtype", item.dtype),
            ("unit", item.unit),
        ):
            if not value:
                findings.append(
                    Finding(CHECK_RULES, f"array item {item.name} states no {label}")
                )
        packages = {p for p in item.unit_package.split(",") if p}
        if packages - {"SI", "MeasurementReferences"}:
            findings.append(
                Finding(
                    CHECK_RULES,
                    f"array item {item.name} has the unit {item.unit}, built from "
                    f"{', '.join(sorted(packages))}: SI throughout (FieldArray::siUnits)",
                )
            )
    return findings + check_interfaces_carry_items(facts) + check_views(facts)


def check_interfaces_carry_items(facts: ModelFacts) -> list[Finding]:
    """Every interface between two parts carries at least one item (prompt 116).

    A connection is an interface when an item of the model flows across it,
    and a dependency, with a doc saying what the use is, when none does. An
    interface whose provider's port definition carries no item is a use
    modelled as a contract it does not have: its item was removed, or it was
    never there.
    """
    findings: list[Finding] = []
    flows = {p.name: p.flows for p in facts.port_definitions}
    for connection in facts.connections:
        if connection.kind != KIND_INTERFACE:
            continue
        provider = facts.part(connection.source_part)
        port = next(
            (
                p
                for p in (provider.ports if provider else ())
                if p.name == connection.source_port
            ),
            None,
        )
        if port is None or not flows.get(port.definition):
            carried = port.definition if port else "an unknown port"
            findings.append(
                Finding(
                    CHECK_RULES,
                    f"interface {connection.name} carries no item ({carried} defines "
                    "none): a connection no item flows across is a dependency",
                )
            )
    return findings


def check_views(facts: ModelFacts) -> list[Finding]:
    """Each view draws the system's own structure, and together they draw all of it.

    A view (``CFD_Views``) is a copy of part of the system, which the kernel
    cannot hold to the original: every part it shows is a part of the system
    under the same name (and, when typed, the same definition), every port it
    shows is that part's port with the same definition and direction, and
    every connection is the system's own, its name, kind, contract and ends.
    Every connection of the system is drawn by some view, and the views the
    model holds are the ones ``VIEWS`` draws, so none is left undrawn.
    """
    findings: list[Finding] = []
    if not facts.parts and not facts.views:
        # A model with no system has nothing to draw (a small model of a test).
        return findings
    listed = {view for _, view in VIEWS}
    held = {view.qualified_name for view in facts.views}
    for missing in sorted(listed - held):
        findings.append(
            Finding(CHECK_RULES, f"the view {missing} is drawn and not in the model")
        )
    for undrawn in sorted(held - listed):
        findings.append(
            Finding(
                CHECK_RULES,
                f"the view {undrawn} is in the model and drawn by no diagram",
            )
        )
    system_parts = {part.usage: part for part in facts.parts}
    system_connections = {(c.name, c.kind): c for c in facts.connections}
    drawn: set[tuple[str, str]] = set()
    for view in facts.views:
        for shown in view.parts:
            part = system_parts.get(shown.usage)
            if part is None:
                findings.append(
                    Finding(
                        CHECK_RULES,
                        f"view {view.name} shows the part {shown.usage}, which the "
                        "system does not hold",
                    )
                )
                continue
            if shown.definition and shown.definition != part.definition:
                findings.append(
                    Finding(
                        CHECK_RULES,
                        f"view {view.name} types {shown.usage} by {shown.definition}; "
                        f"the system's is {part.definition}",
                    )
                )
            ports = {port.name: port for port in part.ports}
            for port in shown.ports:
                if ports.get(port.name) != port:
                    findings.append(
                        Finding(
                            CHECK_RULES,
                            f"view {view.name} shows the port {shown.usage}.{port.name} "
                            f"({'~' if port.conjugated else ''}{port.definition}), which "
                            f"is not {part.definition}'s",
                        )
                    )
        for connection in view.connections:
            key = (connection.name, connection.kind)
            original = system_connections.get(key)
            if original is None or replace(original, doc="") != replace(
                connection, doc=""
            ):
                findings.append(
                    Finding(
                        CHECK_RULES,
                        f"view {view.name} draws the {connection.kind} "
                        f"{connection.name} ({connection.source_part}.{connection.source_port}"
                        f" to {connection.target_part}.{connection.target_port}), which is "
                        "not the system's",
                    )
                )
            else:
                drawn.add(key)
    for connection in facts.connections:
        if (connection.name, connection.kind) not in drawn:
            findings.append(
                Finding(
                    CHECK_RULES,
                    f"the system's {connection.kind} {connection.name} is drawn by "
                    "no view",
                )
            )
    return findings


@dataclass(frozen=True)
class SourceGraph:
    """The modules under ``src/`` and which imports which, from their text.

    ``pages`` are the browser scripts under ``site/`` (prompt 113: the
    decision page), which a part may name as its module; they import nothing
    of ``src/``, so they have no edges. ``scripts`` are the Python files of
    ``scripts/`` and ``directories`` the directories of ``core/``, each as a
    path from the repository's root with a closing slash (prompt 119): a part
    may name either as its module, and neither must have a part. ``edges``
    include each script's imports of ``src/`` and of another script, whether
    by its dotted name or, as a script that puts its own folder on the path
    does, by its bare name.
    """

    modules: tuple[str, ...]
    edges: frozenset[tuple[str, str]]
    pages: tuple[str, ...] = ()
    scripts: tuple[str, ...] = ()
    directories: tuple[str, ...] = ()

    @classmethod
    def read(cls, source_root: Path, repo_root: Path) -> SourceGraph:
        """Derive the graph with ``scripts/gen_system_map.py``'s own functions.

        Returns
        -------
        SourceGraph
            ``modules`` the non-empty files as ``src/name.py``, ``edges`` the
            pairs (importer, imported) among them.
        """
        described, _ = gen_system_map.discover_modules(source_root, repo_root)
        by_dotted = {m.dotted: m.rel_path for m in described}
        edges = {
            (by_dotted[importer], by_dotted[imported])
            for importer, targets in gen_system_map.internal_edges(described).items()
            for imported in targets
        }
        scripts = gen_system_map.analyse_files(
            sorted((repo_root / SCRIPTS_DIR).glob("*.py")), repo_root
        )
        script_names = {m.short: m.rel_path for m in scripts} | {
            m.dotted: m.rel_path for m in scripts
        }
        for script in scripts:
            for imported in script.imports:
                target = by_dotted.get(imported) or script_names.get(imported)
                if target is not None and target != script.rel_path:
                    edges.add((script.rel_path, target))
        pages = tuple(
            sorted(
                path.relative_to(repo_root).as_posix()
                for path in (repo_root / PAGES_DIR).rglob("*.js")
                if path.is_file()
            )
        )
        core = repo_root / CORE_DIR
        directories = tuple(
            sorted(
                path.relative_to(repo_root).as_posix() + "/"
                for path in [core, *core.rglob("*")]
                if path.is_dir()
            )
        )
        return cls(
            modules=tuple(sorted(by_dotted.values())),
            edges=frozenset(edges),
            pages=pages,
            scripts=tuple(sorted(m.rel_path for m in scripts)),
            directories=directories,
        )


def check_structure(facts: ModelFacts, source: SourceGraph) -> list[Finding]:
    """Check 1: every part has a module, every module a part, every import a connection.

    A module with no part passes only while the model lists it as pending. An
    import is checked when both modules have parts and at least one is
    modelled (an import between two external parts is outside the slice); it
    is connected by an interface between the two parts in either direction, or
    by a dependency from the importer's part to the imported one's.
    """
    findings: list[Finding] = []
    modules = set(source.modules)
    by_module: dict[str, PartFact] = {}
    for part in facts.parts:
        if part.role == ROLE_PLANNED:
            # Named before it is built: no module yet, and the prompt that
            # builds it said. Once built it is modelled or external.
            if not part.planned_in:
                findings.append(
                    Finding(
                        CHECK_STRUCTURE,
                        f"part {part.usage} is planned and names no prompt that builds it",
                    )
                )
            if part.module:
                findings.append(
                    Finding(
                        CHECK_STRUCTURE,
                        f"part {part.usage} is planned and names the module "
                        f"{part.module}: a part that is built is modelled or external",
                    )
                )
            continue
        if not part.module:
            findings.append(
                Finding(CHECK_STRUCTURE, f"part {part.usage} is allocated to no module")
            )
            continue
        if not part.doc.strip():
            # The components view renders the documentation as the part's
            # responsibility, which the annotations file held until prompt 119.
            findings.append(
                Finding(
                    CHECK_STRUCTURE,
                    f"part {part.usage} has no documentation: its responsibility "
                    "in the components view would be empty",
                )
            )
        if part.role not in (ROLE_MODELLED, ROLE_EXTERNAL):
            findings.append(
                Finding(
                    CHECK_STRUCTURE, f"part {part.usage} has the role {part.role!r}"
                )
            )
        if part.module not in (
            modules | set(source.pages) | set(source.scripts) | set(source.directories)
        ):
            findings.append(
                Finding(
                    CHECK_STRUCTURE,
                    f"part {part.usage} names the module {part.module}, which is not "
                    f"under src/, a script of {SCRIPTS_DIR}/, a directory of {CORE_DIR}/ "
                    f"or a script of the pages under {PAGES_DIR}/",
                )
            )
        if part.module in by_module:
            findings.append(
                Finding(
                    CHECK_STRUCTURE,
                    f"module {part.module} has two parts, {by_module[part.module].usage} "
                    f"and {part.usage}",
                )
            )
        by_module[part.module] = part

    pending = set(facts.pending_modules)
    for module in sorted(modules - set(by_module) - pending):
        findings.append(
            Finding(
                CHECK_STRUCTURE,
                f"module {module} has no part and is not listed as pending migration",
            )
        )
    for module in sorted(pending & set(by_module)):
        findings.append(
            Finding(
                CHECK_STRUCTURE, f"module {module} is listed as pending and has a part"
            )
        )
    for module in sorted(pending - modules):
        findings.append(
            Finding(CHECK_STRUCTURE, f"pending module {module} is not under src/")
        )

    linked: set[frozenset[str]] = set()
    depends: set[tuple[str, str]] = set()
    for connection in facts.connections:
        if connection.kind == KIND_INTERFACE:
            linked.add(frozenset((connection.source_part, connection.target_part)))
        else:
            depends.add((connection.target_part, connection.source_part))
    for importer, imported in sorted(source.edges):
        first, second = by_module.get(importer), by_module.get(imported)
        if first is None or second is None:
            continue
        if ROLE_MODELLED not in (first.role, second.role):
            continue
        if frozenset((first.usage, second.usage)) in linked:
            continue
        if (first.usage, second.usage) in depends:
            continue
        findings.append(
            Finding(
                CHECK_STRUCTURE,
                f"{importer} imports {imported}, and the model connects "
                f"{first.usage} and {second.usage} by no interface or dependency",
            )
        )
    return findings + check_allocation(facts)


def check_allocation(facts: ModelFacts) -> list[Finding]:
    """Every part of the system allocated to a function, every function given a part.

    The logical layer (prompt 115): an allocation is of a part of the
    system's instance (``sim``) to a function of the tool's (``tool``); every
    part is allocated to at least one function; and every function has at
    least one part allocated to it, or its definition names the pending
    modules that will be allocated to it when their slice lands.
    """
    findings: list[Finding] = []
    part_names = {part.usage for part in facts.parts}
    function_names = {function.usage for function in facts.functions}
    allocated: dict[str, set[str]] = defaultdict(set)
    given: dict[str, set[str]] = defaultdict(set)
    for allocation in facts.allocations:
        source = allocation.allocated.split(".")
        target = allocation.function.split(".")
        if not (
            len(source) == 2
            and source[0] == SYSTEM_INSTANCE
            and source[1] in part_names
            and len(target) == 2
            and target[0] == LOGICAL_INSTANCE
            and target[1] in function_names
        ):
            findings.append(
                Finding(
                    CHECK_STRUCTURE,
                    f"the allocation of {allocation.allocated} to {allocation.function} "
                    f"is not of a part of {SYSTEM_INSTANCE} to a function of "
                    f"{LOGICAL_INSTANCE}",
                )
            )
            continue
        allocated[source[1]].add(target[1])
        given[target[1]].add(source[1])
    for part in facts.parts:
        if not allocated[part.usage]:
            findings.append(
                Finding(
                    CHECK_STRUCTURE,
                    f"part {part.usage} is allocated to no function of {LOGICAL_INSTANCE}",
                )
            )
    for function in facts.functions:
        if not given[function.usage] and not function.pending_modules:
            findings.append(
                Finding(
                    CHECK_STRUCTURE,
                    f"function {function.usage} has no part allocated to it and "
                    "names no pending module",
                )
            )
    for first, second in facts.function_connections:
        findings.append(
            Finding(
                CHECK_STRUCTURE,
                f"the functions {first} and {second} are connected with no direction: "
                "a link is a dependency from the function that receives to the one "
                "that provides (prompt 116)",
            )
        )
    for link in facts.function_links:
        for end in (link.receiver, link.provider):
            if end not in function_names:
                findings.append(
                    Finding(
                        CHECK_STRUCTURE,
                        f"the link {link.name} names {end}, which is not a function of "
                        f"{LOGICAL_INSTANCE}",
                    )
                )
    return findings


def unconnected_imports(
    facts: ModelFacts, source: SourceGraph
) -> list[tuple[str, str]]:
    """Imports with a modelled part at one end and a pending module at the other.

    Not a failure: the pending module's slice has not landed. Listed in the
    dependency view so the boundary of the model is visible. A script with no
    part that imports a part's module is tooling outside the system's
    boundary (prompt 119), not a module waiting for a slice, and is not
    listed; a part's module that imports a script with no part is.
    """
    modelled = {p.module for p in facts.parts if p.role == ROLE_MODELLED}
    with_part = {p.module for p in facts.parts}
    return sorted(
        (importer, imported)
        for importer, imported in source.edges
        if (importer in modelled and imported not in with_part)
        or (
            imported in modelled
            and importer not in with_part
            and importer not in source.scripts
        )
    )


@dataclass(frozen=True)
class KnownIdentifiers:
    """The identifiers a model text may cite, read from the repository's records.

    A requirement is defined by the model alone since prompt 119, so none is
    read here.
    """

    validation: frozenset[str]
    decisions: frozenset[str]

    @classmethod
    def read(cls, paths: Paths) -> KnownIdentifiers:
        """Read the ADR and ECR files and the plan's validation tables."""
        decisions: set[str] = set()
        validation: set[str] = set()
        for folder, pattern in (("ADR", ADR_RE), ("ECR", ECR_RE)):
            directory = paths.repo_root / "docs" / folder
            if directory.is_dir():
                for path in directory.glob("*.md"):
                    match = pattern.match(path.name)
                    if match:
                        decisions.add(match.group(0))
        plan = paths.repo_root / "docs" / "PROJECT_PLAN.md"
        if plan.exists():
            validation |= set(
                re.findall(
                    r"^\|\s*(VAL-\d{3})\b",
                    plan.read_text(encoding="utf-8"),
                    re.MULTILINE,
                )
            )
        return cls(frozenset(validation), frozenset(decisions))


def check_deferred(facts: ModelFacts) -> list[Finding]:
    """A requirement is deferred if and only if it says to when, and then it waits whole.

    ``deferredTo`` is filled for a deferred requirement and for no other, and
    every case that verifies a deferred requirement is pending: one whose case
    has a test or a record to show is not waiting for a later phase (Alex,
    2027-01-01; prompt 128).
    """
    findings: list[Finding] = []
    cases = {c.id: c for c in facts.cases}
    for requirement in facts.requirements:
        deferred = requirement.status == STATUS_DEFERRED
        if deferred and not requirement.deferred_to.strip():
            findings.append(
                Finding(
                    CHECK_TRACEABILITY,
                    f"{requirement.id} is deferred and does not say to which phase",
                )
            )
        if requirement.deferred_to.strip() and not deferred:
            findings.append(
                Finding(
                    CHECK_TRACEABILITY,
                    f"{requirement.id} says what it is deferred to, and its status is "
                    f"{requirement.status or 'none'}",
                )
            )
        if not deferred:
            continue
        for case_id in requirement.cases:
            if case_id in cases and not cases[case_id].pending_on:
                findings.append(
                    Finding(
                        CHECK_TRACEABILITY,
                        f"{requirement.id} is deferred, and its case {case_id} is not "
                        "pending",
                    )
                )
    return findings


def check_traceability(facts: ModelFacts, known: KnownIdentifiers) -> list[Finding]:
    """Check 2: every requirement satisfied and verified, every cited identifier defined.

    A requirement identifier is defined by the model; a VAL identifier by a
    case of the model or a row of the plan's validation tables; an ADR or ECR
    by its file. An obligation needs a parent: a derivation from a
    requirement of the model, or the decision record it rests on where no
    requirement states it; a pending parent, which the migration allowed, is
    a finding since it landed (prompt 119). A test file the register's own "Verified By" text names
    must be named by one of the requirement's cases.
    """
    findings: list[Finding] = []
    part_names = {p.usage for p in facts.parts}
    function_names = {f.usage for f in facts.functions}
    model_ids = {r.id for r in facts.requirements}
    case_ids = {c.id for c in facts.cases}
    for requirement in facts.requirements:
        if not requirement.satisfied_by:
            findings.append(
                Finding(CHECK_TRACEABILITY, f"{requirement.id} is satisfied by no part")
            )
        for satisfier in requirement.satisfied_by:
            name = satisfier.split(".")[-1]
            if name not in part_names and name not in function_names:
                findings.append(
                    Finding(
                        CHECK_TRACEABILITY,
                        f"{requirement.id} is satisfied by {satisfier}, which is not a "
                        f"part of {SYSTEM_INSTANCE} or a function of {LOGICAL_INSTANCE}",
                    )
                )
        if not requirement.cases:
            findings.append(
                Finding(
                    CHECK_TRACEABILITY, f"{requirement.id} has no verification case"
                )
            )
        if requirement.is_obligation:
            if not (
                requirement.derived_from
                or requirement.pending_parents
                or requirement.decisions
            ):
                findings.append(
                    Finding(
                        CHECK_TRACEABILITY,
                        f"{requirement.id} is derived from no parent",
                    )
                )
            for decision in requirement.decisions:
                if decision not in known.decisions:
                    findings.append(
                        Finding(
                            CHECK_TRACEABILITY,
                            f"{requirement.id} rests on {decision}, which nothing defines",
                        )
                    )
            for parent in requirement.pending_parents:
                if parent in model_ids:
                    findings.append(
                        Finding(
                            CHECK_TRACEABILITY,
                            f"{requirement.id} lists {parent} as a pending parent, and the "
                            "model defines it: derive from it instead",
                        )
                    )
                else:
                    findings.append(
                        Finding(
                            CHECK_TRACEABILITY,
                            f"{requirement.id} cites the parent {parent}, which nothing defines",
                        )
                    )
        elif not requirement.status:
            findings.append(
                Finding(CHECK_TRACEABILITY, f"{requirement.id} has no status")
            )

        named = {
            t.split("::", 1)[0]
            for c in facts.cases
            if c.id in requirement.cases
            for t in c.tests
        }
        for path in sorted(
            set(re.findall(r"tests/test_\w+\.py", requirement.verified_by_text))
        ):
            if path not in named:
                findings.append(
                    Finding(
                        CHECK_TRACEABILITY,
                        f"{requirement.id}'s register text names {path}, and none of its "
                        "cases names a test in it",
                    )
                )

    findings += check_kinds(facts)
    findings += check_deferred(facts)

    for case in facts.cases:
        if not case.verifies:
            findings.append(
                Finding(CHECK_TRACEABILITY, f"case {case.id} verifies no requirement")
            )

    cited: dict[str, set[str]] = defaultdict(set)
    for text in facts.texts:
        for pattern, kind in (
            (gen_system_map.REQ_RE, "REQ"),
            (OBLIGATION_RE, "OBL"),
            (VAL_RE, "VAL"),
            (ADR_RE, "ADR"),
            (ECR_RE, "ECR"),
        ):
            for match in pattern.finditer(text):
                cited[kind].add(match.group(0))
    defined = {
        "REQ": model_ids,
        "OBL": model_ids,
        "VAL": case_ids | known.validation,
        "ADR": known.decisions,
        "ECR": known.decisions,
    }
    for kind in sorted(cited):
        for identifier in sorted(cited[kind] - defined[kind]):
            findings.append(
                Finding(
                    CHECK_TRACEABILITY, f"{identifier} is cited and nothing defines it"
                )
            )
    return findings


def obligation_kind(facts: ModelFacts, obligation: RequirementFact) -> str:
    """The kind an obligation inherits: its parents' in the model, or empty.

    Empty when no parent the model holds has a kind, as for an obligation
    whose parent is pending: the model cannot say its kind until the parent
    lands with it.
    """
    kinds = {
        parent.kind
        for parent in (facts.requirement(i) for i in obligation.derived_from)
        if parent is not None and parent.kind
    }
    return kinds.pop() if len(kinds) == 1 else ""


def check_kinds(facts: ModelFacts) -> list[Finding]:
    """Each requirement's kind, and the layer its satisfiers lie in (prompt 115).

    Every requirement of the register carries a kind. A capability is
    satisfied only by functions of the tool, a design constraint only by
    parts of the system. An obligation inherits its parent's kind and is held
    to it; one whose parent the model does not hold yet has no kind the model
    can read, and its satisfiers must at least lie in one layer. Obligations
    derived from parents of two kinds are a finding.
    """
    findings: list[Finding] = []
    part_names = {p.usage for p in facts.parts}
    function_names = {f.usage for f in facts.functions}

    def layer(satisfier: str) -> str:
        name = satisfier.split(".")[-1]
        if name in function_names:
            return KIND_CAPABILITY
        if name in part_names:
            return KIND_DESIGN_CONSTRAINT
        return ""

    for requirement in facts.requirements:
        if requirement.is_obligation:
            parents = {
                parent.kind
                for parent in (facts.requirement(i) for i in requirement.derived_from)
                if parent is not None and parent.kind
            }
            if len(parents) > 1:
                findings.append(
                    Finding(
                        CHECK_TRACEABILITY,
                        f"{requirement.id} derives from parents of two kinds",
                    )
                )
                continue
            kind = obligation_kind(facts, requirement)
        else:
            kind = requirement.kind
            if not kind:
                findings.append(
                    Finding(CHECK_TRACEABILITY, f"{requirement.id} has no kind")
                )
                continue
        layers = {layer(s) for s in requirement.satisfied_by} - {""}
        if not kind:
            if len(layers) > 1:
                findings.append(
                    Finding(
                        CHECK_TRACEABILITY,
                        f"{requirement.id} has no kind the model holds and is satisfied "
                        "by both functions and parts",
                    )
                )
            continue
        for satisfier in requirement.satisfied_by:
            found = layer(satisfier)
            if found == kind or not found:
                continue
            if kind == KIND_CAPABILITY:
                findings.append(
                    Finding(
                        CHECK_TRACEABILITY,
                        f"{requirement.id} is a capability and is satisfied by the "
                        f"physical part {satisfier}: a capability is satisfied only by "
                        f"functions of {LOGICAL_INSTANCE}",
                    )
                )
            else:
                findings.append(
                    Finding(
                        CHECK_TRACEABILITY,
                        f"{requirement.id} is a design constraint and is satisfied by "
                        f"the function {satisfier}: a design constraint is satisfied "
                        f"only by parts of {SYSTEM_INSTANCE}",
                    )
                )
    return findings


# -- tests in the source, and their results in a JUnit file -----------------


def test_names(path: Path) -> set[str]:
    """Every test node a test file defines, as ``Class::test`` or ``test``.

    Read from the file's text with ``ast``: the file is never imported. Class
    names are included by themselves, so a case may name a whole class.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()

    def visit(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("test"):
                    names.add(prefix + node.name)
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                names.add(prefix + node.name)
                visit(node.body, f"{prefix}{node.name}::")

    visit(tree.body, "")
    return names


def split_parameter(node: str) -> tuple[str, str]:
    """Split a named test's parameter id off: ``file::Class[trial]`` to the node and ``trial``.

    The id is empty when the name ends in no bracket.
    """
    if node.endswith("]") and "[" in node:
        base, _, rest = node.partition("[")
        return base, rest[:-1]
    return node, ""


def split_node(node: str) -> tuple[str, str]:
    """Split ``tests/file.py::Class::test`` into the file and the rest."""
    file, _, rest = node.partition("::")
    return file, rest


def missing_test(node: str, repo_root: Path) -> str | None:
    """Why a named test does not exist, or None when it does.

    ``node`` is a file, ``file::Class``, ``file::test`` or
    ``file::Class::test``, any of them with a parameter's id in brackets
    after it (prompt 120: ``file::Class[trial]``, every test under it run
    with that id). A file by itself must define at least one test.
    """
    node, _ = split_parameter(node)
    file, rest = split_node(node)
    path = repo_root / file
    if not file.startswith("tests/") or not file.endswith(".py"):
        return f"{node} is not a test under tests/"
    if not path.is_file():
        return f"{file} does not exist"
    names = test_names(path)
    if not rest:
        return None if names else f"{file} defines no test"
    if rest not in names:
        return f"{file} defines no {rest}"
    return None


@dataclass(frozen=True)
class TestResult:
    """One test case of a JUnit file."""

    __test__ = False  # not a pytest class, whatever its name

    node: str
    outcome: str


PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
# A skip whose reason is the platform (prompt 119): the test runs on another
# platform the suite runs on, as a Linux-only test does in CI's Linux job and
# not in a Windows run. Its reason opens with PLATFORM_SKIP_PREFIX. Read as not
# run here: not a pass, and not a failure of the case that names it.
NOT_RUN_HERE = "not run here"
PLATFORM_SKIP_PREFIX = "platform: "


def read_junit(path: Path) -> list[TestResult]:
    """Read a pytest JUnit XML file into test nodes and their outcomes.

    Returns
    -------
    list[TestResult]
        ``node`` is ``tests/file.py::Class::name`` with a parametrised name
        kept whole. A module skipped whole is one result whose node is the
        file. ``outcome`` is ``failed`` for a failure or an error,
        ``not run here`` for a skip whose reason (the ``message`` pytest
        writes) opens with ``PLATFORM_SKIP_PREFIX``, ``skipped`` for any
        other skip, else ``passed``.
    """
    results: list[TestResult] = []
    for case in ElementTree.parse(path).getroot().iter("testcase"):
        classname = case.get("classname") or ""
        name = case.get("name") or ""
        if not classname:
            node = name.replace(".", "/") + ".py"
        else:
            parts = classname.split(".")
            cut = next(
                (i + 1 for i, part in enumerate(parts) if part.startswith("test_")),
                len(parts),
            )
            node = "/".join(parts[:cut]) + ".py"
            for owner in parts[cut:]:
                node += f"::{owner}"
            node += f"::{name}"
        tags = {child.tag for child in case}
        skip = case.find("skipped")
        if tags & {"failure", "error"}:
            outcome = FAILED
        elif skip is not None and (skip.get("message") or "").startswith(
            PLATFORM_SKIP_PREFIX
        ):
            outcome = NOT_RUN_HERE
        elif skip is not None:
            outcome = SKIPPED
        else:
            outcome = PASSED
        results.append(TestResult(node, outcome))
    return results


def results_for(node: str, results: Sequence[TestResult]) -> list[TestResult]:
    """The results a named test covers: itself, its parameters, or all under it.

    A name with a parameter's id in brackets (``file::Class[trial]``) covers
    only the results run with that id (prompt 120): a result of the named
    test itself or of a test under it, whose id holds the label as whole
    parts, the parts joined by ``-`` (prompt 120b). A test that takes a
    parametrised fixture and is parametrised again runs under a joined id,
    ``[trial-budget]`` or ``[budget-trial]`` by the fixtures' scopes; both are
    covered, and ``[trials]`` or ``[product-trial_budget]`` are not. A label
    holding a ``-`` itself is a run of whole parts in its own order.
    """
    base, parameter = split_parameter(node)
    if parameter:
        label = parameter.split("-")
        width = len(label)

        def covered(result: TestResult) -> bool:
            owner, joined = split_parameter(result.node)
            if owner != base and not owner.startswith(base + "::"):
                return False
            parts = joined.split("-")
            return any(
                parts[i : i + width] == label for i in range(len(parts) - width + 1)
            )

        return [r for r in results if covered(r)]
    return [
        r
        for r in results
        if r.node == node
        or r.node.startswith(node + "::")
        or r.node.startswith(node + "[")
    ]


def merge_results(runs: Sequence[Sequence[TestResult]]) -> list[TestResult]:
    """The results of several test runs read as one, a test's outcome over every run.

    Prompt 120 (AUD-22): CI's test job and its core job each write a JUnit
    file, and a parity test skips in the first and runs in the second. A
    test is failed if it failed in any run, passed if it passed in any run
    and failed in none, not run here if it was skipped for its platform in a
    run and passed in none, and skipped otherwise. Tests keep the order of
    their first appearance.
    """
    outcomes: dict[str, set[str]] = {}
    for results in runs:
        for result in results:
            outcomes.setdefault(result.node, set()).add(result.outcome)
    merged = []
    for node, seen in outcomes.items():
        for outcome in (FAILED, PASSED, NOT_RUN_HERE, SKIPPED):
            if outcome in seen:
                merged.append(TestResult(node, outcome))
                break
    return merged


def check_verification(
    facts: ModelFacts, repo_root: Path, results: Sequence[TestResult] | None
) -> list[Finding]:
    """Check 3: every named test exists; with a JUnit file, each ran as its case says.

    A case of the method ``test`` names at least one test. A case that runs in
    CI needs every result of every named test passed, with at least one
    result each. A case run on the machine of record names a record that
    exists, and its tests need only be collected: present in the file,
    whatever their outcome short of a failure. A case settled at review is
    not a test and names the rule the reviewer applies. A case pending on the
    prompt that builds its part names no test and no record until that prompt
    gives them (prompt 113: the page's usability cases). A test skipped because
    of the platform is not run here (prompt 119): neither a pass nor a
    failure, so it settles nothing either way and ``not_run_here`` lists it;
    a skip for any other reason fails a CI case. A CI case none of whose
    tests ran in the runs read fails (prompt 120, AUD-22): a test skipped for
    its platform settles the case only where another CI platform's run is
    read too (``merge_results``) and it passed there. Without a JUnit file only
    existence is checked, which is all a generated view may depend on.
    """
    findings: list[Finding] = []
    harness_rows: set[str] | None = None
    for case in facts.cases:
        if case.pending_on and case.tests:
            findings.append(
                Finding(
                    CHECK_VERIFICATION,
                    f"case {case.id} is pending on {case.pending_on} and names tests: "
                    "a case whose tests exist is not pending",
                )
            )
        if case.method == METHOD_TEST and not case.tests and not case.pending_on:
            findings.append(
                Finding(CHECK_VERIFICATION, f"case {case.id} names no test")
            )
        if case.runs_on not in (RUNS_ON_CI, RUNS_ON_RECORD, RUNS_ON_REVIEW):
            findings.append(
                Finding(CHECK_VERIFICATION, f"case {case.id} runs on {case.runs_on!r}")
            )
        if (case.runs_on == RUNS_ON_REVIEW) != (case.method != METHOD_TEST):
            findings.append(
                Finding(
                    CHECK_VERIFICATION,
                    f"case {case.id} is a {case.method} that runs on {case.runs_on}: a test "
                    "runs in CI or on the machine of record, anything else is settled at review",
                )
            )
        if case.pending_on and case.records:
            findings.append(
                Finding(
                    CHECK_VERIFICATION,
                    f"case {case.id} is pending on {case.pending_on} and names records: "
                    "a case whose record exists is not pending",
                )
            )
        if case.runs_on != RUNS_ON_CI and not case.records and not case.pending_on:
            findings.append(
                Finding(
                    CHECK_VERIFICATION,
                    f"case {case.id} names no record: a case not settled by a CI test "
                    "names the report that holds its result",
                )
            )
        for record in case.records:
            if record.startswith(HARNESS_PREFIX):
                if harness_rows is None:
                    harness_rows = read_harness_rows(repo_root)
                if record[len(HARNESS_PREFIX) :] not in harness_rows:
                    findings.append(
                        Finding(
                            CHECK_VERIFICATION,
                            f"case {case.id} names the harness row {record}, which "
                            "benchmarks/results.jsonl does not hold",
                        )
                    )
            elif not (repo_root / record.split("#", 1)[0]).is_file():
                findings.append(
                    Finding(
                        CHECK_VERIFICATION,
                        f"case {case.id} names the record {record}, which does not exist",
                    )
                )
        ran = False
        named = False
        flagged = False
        for node in case.tests:
            reason = missing_test(node, repo_root)
            if reason is not None:
                findings.append(
                    Finding(CHECK_VERIFICATION, f"case {case.id}: {reason}")
                )
                continue
            if results is None:
                continue
            found = results_for(node, results)
            named = named or bool(found)
            ran = ran or any(r.outcome in (PASSED, FAILED) for r in found)
            if not found:
                findings.append(
                    Finding(
                        CHECK_VERIFICATION,
                        f"case {case.id}: {node} is not in the test run (not collected)",
                    )
                )
                continue
            failed = [r.node for r in found if r.outcome == FAILED]
            skipped = [r.node for r in found if r.outcome == SKIPPED]
            flagged = (
                flagged
                or bool(failed)
                or (bool(skipped) and case.runs_on == RUNS_ON_CI)
            )
            if failed:
                findings.append(
                    Finding(
                        CHECK_VERIFICATION,
                        f"case {case.id}: {len(failed)} failed, the first {failed[0]}",
                    )
                )
            elif skipped and case.runs_on == RUNS_ON_CI:
                findings.append(
                    Finding(
                        CHECK_VERIFICATION,
                        f"case {case.id}: {len(skipped)} did not run in this test run, the "
                        f"first {skipped[0]}; a test that does not run in CI is marked as "
                        "run on the machine of record, with its report",
                    )
                )
        if case.runs_on == RUNS_ON_CI and named and not ran and not flagged:
            findings.append(
                Finding(
                    CHECK_VERIFICATION,
                    f"case {case.id}: none of its tests ran in the runs read; a case "
                    "run in CI needs at least one of them run on a CI platform read "
                    "(a test skipped for its platform settles nothing)",
                )
            )
    return findings


def not_run_here(
    facts: ModelFacts, results: Sequence[TestResult]
) -> list[tuple[str, str]]:
    """The (case, test) pairs a run skipped because of its platform, in case order.

    Not a finding: the test runs on another platform the suite runs on. Listed
    so a run on one platform says what it did not settle.
    """
    found: list[tuple[str, str]] = []
    for case in facts.cases:
        for node in case.tests:
            for result in results_for(node, results):
                if result.outcome == NOT_RUN_HERE:
                    found.append((case.id, result.node))
    return found


def read_harness_rows(repo_root: Path) -> set[str]:
    """The case names of the rows ``benchmarks/results.jsonl`` holds."""
    path = repo_root / "benchmarks" / "results.jsonl"
    rows: set[str] = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.add(str(json.loads(line).get("case", "")))
    return rows


def read_drawing(path: Path) -> tuple[list[str], list[tuple[str, str]]] | None:
    """The model elements and connections a hand-drawn SVG says it shows.

    The drawing carries them as JSON in a ``<metadata id="sysml-elements">``
    element: ``{"elements": [qualified names], "connections": [[part, part]]}``.
    Returns None when the drawing carries no such list.
    """
    root = ElementTree.parse(path).getroot()
    for element in root.iter():
        if (
            element.tag.rsplit("}", 1)[-1] == "metadata"
            and element.get("id") == DRAWING_METADATA_ID
        ):
            data = json.loads(element.text or "{}")
            connections = [(str(a), str(b)) for a, b in data.get("connections", [])]
            return [str(e) for e in data.get("elements", [])], connections
    return None


def check_drawings(facts: ModelFacts, drawings_dir: Path) -> list[Finding]:
    """Check 4: every hand-drawn diagram shows only what the model still holds.

    Each SVG under the drawings directory lists the elements it shows by
    qualified name and the connections it draws as pairs of parts. A drawing
    with no list, a listed element the model does not hold, or a drawn
    connection the model does not have, in either direction, is a finding.
    """
    findings: list[Finding] = []
    if not drawings_dir.is_dir():
        return findings
    linked = {frozenset((c.source_part, c.target_part)) for c in facts.connections}
    for path in sorted(drawings_dir.glob("*.svg")):
        listed = read_drawing(path)
        if listed is None:
            findings.append(
                Finding(
                    CHECK_DRAWINGS,
                    f"{path.name} carries no list of the elements it shows",
                )
            )
            continue
        elements, connections = listed
        for element in elements:
            if element not in facts.qualified_names:
                findings.append(
                    Finding(
                        CHECK_DRAWINGS,
                        f"{path.name} shows {element}, which the model does not hold",
                    )
                )
        for first, second in connections:
            if frozenset((first, second)) not in linked:
                findings.append(
                    Finding(
                        CHECK_DRAWINGS,
                        f"{path.name} draws {first} connected to {second}, and the model "
                        "does not connect them",
                    )
                )
    return findings


def squeeze(text: str) -> str:
    """A text with every whitespace character removed."""
    return re.sub(r"\s+", "", text)


def register_row(requirement: RequirementFact) -> str:
    """A requirement as a row of the register: id, text, rationale, verified by."""
    return (
        f"| {requirement.id} | {requirement.statement} | {requirement.rationale} | "
        f"{requirement.verified_by_text} |"
    )


def document_rows(document_text: str) -> dict[str, str]:
    """The register's rows of a text in the register's form, by requirement identifier.

    A requirement's row is the first line that opens with its identifier as a
    table cell: a later table that lists the identifier again does not
    replace it.
    """
    rows: dict[str, str] = {}
    for line in document_text.splitlines():
        match = re.match(r"\|\s*(REQ-[A-Z]\d{2}(?:\.\d+)?)\s*\|", line)
        if match:
            rows.setdefault(match.group(1), line.strip())
    return rows


# The register's archived links of each module to the requirements it served
# (SYSTEM.md's component register, archived by prompt 119).
ARCHIVED_LINKS = Path("docs") / "archive" / "system_map_annotations_2026-12-18.toml"
# The archived links neither route reaches, each awaiting the strategy chat's
# decision (prompt 120, AUD-24: a capability whose function the part is not
# allocated to is model feedback, not an edit). An entry that a route reaches
# again is a finding, so the list cannot go stale.
AWAITING_MODEL_FEEDBACK: dict[tuple[str, str], str] = {
    ("src/config.py", "REQ-A02"): (
        "a capability watchTheSensors satisfies; config is allocated to "
        "defineTheRoom alone"
    ),
    ("src/config.py", "REQ-A03"): (
        "a capability watchTheSensors satisfies; config is allocated to "
        "defineTheRoom alone"
    ),
    ("src/placement.py", "REQ-A04"): (
        "a capability watchTheSensors satisfies; placement is allocated to "
        "supportDecisions alone"
    ),
}


def archived_links(repo_root: Path) -> list[tuple[str, str]]:
    """The (module, requirement) pairs of the archived register, in file order; empty without it."""
    path = repo_root / ARCHIVED_LINKS
    if not path.is_file():
        return []
    import tomllib

    document = tomllib.loads(path.read_text(encoding="utf-8"))
    return [
        (module, requirement)
        for module, entry in document.get("modules", {}).items()
        for requirement in entry.get("serves", [])
    ]


def link_route(facts: ModelFacts, module: str, requirement_id: str) -> str | None:
    """How the part holding ``module`` reaches a requirement, or None when it does not.

    A design constraint is reached when the part satisfies it; a capability
    when the part is allocated to a function that satisfies it. Either
    counts through an obligation derived from the requirement as through the
    requirement itself.
    """
    usages = {p.usage for p in facts.parts if p.module == module}
    functions = {
        a.function.split(".")[-1]
        for a in facts.allocations
        if a.allocated.split(".")[-1] in usages
    }
    for requirement in facts.requirements:
        if requirement.id != requirement_id and requirement_id not in (
            requirement.derived_from
        ):
            continue
        satisfiers = {s.split(".")[-1] for s in requirement.satisfied_by}
        if usages & satisfiers:
            return f"{requirement.id} satisfied by the part"
        if functions & satisfiers:
            return f"{requirement.id} satisfied by a function the part is allocated to"
    return None


def check_archived_links(facts: ModelFacts, repo_root: Path) -> list[Finding]:
    """Every archived module-requirement link reached by the model, or awaiting a decision.

    Prompt 120 (AUD-24): a link of the archived register whose module the
    model holds as a part must be reached by one route of ``link_route``,
    unless ``AWAITING_MODEL_FEEDBACK`` names it; a named link that is reached
    is a finding too, so the list is kept current.
    """
    findings: list[Finding] = []
    modules = {p.module for p in facts.parts}
    for module, requirement in archived_links(repo_root):
        if module not in modules:
            continue
        route = link_route(facts, module, requirement)
        awaiting = (module, requirement) in AWAITING_MODEL_FEEDBACK
        if route is None and not awaiting:
            findings.append(
                Finding(
                    CHECK_TRACEABILITY,
                    f"{module} served {requirement} in the archived register, and "
                    "neither a satisfy link of its part nor an allocation of it to a "
                    "function that satisfies it reaches it",
                )
            )
        elif route is not None and awaiting:
            findings.append(
                Finding(
                    CHECK_TRACEABILITY,
                    f"{module} reaches {requirement} ({route}): remove it from "
                    "AWAITING_MODEL_FEEDBACK",
                )
            )
    return findings


def reconcile(
    facts: ModelFacts, paths: Paths, results: Sequence[TestResult] | None = None
) -> list[Finding]:
    """Run every check against the repository and, when given, a test run."""
    source = SourceGraph.read(paths.source_root, paths.repo_root)
    return (
        check_model_rules(facts)
        + check_structure(facts, source)
        + check_traceability(facts, KnownIdentifiers.read(paths))
        + check_archived_links(facts, paths.repo_root)
        + check_verification(facts, paths.repo_root, results)
        + check_drawings(facts, paths.drawings_dir)
    )


# ---------------------------------------------------------------------------
# The generated views
# ---------------------------------------------------------------------------


def _cell(text: str) -> str:
    return text.replace("|", r"\|")


def generated_header(title: str, facts: ModelFacts) -> str:
    """The header every generated view opens with: its source and the model hash."""
    return (
        f"<!-- GENERATED from System-model/*.sysml (model hash {facts.model_hash}). "
        "Do not edit by hand. -->\n"
        f"# {title}\n\n"
        f"- Model: `System-model/` ({', '.join(facts.files)})\n"
        f"- Model hash: `{facts.model_hash}`\n"
        "- Regenerate: `scripts/sysml.ps1 all` (Windows) or "
        "`bash scripts/sysml_wsl.sh all` (WSL2)\n\n"
    )


def deferred_section(facts: ModelFacts) -> list[str]:
    """The deferred requirements, each with the phase it waits for and why."""
    deferred = [r for r in facts.requirements if r.status == STATUS_DEFERRED]
    lines = [
        "\n## Requirements deferred\n\n"
        "An approved requirement that waits for a later phase, with the reason. "
        "Every case that verifies it is pending.\n\n"
    ]
    if not deferred:
        return [*lines, "None.\n"]
    lines.append("| Requirement | Status | Deferred to | Cases |\n|---|---|---|---|\n")
    lines += [
        f"| {r.id} | {r.status} | {_cell(r.deferred_to) or '**none**'} | "
        f"{', '.join(r.cases) or '**none**'} |\n"
        for r in deferred
    ]
    return lines


def render_requirements(facts: ModelFacts) -> str:
    """The requirements register: the rows, then status and the obligations."""
    lines = [generated_header("Requirements register", facts)]
    register = [r for r in facts.requirements if not r.is_obligation]
    obligations = [r for r in facts.requirements if r.is_obligation]
    lines.append(
        "The rows below are the model's requirements in the form of docs/SYSTEM.md "
        "section 2, which the model replaced (archived as "
        "docs/archive/SYSTEM_2026-12-18.md): the statement, the rationale with its "
        "dated history, and the register's own account of what verifies it.\n\n"
    )
    lines.append("| ID | Requirement | Rationale | Verified By |\n")
    lines.append("|----|-------------|-----------|-------------|\n")
    for requirement in register:
        lines.append(register_row(requirement) + "\n")
    lines.append("\n## Status and links\n\n")
    lines.append(
        "| ID | Status | Kind | Satisfied by | Verification cases | Obligations |\n"
    )
    lines.append("|---|---|---|---|---|---|\n")
    for requirement in register:
        children = [o.id for o in obligations if requirement.id in o.derived_from]
        lines.append(
            f"| {requirement.id} | {requirement.status} | {requirement.kind or '**none**'} | "
            f"{', '.join(requirement.satisfied_by) or '**none**'} | "
            f"{', '.join(requirement.cases) or '**none**'} | {', '.join(children) or '-'} |\n"
        )
    lines += deferred_section(facts)
    lines.append("\n## Obligations\n\n")
    lines.append(
        "What a part takes on at a boundary, each derived from its parent requirement "
        "and each with a verification case. A parent marked decision is a decision "
        "record, where no requirement of the register states the obligation; one "
        "marked pending, a requirement the model did not yet hold, is a finding "
        "since the migration ended.\n\n"
    )
    lines.append(
        "| ID | Obligation | Parent | From | Satisfied by | Verification cases |\n"
    )
    lines.append("|---|---|---|---|---|---|\n")
    for obligation in obligations:
        parents = (
            list(obligation.derived_from)
            + [f"{p} (pending)" for p in obligation.pending_parents]
            + [f"{d} (decision)" for d in obligation.decisions]
        )
        lines.append(
            f"| {obligation.id} | {_cell(obligation.statement)} | "
            f"{', '.join(parents) or '**none**'} | {_cell(obligation.source)} | "
            f"{', '.join(obligation.satisfied_by) or '**none**'} | "
            f"{', '.join(obligation.cases) or '**none**'} |\n"
        )
    return "".join(lines)


def render_traceability(facts: ModelFacts) -> str:
    """The traceability matrix: requirement, part, case, tests, where the result is read."""
    lines = [generated_header("Traceability matrix", facts)]
    lines.append(
        "A result is never written here or in the model (ADR-019 D.3). A case that "
        "runs in CI is settled by the test run's own JUnit XML, which "
        "`sysml_tool.py reconcile --junit FILE` reads; a case run on the machine of "
        "record names the report that holds its result.\n\n"
    )
    lines.append(
        "| Requirement | Satisfied by | Case | Method | Runs on | Pending on | Tests "
        "| Records |\n"
    )
    lines.append("|---|---|---|---|---|---|---|---|\n")
    cases = {c.id: c for c in facts.cases}
    for requirement in facts.requirements:
        satisfied = ", ".join(requirement.satisfied_by) or "**none**"
        if not requirement.cases:
            lines.append(f"| {requirement.id} | {satisfied} | **none** | | | | | |\n")
        for case_id in requirement.cases:
            case = cases[case_id]
            tests = "<br>".join(f"`{t}`" for t in case.tests) or "-"
            records = "<br>".join(f"`{r}`" for r in case.records) or "-"
            lines.append(
                f"| {requirement.id} | {satisfied} | {case.id} | {case.method} | "
                f"{case.runs_on} | {_cell(case.pending_on) or '-'} | {tests} | "
                f"{records} |\n"
            )
    lines += deferred_section(facts)
    unverified = unverified_requirements(facts)
    lines.append("\n## Requirements accepted and unverified\n\n")
    lines.append(
        "An accepted requirement every case of which is pending on later work "
        "names no test and no record yet: it is unverified, whatever the checks "
        "say of the rest (prompt 120).\n\n"
    )
    if unverified:
        lines.append(
            "| Requirement | Status | Case | Pending on |\n|---|---|---|---|\n"
        )
        for requirement, pending in unverified:
            for case in pending:
                lines.append(
                    f"| {requirement.id} | {requirement.status} | {case.id} | "
                    f"{_cell(case.pending_on)} |\n"
                )
    else:
        lines.append("None.\n")
    lines.append("\n## Verification cases\n\n")
    lines.append("| Case | What it shows | Verifies |\n|---|---|---|\n")
    for case in facts.cases:
        lines.append(
            f"| {case.id} | {_cell(case.doc)} | {', '.join(case.verifies) or '**none**'} |\n"
        )
    return "".join(lines)


def render_interfaces(facts: ModelFacts) -> str:
    """The interface view: parts and ports, the items that flow, their data contracts."""
    lines = [generated_header("Interface view", facts)]
    definitions = {p.name: p for p in facts.port_definitions}
    lines.append("## Parts and ports\n\n")
    lines.append("| Part | Module | Role | Port | Port definition | Carries |\n")
    lines.append("|---|---|---|---|---|---|\n")
    for part in facts.parts:
        if not part.ports:
            lines.append(
                f"| `{part.usage}` | `{part.module}` | {part.role} | - | - | - |\n"
            )
        for port in part.ports:
            flows = (
                definitions[port.definition].flows
                if port.definition in definitions
                else ()
            )
            carried = []
            for flow in flows:
                direction = flow.direction
                if port.conjugated:
                    direction = {"in": "out", "out": "in"}.get(direction, direction)
                mark = ", read-only" if flow.read_only else ""
                carried.append(f"{direction} `{flow.item}{flow.multiplicity}`{mark}")
            tilde = "~" if port.conjugated else ""
            lines.append(
                f"| `{part.usage}` | `{part.module}` | {part.role} | `{port.name}` | "
                f"`{tilde}{port.definition}` | {'; '.join(carried) or '-'} |\n"
            )
    lines.append("\n## Items\n\n")
    lines.append(
        "An item is a data contract, not a signature: what a consumer relies on. "
        "Shapes are in terms of the grid; `read-only` is stated where the item "
        "flows, in the table above.\n\n"
    )
    lines.append(
        "| Item | Specializes | Shape | dtype | Layout | Unit | Members | Constraints |\n"
    )
    lines.append("|---|---|---|---|---|---|---|---|\n")
    for item in facts.items:
        members = "<br>".join(
            f"`{m.name}: {m.type}{m.multiplicity}`"
            + (f" = {m.value}" if m.value else "")
            for m in item.members
        )
        constraints = "<br>".join(
            f"**{c.name}**: {_cell(c.doc)}" if c.doc else f"**{c.name}**"
            for c in item.constraints
        )
        shape = f"[{item.dims}]" if item.dims else "-"
        lines.append(
            f"| `{item.name}` | {', '.join(item.specializes) or '-'} | {shape} | "
            f"{item.dtype or '-'} | {item.layout or '-'} | {_cell(item.unit) or '-'} | "
            f"{members or '-'} | {constraints or '-'} |\n"
        )
    lines.append("\n## What each item is\n\n")
    for item in facts.items:
        lines.append(f"- `{item.name}`: {item.doc or '(no documentation)'}\n")
    lines.append(
        "\n## Port definitions\n\n| Port definition | Items | Purpose |\n|---|---|---|\n"
    )
    for definition in facts.port_definitions:
        flows = "<br>".join(
            f"{f.direction} `{f.name}: {f.item}{f.multiplicity}`"
            + (" (read-only)" if f.read_only else "")
            for f in definition.flows
        )
        lines.append(
            f"| `{definition.name}` | {flows or '-'} | {_cell(definition.doc)} |\n"
        )
    lines.append(
        "\n## Interface definitions\n\n| Interface | Ends | Contract |\n|---|---|---|\n"
    )
    for interface in facts.interface_definitions:
        ends = ", ".join(f"`{e}`" for e in interface.ends)
        lines.append(f"| `{interface.name}` | {ends} | {_cell(interface.doc)} |\n")
    return "".join(lines)


def cascade(facts: ModelFacts) -> dict[str, dict[str, set[str]]]:
    """For each part, the parts that receive something from it, and what.

    An interface's provider hands its port definition's ``out`` items to the
    consumer and receives its ``in`` items from it, so a service port puts
    both ends in each other's row. A dependency's supplier is checked by its
    client.
    """
    flows = {p.name: p.flows for p in facts.port_definitions}
    found: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for connection in facts.connections:
        if connection.kind == KIND_DEPENDENCY:
            found[connection.source_part][connection.target_part].add("(dependency)")
            continue
        provider = facts.part(connection.source_part)
        port = next(
            (
                p
                for p in (provider.ports if provider else ())
                if p.name == connection.source_port
            ),
            None,
        )
        for flow in flows.get(port.definition, ()) if port else ():
            if flow.direction == "in":
                found[connection.target_part][connection.source_part].add(flow.item)
            else:
                found[connection.source_part][connection.target_part].add(flow.item)
    return found


def render_dependencies(facts: ModelFacts, source: SourceGraph) -> str:
    """The dependency view: the model's matrix, its cascade, and the source's graph."""
    lines = [generated_header("Dependency matrix", facts)]
    names = [p.usage for p in facts.parts]
    cells: dict[tuple[str, str], list[str]] = defaultdict(list)
    for connection in facts.connections:
        label = connection.contract or "(dependency)"
        cells[(connection.source_part, connection.target_part)].append(label)
    lines.append(
        "Rows provide, columns consume. From the interfaces and dependencies of "
        f"`{SYSTEM_DEFINITION}`.\n\n"
    )
    lines.append("| Provider \\ Consumer | " + " | ".join(names) + " |\n")
    lines.append("|---|" + "|".join(["---"] * len(names)) + "|\n")
    for row in names:
        entries = []
        for column in names:
            if row == column:
                entries.append("--")
            else:
                entries.append(", ".join(sorted(set(cells.get((row, column), [])))))
        lines.append(f"| **{row}** | " + " | ".join(entries) + " |\n")

    lines.append("\n## Connections\n\n")
    lines.append(
        "| Connection | Kind | Provider | Consumer | Contract |\n|---|---|---|---|---|\n"
    )
    for connection in facts.connections:
        source_end = connection.source_part + (
            f".{connection.source_port}" if connection.source_port else ""
        )
        target_end = connection.target_part + (
            f".{connection.target_port}" if connection.target_port else ""
        )
        contract = (
            f"`{connection.contract}`" if connection.contract else _cell(connection.doc)
        )
        lines.append(
            f"| `{connection.name}` | {connection.kind} | `{source_end}` | `{target_end}` | "
            f"{contract} |\n"
        )

    lines.append("\n## Cascade: if you change a part, check what it hands to\n\n")
    lines.append(
        "Generated from the connections above, in place of the archived SYSTEM.md 3.2's "
        "hand-kept rows: for each part, the parts that receive an item from it, "
        "whichever end of the interface provides. What to check is each item's "
        "constraints and the obligations on the part that hands it over (the "
        "interface view and the requirements register).\n\n"
    )
    lines.append("| Changed part | Check these parts | Through |\n|---|---|---|\n")
    for part in facts.parts:
        receivers = cascade(facts).get(part.usage, {})
        if not receivers:
            continue
        through = sorted({item for items in receivers.values() for item in items})
        lines.append(
            f"| `{part.usage}` | {', '.join(f'`{c}`' for c in sorted(receivers))} | "
            f"{', '.join(f'`{t}`' for t in through)} |\n"
        )

    by_module = {p.module: p for p in facts.parts}
    linked = {frozenset((c.source_part, c.target_part)): c for c in facts.connections}
    lines.append("\n## The source's import graph beside the model\n\n")
    lines.append(
        "Derived from the import statements under `src/` by "
        "`scripts/gen_system_map.py`'s functions: the evidence the model is checked "
        "against (ADR-019 D.1). Each import between two modules that have parts, "
        "with what connects them in the model.\n\n"
    )
    lines.append("| Importer | Imported | Connected in the model by |\n|---|---|---|\n")
    for importer, imported in sorted(source.edges):
        first, second = by_module.get(importer), by_module.get(imported)
        if first is None or second is None:
            continue
        connection = linked.get(frozenset((first.usage, second.usage)))
        if connection is not None:
            how = f"`{connection.name}` ({connection.kind})"
        elif ROLE_MODELLED not in (first.role, second.role):
            how = "not checked: both parts are external to the slice"
        else:
            how = "**NOT CONNECTED**"
        lines.append(f"| `{importer}` | `{imported}` | {how} |\n")

    loose = unconnected_imports(facts, source)
    lines.append("\n## Imports that cross the edge of the model\n\n")
    lines.append(
        "A modelled part's module on one side, a module with no part yet on the "
        "other. Not a failure: the other module's slice has not landed "
        "(ADR-019 G).\n\n"
    )
    lines.append("| Importer | Imported |\n|---|---|\n")
    for importer, imported in loose:
        lines.append(f"| `{importer}` | `{imported}` |\n")
    lines.append("\n## Modules pending migration\n\n")
    for module in facts.pending_modules:
        lines.append(f"- `{module}`\n")
    return "".join(lines)


def unverified_requirements(
    facts: ModelFacts,
) -> list[tuple[RequirementFact, list[CaseFact]]]:
    """Each accepted requirement whose every case is pending, with those cases.

    Prompt 120 (AUD-22): such a requirement names no test and no record and
    passes the checks for that reason; it is unverified.
    """
    cases = {c.id: c for c in facts.cases}
    found = []
    for requirement in facts.requirements:
        if requirement.status != STATUS_ACCEPTED or not requirement.cases:
            continue
        own = [cases[c] for c in requirement.cases if c in cases]
        if own and all(c.pending_on for c in own):
            found.append((requirement, own))
    return found


def render_reconciliation(facts: ModelFacts, findings: Sequence[Finding]) -> str:
    """The reconciliation report: each check, what it read, and what it found."""
    lines = [generated_header("Reconciliation of the model with the code", facts)]
    lines.append(
        "The four checks of ADR-019 D, with the model's own rules and the "
        "comparison of the register's text. This view is generated without a test "
        "run, so check 3 here is that every named test and record exists; whether "
        "the tests passed is read from a JUnit XML file by `reconcile --junit`.\n\n"
    )
    register = [r for r in facts.requirements if not r.is_obligation]
    obligations = [r for r in facts.requirements if r.is_obligation]
    named = sorted({t for c in facts.cases for t in c.tests})
    lines.append("## What the model holds\n\n| Kind | Count |\n|---|---|\n")
    for label, count in (
        ("Parts modelled", sum(p.role == ROLE_MODELLED for p in facts.parts)),
        ("Parts external", sum(p.role == ROLE_EXTERNAL for p in facts.parts)),
        ("Interfaces", sum(c.kind == KIND_INTERFACE for c in facts.connections)),
        ("Dependencies", sum(c.kind == KIND_DEPENDENCY for c in facts.connections)),
        ("Item definitions", len(facts.items)),
        ("Port definitions", len(facts.port_definitions)),
        ("Requirements", len(register)),
        ("Obligations", len(obligations)),
        (
            "Obligations derived from a requirement the model holds",
            sum(bool(o.derived_from) for o in obligations),
        ),
        (
            "Obligations whose parent requirement is pending",
            sum(bool(o.pending_parents) and not o.derived_from for o in obligations),
        ),
        (
            "Obligations resting on a decision record alone",
            sum(
                bool(o.decisions) and not o.derived_from and not o.pending_parents
                for o in obligations
            ),
        ),
        ("Verification cases", len(facts.cases)),
        ("Tests named", len(named)),
        ("Modules pending migration", len(facts.pending_modules)),
    ):
        lines.append(f"| {label} | {count} |\n")
    lines.append("\n## Checks\n\n| Check | Result | Findings |\n|---|---|---|\n")
    for check in ALL_CHECKS:
        count = sum(f.check == check for f in findings)
        lines.append(
            f"| {check} | {'PASS' if count == 0 else '**FAIL**'} | {count} |\n"
        )
    unverified = unverified_requirements(facts)
    lines.append(
        "\n## Pending and unverified\n\n"
        "A case pending on later work names no test and no record, and passes the "
        "checks for that reason alone: the requirements it alone verifies are "
        "**UNVERIFIED**, not settled (prompt 120).\n\n"
    )
    if unverified:
        lines.append(
            "| Requirement | Status | Case | Pending on |\n|---|---|---|---|\n"
        )
        for requirement, pending in unverified:
            for case in pending:
                lines.append(
                    f"| {requirement.id} | {requirement.status} | {case.id} | "
                    f"{_cell(case.pending_on)} |\n"
                )
        lines.append(f"\n{len(unverified)} requirement(s) UNVERIFIED.\n")
    else:
        lines.append("None.\n")
    lines += deferred_section(facts)
    if findings:
        lines.append("\n## Findings\n\n")
        for finding in findings:
            lines.append(f"- **{finding.check}**: {finding.message}\n")
    return "".join(lines)


def render_verification(
    facts: ModelFacts, results: Sequence[TestResult], junit_name: str
) -> str:
    """The verification record of one test run: each case's tests and their outcomes.

    Not a committed view: it depends on the run. Written beside the export.
    """
    lines = [f"# Verification against {junit_name} (model hash {facts.model_hash})\n\n"]
    lines.append(
        "| Case | Runs on | Test | Passed | Failed | Skipped | Not run here |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    for case in facts.cases:
        for node in case.tests:
            found = results_for(node, results)
            counts = {
                o: sum(r.outcome == o for r in found)
                for o in (PASSED, FAILED, SKIPPED, NOT_RUN_HERE)
            }
            lines.append(
                f"| {case.id} | {case.runs_on} | `{node}` | {counts[PASSED]} | "
                f"{counts[FAILED]} | {counts[SKIPPED]} | {counts[NOT_RUN_HERE]} |\n"
            )
    return "".join(lines)


VIEW_NAMES = (
    "REQUIREMENTS.md",
    "RTM.md",
    "ICD.md",
    "DSM.md",
    "RECONCILIATION.md",
    "RECORDS.json",
    "ALLOCATION.md",
    "COMPONENTS.md",
)
# The decision index (prompt 119, from docs/SYSTEM.md section 6): generated
# from the ADR and ECR files, written beside them, compared by views --check.
DECISION_INDEX = Path("docs") / "ADR" / "INDEX.md"
DECISION_FOLDERS = (("ADR", ADR_RE), ("ECR", ECR_RE))
# The files of a part whose module is a directory of core/ that its line count
# and the source fingerprint read: the C and C++ and CUDA sources and headers.
CORE_SOURCE_SUFFIXES = (".c", ".h", ".hpp", ".cpp", ".cu", ".cuh")
# The items that are files other programs read (prompt 112): each is written to
# RECORDS.json as its datasets, attributes and constraints, so a reader (the
# batch's tests, prompt 113's page) is checked against the model and not prose.
RECORD_ITEMS = ("ReleaseRecord",)


def render_records(facts: ModelFacts) -> str:
    """The file records' contracts as JSON: each dataset's shape, dtype and unit.

    A record item's member items are its datasets, each typed by an array
    item whose shape names its dimensions (``dims``, split at commas); its
    attributes are the file's attributes; its constraints are named rules a
    reader checks. The first line carries the model hash, as every view's.
    """
    items = {item.name: item for item in facts.items}
    body: dict[str, Any] = {}
    for name in RECORD_ITEMS:
        item = items.get(name)
        if item is None:
            continue
        datasets = []
        attributes = []
        for member in item.members:
            if member.kind == "item":
                array = items.get(member.type)
                datasets.append(
                    {
                        "name": member.name,
                        "item": member.type,
                        "dims": [d.strip() for d in array.dims.split(",")]
                        if array
                        else [],
                        "dtype": array.dtype if array else "",
                        "unit": array.unit if array else "",
                        "doc": array.doc if array else "",
                    }
                )
            else:
                attributes.append(
                    {
                        "name": member.name,
                        "type": member.type,
                        "multiplicity": member.multiplicity,
                    }
                )
        body[name] = {
            "qualified_name": item.qualified_name,
            "doc": item.doc,
            "attributes": attributes,
            "datasets": datasets,
            "constraints": [{"name": c.name, "doc": c.doc} for c in item.constraints],
        }
    generated = (
        f"GENERATED from System-model/*.sysml (model hash {facts.model_hash}). "
        "Do not edit by hand."
    )
    lines = json.dumps({"generated": generated, **body}, indent=2).split("\n")
    return "{" + lines[1].strip() + "\n" + "\n".join(lines[2:]) + "\n"


def render_allocation(facts: ModelFacts) -> str:
    """The allocation matrix: each physical part against the functions it is allocated to.

    Then each function: the parts allocated to it, the modules it waits on,
    the functions it receives from (the logical layer's links), and the
    requirements it satisfies; then each link and what flows along it.
    """
    lines = [
        generated_header("Allocation of the physical parts to the functions", facts)
    ]
    lines.append(
        f"The logical layer (`{LOGICAL_DEFINITION}`, prompt 115): what the system does, "
        "independent of the code that does it. Each part of the system "
        f"(`{SYSTEM_DEFINITION}`) is allocated to a function; a capability is satisfied "
        "by a function, a design constraint by a part "
        "(`docs/model_migration/logical_layer.md`).\n\n"
    )
    functions = [f.usage for f in facts.functions]
    allocated: dict[str, set[str]] = defaultdict(set)
    for allocation in facts.allocations:
        part = allocation.allocated.split(".")[-1]
        allocated[part].add(allocation.function.split(".")[-1])
    lines.append("## Functions by physical part\n\n")
    lines.append("| Part | Module | " + " | ".join(functions) + " |\n")
    lines.append("|---|---|" + "---|" * len(functions) + "\n")
    for part in facts.parts:
        marks = ["X" if f in allocated[part.usage] else "" for f in functions]
        lines.append(
            f"| {part.usage} | `{part.module}` | " + " | ".join(marks) + " |\n"
        )
    lines.append("\n## Each function\n\n")
    lines.append(
        "| Function | Parts allocated | Pending modules | Receives from | Satisfies |\n"
        "|---|---|---|---|---|\n"
    )
    for function in facts.functions:
        parts = sorted(p for p, fs in allocated.items() if function.usage in fs)
        needs = sorted(
            {
                link.provider
                for link in facts.function_links
                if link.receiver == function.usage
            }
        )
        satisfies = [
            r.id
            for r in facts.requirements
            if function.usage in {s.split(".")[-1] for s in r.satisfied_by}
        ]
        lines.append(
            f"| {function.usage} | {', '.join(parts) or '**none**'} | "
            f"{', '.join(f'`{m}`' for m in function.pending_modules) or '-'} | "
            f"{', '.join(needs) or '-'} | {', '.join(satisfies) or '-'} |\n"
        )
    lines.append(
        "\n## The links between the functions\n\nEach link is a dependency from the "
        "function that receives to the function that provides (prompt 116); the "
        "functions' diagram draws them.\n\n"
        "| Link | Receives | Provides | What flows |\n|---|---|---|---|\n"
    )
    for link in facts.function_links:
        lines.append(
            f"| `{link.name}` | {link.receiver} | {link.provider} | {_cell(link.doc)} |\n"
        )
    lines.append(
        "\n## What each function does\n\n| Function | Definition | Doc |\n|---|---|---|\n"
    )
    for function in facts.functions:
        lines.append(
            f"| {function.usage} | {function.definition} | {_cell(function.doc)} |\n"
        )
    return "".join(lines)


def count_lines(raw: bytes) -> int:
    """A file's lines, line endings normalised, so every checkout counts the same."""
    return len(raw.replace(b"\r\n", b"\n").splitlines())


def part_files(part: PartFact, facts: ModelFacts, repo_root: Path) -> list[Path]:
    """The files a part's module is: its one file, or a core directory's sources.

    A directory's sources are its files whose suffix is one of
    ``CORE_SOURCE_SUFFIXES``, less those under a directory another part names
    (the CPU core's ``core/`` leaves ``core/cuda/`` to the device's part).
    """
    if not part.module.endswith("/"):
        path = repo_root / part.module
        return [path] if path.is_file() else []
    others = [
        p.module
        for p in facts.parts
        if p.module != part.module
        and p.module.endswith("/")
        and p.module.startswith(part.module)
    ]
    found = []
    for path in sorted((repo_root / part.module).rglob("*")):
        relative = path.relative_to(repo_root).as_posix()
        if (
            path.is_file()
            and path.suffix in CORE_SOURCE_SUFFIXES
            and not any(relative.startswith(other) for other in others)
        ):
            found.append(path)
    return found


def render_components(facts: ModelFacts, paths: Paths) -> str:
    """The components view: each part, its module, its lines and its responsibility.

    In place of docs/SYSTEM.md sections 3.1, 3.4, 3.5 and 3.6 (prompt 119):
    the responsibility is the part's documentation, the import map and the
    runtime edges are the package's, read by ``scripts/gen_system_map.py``'s
    functions, and the fingerprint hashes every file the table counts, the
    package's empty files included, so ``views --check`` finds a view the
    source has moved past.
    """
    lines = [generated_header("Components and the source tree", facts)]
    lines.append(
        "## Components\n\nEach part of the system, the module it is allocated to, "
        "its lines (a directory's C, C++ and CUDA sources, less a directory "
        "another part names) and its responsibility, which is the part's "
        "documentation in the model. Which requirements a part satisfies is in "
        "REQUIREMENTS.md and RTM.md.\n\n"
    )
    lines.append("| Part | Module | Lines | Responsibility |\n|---|---|---|---|\n")
    hashed: dict[str, bytes] = {}
    total = 0
    for part in facts.parts:
        files = part_files(part, facts, paths.repo_root)
        count = 0
        for path in files:
            raw = path.read_bytes()
            hashed[path.relative_to(paths.repo_root).as_posix()] = raw
            count += count_lines(raw)
        total += count
        lines.append(
            f"| `{part.usage}` | `{part.module}` | {count} | "
            f"{_cell(_one_line(part.doc)) or '**none**'} |\n"
        )
    described, empty = gen_system_map.discover_modules(
        paths.source_root, paths.repo_root
    )
    for module in described + empty:
        hashed.setdefault(module.rel_path, module.source)
    lines.append(f"\nTotal {len(facts.parts)} parts, {total} lines in their modules.\n")
    edges = gen_system_map.internal_edges(described)
    lines.append("\n## The package's import map\n\n")
    lines.append("\n".join(gen_system_map.render_dsm(described, edges)) + "\n")
    lines.append("\n## Runtime edges\n\n")
    lines.append(
        "Static import analysis cannot see a function bound into a registry by a "
        "decorator, so this table lists every non-inert decorator application in "
        "`src/`.\n\n"
    )
    lines.append("\n".join(gen_system_map.render_runtime_edges(described)) + "\n")
    lines.append("\n## Source fingerprint\n\n")
    lines.append(
        "| Property | Value |\n|---|---|\n"
        "| Scope | the parts' modules and `src/**/*.py` |\n"
        f"| Files hashed | {len(hashed)} |\n"
        "| Digest | "
        f"`sha256:{gen_system_map.content_fingerprint(sorted(hashed.items()))}` |\n\n"
        "A content hash of every file above, path and length included, line endings "
        "normalised: `views --check` compares this view byte for byte, so a change "
        "to any of them fails it until the view is written again.\n"
    )
    return "".join(lines)


def render_decision_index(repo_root: Path) -> str:
    """The decision index: every ADR and ECR file, its identifier and its title.

    In place of docs/SYSTEM.md section 6 (prompt 119). Read from the files
    alone: an identifier at the start of the name, the title from the first
    heading, which reads ``# ADR-NNN: Title``.
    """
    lines = [
        "<!-- GENERATED from docs/ADR/ and docs/ECR/ by scripts/sysml_tool.py views. "
        "Do not edit by hand. -->\n",
        "# Decision records\n\n",
        "Every architecture decision record (`docs/ADR/`) and engineering change "
        "request (`docs/ECR/`), from its file. `sysml_tool.py views --check` "
        "compares this index with the files.\n\n",
        "| Record | Title | File |\n|---|---|---|\n",
    ]
    for folder, pattern in DECISION_FOLDERS:
        directory = repo_root / "docs" / folder
        for path in sorted(directory.glob("*.md")) if directory.is_dir() else []:
            match = pattern.match(path.name)
            if match is None:
                continue
            identifier = match.group(0)
            heading = next(
                (
                    line[2:].strip()
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.startswith("# ")
                ),
                "",
            )
            title = heading.removeprefix(f"{identifier}:").strip() or "**no title**"
            lines.append(
                f"| {identifier} | {_cell(title)} | `{folder}/{path.name}` |\n"
            )
    return "".join(lines)


def render_views(
    facts: ModelFacts, paths: Paths
) -> tuple[dict[str, str], list[Finding]]:
    """Every generated view's text, and the findings of the checks without a test run."""
    source = SourceGraph.read(paths.source_root, paths.repo_root)
    findings = reconcile(facts, paths, results=None)
    return (
        {
            "REQUIREMENTS.md": render_requirements(facts),
            "RTM.md": render_traceability(facts),
            "ICD.md": render_interfaces(facts),
            "DSM.md": render_dependencies(facts, source),
            "RECONCILIATION.md": render_reconciliation(facts, findings),
            "RECORDS.json": render_records(facts),
            "ALLOCATION.md": render_allocation(facts),
            "COMPONENTS.md": render_components(facts, paths),
        },
        findings,
    )


def write_views(
    facts: ModelFacts,
    paths: Paths,
    check_only: bool = False,
    results: Sequence[TestResult] | None = None,
) -> bool:
    """Write the views, or with ``check_only`` compare them and write nothing.

    Returns
    -------
    bool
        False when a check has a finding or, under ``check_only``, a view is
        stale or a diagram is missing, empty or drawn from another model.
    """
    views, findings = render_views(facts, paths)
    if results is not None:
        findings = reconcile(facts, paths, results=results)
        for case_id, node in not_run_here(facts, results):
            print(f"NOT RUN HERE: case {case_id}: {node}", file=sys.stderr)
    for finding in findings:
        print(f"RECONCILIATION {finding.check}: {finding.message}", file=sys.stderr)

    index = render_decision_index(paths.repo_root)
    index_path = paths.repo_root / DECISION_INDEX
    if check_only:
        stale = []
        for name, content in views.items():
            path = paths.gen_dir / name
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                stale.append(paths.relative(path))
        if not index_path.exists() or index_path.read_text(encoding="utf-8") != index:
            stale.append(paths.relative(index_path))
        bad_diagrams = []
        for filename, _ in VIZ_SPECS:
            path = paths.diag_dir / filename
            if not path.exists() or path.stat().st_size == 0:
                bad_diagrams.append(f"{filename} (missing)")
            elif svg_model_hash(path) != facts.model_hash:
                bad_diagrams.append(f"{filename} (drawn from another model)")
            elif incomplete_diagram(filename, path.read_text(encoding="utf-8")):
                bad_diagrams.append(f"{filename} (marked incomplete by the renderer)")
        drawn = {filename for filename, _ in VIZ_SPECS}
        if paths.diag_dir.is_dir():
            for path in sorted(paths.diag_dir.glob("*.svg")):
                if path.name not in drawn:
                    bad_diagrams.append(f"{path.name} (no view draws it)")
        if stale:
            print("STALE VIEWS: " + ", ".join(stale), file=sys.stderr)
        if bad_diagrams:
            print("DIAGRAMS: " + ", ".join(bad_diagrams), file=sys.stderr)
        if stale or bad_diagrams or findings:
            return False
        print("Views and diagrams are current and the reconciliation passes.")
        return True

    paths.gen_dir.mkdir(parents=True, exist_ok=True)
    for name, content in views.items():
        (paths.gen_dir / name).write_text(content, encoding="utf-8", newline="\n")
        print(f"Wrote {paths.relative(paths.gen_dir / name)}")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(index, encoding="utf-8", newline="\n")
    print(f"Wrote {paths.relative(index_path)}")
    return not findings


# ---------------------------------------------------------------------------
# Queries and the entry point
# ---------------------------------------------------------------------------


def print_query(facts: ModelFacts, topic: str, identifier: str | None) -> None:
    """Print one topic of the model for a reader at a terminal."""
    if topic == "parts":
        for part in facts.parts:
            print(f"{part.usage:24s} {part.role:9s} {part.module}")
            for port in part.ports:
                print(
                    f"    {'~' if port.conjugated else ' '}{port.definition:28s} {port.name}"
                )
    elif topic == "interfaces":
        for connection in facts.connections:
            print(
                f"{connection.name:32s} {connection.source_part}.{connection.source_port} -> "
                f"{connection.target_part}.{connection.target_port} "
                f"[{connection.contract or connection.kind}]"
            )
    elif topic == "items":
        for item in facts.items:
            print(f"{item.name:24s} [{item.dims}] {item.dtype} {item.unit}")
            for constraint in item.constraints:
                print(f"    {constraint.name}: {constraint.doc}")
    elif topic == "reqs":
        for requirement in facts.requirements:
            if identifier and requirement.id.upper() != identifier.upper():
                continue
            print(
                f"{requirement.id} [{requirement.status or 'obligation'}"
                f"{', ' + requirement.kind if requirement.kind else ''}] satisfied by "
                f"{', '.join(requirement.satisfied_by) or 'NONE'}; cases "
                f"{', '.join(requirement.cases) or 'NONE'}"
            )
            if identifier:
                if requirement.deferred_to:
                    print(f"  Deferred to {requirement.deferred_to}")
                print(f"  {requirement.statement}")
                print(f"  Rationale: {requirement.rationale}")
    elif topic == "cases":
        for case in facts.cases:
            print(
                f"{case.id} [{case.method}, {case.runs_on}] verifies {', '.join(case.verifies)}"
            )
            for test in case.tests:
                print(f"    {test}")
    elif topic == "orphans":
        used = {(c.source_part, c.source_port) for c in facts.connections} | {
            (c.target_part, c.target_port) for c in facts.connections
        }
        for part in facts.parts:
            for port in part.ports:
                if (part.usage, port.name) not in used:
                    print(f"unused port: {part.usage}.{port.name}")
        for requirement in facts.requirements:
            if not requirement.satisfied_by or not requirement.cases:
                print(f"unlinked requirement: {requirement.id}")
        for case in facts.cases:
            if not case.verifies:
                print(f"case verifying nothing: {case.id}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; 0 when it passes, 1 when a gate fails, 3 on a structural fault."""
    parser = argparse.ArgumentParser(
        description="Validate the SysML v2 model, generate its views, check it against the code."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--model-dir", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "validate", help="Compile every model file and export the model."
    )
    commands.add_parser("viz", help="Validate and render the diagrams.")
    views = commands.add_parser("views", help="Write the generated views.")
    views.add_argument(
        "--check", action="store_true", help="Read-only; exit 1 when stale."
    )
    views.add_argument(
        "--junit",
        type=Path,
        action="append",
        help="Also check the tests' results in this file; give it once per run read.",
    )
    recon = commands.add_parser(
        "reconcile", help="Run the checks and print the report."
    )
    recon.add_argument(
        "--junit",
        type=Path,
        action="append",
        help="A pytest JUnit XML file to read results from; once per run read.",
    )
    everything = commands.add_parser(
        "all", help="Validate, render, write the views, reconcile."
    )
    everything.add_argument("--junit", type=Path, action="append")
    query = commands.add_parser("query", help="Print one topic of the exported model.")
    query.add_argument(
        "topic", choices=["parts", "interfaces", "items", "reqs", "cases", "orphans"]
    )
    query.add_argument("--id", help="One requirement, with its text.")
    pin = commands.add_parser(
        "pin-address",
        help="Write the local address into the installed kernel setting and read it back.",
    )
    pin.add_argument(
        "--check", action="store_true", help="Read it back only; exit 1 unless local."
    )
    args = parser.parse_args(argv)

    paths = Paths(
        repo_root=args.repo_root,
        model_dir=args.model_dir or args.repo_root / "System-model",
    )
    starts_kernel = not (args.command == "views" and args.check)
    junit = getattr(args, "junit", None)
    try:
        # Every command scans the model first: before the re-run in the
        # namespace, a kernel, the cache or the environment's kernel setting.
        # Where the namespace cannot be made, the re-run ends the command with
        # unshare's own exit before the child reads a file (prompt 112d).
        scan_local_only(model_files(paths.model_dir))
        # The opt-out is ruled on next, whatever the command: refused off
        # GitHub Actions, and said aloud where it is honoured on Linux, so a
        # log shows the kernel ran without the namespace. Off Linux the tool
        # never makes a namespace, so there is nothing to announce.
        if not namespace_required() and sys.platform.startswith("linux"):
            print(NAMESPACE_OFF_NOTICE, file=sys.stderr)
        if args.command == "pin-address":
            return pin_address(check_only=args.check)
        if (
            starts_kernel
            and namespace_required()
            and sys.platform.startswith("linux")
            and os.environ.get(NAMESPACE_MARK) != "1"
        ):
            # Run this command again inside a loopback-only network namespace, so
            # the kernel and its client share a loopback and reach nothing else.
            given = list(sys.argv[1:] if argv is None else argv)
            return subprocess.run(
                namespace_command(given),
                env={**os.environ, NAMESPACE_MARK: "1"},
                check=False,
            ).returncode

        # Prompt 120 (AUD-22): every run read as one (CI's test and core jobs).
        results = merge_results([read_junit(path) for path in junit]) if junit else None
        if args.command == "validate":
            run_validate_and_export(paths, render_viz=False)
        elif args.command == "viz":
            run_validate_and_export(paths, render_viz=True)
        elif args.command == "views":
            facts = extract_facts(load_ast(paths, auto_validate=not args.check))
            if not write_views(facts, paths, check_only=args.check, results=results):
                return 1
        elif args.command == "reconcile":
            facts = extract_facts(load_ast(paths, auto_validate=True))
            findings = reconcile(facts, paths, results=results)
            print(render_reconciliation(facts, findings))
            if results is not None:
                for case_id, node in not_run_here(facts, results):
                    print(f"NOT RUN HERE: case {case_id}: {node}")
                record = paths.cache_ast.parent / "VERIFICATION.md"
                record.write_text(
                    render_verification(
                        facts, results, ", ".join(path.name for path in junit)
                    ),
                    encoding="utf-8",
                    newline="\n",
                )
                print(f"Wrote {paths.relative(record)}")
            if findings:
                return 1
        elif args.command == "all":
            facts = extract_facts(run_validate_and_export(paths, render_viz=True))
            if not write_views(facts, paths, check_only=False, results=results):
                return 1
        elif args.command == "query":
            facts = extract_facts(load_ast(paths, auto_validate=True))
            print_query(facts, args.topic, args.id)
    except ToolError as error:
        print(f"sysml_tool: {error}", file=sys.stderr)
        return 3
    except gen_system_map.GeneratorError as error:
        print(f"sysml_tool: {error}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

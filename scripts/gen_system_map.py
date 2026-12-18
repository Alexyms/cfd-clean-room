#!/usr/bin/env python
"""Read the source tree's modules and import graph for the system model's tool.

PROVENANCE. Ported from the Agora repository
(http://alex@asustor-nas.tailacfe35.ts.net:3000/Hermes/agora.git), file
scripts/gen_system_map.py, taken at commit 8c15330fa8869805bfc2210f5410db6a63bc064d
(the file itself was last changed in 270200e). The core is carried across
unchanged: AST module discovery, the internal edge graph, the depth-first
cycle search and the content-hash fingerprint. What differs from the origin:
the tool-surface and http-surface regions and the code feeding them are
dropped (no MCP tools, no HTTP routes here), the --verify-live check is
dropped with them, the requirement identifier pattern is widened to this
repository's letter-plus-number scheme, and the default paths are retargeted.
Since prompt 119 the script writes nothing: docs/SYSTEM.md, whose section 3
it regenerated, is archived, and the regions it wrote are the system model's
view System-model/generated/COMPONENTS.md, which scripts/sysml_tool.py
renders with the functions here and ``views --check`` compares. The markers,
the splice, the annotations file and the document's I/O went with it. When a
defect is fixed in one copy, diff against that commit to decide whether the
fix transfers.

Run:

    python scripts/gen_system_map.py --check    # the model's views are current

which is ``scripts/sysml_tool.py views --check``, kept under this name for the
pre-commit checklist (scripts/preflight.py).

THREE PROPERTIES THIS SCRIPT IS BUILT AROUND. Each is asserted in
tests/test_system_map.py.

1. It parses; it never imports the code under analysis. A guard that runs
   underneath the thing it guards is not a guard. Importing src.solver_staggered
   to describe it would make this reading fail exactly when the solver is
   broken, which is the moment its output matters most. ast reads the file
   whatever state it is in.

2. Output is deterministic, so a regeneration with no source change is a
   zero-line diff. Every table is sorted by an explicit key. The provenance
   fingerprint is a content hash rather than a timestamp for exactly this
   reason: a timestamp changes on every run, which destroys idempotence and
   turns each regeneration into a diff nobody reads.

3. The fingerprint is of content, path and length included, line endings
   normalised, so the same tree hashes the same on Windows and on a Linux
   runner and a moved line changes it.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Requirement identifiers, as they appear in the section 2 register and in the
# annotations file. Derived from the register itself: every row identifier is
# REQ-, one uppercase subsystem letter (S, T, C, A, V, N today), exactly two
# digits, and optionally a dot and a derived-requirement number that carries
# the parent in the identifier (REQ-S12.1 is derived from REQ-S12). A single
# letter class rather than the six seen, so a new subsystem prefix is parsed
# instead of silently dropped from the register.
REQ_RE = re.compile(r"REQ-([A-Z])(\d{2})(?:\.(\d+))?")

# Decorators that bind nothing into a dispatch registry. THIS IS A DENY-LIST AND
# THAT IS DELIBERATE, because the two directions fail differently here. An
# allow-list of known registries drops an unrecognised decorator silently, so a
# new registration mechanism would be missing from a table whose whole purpose
# is to name registration mechanisms that imports cannot see. A deny-list of
# inert decorators makes an unrecognised one show up as an extra row: noise,
# which someone reads and resolves, rather than silence, which nobody can.
INERT_DECORATORS = frozenset(
    {
        "dataclass",
        "dataclasses.dataclass",
        "property",
        "cached_property",
        "functools.cached_property",
        "staticmethod",
        "classmethod",
        "abstractmethod",
        "abc.abstractmethod",
        "overload",
        "typing.overload",
        "override",
        "typing.override",
        "functools.wraps",
    }
)


class GeneratorError(Exception):
    """A structural problem: an unparsable file, an empty source tree, no register."""


# ---------------------------------------------------------------------------
# Source analysis: ast only, never import
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecoratorFacts:
    dotted: str
    module_rel: str
    function: str


@dataclass
class ModuleFacts:
    rel_path: str  # posix, relative to the repository root
    dotted: str  # e.g. "src.solver_staggered"
    lines: int
    source: bytes
    imports: frozenset[str]
    decorators: tuple[DecoratorFacts, ...]

    @property
    def short(self) -> str:
        return self.dotted.rsplit(".", 1)[-1]


def _dotted_name(path: Path, repo_root: Path) -> str:
    rel = path.resolve().relative_to(repo_root.resolve())
    parts = list(rel.parts)
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][: -len(".py")]
    return ".".join(parts)


def _decorator_dotted(node: ast.expr) -> str:
    """`dataclass(frozen=True)` -> `dataclass`; bare name unchanged."""
    target = node.func if isinstance(node, ast.Call) else node
    try:
        return ast.unparse(target)
    except Exception:  # pragma: no cover - ast.unparse handles every expr we can meet
        return "<unparsable>"


def _analyse_module(path: Path, repo_root: Path) -> ModuleFacts:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:  # pragma: no cover - would be a broken checkout
        raise GeneratorError(f"{path}: not valid UTF-8 ({exc}).") from exc

    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        raise GeneratorError(
            f"{path}: cannot be parsed ({exc.msg} at line {exc.lineno}). The system map "
            "is generated from source text, so a file that does not parse stops the "
            "generation rather than being described from a stale reading of it."
        ) from exc

    dotted = _dotted_name(path, repo_root)
    package = dotted if path.name == "__init__.py" else dotted.rsplit(".", 1)[0]

    imports: set[str] = set()
    decorators: list[DecoratorFacts] = []
    rel_path = path.resolve().relative_to(repo_root.resolve()).as_posix()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            # Relative imports resolved against the containing package, so a
            # future `from . import mesh` is an edge in the matrix rather than
            # a hole in it.
            if node.level:
                base_parts = package.split(".")
                base = ".".join(
                    base_parts[: len(base_parts) - (node.level - 1)] or base_parts
                )
                root = f"{base}.{node.module}" if node.module else base
            else:
                root = node.module or ""
            if root:
                imports.add(root)
                for alias in node.names:
                    imports.add(f"{root}.{alias.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for decorator in node.decorator_list:
                dotted_dec = _decorator_dotted(decorator)
                if dotted_dec in INERT_DECORATORS:
                    continue
                decorators.append(
                    DecoratorFacts(
                        dotted=dotted_dec, module_rel=rel_path, function=node.name
                    )
                )

    return ModuleFacts(
        rel_path=rel_path,
        dotted=dotted,
        lines=len(text.splitlines()),
        source=raw,
        imports=frozenset(imports),
        decorators=tuple(decorators),
    )


def discover_modules(
    source_root: Path, repo_root: Path
) -> tuple[list[ModuleFacts], list[ModuleFacts]]:
    """Every .py under source_root, split into (described, empty).

    Scope is the package only. scripts/ and tests/ are tooling and must not
    appear in the package's own dependency matrix. A matrix that included its
    own generator would describe the toolchain rather than the system.

    Empty __init__.py files are counted and named but not given a row: a
    package marker with no code has no responsibility to record and no edges
    to draw. A NON-empty __init__.py is described like any other module,
    because at that point it is one.
    """
    paths = sorted(source_root.rglob("*.py"), key=lambda p: p.as_posix())
    if not paths:
        raise GeneratorError(
            f"{source_root}: no Python files found. Refusing to write a system map that "
            "describes an empty tree. An empty result is indistinguishable from a "
            "misconfigured source root."
        )
    modules = [_analyse_module(p, repo_root) for p in paths]
    described = [m for m in modules if m.source.strip()]
    empty = [m for m in modules if not m.source.strip()]
    return described, empty


def analyse_files(paths: list[Path], repo_root: Path) -> list[ModuleFacts]:
    """The non-empty files among ``paths``, each parsed and never imported.

    For files outside the package, as the model tool reads the scripts that
    are parts of the system (prompt 119).
    """
    modules = [_analyse_module(p, repo_root) for p in paths]
    return [m for m in modules if m.source.strip()]


def internal_edges(modules: list[ModuleFacts]) -> dict[str, set[str]]:
    """Module -> the described modules it imports. Keyed by dotted name."""
    known = {m.dotted for m in modules}
    edges: dict[str, set[str]] = {m.dotted: set() for m in modules}
    for module in modules:
        for imported in module.imports:
            if imported in known and imported != module.dotted:
                edges[module.dotted].add(imported)
    return edges


def find_cycles(edges: dict[str, set[str]]) -> list[tuple[str, ...]]:
    """Every simple cycle, canonicalised and sorted, so the answer is deterministic.

    Not "cycles at depth 2". A two-module cycle is the one people look for and
    the one a matrix makes visible by eye; a three-module cycle is the one that
    actually happens, and a check that reports only pairs would answer "none"
    in its presence.
    """
    found: set[tuple[str, ...]] = set()
    stack: list[str] = []
    on_stack: set[str] = set()

    def walk(node: str) -> None:
        stack.append(node)
        on_stack.add(node)
        for neighbour in sorted(edges.get(node, ())):
            if neighbour in on_stack:
                cycle = stack[stack.index(neighbour) :]
                pivot = cycle.index(min(cycle))
                found.add(tuple(cycle[pivot:] + cycle[:pivot]))
            else:
                walk(neighbour)
        stack.pop()
        on_stack.discard(node)

    for start in sorted(edges):
        walk(start)
    return sorted(found)


def parse_requirement_ids(document_text: str) -> list[str]:
    """Requirement identifiers declared in the section 2 register, in document order.

    Only rows of the register count, not every mention in the file. A
    requirement is declared by having a row of its own; referring to one in
    prose does not create it, and a parser that could not tell the difference
    would report a typo as a requirement.
    """
    section = _register_section(document_text)
    ids: list[str] = []
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if not cells:
            continue
        if REQ_RE.fullmatch(cells[0]):
            ids.append(cells[0])
    if not ids:
        raise GeneratorError(
            "SYSTEM.md: no requirement rows found in section 2. Either the register is "
            "empty or the table format changed, and the second is a documentation "
            "decision rather than something this script may paper over."
        )
    return ids


def _register_section(document_text: str) -> str:
    start = re.search(r"^##\s*2\.", document_text, re.MULTILINE)
    if start is None:
        raise GeneratorError(
            "SYSTEM.md: cannot find the '## 2.' requirements register heading."
        )
    end = re.search(r"^##\s*3\.", document_text[start.end() :], re.MULTILINE)
    return (
        document_text[start.end() : start.end() + end.start()]
        if end
        else document_text[start.end() :]
    )


# ---------------------------------------------------------------------------
# Rendering, for the model tool's components view
# ---------------------------------------------------------------------------


def render_dsm(modules: list[ModuleFacts], edges: dict[str, set[str]]) -> list[str]:
    names = sorted(m.short for m in modules)
    by_dotted = {m.dotted: m.short for m in modules}
    short_edges = {
        by_dotted[dotted]: sorted(by_dotted[t] for t in targets)
        for dotted, targets in edges.items()
    }

    label_width = max(len(n) for n in names) + 3
    header = " " * label_width
    starts: dict[str, int] = {}
    for name in names:
        starts[name] = len(header)
        header += name + "  "
    lines = ["```", header.rstrip()]

    for row in names:
        rendered = row.ljust(label_width)
        for column in names:
            mark = "X" if column in short_edges.get(row, ()) else "."
            position = starts[column] + (len(column) - 1) // 2
            rendered = rendered.ljust(position) + mark
        lines.append(rendered.rstrip())

    total = sum(len(v) for v in short_edges.values())
    lines.append("```")
    lines.append("")
    lines.append(f"Rows import columns. Edges, {total} total:")
    lines.append("")
    lines.append("```")
    importer_width = max(len(n) for n in names) + 1
    for name in names:
        targets = short_edges.get(name, [])
        if targets:
            lines.append(f"{name.ljust(importer_width)}-> {', '.join(targets)}")
    lines.append("```")
    lines.append("")

    cycles = find_cycles({m.dotted: edges[m.dotted] for m in modules})
    if cycles:
        rendered_cycles = "; ".join(
            " -> ".join(by_dotted[n] for n in cycle) + f" -> {by_dotted[cycle[0]]}"
            for cycle in cycles
        )
        lines.append(f"Cycles of any length: **{len(cycles)}**. {rendered_cycles}.")
    else:
        lines.append(
            "Cycles of any length: **none**. Checked by depth-first search over the "
            "whole graph, not by looking for mutual pairs. A three-module cycle is the "
            "one that actually happens and a pair check answers 'none' in its presence."
        )
    lines.append("")
    lines.append(
        "This matrix is generated from the import statements in `src/` and describes "
        "the modules that exist today. What a change of one module asks of the parts "
        "that receive from it is the cascade of DSM.md, generated from the model's "
        "connections."
    )
    return lines


def render_runtime_edges(modules: list[ModuleFacts]) -> list[str]:
    """Decorator-bound registrations: what the import graph structurally cannot see.

    A decorator that puts a function into a registry dispatched at call time
    is an edge no import expresses. When this table is empty, that emptiness
    is the finding: the import graph is the complete dispatch story.
    """
    grouped: dict[tuple[str, str], list[DecoratorFacts]] = {}
    for module in modules:
        for decorator in module.decorators:
            grouped.setdefault((decorator.dotted, decorator.module_rel), []).append(
                decorator
            )

    lines = ["| Registry | Bound in | Applications | Functions |", "|---|---|---|---|"]
    for (dotted, module_rel), applications in sorted(grouped.items()):
        functions = {d.function for d in applications}
        lines.append(
            f"| `{dotted}` | `{module_rel}` | {len(applications)} | {len(functions)} |"
        )
    lines.append("")
    if not grouped:
        lines.append(
            "**No runtime-bound edges.** Every decorator in `src/` is one of the inert "
            "set (`dataclass`, `staticmethod`, `property` and their kin), which bind "
            "nothing into a dispatch registry. The dependency matrix above is therefore "
            "the complete dispatch story for this system: nothing is bound at runtime "
            "that the import graph cannot see. This table exists so that the day a "
            "registry appears, it shows up here as a row rather than as silence."
        )
        lines.append("")
    lines.append(
        "**Source-derived. Nothing here is evidence about a running process.** These "
        "are decorator applications counted in the source text. `Applications` exceeds "
        "`Functions` where one function carries several non-inert decorators."
    )
    return lines


def source_fingerprint(modules: list[ModuleFacts], empty: list[ModuleFacts]) -> str:
    """SHA-256 over the analysed files, path and length included.

    A CONTENT HASH, NOT A GIT SHA AND NOT A TIMESTAMP, and both alternatives are
    traps rather than preferences. A git sha describes the last commit while
    the working tree here is routinely dirty, so the document would claim a
    currency it does not have, the exact class of defect it is meant to
    detect. A timestamp changes on every run, which destroys idempotence and
    makes every regeneration a diff.

    Path and byte length are hashed alongside the content so that renaming a
    module, or moving a line between two files, changes the digest.
    Concatenating contents alone would not.

    Line endings are normalised to LF before hashing, and the length is taken
    from the normalised bytes. Without that the digest records the checkout
    configuration of whichever machine generated it rather than the content,
    so the same tree hashes differently on Windows and on a Linux runner and
    the check fails for a reason unrelated to what it checks. A check that
    fails spuriously gets deleted, and the staleness detection goes with it.
    """
    return content_fingerprint([(m.rel_path, m.source) for m in modules + empty])


def content_fingerprint(files: list[tuple[str, bytes]]) -> str:
    """SHA-256 over (path, bytes) pairs, in path order, as ``source_fingerprint`` hashes.

    Any file, not only a parsed module: the model tool hashes every file its
    components table counts, the compiled core's sources among them (prompt
    119). Line endings are normalised to LF first, for the reason
    ``source_fingerprint`` gives.
    """
    digest = hashlib.sha256()
    for rel_path, raw in sorted(files):
        source = raw.replace(b"\r\n", b"\n")
        digest.update(rel_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(source)).encode("ascii"))
        digest.update(b"\0")
        digest.update(source)
        digest.update(b"\0")
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """``--check``: the system model's views are current, the system map among them.

    The regions this script wrote into docs/SYSTEM.md are the model's view
    COMPONENTS.md since prompt 119, and their check is the model tool's
    ``views --check``, which starts no kernel. Exit 0 when current, 1 when a
    view is stale or the reconciliation fails, 3 on a structural fault.
    """
    parser = argparse.ArgumentParser(
        description="Check the system model's generated views, the system map among them."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        required=True,
        help="Read-only: run scripts/sysml_tool.py views --check.",
    )
    parser.parse_args(argv)
    # The model tool imports this module, so it is imported here, at the call.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import sysml_tool

    return sysml_tool.main(["views", "--check"])


if __name__ == "__main__":
    raise SystemExit(main())

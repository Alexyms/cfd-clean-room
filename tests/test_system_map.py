"""The source tree's reading for the system model, checked where its failures occur.

Ported with scripts/gen_system_map.py from the Agora repository
(tests/test_system_map.py at commit 8c15330fa8869805bfc2210f5410db6a63bc064d).
Since prompt 119 the script writes nothing: docs/SYSTEM.md, whose regions it
regenerated, is archived, and the regions are the model's view COMPONENTS.md,
which scripts/sysml_tool.py renders with the functions here and
``views --check`` compares (tests/test_sysml_tool.py, ``TestViews``). The
tests of the markers, the splice, the annotations file and the real document
went with them; what remains is checked here: the reading parses and never
imports, the fingerprint is a content hash, the identifier pattern is the
register's, the runtime edges table says when it is empty, and ``--check``
is the model tool's views check.

Every check that could pass vacuously carries a control: a fingerprint that
hashes nothing is stable, so it is paired with an edit that must move it.
The fixture trees are temporary directories, never src/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import gen_system_map  # noqa: E402 -- scripts/ is not a package; path set above

pytestmark = pytest.mark.unit


def write_tree(root: Path, modules: dict[str, str] | None = None) -> Path:
    """A miniature src/ package under ``root``; returns its source root.

    Deliberately not a copy of the real one. A fixture that mirrored src/
    would fail every time somebody added a module.
    """
    modules = modules or {
        "src/alpha.py": "import src.beta\n\n\ndef f():\n    return 1\n",
        "src/beta.py": "VALUE = 2\n",
        "src/__init__.py": "",
    }
    for rel, body in modules.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8", newline="")
    return root / "src"


def digest(root: Path) -> str:
    """The source fingerprint of the tree under ``root``."""
    described, empty = gen_system_map.discover_modules(root / "src", root)
    return gen_system_map.source_fingerprint(described, empty)


class TestTheReadingParsesAndNeverImports:
    """A guard that runs underneath the thing it guards is not a guard.

    Importing src.solver_staggered to describe it would make the reading fail
    exactly when the solver is broken, the moment its output matters most.
    """

    def test_a_module_that_explodes_on_import_is_still_described(self, tmp_path):
        """The behavioural control, not a grep for the word `import`.

        This module cannot be imported without raising. It parses perfectly
        well, so a parsing reader describes it and an importing one dies.
        """
        source = write_tree(
            tmp_path,
            {
                "src/__init__.py": "",
                "src/landmine.py": (
                    "raise RuntimeError('this module cannot be imported')\n"
                    "import src.other\n"
                    "\n\ndef unreachable():\n    return 1\n"
                ),
                "src/other.py": "VALUE = 1\n",
            },
        )
        described, empty = gen_system_map.discover_modules(source, tmp_path)
        assert [m.rel_path for m in described] == ["src/landmine.py", "src/other.py"]
        assert [m.rel_path for m in empty] == ["src/__init__.py"]
        assert gen_system_map.internal_edges(described) == {
            "src.landmine": {"src.other"},
            "src.other": set(),
        }
        assert "src.landmine" not in sys.modules

    def test_a_module_that_does_not_parse_stops_the_reading_and_names_the_file(
        self, tmp_path
    ):
        """The other half. Parsing is not a way of tolerating anything."""
        source = write_tree(
            tmp_path,
            {"src/__init__.py": "", "src/broken.py": "def f(:\n    pass\n"},
        )
        with pytest.raises(gen_system_map.GeneratorError, match=r"broken\.py"):
            gen_system_map.discover_modules(source, tmp_path)

    def test_a_three_module_cycle_is_found(self, tmp_path):
        """The cycle a pair check misses, found by the depth-first search."""
        source = write_tree(
            tmp_path,
            {
                "src/a.py": "import src.b\n",
                "src/b.py": "import src.c\n",
                "src/c.py": "import src.a\n",
                "src/d.py": "import src.a\n",
            },
        )
        described, _ = gen_system_map.discover_modules(source, tmp_path)
        cycles = gen_system_map.find_cycles(gen_system_map.internal_edges(described))
        assert cycles == [("src.a", "src.b", "src.c")]


class TestTheFingerprintIsAContentHash:
    def test_two_readings_produce_the_same_digest(self, tmp_path):
        """A timestamp would fail this, which is exactly why it is not a timestamp."""
        write_tree(tmp_path)
        assert digest(tmp_path) == digest(tmp_path)

    def test_editing_a_source_file_changes_the_digest(self, tmp_path):
        """The control for the test above: an edit must move it."""
        write_tree(tmp_path)
        before = digest(tmp_path)
        (tmp_path / "src" / "beta.py").write_text("VALUE = 3\n", encoding="utf-8")
        assert digest(tmp_path) != before

    def test_moving_a_line_between_two_files_changes_the_digest(self, tmp_path):
        """The control for hashing paths and lengths alongside content.

        Concatenating file contents and hashing the result would answer
        identically here: the same bytes, in the same order, in a differently
        shaped tree.
        """
        modules = {
            "src/__init__.py": "",
            "src/one.py": "A = 1\nB = 2\n",
            "src/two.py": "C = 3\n",
        }
        write_tree(tmp_path, modules)
        before = digest(tmp_path)
        (tmp_path / "src" / "one.py").write_text("A = 1\n", encoding="utf-8")
        (tmp_path / "src" / "two.py").write_text("B = 2\nC = 3\n", encoding="utf-8")
        assert digest(tmp_path) != before

    def test_the_digest_ignores_line_endings_and_the_order_files_arrive_in(self):
        """A Windows checkout and a Linux runner hash the same tree the same."""
        files = [("src/a.py", b"A = 1\nB = 2\n"), ("src/b.py", b"C = 3\n")]
        crlf = [(path, raw.replace(b"\n", b"\r\n")) for path, raw in reversed(files)]
        assert gen_system_map.content_fingerprint(
            crlf
        ) == gen_system_map.content_fingerprint(files)
        assert gen_system_map.content_fingerprint(
            [("src/a.py", b"A = 1\n")]
        ) != gen_system_map.content_fingerprint(files)


class TestTheRequirementPatternMatchesThisRegister:
    """The identifier scheme was widened from the origin's REQ-AGORA-nnn.

    Asserted against what the register contains, in both directions; the
    model tool reads every cited identifier with it.
    """

    @pytest.mark.parametrize(
        "identifier",
        ["REQ-S01", "REQ-T10", "REQ-C04", "REQ-A06", "REQ-V03", "REQ-N03", "REQ-S12.1"],
    )
    def test_every_prefix_in_the_register_is_accepted(self, identifier):
        assert gen_system_map.REQ_RE.fullmatch(identifier)

    @pytest.mark.parametrize(
        "identifier",
        [
            "REQ-AGORA-001",
            "REQ-S1",
            "REQ-S001",
            "REQ-s01",
            "REQ-01",
            "VAL-001",
            "REQ-S12.",
            "REQ-S12.a",
        ],
    )
    def test_shapes_outside_the_scheme_are_rejected(self, identifier):
        assert gen_system_map.REQ_RE.fullmatch(identifier) is None


class TestTheRuntimeEdgesTableSaysWhenItIsEmpty:
    """An empty table is a finding, and the view has to say so in words."""

    def test_an_inert_only_tree_renders_the_no_edges_statement(self, tmp_path):
        source = write_tree(
            tmp_path,
            {
                "src/__init__.py": "",
                "src/plain.py": (
                    "from dataclasses import dataclass\n\n\n@dataclass\nclass P:\n"
                    "    x: int\n\n    @property\n    def y(self) -> int:\n"
                    "        return self.x\n"
                ),
            },
        )
        described, _ = gen_system_map.discover_modules(source, tmp_path)
        region = "\n".join(gen_system_map.render_runtime_edges(described))
        assert "No runtime-bound edges" in region
        assert "complete dispatch story" in region
        assert "Source-derived" in region

    def test_a_non_inert_decorator_becomes_a_row_instead(self, tmp_path):
        """The control: the statement must disappear the moment a registry appears."""
        source = write_tree(
            tmp_path,
            {
                "src/__init__.py": "",
                "src/registry.py": (
                    "import functools\n\n\ndef register(fn):\n    return fn\n\n\n"
                    "@register\ndef bound():\n    return 1\n"
                ),
            },
        )
        described, _ = gen_system_map.discover_modules(source, tmp_path)
        region = "\n".join(gen_system_map.render_runtime_edges(described))
        assert "| `register` | `src/registry.py` | 1 | 1 |" in region
        assert "No runtime-bound edges" not in region


class TestTheCheckIsTheModelsViewsCheck:
    """``--check`` runs ``sysml_tool.py views --check`` and returns its status."""

    @pytest.mark.parametrize("status", [0, 1, 3])
    def test_the_check_returns_the_views_checks_status(self, monkeypatch, status):
        import sysml_tool

        calls: list[list[str]] = []

        def fake(argv: list[str]) -> int:
            calls.append(argv)
            return status

        monkeypatch.setattr(sysml_tool, "main", fake)
        assert gen_system_map.main(["--check"]) == status
        assert calls == [["views", "--check"]]

    def test_without_the_check_flag_nothing_runs(self, monkeypatch):
        """The script writes nothing, so a call without ``--check`` is refused."""
        import sysml_tool

        monkeypatch.setattr(sysml_tool, "main", lambda argv: pytest.fail("ran"))
        with pytest.raises(SystemExit) as refused:
            gen_system_map.main([])
        assert refused.value.code == 2

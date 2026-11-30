"""Whether this branch changes a test that asserts a stored hash.

    python docs/reports/probe99/hash99.py

Writes ``results/builder99/hash_tests.json``. For every test module the branch
changes, each function or method at the merge base with main whose source holds
a stored hash (a 64-digit hexadecimal literal, ``sha256`` or ``hexdigest``) is
compared with the function of the same qualified name at HEAD, source for
source. The record lists them and the ones that differ; "every stored hash test
unchanged" holds when that list is empty. Run on Windows, where git is.
"""

import ast
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "results" / "builder99" / "hash_tests.json"
BASE_REF = "origin/main"
HASH = re.compile(r"[0-9a-f]{64}|sha256|hexdigest")


def git(*args: str) -> str:
    """The output of one git command in the checkout."""
    done = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return done.stdout


def functions(source: str) -> dict[str, str]:
    """Every function and method of a module by qualified name, with its source."""
    tree = ast.parse(source)
    out: dict[str, str] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}{child.name}"
                out[name] = ast.get_source_segment(source, child) or ""
                visit(child, f"{name}.")
            elif isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.")

    visit(tree, "")
    return out


def main() -> int:
    """Write the record."""
    head = git("rev-parse", "HEAD").strip()
    base = git("merge-base", BASE_REF, "HEAD").strip()
    changed = [
        p
        for p in git("diff", "--name-only", base, "HEAD", "--", "tests").split()
        if p.endswith(".py")
    ]
    checked, differ = [], []
    for path in changed:
        try:
            before = git("show", f"{base}:{path}")
        except subprocess.CalledProcessError:
            continue
        after = git("show", f"HEAD:{path}")
        old, new = functions(before), functions(after)
        for name, text in old.items():
            if not HASH.search(text):
                continue
            entry = f"{path}::{name}"
            checked.append(entry)
            if new.get(name) != text:
                differ.append(entry)
    record = {
        "base": base,
        "head": head,
        "changed test modules": changed,
        "functions holding a stored hash at the base": checked,
        "changed by the branch": differ,
        "unchanged": not differ,
    }
    OUT.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"{len(checked)} functions hold a stored hash; changed: {differ or 'none'}")
    return 0 if not differ else 1


if __name__ == "__main__":
    raise SystemExit(main())

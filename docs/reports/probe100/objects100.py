"""Prompt 100: the CPU core's object code before and after the shared mark.

    python3 docs/reports/probe100/objects100.py BASE_LIB HEAD_LIB OUT.json

BASE_LIB and HEAD_LIB are two builds of ``libcfdcore.a`` under the same flags
(``docs/reports/probe100/CMakeLists.txt`` with ``CPU100_ONLY``): main's core and
the checkout's. Each object's functions are disassembled by ``objdump -dr
--no-show-raw-insn`` and compared function by function, the instructions with
their addresses taken out, so that a function moved within its object reads the
same. In a relocatable object a call or a load from the constants carries a
placeholder, and what it refers to is in the relocation record that ``-r``
prints after the instruction; each relocation's type, target and addend stay in
the compared text, so that a changed callee or constant shows (review 100's S2).
Run under WSL2, where binutils is.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ADDRESS = re.compile(
    r"^\s*[0-9a-f]+:\s*"
)  # an instruction's address, or a relocation's offset
TARGET = re.compile(r"\b[0-9a-f]+ <([^>+]+)(\+0x[0-9a-f]+)?>")
SYMBOL = re.compile(r"^[0-9a-f]+ <(.+)>:$")


def functions(library: Path) -> dict[str, dict[str, list[str]]]:
    """Per object of the archive, each function's instructions, addresses removed."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["ar", "x", str(library)], cwd=tmp, check=True)
        out: dict[str, dict[str, list[str]]] = {}
        for obj in sorted(Path(tmp).glob("*.o")):
            text = subprocess.run(
                ["objdump", "-d", "-r", "--no-show-raw-insn", str(obj)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            symbols: dict[str, list[str]] = {}
            current = None
            for line in text.splitlines():
                match = SYMBOL.match(line)
                if match:
                    current = match.group(1)
                    symbols[current] = []
                elif current is not None and ADDRESS.match(line):
                    body = ADDRESS.sub("", line)
                    symbols[current].append(TARGET.sub(r"<\1>", body).strip())
            out[obj.name] = symbols
        return out


def main() -> int:
    """Compare the two archives and write the record."""
    base_lib, head_lib, out_path = (Path(a) for a in sys.argv[1:4])
    base, head = functions(base_lib), functions(head_lib)
    record: dict[str, object] = {"objects": {}}
    for name in sorted(set(base) | set(head)):
        b, h = base.get(name, {}), head.get(name, {})
        record["objects"][name] = {
            "functions_base": len(b),
            "functions_head": len(h),
            "same": sorted(f for f in set(b) & set(h) if b[f] == h[f]),
            "differ": sorted(f for f in set(b) & set(h) if b[f] != h[f]),
            "only_base": sorted(set(b) - set(h)),
            "only_head": sorted(set(h) - set(b)),
        }
    objects = record["objects"]
    record["functions_compared"] = sum(
        len(o["same"]) + len(o["differ"]) for o in objects.values()
    )
    record["functions_differ"] = sum(len(o["differ"]) for o in objects.values())
    record["only_head"] = {
        k: o["only_head"] for k, o in objects.items() if o["only_head"]
    }
    record["only_base"] = {
        k: o["only_base"] for k, o in objects.items() if o["only_base"]
    }
    Path(out_path).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(
        f"{record['functions_compared']} functions compared, "
        f"{record['functions_differ']} differ; only in head: {record['only_head']}; "
        f"only in base: {record['only_base']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

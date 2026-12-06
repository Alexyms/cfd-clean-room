"""Prompt 106, section 1: the device's allocations filled with a poison byte, in a copy of core/.

    python docs/reports/probe106/poison106.py TREE

Edits the copy of ``core/`` under TREE (never the checkout's): every device arena
(``cudaMalloc`` in ``run.cu``, the run's and an interval's) is filled with the byte
named by ``CFD_PROBE106_POISON`` (for example ``0xff``, which makes every double a
NaN and every word -1) as soon as it is allocated, and every pinned host buffer
(``run.cu``, ``march.cu``, ``pressure.cu``) likewise. Unset, the copy is the
checkout's code. With it set, a result that rests on memory nothing has written
reads the poison instead of what the driver happened to give, and the parity
tests, which compare the device's bits with the CPU core's, fail on it.
``poison_build.sh`` (beside this file) builds the copy, ``poison_check.sh`` checks
that the fill takes effect (``poison_check.cpp``), and ``poison_run.sh`` runs CTest's
``cuda`` label and the device's parity modules under each poison byte.
"""

import sys
from pathlib import Path

HELPER = """
#include <cstdlib>
#include <cstring>

namespace cfdcore::cuda::probe106 {
// The poison byte, or -1 when CFD_PROBE106_POISON is unset.
inline int poison_byte() {
    static const int byte = [] {
        const char* v = std::getenv("CFD_PROBE106_POISON");
        return v == nullptr ? -1 : static_cast<int>(std::strtol(v, nullptr, 0) & 0xff);
    }();
    return byte;
}
inline void poison_device(void* p, std::size_t bytes) {
    if (poison_byte() >= 0 && p != nullptr) {
        cudaMemset(p, poison_byte(), bytes);
        cudaDeviceSynchronize();
    }
}
inline void poison_host(void* p, std::size_t bytes) {
    if (poison_byte() >= 0 && p != nullptr) {
        std::memset(p, poison_byte(), bytes);
    }
}
}  // namespace cfdcore::cuda::probe106
"""


def replace(path: Path, old: str, new: str) -> None:
    """Replace the one occurrence of old in path, refusing a miss."""
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (path, old[:60], text.count(old))
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def main() -> None:
    """Apply the edit to the copy under argv[1]."""
    src = Path(sys.argv[1]) / "core" / "cuda" / "src"
    helper = src / "poison106.cuh"
    helper.write_text(
        "#pragma once\n#include <cuda_runtime.h>\n" + HELPER, encoding="utf-8"
    )
    run = src / "run.cu"
    text = run.read_text(encoding="utf-8")
    first_include = text.index("#include")
    run.write_text(
        text[:first_include] + '#include "poison106.cuh"\n' + text[first_include:],
        encoding="utf-8",
        newline="\n",
    )
    replace(
        run,
        "    state->arena = static_cast<char*>(arena);\n    state->capacity = arena_bytes;\n",
        "    probe106::poison_device(arena, arena_bytes);\n"
        "    state->arena = static_cast<char*>(arena);\n    state->capacity = arena_bytes;\n",
    )
    replace(
        run,
        "    state->pinned = static_cast<std::int64_t*>(pinned);\n",
        "    probe106::poison_host(pinned, device_resources::pinned_words * sizeof(std::int64_t));\n"
        "    state->pinned = static_cast<std::int64_t*>(pinned);\n",
    )
    text = run.read_text(encoding="utf-8")
    old = 's = detail::status_of(cudaMalloc(&arena, bytes), "cudaMalloc (interval)");\n'
    assert text.count(old) == 1
    run.write_text(
        text.replace(
            old,
            old
            + "    if (s.ok()) {\n        probe106::poison_device(arena, bytes);\n    }\n",
        ),
        encoding="utf-8",
        newline="\n",
    )
    march = src / "march.cu"
    text = march.read_text(encoding="utf-8")
    first_include = text.index("#include")
    text = text[:first_include] + '#include "poison106.cuh"\n' + text[first_include:]
    for target, size in (
        ("s->pinned_report.data", "report_size * sizeof(double)"),
        ("s->pinned_rows.data", "chunk * row_size * sizeof(double)"),
        ("s->pinned_asked", "sizeof(std::int64_t)"),
    ):
        old = f"cudaMallocHost(&{target}, {size})"
        assert text.count(old) == 1, old
        # The call's status is kept; the buffer is filled when it was given.
        text = text.replace(
            old,
            f"[&] {{ const cudaError_t e = cudaMallocHost(&{target}, {size}); "
            f"if (e == cudaSuccess) probe106::poison_host({target}, {size}); return e; }}()",
        )
    march.write_text(text, encoding="utf-8", newline="\n")
    pressure = src / "pressure.cu"
    text = pressure.read_text(encoding="utf-8")
    first_include = text.index("#include")
    text = text[:first_include] + '#include "poison106.cuh"\n' + text[first_include:]
    old = (
        "cudaHostAlloc(&p, std::max<std::size_t>(1, n) * sizeof(T),\n"
        "                                                         cudaHostAllocDefault)"
    )
    assert text.count(old) == 1
    text = text.replace(
        old,
        "[&] { const cudaError_t e = cudaHostAlloc(&p, std::max<std::size_t>(1, n) * sizeof(T), "
        "cudaHostAllocDefault); if (e == cudaSuccess) probe106::poison_host(p, "
        "std::max<std::size_t>(1, n) * sizeof(T)); return e; }()",
    )
    pressure.write_text(text, encoding="utf-8", newline="\n")
    print("poisoned", src)


if __name__ == "__main__":
    main()

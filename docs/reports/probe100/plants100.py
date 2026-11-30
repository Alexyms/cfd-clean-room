"""Prompt 100's planted defects: each one an exact-text edit in a copy of the tree.

    python3 docs/reports/probe100/plants100.py linux OUT.json [NAME ...]    # under WSL2
    python docs/reports/probe100/plants100.py windows OUT.json [NAME ...]   # on Windows

Linux: the device module's plants. The checkout's ``core/`` is copied to
``~/plants100/core`` and built once there (CUDA on, the tests on, the Python
module off); each plant is applied, the test program rebuilt, and the ``cuda``
tests run with ``CFD_REQUIRE_CUDA=1``; the plant is then taken out. Caught: the
build fails, or a test fails.

Windows: section 0's plants of the comparator. The checkout's tracked
``src scripts tests configs validation pyproject.toml`` are copied to
``results/builder100/s0tree``; each plant is applied there and
``tests/test_compare_runs.py`` run with the copy first on the path. Caught: a
test fails.

A plant whose text is not found exactly once is refused, so that a plant
cannot pass by not applying. A plant must still build under the core's
-Werror: one that would leave a name unused uses it (a ``(void)`` cast, or a
clause that never decides), so that the tests, not a warning, catch it. A
plant meant to fail the build (a shared mark dropped) is recorded as caught
by the build.
"""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NVCC = "/usr/local/cuda-13.3/bin/nvcc"

RUN = "core/cuda/src/run.cu"
RUN_H = "core/cuda/include/cfdcore/cuda/run.hpp"
RED = "core/cuda/src/reductions.cu"
PLANTED = "core/cuda/src/planted.cu"
SCALAR = "core/include/cfdcore/scalar.hpp"
LANES = "core/include/cfdcore/lanes.hpp"
CMP = "scripts/compare_runs.py"

# (name, what the plant does, file, old, new)
LINUX = [
    (
        "stride_swapped",
        "the device's stride per direction read from the other direction",
        RUN,
        "        out.cell_stride[d] = fields.cell_stride(d);\n",
        "        out.cell_stride[d] = fields.cell_stride(D - 1 - d);\n",
    ),
    (
        "low_face_by_cells",
        "the device's low face of a cell found by the cell count, not the stride times it",
        RUN_H,
        "        return cell + (cell / (cell_stride[d] * cells[d])) * cell_stride[d];\n",
        "        return cell + (cell / cells[d]) * cell_stride[d];\n",
    ),
    (
        "pairwise_split_off_by_one",
        "the pairwise tree's split one element past NumPy's",
        RED,
        "    half -= half % unroll;\n    const std::int64_t l",
        "    half -= half % unroll;\n    half += 1;\n    const std::int64_t l",
    ),
    (
        "blocks_out_of_order",
        "the blocks' sums added to 0.0 from the last block",
        RED,
        "        for (std::int64_t k = 0; k < blocks; ++k) {\n            total += values[roots[k]];",
        "        for (std::int64_t k = blocks; k-- > 0;) {\n            total += values[roots[k]];",
    ),
    (
        "max_drops_nan",
        "the maximum's comparison dropping a NaN",
        RED,
        "    return (v > m || v != v) ? v : m;\n",
        "    return v > m ? v : m;\n",
    ),
    (
        "max_nan_not_canonical",
        "the maximum returning the NaN it met, not the quiet NaN",
        RED,
        "        *result = m != m ? CFDCORE_BIT_CAST(double, quiet_nan_bits) : m;\n",
        "        (void)quiet_nan_bits;\n        *result = m;\n",
    ),
    (
        "flag_one_late",
        "the while node's flag set from the iteration before",
        PLANTED,
        "    state[go_word] = go;\n    if constexpr (InGraph) {\n"
        "        cudaGraphSetConditional(handle, go ? 1u : 0u);\n",
        "    const bool before = state[go_word] != 0;\n    state[go_word] = go;\n"
        "    if constexpr (InGraph) {\n        cudaGraphSetConditional(handle, before ? 1u : 0u);\n",
    ),
    (
        "west_from_the_row_below",
        "the device's west neighbour of a row's first cell read from the cell before it",
        PLANTED,
        "    const double x_west = i > 0 ? x[cell - sx] : 0.0;\n",
        "    const double x_west = cell > 0 ? x[cell - sx] : 0.0;\n",
    ),
    (
        "graph_not_rerecorded",
        "a graph replayed on its old arrays when its key changed",
        RUN,
        "    return slot.exec != nullptr && slot.key == key;\n",
        "    return slot.exec != nullptr || key.empty();\n",
    ),
    (
        "arena_not_freed",
        "the run's arena not freed when it ends",
        RUN,
        "    if (arena != nullptr) {\n        cudaFree(arena);\n    }\n",
        "    (void)arena;\n",
    ),
    (
        "out_of_memory_not_named",
        "every CUDA error read as a device error, the memory's exhaustion among them",
        RUN,
        "    out.code = error == cudaErrorMemoryAllocation ? status_code::out_of_memory\n"
        "                                                  : status_code::device_error;\n",
        "    out.code = status_code::device_error;\n",
    ),
    (
        "mark_dropped_np_maximum",
        "the shared mark dropped from np_maximum, which the device's face value calls",
        SCALAR,
        "CFDCORE_INLINE CFDCORE_SHARED double np_maximum(double a, double b) {",
        "CFDCORE_INLINE double np_maximum(double a, double b) {",
    ),
    (
        "mark_dropped_keep",
        "the shared mark dropped from lanes::keep, which the planted solve calls",
        LANES,
        "CFDCORE_INLINE CFDCORE_SHARED double keep(mask m, double value) {",
        "CFDCORE_INLINE double keep(mask m, double value) {",
    ),
]

WINDOWS = [
    (
        "s0_settings_dropped",
        "the fingerprint of the room alone, without the transport and particle sections",
        CMP,
        "    for section in (*ROOM_SECTIONS, *SETTING_SECTIONS):\n",
        "    for section in ROOM_SECTIONS:\n",
    ),
    (
        "s0_transport_dropped",
        "the fingerprint without the transport section",
        CMP,
        'SETTING_SECTIONS = ("transport", "particles")\n',
        'SETTING_SECTIONS = ("particles",)\n',
    ),
    (
        "s0_particles_dropped",
        "the fingerprint without the particles section",
        CMP,
        'SETTING_SECTIONS = ("transport", "particles")\n',
        'SETTING_SECTIONS = ("transport",)\n',
    ),
    (
        "cmp_bitwise_capped_self",
        "the bitwise flag not reading the cap flags (test 99 S2)",
        CMP,
        "        and same_bytes(counts_r.capped, counts_o.capped)\n",
        "        and same_bytes(counts_r.capped, counts_r.capped)\n",
    ),
    (
        "cmp_bitwise_steps_self",
        "the bitwise flag not reading the counts' steps (test 99 S2)",
        CMP,
        "        and same_bytes(counts_r.steps, counts_o.steps)\n",
        "        and same_bytes(counts_r.steps, counts_r.steps)\n",
    ),
    (
        "cmp_bound_strict",
        "a difference equal to its bound not explained (test 99 S2)",
        CMP,
        "            elif not value <= bound:\n",
        "            elif not value < bound:\n",
    ),
    (
        "cmp_more_counts_as_flips",
        "the count of differing steps taken as those with more sweeps alone (test 99 S2)",
        CMP,
        "            differ = self.flips.differ[k] if k < len(self.flips.differ) else 0\n",
        "            differ = self.flips.more[k] if k < len(self.flips.more) else 0\n",
    ),
]


def commit() -> str:
    """The checkout's HEAD, read from .git."""
    head = (ROOT / ".git" / "HEAD").read_text(encoding="utf-8").strip()
    if head.startswith("ref: "):
        path = ROOT / ".git" / head[5:]
        if path.exists():
            return path.read_text(encoding="utf-8").strip()[:7]
        for line in (
            (ROOT / ".git" / "packed-refs").read_text(encoding="utf-8").splitlines()
        ):
            if line.endswith(head[5:]):
                return line.split()[0][:7]
    return head[:7]


def apply(tree: Path, path: str, old: str, new: str) -> bytes:
    """The plant applied; returns the file's bytes before it."""
    target = tree / path
    raw = target.read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if text.count(old) != 1:
        raise SystemExit(
            f"plants100: the text of a plant in {path} is found {text.count(old)} times"
        )
    target.write_bytes(text.replace(old, new).encode("utf-8"))
    return raw


def failures(text: str) -> list[str]:
    """The failed tests a run's output names."""
    names = []
    for line in text.splitlines():
        line = line.strip()
        if (
            line.startswith("[  FAILED  ]")
            and "listed below" not in line
            and " ms)" in line
        ):
            names.append(line.split()[3])
        elif line.startswith("FAILED "):
            names.append(line.split()[1].split(" - ")[0])
    return sorted(set(names))


def linux(names: list[str]) -> list[dict]:
    """The device plants, in a copy of core/ built once."""
    home = Path.home() / "plants100"
    tree = home / "tree"
    build = home / "build"
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    shutil.copytree(ROOT / "core", tree / "core")
    configure = [
        "cmake",
        "-S",
        str(tree / "core"),
        "-B",
        str(build),
        "-G",
        "Ninja",
        "-DCFD_CORE_CUDA=ON",
        f"-DCMAKE_CUDA_COMPILER={NVCC}",
        "-DCFD_CORE_PYTHON=OFF",
        "-DCFD_CORE_WERROR=ON",
    ]
    subprocess.run(configure, check=True, capture_output=True)
    env = {**os.environ, "CFD_REQUIRE_CUDA": "1"}

    def build_and_test() -> tuple[bool, list[str], str]:
        made = subprocess.run(
            ["cmake", "--build", str(build), "--target", "cfdcore_cuda_tests"],
            capture_output=True,
            text=True,
        )
        if made.returncode != 0:
            errors = [line for line in made.stdout.splitlines() if "error" in line]
            return False, [], errors[0][:300] if errors else "the build failed"
        ran = subprocess.run(
            [str(build / "cfdcore_cuda_tests")],
            capture_output=True,
            text=True,
            env=env,
            timeout=1800,
        )
        return ran.returncode == 0, failures(ran.stdout), ""

    ok, failed, _ = build_and_test()
    if not ok:
        raise SystemExit(f"plants100: the unplanted tree fails: {failed}")
    rows = []
    for name, what, path, old, new in LINUX:
        if names and name not in names:
            continue
        raw = apply(tree, path, old, new)
        try:
            ok, failed, build_error = build_and_test()
        finally:
            (tree / path).write_bytes(raw)
        rows.append(
            {
                "name": name,
                "what": what,
                "file": path,
                "caught": not ok,
                "by": "the build" if build_error else "tests",
                "build_error": build_error,
                "failed": failed,
            }
        )
        print(
            name, "caught" if not ok else "SURVIVED", build_error or failed, flush=True
        )
    ok, failed, _ = build_and_test()
    if not ok:
        raise SystemExit(f"plants100: the tree after the plants fails: {failed}")
    return rows


def windows(names: list[str]) -> list[dict]:
    """Section 0's comparator plants, in a copy of the tracked Python tree."""
    tree = ROOT / "results" / "builder100" / "s0tree"
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    listed = subprocess.run(
        [
            "git",
            "ls-files",
            "src",
            "scripts",
            "tests",
            "configs",
            "validation",
            "pyproject.toml",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    for rel in listed:
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, tree / rel)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(tree)}
    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_compare_runs.py",
        "-q",
        "--tb=no",
        "-p",
        "no:cacheprovider",
        "-rf",
    ]
    rows = []
    for name, what, path, old, new in WINDOWS:
        if names and name not in names:
            continue
        raw = apply(tree, path, old, new)
        try:
            ran = subprocess.run(
                command, cwd=tree, env=env, capture_output=True, text=True
            )
        finally:
            (tree / path).write_bytes(raw)
        rows.append(
            {
                "name": name,
                "what": what,
                "file": path,
                "caught": ran.returncode != 0,
                "by": "tests",
                "failed": failures(ran.stdout),
                "summary": ran.stdout.strip().splitlines()[-1]
                if ran.stdout.strip()
                else "",
            }
        )
        print(
            name,
            "caught" if ran.returncode else "SURVIVED",
            rows[-1]["failed"],
            flush=True,
        )
    return rows


def main() -> int:
    """Run one platform's plants and write the record."""
    platform, out = sys.argv[1], Path(sys.argv[2])
    names = sys.argv[3:]
    started = datetime.now().isoformat(timespec="seconds")
    rows = linux(names) if platform == "linux" else windows(names)
    record = {
        "kind": "plants",
        "platform": platform,
        "commit": commit(),
        "started": started,
        "ended": datetime.now().isoformat(timespec="seconds"),
        "plants": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    survived = [r["name"] for r in rows if not r["caught"]]
    print(f"{len(rows) - len(survived)} of {len(rows)} caught; survived: {survived}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

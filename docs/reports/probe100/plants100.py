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

The list holds prompt 100's plants and the plants of prompt 100b's round 1: the
tester's graph-key, memory, refusal and stop plants of test 100, each of which
a test now catches.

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
PLANTED_CPP = "core/cuda/src/planted.cpp"
PLANTED_H = "core/cuda/include/cfdcore/cuda/planted.hpp"
SCALAR = "core/include/cfdcore/scalar.hpp"
LANES = "core/include/cfdcore/lanes.hpp"
CMP = "scripts/compare_runs.py"

# The key's loop in run.cu (detail::key_of).
KEY_LOOP = (
    "    for (const device_span& a : arrays) {\n"
    "        key.push_back(reinterpret_cast<std::uintptr_t>(a.data));\n"
    "        key.push_back(a.size);\n"
    "    }\n"
)
# The planted solve's device guard of a refusal of its host arrays, by the array.
NEED = '    need(s.{0}.size(), {1}, "{0}");\n'


def need(array: str, size: str) -> tuple[str, str]:
    """The removal of one of solve_on_host's length checks."""
    return NEED.format(array, size), ""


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
    # ---- round 1 (prompt 100b): the graphs' key
    (
        "key_last_array_only",
        "a graph's key holding its last array alone, so another input into the same output is not recorded again",
        RUN,
        KEY_LOOP,
        "    if (!arrays.empty()) {\n"
        "        const device_span& a = arrays.back();\n"
        "        key.push_back(reinterpret_cast<std::uintptr_t>(a.data));\n"
        "        key.push_back(a.size);\n"
        "    }\n",
    ),
    (
        "key_first_array_only",
        "a graph's key holding its first array alone",
        RUN,
        KEY_LOOP,
        "    if (!arrays.empty()) {\n"
        "        const device_span& a = arrays.front();\n"
        "        key.push_back(reinterpret_cast<std::uintptr_t>(a.data));\n"
        "        key.push_back(a.size);\n"
        "    }\n",
    ),
    (
        "key_addresses_only",
        "a graph's key holding the arrays' addresses without their lengths",
        RUN,
        KEY_LOOP,
        "    for (const device_span& a : arrays) {\n"
        "        key.push_back(reinterpret_cast<std::uintptr_t>(a.data));\n"
        "    }\n",
    ),
    (
        "solve_key_without_start",
        "the planted solve's graph keyed on its output alone, so another start field is not recorded again",
        PLANTED,
        "    const device_span key[] = {start, out};\n",
        "    const device_span key[] = {out, out};\n",
    ),
    (
        "solve_key_without_out",
        "the planted solve's graph keyed on its start alone",
        PLANTED,
        "    const device_span key[] = {start, out};\n",
        "    const device_span key[] = {start, start};\n",
    ),
    # ---- the stop at equality
    (
        "stop_strict",
        "the device's stop met only by a maximum under the stop, not one equal to it",
        PLANTED,
        "    const bool met = *largest <= parameters[stop_at];\n",
        "    const bool met = *largest < parameters[stop_at];\n",
    ),
    (
        "cap_clause_first",
        "the device's cap read before the stop, so a stop met on the cap's last sweep reads capped",
        PLANTED,
        "    if (met) {\n"
        "        state[converged_word] = 1;\n"
        "    } else if (sweeps < cap) {\n"
        "        state[sweeps_word] = sweeps + 1;\n"
        "        go = true;\n"
        "    }\n",
        "    if (sweeps >= cap) {\n"
        "        go = false;\n"
        "    } else if (met) {\n"
        "        state[converged_word] = 1;\n"
        "    } else {\n"
        "        state[sweeps_word] = sweeps + 1;\n"
        "        go = true;\n"
        "    }\n",
    ),
    (
        "host_stop_strict",
        "the CPU core's stop met only by a residual under it, not one equal to it",
        PLANTED_H,
        "    return lanes::mask_of(!(std::fabs(r) <= stop));\n",
        "    return lanes::mask_of(!(std::fabs(r) < stop));\n",
    ),
    (
        "host_cap_clause_first",
        "the CPU core's cap read before the stop, so a stop met on the cap's last sweep reads capped",
        PLANTED_CPP,
        "        if (out == lanes::none) {\n"
        "            result.converged = true;\n"
        "            break;\n"
        "        }\n"
        "        if (result.sweeps >= s.cap) {\n"
        "            break;\n"
        "        }\n",
        "        if (result.sweeps >= s.cap) {\n"
        "            break;\n"
        "        }\n"
        "        if (out == lanes::none) {\n"
        "            result.converged = true;\n"
        "            break;\n"
        "        }\n",
    ),
    # ---- what a run frees, over many runs
    (
        "old_graph_not_freed",
        "a slot's earlier graph not freed when it is recorded again",
        RUN,
        "    slot.clear();\n    slot.graph = graph;\n",
        "    slot.key.clear();\n    slot.graph = graph;\n",
    ),
    (
        "graphs_not_destroyed",
        "the graphs not destroyed when the run ends",
        RUN,
        "graph_slot::~graph_slot() { clear(); }\n",
        "graph_slot::~graph_slot() {}\n",
    ),
    (
        "stream_not_destroyed",
        "the stream not destroyed when the run ends",
        RUN,
        "    if (stream != nullptr) {\n        cudaStreamDestroy(stream);\n    }\n",
        "    (void)stream;\n",
    ),
    # ---- the refusals
    (
        "refusal_upload_words_length",
        "upload_words not refusing arrays of different lengths",
        RUN,
        "    if (to.size != from.size()) {\n"
        '        throw std::invalid_argument("upload_words: the device array and the host\'s differ in length");\n'
        "    }\n",
        "",
    ),
    (
        "refusal_download_words_length",
        "download_words not refusing arrays of different lengths",
        RUN,
        "    if (from.size != to.size()) {\n"
        "        throw std::invalid_argument(\n"
        '            "download_words: the device array and the host\'s differ in length");\n'
        "    }\n",
        "",
    ),
    (
        "refusal_face_field_bytes",
        "face_field_bytes not refusing a direction outside 0 to D - 1",
        RUN,
        "    if (d < 0 || d >= D) {\n"
        '        throw std::invalid_argument("face_field_bytes: the direction is outside 0 to D - 1");\n'
        "    }\n",
        "",
    ),
    (
        "refusal_out_size",
        "the planted solve not refusing an output of another length",
        PLANTED,
        "    if (start.size != fields.cell_count || out.size != fields.cell_count) {\n",
        "    if (start.size != fields.cell_count) {\n",
    ),
    (
        "refusal_fluid_size",
        "the device's upload not refusing a fluid field of another length",
        PLANTED,
        "    if (s.fluid.size() != n) {\n"
        '        throw std::invalid_argument("planted solve: fluid does not have the layout\'s length");\n'
        "    }\n",
        "",
    ),
    *[
        (
            f"refusal_host_{array}",
            f"the CPU solve not refusing {array} of another length",
            PLANTED_CPP,
            *need(array, size),
        )
        for array, size in (
            ("a", "n"),
            ("fluid", "n"),
            ("start", "n"),
            ("g_x", "fields.face_count(0)"),
            ("g_y", "fields.face_count(1)"),
        )
    ],
    *[
        (
            f"refusal_host_{array}",
            f"the CPU solve not refusing {array} of another length",
            PLANTED_CPP,
            f'    need({array}.size(), n, "{array}");\n',
            "",
        )
        for array in ("x", "r", "spare")
    ],
    # ---- an exception inside a recording
    (
        "exception_leaves_the_capture",
        "a throw out of the work of a recording leaving the stream capturing",
        RUN,
        "        detail::capture_guard guard(state_->stream, true);\n"
        "        work = enqueue();\n"
        "        guard.release();\n",
        "        work = enqueue();\n",
    ),
    # ---- device_seconds
    (
        "seconds_in_microseconds",
        "device_seconds reading the events' milliseconds as microseconds",
        RUN,
        "        seconds = static_cast<double>(ms) * 1e-3;\n",
        "        seconds = static_cast<double>(ms) * 1e-6;\n",
    ),
    (
        "seconds_events_swapped",
        "device_seconds taking the interval from the stop to the start",
        RUN,
        "cudaEventElapsedTime(&ms, start, stop)",
        "cudaEventElapsedTime(&ms, stop, start)",
    ),
    (
        "seconds_set_on_failure",
        "device_seconds writing its result whether or not the work failed",
        RUN,
        "    if (s.ok()) {\n        s = work();\n    }\n",
        "    if (s.ok()) {\n        s = work();\n        seconds = 0.0;\n    }\n",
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
        'SETTING_SECTIONS = ("fluid", "transport", "particles")\n',
        'SETTING_SECTIONS = ("fluid", "particles")\n',
    ),
    (
        "s0_particles_dropped",
        "the fingerprint without the particles section",
        CMP,
        'SETTING_SECTIONS = ("fluid", "transport", "particles")\n',
        'SETTING_SECTIONS = ("fluid", "transport")\n',
    ),
    (
        "s0_fluid_dropped",
        "the fingerprint without the fluid section (prompt 100b)",
        CMP,
        'SETTING_SECTIONS = ("fluid", "transport", "particles")\n',
        'SETTING_SECTIONS = ("transport", "particles")\n',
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
            # The compiler's own error lines, not its command line, which holds
            # "--Werror" and would be taken for one (test 100's S5).
            errors = [
                line.strip()
                for line in (made.stdout + made.stderr).splitlines()
                if ("error:" in line or "error #" in line or "Error:" in line)
                and "nvcc -forward" not in line
                and "/usr/bin/c++ " not in line
            ]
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

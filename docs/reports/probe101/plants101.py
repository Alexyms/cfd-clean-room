"""Prompt 101's planted defects: each one an exact-text edit in a copy of the tree.

    python3 docs/reports/probe101/plants101.py OUT.json [NAME ...]    # under WSL2

The checkout's ``core/`` is copied to ``~/plants101/tree/core`` and built once
there (CUDA on, the tests on, the Python module off, under -Werror); each plant
is applied, the test program rebuilt, and the class step's ``cuda`` tests
(``DeviceTransport.*``) run with ``CFD_REQUIRE_CUDA=1``; the plant is then
taken out. Caught: the build fails, or a test fails. The tree is built and
tested unplanted before the first plant and after the last.

The prompt's seven plants come first, then the builder's. A plant whose text
is not found exactly once is refused, so that a plant cannot pass by not
applying; a plant must build under -Werror, so that a test, not a warning,
catches it.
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
CU = "core/cuda/src/transport.cu"

# (name, what, file, old, new)
PLANTS: list[tuple[str, str, str, str, str]] = [
    (
        "leftover_before_test",
        "the leftover formed before the max-norm test passes (fused form): formed "
        "every iteration, the stop still requiring the max-norm test",
        CU,
        "    __syncthreads();\n    if (met) {\n        const double* r = a.r;\n",
        "    __syncthreads();\n    if (true) {\n        const double* r = a.r;\n",
    ),
    (
        "budget_out_of_order",
        "a budget term summed out of order: a slot's deposition added direction 1's "
        "faces first",
        CU,
        "        double total = sums[0];\n        total = total + sums[1];\n"
        "        total = total + sums[2];\n        total = total + sums[3];\n",
        "        double total = sums[2];\n        total = total + sums[3];\n"
        "        total = total + sums[0];\n        total = total + sums[1];\n",
    ),
    (
        "fraction_wrong_vent",
        "a recirculation's fraction applied to another discharge (the next one's)",
        CU,
        "            value = a.q.passed[air] * carried;\n",
        "            value = a.q.passed[(air + 1) % a.q.airs] * carried;\n",
    ),
    (
        "source_after_solve",
        "the source added after the solve: not in the explicit update, added to the "
        "solve's output",
        CU,
        "    if (a.q.has_source) {\n"
        "        value = cfdcore::transport::add_source(value, a.q.dt_rate[i]);\n    }\n",
        "",
    ),
    (
        "breach_against_step_supply",
        "the breach tested against the particles the step supplied (its inflow and "
        "source) instead of the total S_n",
        CU,
        "std::fabs(b[b_leftover]) >= a.keys.limit * supplied) {",
        "std::fabs(b[b_leftover]) >= a.keys.limit * (supplied - b[b_initial])) {",
    ),
    (
        "last_block_reads_unwritten",
        "the fused kernel's last block reading partials not yet written: each block "
        "writes its partial after it has counted itself in",
        CU,
        "    if (threadIdx.x == 0) {\n        a.partials[blockIdx.x] = block;\n    }\n"
        "    if (!detail::last_block(&a.counters[2])) {\n        return;\n    }\n",
        "    if (!detail::last_block(&a.counters[2])) {\n"
        "        if (threadIdx.x == 0) {\n            a.partials[blockIdx.x] = block;\n"
        "        }\n        return;\n    }\n",
    ),
    (
        "cap_not_flagged",
        "the cap's last sweep not flagged: a solve the cap ends is recorded as converged",
        CU,
        "    } else if (w[w_sweeps] >= a.keys.cap) {\n        go = 0;\n",
        "    } else if (w[w_sweeps] >= a.keys.cap) {\n        go = 0;\n"
        "        w[w_converged] = 1;\n",
    ),
    # The builder's.
    (
        "cap_before_stop",
        "the cap read before the stop: a stop met on the cap's last sweep is capped",
        CU,
        "    if (w[w_met] != 0 && w[w_accepted] != 0) {\n        w[w_converged] = 1;\n"
        "    } else if (w[w_sweeps] >= a.keys.cap) {\n",
        "    if (w[w_sweeps] >= a.keys.cap) {\n        go = 0;\n"
        "    } else if (w[w_met] != 0 && w[w_accepted] != 0) {\n"
        "        w[w_converged] = 1;\n    } else if (w[w_sweeps] >= a.keys.cap) {\n",
    ),
    (
        "stop_strict",
        "the max-norm stop strict (< in place of <=), fused form",
        CU,
        "        met = largest <= a.reals[r_stop];\n",
        "        met = largest < a.reals[r_stop];\n",
    ),
    (
        "final_leftover_skipped",
        "the last residual's leftover not formed after a capped solve",
        CU,
        "    if (a.words[w_diffuses] == 0 || a.words[w_formed] == a.words[w_id]) {\n",
        "    if (a.words[w_diffuses] == 0 || a.words[w_formed] != -1) {\n",
    ),
    (
        "vent_override_dropped",
        "a vent face's flux left as the scheme's",
        CU,
        "        if (a.q.vents && a.q.vent_flag[d][face] != 0) {\n",
        "        if (a.q.vents && a.q.vent_flag[d][face] != 0 && false) {\n",
    ),
    (
        "stable_strict",
        "a step equal to the stable step refused (< in place of <=)",
        CU,
        "    } else if (!(dt <= stable)) {\n",
        "    } else if (!(dt < stable)) {\n",
    ),
    (
        "initial_every_step",
        "the initial content booked at every step, not the first alone",
        CU,
        "    if (threadIdx.x == 0 && a.q.budget[b_initial_set] == 0.0) {\n",
        "    if (threadIdx.x == 0 && a.q.budget[b_initial_set] >= 0.0) {\n",
    ),
    (
        "surface_high_cell",
        "a high domain face's deposition read from its line's first cell",
        CU,
        "                            end == 0 ? line.cell : line.cell + high_cell));\n",
        "                            end == 0 ? line.cell : line.cell + 0 * high_cell));\n",
    ),
    (
        "graph_key_ignored",
        "a step graph replayed on other fields than it was recorded on",
        CU,
        "    if (!detail::current(slot, detail::key_of(key))) {\n",
        "    if (slot.exec == nullptr && !detail::current(slot, detail::key_of(key))) {\n",
    ),
    (
        "quick_far_solid_ignored",
        "a far node inside a SOLID cell read as a cell (the SOLID mask dropped)",
        CU,
        "            const mask solid_below = at_low ? lanes::none : as_mask(a.g.solid[low_cell - s]);\n",
        "            const mask solid_below = lanes::none;\n"
        "            (void)a.g.solid[low_cell - (at_low ? 0 : s)];\n",
    ),
]

# The source-after-solve plant's second edit: the rate added to the solve's output.
SOURCE_AFTER = (
    CU,
    "    if (x != a.out) {\n        a.out[i] = x[i];\n    }\n",
    "    if (x != a.out) {\n        a.out[i] = x[i];\n    }\n"
    "    if (a.q.has_source) {\n        a.out[i] = a.out[i] + a.q.dt_rate[i];\n    }\n",
)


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
            f"plants101: a plant's text in {path} is found {text.count(old)} times"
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
    return sorted(set(names))


def main() -> int:
    """Every plant built and tested in turn; the record written."""
    out_path = Path(sys.argv[1])
    names = sys.argv[2:]
    home = Path.home() / "plants101"
    tree = home / "tree"
    build = home / "build"
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    shutil.copytree(ROOT / "core", tree / "core")
    subprocess.run(
        [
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
        ],
        check=True,
        capture_output=True,
    )
    env = {**os.environ, "CFD_REQUIRE_CUDA": "1"}

    def build_and_test() -> tuple[bool, list[str], str]:
        made = subprocess.run(
            ["cmake", "--build", str(build), "--target", "cfdcore_cuda_tests"],
            capture_output=True,
            text=True,
        )
        if made.returncode != 0:
            errors = [
                line.strip()
                for line in (made.stdout + made.stderr).splitlines()
                if ("error:" in line or "error #" in line)
                and "nvcc -forward" not in line
                and "/usr/bin/c++ " not in line
            ]
            return False, [], errors[0][:300] if errors else "the build failed"
        ran = subprocess.run(
            [str(build / "cfdcore_cuda_tests"), "--gtest_filter=DeviceTransport.*"],
            capture_output=True,
            text=True,
            env=env,
            timeout=1800,
        )
        return ran.returncode == 0, failures(ran.stdout), ""

    ok, failed, error = build_and_test()
    if not ok:
        raise SystemExit(f"plants101: the unplanted tree fails: {failed} {error}")
    rows = []
    for name, what, path, old, new in PLANTS:
        if names and name not in names:
            continue
        raws = [(path, apply(tree, path, old, new))]
        if name == "source_after_solve":
            raws.append((SOURCE_AFTER[0], apply(tree, *SOURCE_AFTER)))
        try:
            ok, failed, build_error = build_and_test()
        finally:
            for p, raw in reversed(raws):
                (tree / p).write_bytes(raw)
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
    ok, failed, error = build_and_test()
    if not ok:
        raise SystemExit(
            f"plants101: the tree after the plants fails: {failed} {error}"
        )
    record = {
        "commit": commit(),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "plants": rows,
    }
    out_path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

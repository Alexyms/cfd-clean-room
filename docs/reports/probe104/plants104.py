"""Prompt 104's planted defects: each built in a copy of ``core/`` and run against the nets.

    ~/.venvs/cfd_clean_room/bin/python docs/reports/probe104/plants104.py [--only NAME ...]

Run under WSL2 from the checkout's root. The checkout's ``core/`` is copied to
``~/plants104/core`` and built once in ``~/build/plants104`` (CUDA on, the tests
and the Python module, -Werror), with prompt 104's device program in
``~/build/plants104-probe``. Each plant then edits one file of the copy, the two
builds are made again (only what the edit touches recompiles), and the nets run:

- CTest's device tests of this pass (the ``Elementary*`` and ``DeviceMomentum*``
  GoogleTest suites), every test that fails named;
- for a plant in the elementary functions, ``elementary104`` on prompt 98's
  captured sets and on a million random arguments of each function; and where
  none of those differs, the probe's random sets of the plant's function at
  10^8 arguments each (the deep net), to tell a plant the tests cannot see from
  one that changes no result;
- for a plant in the predictor, the parity module
  ``tests/test_core_cuda_momentum.py`` (stopped at its first failure) and the
  probe's replay of prompt 92's captured calls, both with the plant's module.

The edit is then undone. A control with no edit runs first, and must pass every
net. Records go to ``results/builder104/plants/``.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder104" / "plants"
COPY = Path.home() / "plants104"
BUILD = Path.home() / "build" / "plants104"
PROBE_BUILD = Path.home() / "build" / "plants104-probe"
PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
NVCC = "/usr/local/cuda-13.3/bin/nvcc"
CAPTURED = ROOT / "results" / "builder98" / "capture_functions.json"

CUH = "cuda/src/elementary.cuh"
TABLES = "cuda/src/elementary_tables.cuh"
MOMENTUM = "cuda/src/momentum.cu"

# name: (kind, file, old, new, what it plants). An old text is found once.
PLANTS = {
    "pow_extra_contraction": (
        "elementary",
        CUH,
        "    const double hi = t2 + ar2;\n",
        "    const double hi = __fma_rn(r, ar, t2);\n",
        "pow's log_inline: hi = t2 + r ar fused, a contraction the C library does not make",
    ),
    "exp_subnormal_contraction": (
        "elementary",
        CUH,
        "    const double product = scale * tmp;\n    double y = scale + product;\n    if (y < 1.0) {\n",
        "    const double product = scale * tmp;\n    double y = __fma_rn(scale, tmp, scale);\n    if (y < 1.0) {\n",
        "exp's subnormal range: scale + scale tmp fused, which GCC leaves apart there",
    ),
    "log_missing_contraction": (
        "elementary",
        CUH,
        "    const double lo = __fma_rn(kd, log_ln2_lo(), w - hi + r);\n",
        "    const double lo = kd * log_ln2_lo() + (w - hi + r);\n",
        "log: k Ln2lo + (w - hi + r) unfused, a contraction the C library makes",
    ),
    "exp_missing_contraction": (
        "elementary",
        CUH,
        "    double kd = __fma_rn(inv_ln2_n(), x, shift());\n",
        "    double kd = inv_ln2_n() * x + shift();\n",
        "exp and pow: z + Shift unfused",
    ),
    "log_table_entry": (
        "elementary",
        TABLES,
        "log_table:75",
        "",
        "log's table: logc of subinterval 37, its last bit flipped",
    ),
    "exp_table_entry": (
        "elementary",
        TABLES,
        "exp_table:100",
        "",
        "exp's table: the tail of 2^(50/128), its last bit flipped",
    ),
    "exp_final_unfused": (
        "elementary",
        CUH,
        "    const double scale = as_double(sbits);\n    return __fma_rn(scale, tmp, scale);\n",
        "    const double scale = as_double(sbits);\n    return scale + scale * tmp;\n",
        "exp and pow: the result scale + scale tmp unfused, a contraction GCC makes",
    ),
    "exp_table_scale_entry": (
        "elementary",
        TABLES,
        "exp_table:101",
        "",
        "exp's table: the scale bits of 2^(50/128), their last bit flipped",
    ),
    "cube_by_products": (
        "elementary",
        CUH,
        "    std::uint32_t sign_bias = 0;\n    std::uint64_t ix = as_bits(x);\n",
        "    if (y == 3.0) {\n        return x * x * x;\n    }\n"
        "    std::uint32_t sign_bias = 0;\n    std::uint64_t ix = as_bits(x);\n",
        "pow: a cube by products in place of pow",
    ),
    "coefficient_direction_swapped": (
        "predictor",
        MOMENTUM,
        "        double a_s_plus = lanes::keep(unknown, w.Pc[cell_high]);\n"
        "        double a_s_minus = lanes::keep(unknown, w.Mc[cell_low]);\n",
        "        double a_s_plus = lanes::keep(unknown, w.Mc[cell_low]);\n"
        "        double a_s_minus = lanes::keep(unknown, w.Pc[cell_high]);\n",
        "the streamwise neighbour coefficients' directions swapped",
    ),
    "wall_stencil_dropped": (
        "predictor",
        MOMENTUM,
        "                m = lanes::select(q.takes_wall[k], w.wall[C][k], m);\n",
        "                m = lanes::select(q.takes_wall[k], m, m);\n",
        "the wall stencil's viscosity not taken where a field is given",
    ),
    "sweep_reads_this_sweep": (
        "predictor",
        MOMENTUM,
        "        if (held) {\n"
        "            sweep_kernel<C, true><<<blocks, detail::threads, 0, s.stream()>>>(w, current, next);\n"
        "        } else {\n"
        "            sweep_kernel<C, false><<<blocks, detail::threads, 0, s.stream()>>>(w, current, next);\n",
        "        if (held) {\n"
        "            sweep_kernel<C, true><<<blocks, detail::threads, 0, s.stream()>>>(w, next, next);\n"
        "        } else {\n"
        "            sweep_kernel<C, false><<<blocks, detail::threads, 0, s.stream()>>>(w, next, next);\n",
        "a sweep reading the iterate it writes, not the last sweep's",
    ),
    "obstacle_form_dropped": (
        "predictor",
        MOMENTUM,
        "        q = lanes::select(positive & o.blocked_pos[cell], alt_pos, q);\n",
        "        q = lanes::select(positive & o.blocked_pos[cell] & lanes::none, alt_pos, q);\n",
        "the cells' deferred correction without the obstacles' form toward s+",
    ),
    "far_wall_dropped": (
        "predictor",
        MOMENTUM,
        "        value = lanes::select(positive & q.far_wall_low[k], wall_pos, value);\n",
        "        value = lanes::select(positive & q.far_wall_low[k] & lanes::none, wall_pos, value);\n",
        "the corners' deferred correction without the wall as the far node",
    ),
    "edge_value_dropped": (
        "predictor",
        MOMENTUM,
        "    known = known + lanes::keep(is_known, a * value);\n",
        "    known = known + lanes::keep(is_known, a);\n",
        "a Dirichlet edge's value not in the source",
    ),
    "held_faces_ignored": (
        "predictor",
        MOMENTUM,
        "            out[f] = lanes::select(unknown, next, lanes::keep(o.held[f], own[f]));\n",
        "            out[f] = lanes::select(unknown, next, lanes::keep(o.held[f] & lanes::none, own[f]));\n",
        "a vent face the sweeps keep set to zero",
    ),
    "harmonic_solid_dropped": (
        "predictor",
        MOMENTUM,
        "    const double a = lanes::select(w.solid[low] & ~w.solid[high], hi, lo);\n",
        "    const double a = lo;\n",
        "the harmonic mean taking a SOLID cell's own viscosity",
    ),
    "relaxation_product_reordered": (
        "predictor",
        MOMENTUM,
        "w.relaxation * a_p * own;\n",
        "w.relaxation * own * a_p;\n",
        "the relaxation term's products in another order",
    ),
}


def commit() -> str:
    """HEAD's hash read from the checkout's files (git runs on Windows only)."""
    head = (ROOT / ".git" / "HEAD").read_text().strip()
    if not head.startswith("ref: "):
        return head
    ref = ROOT / ".git" / head[5:]
    if ref.exists():
        return ref.read_text().strip()
    for line in (ROOT / ".git" / "packed-refs").read_text().splitlines():
        if line.endswith(head[5:]):
            return line.split()[0]
    return "unknown"


# The probe's random sets of each function (probe104.RANDOM_SETS), at 10^8.
DEEP = {
    "log": (("log_positive", 1041), ("log_all", 1042)),
    "exp": (("exp_finite", 1044), ("exp_all", 1043)),
    "pow": (
        ("pow_band", 1045),
        ("pow_cube", 1047),
        ("pow_three_halves", 1048),
        ("pow_square", 1049),
        ("pow_quarter", 1050),
        ("pow_all", 1046),
    ),
}
FUNCTION_OF = {
    "pow_extra_contraction": "pow",
    "exp_subnormal_contraction": "exp",
    "log_missing_contraction": "log",
    "exp_missing_contraction": "exp",
    "log_table_entry": "log",
    "exp_table_entry": "exp",
    "exp_final_unfused": "exp",
    "exp_table_scale_entry": "exp",
    "cube_by_products": "pow",
}
DEEP_COUNT = 100_000_000


def shell(command: list[str], **keys: object) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, **keys)


def prepare() -> None:
    """The copy of core/ and its two builds."""
    if COPY.exists():
        shutil.rmtree(COPY)
    COPY.mkdir(parents=True)
    # Copied without the checkout's times (shutil.copy, not copy2): every file is
    # newer than any object an earlier run left in the build trees, so that the
    # control is built from the checkout and not from the last plant's objects.
    shutil.copytree(ROOT / "core", COPY / "core", copy_function=shutil.copy)
    probe = COPY / "probe104"
    probe.mkdir()
    for name in ("CMakeLists.txt", "elementary104.cpp", "division104.cu"):
        shutil.copy(HERE / name, probe / name)
    # The probe's CMakeLists finds the core three levels up; the copy's is beside it.
    text = (probe / "CMakeLists.txt").read_text(encoding="utf-8")
    (probe / "CMakeLists.txt").write_text(
        text.replace(
            "${CMAKE_CURRENT_SOURCE_DIR}/../../../core",
            "${CMAKE_CURRENT_SOURCE_DIR}/../core",
        ),
        encoding="utf-8",
    )
    done = shell(
        [
            "cmake",
            "-S",
            str(COPY / "core"),
            "-B",
            str(BUILD),
            "-G",
            "Ninja",
            "-DCFD_CORE_CUDA=ON",
            "-DCFD_CORE_WERROR=ON",
            f"-DCMAKE_CUDA_COMPILER={NVCC}",
            f"-DPython_EXECUTABLE={PYTHON}",
        ]
    )
    if done.returncode != 0:
        raise SystemExit(done.stdout + done.stderr)
    done = shell(
        [
            "cmake",
            "-S",
            str(probe),
            "-B",
            str(PROBE_BUILD),
            "-G",
            "Ninja",
            f"-DCMAKE_CUDA_COMPILER={NVCC}",
        ]
    )
    if done.returncode != 0:
        raise SystemExit(done.stdout + done.stderr)


def build() -> str | None:
    """The plant's builds; the compiler's complaint, or None."""
    for tree, targets in (
        (BUILD, ["cfdcore_cuda_tests", "_cfdcore"]),
        (PROBE_BUILD, ["elementary104"]),
    ):
        done = shell(["cmake", "--build", str(tree), "--target", *targets])
        if done.returncode != 0:
            return (done.stdout + done.stderr)[-3000:]
    return None


def flip_table_entry(text: str, where: str) -> str:
    """The last hex digit of entry `index` of a table flipped in its lowest bit."""
    table, index = where.split(":")
    start = text.index(f"{table}[")
    lines = text[start:].split("\n")
    line = lines[1 + int(index)]
    word = re.search(r"0x([0-9a-f]{16})ULL", line)
    assert word is not None, line
    value = int(word.group(1), 16) ^ 1
    lines[1 + int(index)] = line.replace(word.group(1), f"{value:016x}")
    return text[:start] + "\n".join(lines)


def apply(name: str) -> str:
    """The plant's edit in the copy; returns the file's text before it."""
    _kind, file, old, new, _what = PLANTS[name]
    path = COPY / "core" / file
    before = path.read_text(encoding="utf-8")
    if file == TABLES:
        after = flip_table_entry(before, old)
    else:
        assert before.count(old) == 1, (name, old)
        after = before.replace(old, new)
    assert after != before
    path.write_text(after, encoding="utf-8")
    return before


def ctest_nets() -> dict:
    """The device tests of this pass, each failing test named."""
    done = shell(
        [
            str(BUILD / "cfdcore_cuda_tests"),
            "--gtest_filter=Elementary*:DeviceMomentum*",
            "--gtest_brief=1",
        ],
        env={**os.environ, "CFD_REQUIRE_CUDA": "1"},
        timeout=1800,
    )
    failed = sorted(set(re.findall(r"\[  FAILED  \] (\S+)", done.stdout)))
    return {"returncode": done.returncode, "failed": failed}


def elementary_nets() -> dict:
    """elementary104 on the captured sets and a million random arguments a function."""
    captured = json.loads(CAPTURED.read_text(encoding="utf-8"))
    rows = []
    program = str(PROBE_BUILD / "elementary104")
    for entry in captured["sets"]:
        command = [program, "captured", entry["name"], entry["function"], entry["x"]]
        if "y" in entry:
            command.append(entry["y"])
        rows.append(json.loads(shell(command).stdout))
    for name in ("log_positive", "exp_finite", "pow_band", "pow_cube"):
        rows.append(json.loads(shell([program, "random", name, "1000000", "7"]).stdout))
    return {r["set"]: r["differ"] for r in rows}


def predictor_nets(name: str) -> dict:
    """The parity module and the replay, with the plant's module."""
    env = {
        **os.environ,
        "PYTHONPATH": f"{BUILD}:{ROOT}",
        "CFD_REQUIRE_CUDA": "1",
        "CFD_CORE_REQUIRED": "1",
        "NPY_DISABLE_CPU_FEATURES": "X86_V4",
        "OPENBLAS_NUM_THREADS": "1",
    }
    done = shell(
        [
            str(PYTHON),
            "-m",
            "pytest",
            "-x",
            "-q",
            "--tb=no",
            "-rf",
            "-p",
            "no:cacheprovider",
            "tests/test_core_cuda_momentum.py",
        ],
        cwd=ROOT,
        env=env,
        timeout=7200,
    )
    failed = re.findall(r"^FAILED (\S+)", done.stdout, flags=re.M)
    summary = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
    replay = shell(
        [
            str(PYTHON),
            "-u",
            str(HERE / "probe104.py"),
            "replay",
            "--out",
            f"plants/replay_{name}.json",
        ],
        cwd=ROOT,
        env=env,
        timeout=3600,
    )
    record = {}
    path = RESULTS / f"replay_{name}.json"
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
    return {
        "parity_returncode": done.returncode,
        "parity_first_failed": failed[:3],
        "parity_summary": summary,
        "replay_returncode": replay.returncode,
        "replay_predict_equal": record.get("predict_equal"),
        "replay_predict_calls": record.get("predict_calls"),
    }


def deep_nets(function: str) -> dict:
    """The probe's random sets of one function at 10^8 arguments each, each set's differing count."""
    program = str(PROBE_BUILD / "elementary104")
    out = {}
    for name, seed in DEEP[function]:
        row = json.loads(
            shell([program, "random", name, str(DEEP_COUNT), str(seed)]).stdout
        )
        out[name] = {
            "values": row["values"],
            "differ": row["differ"],
            "first": row["first"][:1],
        }
    return out


def run_one(name: str | None) -> dict:
    """One plant (None: the control), its builds and its nets."""
    kind = "control" if name is None else PLANTS[name][0]
    before = None
    if name is not None:
        before = apply(name)
    try:
        complaint = build()
        row: dict[str, object] = {
            "plant": name or "control",
            "kind": kind,
            "what": "no edit" if name is None else PLANTS[name][4],
            "build": complaint is None,
        }
        if complaint is not None:
            row["build_output"] = complaint
            row["caught"] = "by the build"
            return row
        row["ctest"] = ctest_nets()
        if kind in ("control", "elementary"):
            row["elementary"] = elementary_nets()
        if kind in ("control", "predictor"):
            row["predictor"] = predictor_nets(name or "control")
        caught = bool(row["ctest"]["failed"])
        if "elementary" in row:
            caught = caught or any(row["elementary"].values())
            if not caught and name is not None:
                row["deep"] = deep_nets(FUNCTION_OF[name])
                if any(d["differ"] for d in row["deep"].values()):
                    caught = "by the deep net alone"
        if "predictor" in row:
            p = row["predictor"]
            caught = (
                caught
                or p["parity_returncode"] != 0
                or p["replay_predict_equal"] != p["replay_predict_calls"]
            )
        row["caught"] = caught
        return row
    finally:
        if name is not None:
            (COPY / "core" / PLANTS[name][1]).write_text(before, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--no-prepare", action="store_true")
    args = parser.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not args.no_prepare:
        prepare()
    names = list(PLANTS) if args.only is None else args.only
    rows = []
    for name in [None, *names]:
        row = run_one(name)
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("plant", "caught")}), flush=True)
        (RESULTS / f"{row['plant']}.json").write_text(
            json.dumps(row, indent=1) + "\n", encoding="utf-8"
        )
    # The control's nets all pass; every plant is caught.
    control = rows[0]
    record = {
        "control_passes": control["caught"] is False,
        "plants": len(rows) - 1,
        "caught": sum(1 for r in rows[1:] if r["caught"]),
        "rows": rows,
        "commit": commit(),
    }
    (RESULTS / "plants.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(
        record["caught"],
        "of",
        record["plants"],
        "caught; control passes:",
        record["control_passes"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

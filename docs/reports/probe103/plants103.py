"""Prompt 103's planted defects: each an exact-text edit the device's tests must fail for.

    python docs/reports/probe103/plants103.py [--only NAME ...] [--out PATH]

Run under WSL2 (``results/builder102/py.sh``). Each plant is applied to a scratch
copy of ``core/`` (``~/scratch103/plant_tree``), built there under ``-Werror``
(``~/build/plants103``, the device's tests alone) and the pressure correction's
CTests run (``DevicePressure*``, ``DeviceMultigrid*`` and ``DevicePseudoInverse*``,
with ``CFD_REQUIRE_CUDA=1``); the file is put back before the next plant. A plant
is caught when a test fails; one whose edit does not apply, or whose build
fails, is recorded as such and counted neither way. The records go to
``results/builder103/plants.json`` with the commit they were made at, each
plant's row naming the tests that failed.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from probe103 import RESULTS  # noqa: E402 -- follows sys.path.insert

sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe102"))
from probe102 import commit  # noqa: E402 -- follows sys.path.insert

TREE = Path.home() / "scratch103" / "plant_tree"
BUILD = Path.home() / "build" / "plants103"
NVCC = "/usr/local/cuda-13.3/bin/nvcc"
SOURCE = "cuda/src/pressure.cu"
INTERNAL = "cuda/src/pressure_internal.cuh"
FILTER = "DevicePressure*:DeviceMultigrid*:DevicePseudoInverse*"

# Each plant: the file under core/, the edits (old text, new text), and what it
# is. The prompt's ten first, then the builder's.
PLANTS: dict[str, dict] = {
    "outlet_coefficient_dropped": {
        "file": SOURCE,
        "what": "an outlet's coefficient dropped (the right edge's face borrows nothing)",
        "edits": [
            (
                "            if (i == a.n0 && a.outlet_high0[j] != 0 && a.diag0[f - 1] > 0.0) {",
                "            if (i == a.n0 + 1 && a.outlet_high0[j] != 0 && a.diag0[f - 1] > 0.0) {",
            )
        ],
    },
    "galerkin_diagonal_without_inner_couplings": {
        "file": INTERNAL,
        "what": "a Galerkin diagonal without the twice-the-inner-couplings term",
        "edits": [
            (
                "                          2.0 * inside;",
                "                          0.0 * inside;",
            )
        ],
    },
    "odd_side_last_group_widened": {
        "file": INTERNAL,
        "what": "an odd side's last group widened (it reads the cell beyond the row)",
        "edits": [
            (
                "        return (j < fine.n1 && i < fine.n0) ? field[i + j * fine.n0] : 0.0;",
                "        return (j < fine.n1 && i <= fine.n0) ? field[i + j * fine.n0] : 0.0;",
            )
        ],
    },
    "smoothing_weight_changed": {
        "file": SOURCE,
        "what": "the smoothing weight changed (by one part in 2^30)",
        "edits": [
            (
                "    v.weight = keys.weight;",
                "    v.weight = keys.weight * (1.0 + 0x1.0p-30);",
            )
        ],
    },
    "cutoff_against_smallest_magnitude": {
        "file": SOURCE,
        "what": "the pseudo-inverse's cutoff taken against the smallest magnitude",
        "edits": [
            (
                "        double largest = 0.0;\n"
                "        for (std::size_t k = 0; k < n; ++k) {\n"
                "            largest = largest < d.values[k] ? d.values[k] : largest;\n"
                "        }",
                "        double largest = 0.0;\n"
                "        for (std::size_t k = 0; k < n; ++k) {\n"
                "            const double magnitude = fabs(d.values[k]);\n"
                "            largest = magnitude > 0.0 && (largest == 0.0 || magnitude < largest)\n"
                "                          ? magnitude\n"
                "                          : largest;\n"
                "        }",
            )
        ],
    },
    "projection_mean_over_every_cell": {
        "file": SOURCE,
        "what": "the projection's mean taken over every cell",
        "edits": [
            (
                "    const std::int64_t count = v.words[in::w_count];\n    if (count == 0) {",
                "    const std::int64_t count = v.words[in::w_count] == 0 ? 0 : "
                "static_cast<std::int64_t>(v.n);\n    if (count == 0) {",
            ),
            (
                "    const auto term = [&](std::int64_t k) { return field[cells[k]]; };",
                "    const auto term = [&](std::int64_t k) { return cells == nullptr ? 0.0 : "
                "field[k]; };",
            ),
        ],
    },
    "pin_at_another_cell": {
        "file": SOURCE,
        "what": "the pin at another cell (the one after the first FLUID cell)",
        "edits": [
            (
                "    a.pin_cell = c->cpu->pin_cell();",
                "    a.pin_cell = c->cpu->pin_cell() + 1;",
            )
        ],
    },
    "true_residual_confirmation_skipped": {
        "file": SOURCE,
        "what": "the true-residual confirmation skipped (the recursion's stop taken as met)",
        "edits": [
            (
                "        w[in::w_check] = sqrt(total) <= x[in::x_stop] ? 1 : 0;",
                "        w[in::w_check] = 0;\n"
                "        if (sqrt(total) <= x[in::x_stop]) {\n"
                "            x[in::x_norm] = sqrt(total);\n"
                "            w[in::w_products] = w[in::w_iterations] + 1;\n"
                "            w[in::w_done] = 1;\n"
                "        }",
            )
        ],
    },
    "dot_blocks_out_of_order": {
        "file": SOURCE,
        "what": "a dot product's blocks (the rows' sums) combined out of order",
        "edits": [
            (
                "    for (std::size_t k = 0; k < v.n1; ++k) {\n        total += v.rowsums[k];",
                "    for (std::size_t k = v.n1; k-- > 0;) {\n        total += v.rowsums[k];",
            )
        ],
    },
    "p_crossed_back_before_correction": {
        "file": SOURCE,
        "what": "the corrected p crossed back before the correction is formed",
        "edits": [
            (
                "        st = build_solve(s, graph, build, true, false);\n"
                "    }\n"
                "    if (st.ok()) {\n"
                "        st = build.capture(graph, [&] {\n"
                "            status w = enqueue_apply(c.a, s.v, c.stream());\n"
                "            if (w.ok()) {\n"
                "                w = enqueue_download(c);\n"
                "            }",
                "        st = build_solve(s, graph, build, true, false);\n"
                "    }\n"
                "    if (st.ok()) {\n"
                "        st = build.capture(graph, [&] {\n"
                "            status w = enqueue_download(c);\n"
                "            if (w.ok()) {\n"
                "                w = enqueue_apply(c.a, s.v, c.stream());\n"
                "            }",
            )
        ],
    },
    # The builder's.
    "mean_tree_split_unaligned": {
        "file": SOURCE,
        "what": "the mean's pairwise tree split at half the count, not rounded to eight",
        "edits": [
            (
                "        std::int64_t half = n / 2;\n        half -= half % unroll;\n"
                "        if (((i >> b) & 1) != 0) {",
                "        std::int64_t half = n / 2;\n        half -= half % (unroll / unroll);\n"
                "        if (((i >> b) & 1) != 0) {",
            )
        ],
    },
    "rotations_in_another_order": {
        "file": SOURCE,
        "what": "the eigensolver's pairs rotated in another order (q from the last row)",
        "edits": [
            (
                "                for (std::size_t q = p + 1; q < rank; ++q) {",
                "                for (std::size_t q = rank - 1; q > p; --q) {",
            )
        ],
    },
    "dense_dot_combined_in_another_order": {
        "file": INTERNAL,
        "what": "the eigensolver's dot product's running sums combined in another order",
        "edits": [
            (
                "    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));",
                "    return (((s[0] + s[1]) + s[2]) + s[3]) + ((s[4] + s[5]) + (s[6] + s[7]));",
            )
        ],
    },
    "prolongation_from_the_wrong_group": {
        "file": INTERNAL,
        "what": "a fine cell prolonged from the group above its own",
        "edits": [
            (
                "        return x[c] + z[i / 2 + (j / 2) * coarse_n0];",
                "        return x[c] + z[i / 2 + ((j + 1) / 2) * coarse_n0];",
            )
        ],
    },
    "stop_strictly_below": {
        "file": SOURCE,
        "what": "the recursion's stop read strictly below the level, not at it",
        "edits": [
            (
                "        w[in::w_check] = sqrt(total) <= x[in::x_stop] ? 1 : 0;",
                "        w[in::w_check] = sqrt(total) < x[in::x_stop] ? 1 : 0;",
            )
        ],
    },
    "one_iteration_past_the_cap": {
        "file": SOURCE,
        "what": "one iteration past the cap",
        "edits": [
            (
                "            const bool more = !ended && w[in::w_iterations] < w[in::w_max_iter];",
                "            const bool more = !ended && w[in::w_iterations] <= w[in::w_max_iter];",
            )
        ],
    },
    "jacobi_inverse_unmasked": {
        "file": SOURCE,
        "what": "the Jacobi preconditioner's inverse not masked where there is no equation",
        "edits": [
            (
                "        v.inverse_diagonal[c] = lanes::keep(lanes::mask_of(centre[c] > 0.0), "
                "1.0 / centre[c]);",
                "        v.inverse_diagonal[c] = 1.0 / centre[c];",
            )
        ],
    },
}


def run(command: list[str], **keys: object) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, check=False, **keys)


def device_tree() -> None:
    """A scratch copy of core/ to plant in, the build tree's cache kept."""
    if TREE.exists():
        shutil.rmtree(TREE)
    shutil.copytree(
        ROOT / "core", TREE, ignore=shutil.ignore_patterns("__pycache__", "build")
    )


def apply(text: str, edits: list[tuple[str, str]]) -> str | None:
    """The text with every edit made, or None where an edit's old text is not found once."""
    for old, new in edits:
        if text.count(old) != 1:
            return None
        text = text.replace(old, new)
    return text


def device_plant(name: str, plant: dict) -> dict:
    """One plant: built under -Werror, the pressure tests run, the file put back."""
    target = TREE / plant["file"]
    pristine = target.read_text(encoding="utf-8")
    edited = apply(pristine.replace("\r\n", "\n"), plant["edits"])
    if edited is None:
        return {"name": name, "applied": False}
    try:
        target.write_text(edited, encoding="utf-8")
        configure = run(
            [
                "cmake",
                "-S",
                str(TREE),
                "-B",
                str(BUILD),
                "-G",
                "Ninja",
                "-DCFD_CORE_CUDA=ON",
                "-DCFD_CORE_PYTHON=OFF",
                "-DCFD_CORE_WERROR=ON",
                f"-DCMAKE_CUDA_COMPILER={NVCC}",
            ]
        )
        build = run(["cmake", "--build", str(BUILD), "--target", "cfdcore_cuda_tests"])
        if configure.returncode != 0 or build.returncode != 0:
            return {
                "name": name,
                "applied": True,
                "built": False,
                "log": (configure.stdout + build.stdout)[-2000:],
            }
        env = {**os.environ, "CFD_REQUIRE_CUDA": "1"}
        tests = run(
            [
                str(BUILD / "cfdcore_cuda_tests"),
                f"--gtest_filter={FILTER}",
                "--gtest_brief=1",
            ],
            env=env,
            timeout=1800,
        )
        failed = sorted(
            {
                line.split("]", 1)[1].strip().split(" ")[0]
                for line in tests.stdout.splitlines()
                if line.startswith("[  FAILED  ]") and "." in line
            }
        )
        return {
            "name": name,
            "applied": True,
            "built": True,
            "exit": tests.returncode,
            "failed": failed,
            "caught": tests.returncode != 0,
        }
    finally:
        target.write_text(pristine.replace("\r\n", "\n"), encoding="utf-8")


def control() -> dict:
    """The tree unplanted: built and its tests passing, before any plant."""
    return device_plant("control", {"file": SOURCE, "edits": []})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=RESULTS / "plants.json")
    args = parser.parse_args(argv)
    names = args.only or list(PLANTS)
    device_tree()
    out: dict = {
        "commit": commit(),
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    first = control()
    out["control"] = first
    print("control", "passes" if first.get("exit") == 0 else first, flush=True)
    if first.get("exit") != 0:
        args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        return 1
    rows = []
    for name in names:
        plant = PLANTS[name]
        row = device_plant(name, plant)
        row["what"] = plant["what"]
        row["file"] = plant["file"]
        rows.append(row)
        print(name, "caught" if row.get("caught") else row, flush=True)
    out["plants"] = rows
    out["finished"] = datetime.now().isoformat(timespec="seconds")
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

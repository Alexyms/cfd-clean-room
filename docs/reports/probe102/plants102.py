"""Prompt 102's planted defects: each an exact-text edit the tests must fail for.

    python docs/reports/probe102/plants102.py [--only NAME ...]

Run under WSL2 (``results/builder102/py.sh``). A device plant is applied to a
scratch copy of ``core/`` (``~/scratch102/plant_tree``), built there under
``-Werror`` (``~/build/plants102``, the device's tests alone) and the march's
CTests run (``DeviceMarch.*``, with ``CFD_REQUIRE_CUDA=1``); the file is put
back before the next plant. The stage-list plant is applied to a scratch copy of
the checkout's Python (``~/scratch102/py_tree``) and the tests that read the
stage list run against the installed ``_cfdcore``. A plant is caught when a
test fails; one whose edit does not apply, or whose build fails, is recorded as
such and not counted either way. The records go to
``results/builder102/plants.json`` (``--out`` names another file) with the commit
they were made at. A Python plant's row names the tests that failed.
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

from probe102 import RESULTS, commit  # noqa: E402 -- follows sys.path.insert

TREE = Path.home() / "scratch102" / "plant_tree"
BUILD = Path.home() / "build" / "plants102"
PY_TREE = Path.home() / "scratch102" / "py_tree"
NVCC = "/usr/local/cuda-13.3/bin/nvcc"
MARCH = "cuda/src/march.cu"
TRANSPORT = "cuda/src/transport.cu"

# Each plant: the file under core/ (or src/ for the Python one), the edits, and
# what it is. The prompt's seven first, then the builder's.
PLANTS: dict[str, dict] = {
    "channel_cells_reversed": {
        "file": MARCH,
        "what": "a channel's field summed in another order (its members reversed)",
        "edits": [
            (
                "    for (std::int64_t at = m.member_start[k]; at < m.member_start[k + 1]; ++at) {\n"
                "        sum = march_cells::channel_add(sum, v.fields[m.members[at]][i]);",
                "    for (std::int64_t at = m.member_start[k + 1] - 1; at >= m.member_start[k];"
                " --at) {\n"
                "        sum = march_cells::channel_add(sum, v.fields[m.members[at]][i]);",
            )
        ],
    },
    "channel_readings_reversed": {
        "file": MARCH,
        "what": "a channel's sensor reading summed in another order",
        "edits": [
            (
                "            for (std::int64_t at = m.member_start[k]; at < m.member_start[k + 1];"
                " ++at) {\n"
                "                total = march_cells::channel_add(total,"
                " m.readings[m.members[at] * s + j]);",
                "            for (std::int64_t at = m.member_start[k + 1] - 1;"
                " at >= m.member_start[k]; --at) {\n"
                "                total = march_cells::channel_add(total,"
                " m.readings[m.members[at] * s + j]);",
            )
        ],
    },
    "arrival_one_step_late": {
        "file": MARCH,
        "what": "an arrival read one step late (the map given the step before's time)",
        "edits": [
            (
                "    const double t = m.reals[x_t];\n    const bool started",
                "    const double t = m.reals[x_t] - m.reals[x_dt];\n    const bool started",
            )
        ],
    },
    "hold_before_recovery": {
        "file": MARCH,
        "what": "the hold read before the step's recovery fields are formed",
        "edits": [
            (
                "    m.reals[x_maps_t] = t;\n    if (m.recovery) {",
                "    m.reals[x_maps_t] = t;\n    const bool early = hold_holds(m);\n"
                "    if (m.recovery) {",
            ),
            (
                "    const bool held = hold_holds(m);\n    w[m_run] = w[m_taken] < w[m_asked]",
                "    const bool held = early;\n    w[m_run] = w[m_taken] < w[m_asked]",
            ),
        ],
    },
    "stopped_class_swept": {
        "file": TRANSPORT,
        "what": "a stopped class swept again while others sweep",
        "edits": [
            (
                "    if (a.words[w_loop] != 0) {\n"
                "        fused_body<false>(a, [&](unsigned go) { a.words[w_loop] = go; });",
                "    if (a.words[w_solve] != 0) {\n"
                "        fused_body<false>(a, [&](unsigned go) { a.words[w_loop] = go; });",
            )
        ],
    },
    "rows_copied_before_last_step": {
        "file": MARCH,
        "what": "the chunk's records copied before its last step (one row short)",
        "edits": [
            (
                "                                               taken * s.row_size * sizeof(double),",
                "                                               (taken - 1) * s.row_size *"
                " sizeof(double),",
            )
        ],
    },
    "breach_lets_the_chunk_continue": {
        "file": MARCH,
        "what": "a breach that lets the chunk continue (the close's stop skips a breach)",
        "edits": [
            (
                "        if (v.reports[k * v.report_stride + together::rep_code] != 0.0) {",
                "        if (v.reports[k * v.report_stride + together::rep_code] != 0.0 &&\n"
                "            v.reports[k * v.report_stride + together::rep_code] !=\n"
                "                static_cast<double>(cfdcore::transport::status::breach)) {",
            )
        ],
    },
    "stage_list_left_out": {
        "file": "src/time_integration.py",
        "python": True,
        "what": "the stage list left out of the run file",
        "edits": [
            (
                "            device_stages=device_stages(config),\n",
                "            device_stages=None,\n",
            )
        ],
        "tests": [
            "tests/test_core_backend.py::test_a_cuda_run_is_the_core_run_but_for_its_backend_and_stages",
            "tests/test_time_integration.py::TestBackendKeyInTheRun::"
            "test_run_hands_a_cuda_runs_stages_to_its_file_and_its_restart_check",
        ],
    },
    # The builder's.
    "fields_not_put_back": {
        "file": MARCH,
        "what": "the fields of the classes after a failing one not put back",
        "edits": [
            (
                "        if (m.put_back[k] != 0) {\n            v.fields[k][i] = v.held[k][i];",
                "        if (m.put_back[k] < 0) {\n            v.fields[k][i] = v.held[k][i];",
            )
        ],
    },
    "budgets_not_put_back": {
        "file": MARCH,
        "what": "the budgets of the classes after a failing one not put back",
        "edits": [
            (
                "                    v.budgets[k * together::budget_size + b] =\n"
                "                        v.saved[k * together::budget_size + b];",
                "                    (void)v.saved[k * together::budget_size + b];",
            )
        ],
    },
    "classes_after_a_refusal_step": {
        "file": TRANSPORT,
        "what": "the classes after one refused before its step take the step",
        # The close puts back every class after the failing one that took the
        # step (its field and budget as the step found them), so the copy's stop
        # of the classes after a refused one changes no result: it saves their work.
        "equivalent": "the close's put-back undoes the step of every class after a "
        "failing one; the copy's stop of them saves their work and changes no result",
        "edits": [
            (
                "        if (refused) {\n            all[k].words[w_go] = 0;\n        } else {",
                "        if (refused) {\n            (void)all[k].words[w_go];\n        } else {",
            )
        ],
    },
    "interval_end_not_t_end": {
        "file": MARCH,
        "what": "the interval's last step at t_start + steps dt, not at t_end",
        "edits": [
            (
                "    const double t = i == w[m_steps] ? m.reals[x_t_end]",
                "    const double t = i < 0 ? m.reals[x_t_end]",
            )
        ],
    },
    "budget_saved_after_booking": {
        "file": TRANSPORT,
        "what": "a class's budget saved for putting back after its source is booked",
        "edits": [
            (
                "    if constexpr (together) {\n        for (std::size_t b = 0; b < budget_size; ++b) {\n"
                "            a.saved[b] = a.q.budget[b];\n        }\n    }\n    set(go);",
                "    set(go);",
            ),
            (
                "    double* b = a.q.budget;\n    const double* r = a.bb.plan.results;\n"
                "    if (a.q.has_source) {",
                "    double* b = a.q.budget;\n    const double* r = a.bb.plan.results;\n"
                "    if (a.saved != nullptr) {\n        for (std::size_t s = 0; s < budget_size;"
                " ++s) {\n            a.saved[s] = b[s];\n        }\n    }\n"
                "    if (a.q.has_source) {",
            ),
        ],
    },
    "means_of_the_step_before": {
        "file": MARCH,
        "what": "the recovery's means read from the budgets saved before the step",
        "edits": [
            (
                "            m.means[k] = v.budgets[k * together::budget_size + together::b_current]"
                " / m.free_area;",
                "            m.means[k] = v.saved[k * together::budget_size + together::b_current]"
                " / m.free_area;",
            )
        ],
    },
}


def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kwargs)


def apply(text: str, edits: list[tuple[str, str]]) -> str | None:
    """The text with every edit made, or None when one does not match exactly once."""
    for old, new in edits:
        if text.count(old) != 1:
            return None
        text = text.replace(old, new)
    return text


def device_tree() -> None:
    """The scratch copy of core/, configured once."""
    if TREE.exists():
        shutil.rmtree(TREE)
    shutil.copytree(ROOT / "core", TREE)
    done = run(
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
    if done.returncode != 0:
        raise SystemExit(done.stdout + done.stderr)


def device_plant(name: str, plant: dict) -> dict:
    """One device plant: applied, built, the march's tests run, the file put back."""
    target = TREE / plant["file"]
    pristine = (ROOT / "core" / plant["file"]).read_bytes().decode("utf-8")
    edited = apply(pristine.replace("\r\n", "\n"), plant["edits"])
    if edited is None:
        return {"name": name, "applied": False}
    target.write_text(edited, encoding="utf-8")
    try:
        build = run(["cmake", "--build", str(BUILD), "--target", "cfdcore_cuda_tests"])
        if build.returncode != 0:
            return {
                "name": name,
                "applied": True,
                "built": False,
                "log": build.stdout[-2000:],
            }
        env = {**os.environ, "CFD_REQUIRE_CUDA": "1"}
        tests = run(
            [
                str(BUILD / "cfdcore_cuda_tests"),
                "--gtest_filter=DeviceMarch.*",
                "--gtest_brief=1",
            ],
            env=env,
            timeout=1200,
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


def python_plant(name: str, plant: dict) -> dict:
    """A Python plant: a scratch copy of the checkout, its tests against the installed core.

    The copy holds every top-level part of the checkout but its history, its
    environments and its results. The plant's tests run there first without the
    plant (the control, which must pass), then with it.
    """
    if PY_TREE.exists():
        shutil.rmtree(PY_TREE)
    PY_TREE.mkdir(parents=True)
    for source in ROOT.iterdir():
        if source.name in (".git", ".venv", "results", ".ruff_cache", ".pytest_cache"):
            continue
        if source.is_dir():
            shutil.copytree(
                source,
                PY_TREE / source.name,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        else:
            shutil.copy2(source, PY_TREE / source.name)
    env = {
        **os.environ,
        "PYTHONPATH": str(PY_TREE),
        "CFD_CORE_REQUIRED": "1",
        "CFD_REQUIRE_CUDA": "1",
    }

    def tests() -> subprocess.CompletedProcess:
        return run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "--tb=no",
                "-rfE",
                *plant["tests"],
            ],
            cwd=PY_TREE,
            env=env,
            timeout=3000,
        )

    control = tests()
    if control.returncode != 0:
        return {
            "name": name,
            "applied": False,
            "control": control.stdout.strip().splitlines()[-1:],
        }
    target = PY_TREE / plant["file"]
    edited = apply(
        target.read_text(encoding="utf-8").replace("\r\n", "\n"), plant["edits"]
    )
    if edited is None:
        return {"name": name, "applied": False}
    target.write_text(edited, encoding="utf-8")
    planted = tests()
    # `-rfE` lists each failed test and each error as `FAILED id - why` or
    # `ERROR id`. A plant is caught by a test that fails, not by an error of the
    # setup, which the control would also have shown.
    lines = planted.stdout.strip().splitlines() if planted.stdout else []
    failed = [line.split(" ")[1] for line in lines if line.startswith("FAILED ")]
    errors = [line.split(" ")[1] for line in lines if line.startswith("ERROR ")]
    return {
        "name": name,
        "applied": True,
        "built": True,
        "control": control.stdout.strip().splitlines()[-1:],
        "exit": planted.returncode,
        "summary": lines[-1:],
        "failed": failed,
        "errors": errors,
        "caught": bool(failed),
    }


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
    rows = []
    for name in names:
        plant = PLANTS[name]
        row = (
            python_plant(name, plant)
            if plant.get("python")
            else device_plant(name, plant)
        )
        row["what"] = plant["what"]
        if "equivalent" in plant:
            row["equivalent"] = plant["equivalent"]
        row["file"] = plant["file"]
        rows.append(row)
        print(name, "caught" if row.get("caught") else row, flush=True)
    out["plants"] = rows
    out["finished"] = datetime.now().isoformat(timespec="seconds")
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

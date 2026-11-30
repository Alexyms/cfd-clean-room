"""Prompt 99's planted defects, and the runner that shows the tests catch each.

    python docs/reports/probe99/plants99.py check
    python docs/reports/probe99/plants99.py run --platform windows --tree TREE
    python docs/reports/probe99/plants99.py run --platform linux --tree TREE --build B

A plant is one exact-text edit of one file (found exactly once, or the plant is
refused), made in a copy of the commit's tree (``git archive``), with the tests
that should catch it run there. Caught: pytest exits other than 0. The first
seven are the prompt's list; the rest the builder's, one per rule of this step
the prompt's list does not reach. ``windows`` plants run on Windows'
environment; ``linux`` plants need the core built with CUDA and run under WSL2
with the build tree on ``PYTHONPATH`` and ``CFD_REQUIRE_CUDA=1``. ``PYTHONPATH``
is set to the tree (and the build tree), so the checkout's sources never shadow
the planted ones. The comparator's plants read the run files of
``tests/test_compare_runs.py``'s fixtures, built once by ``build_runs`` from the
unplanted tree (``CFD_COMPARE_RUNS``): no comparator plant changes how a run is
made. ``check`` applies every plant to the sources in memory and reports one
whose text is not found once. The records go to
``results/builder99/plants_<platform>.json``.
"""

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


@dataclasses.dataclass(frozen=True)
class Plant:
    """One planted defect: the file, the text replaced, the tests that catch it."""

    name: str
    what: str
    path: str
    old: str
    new: str
    platform: str
    tests: tuple[str, ...]


TI = "src/time_integration.py"
IO = "src/io_manager.py"
CMP = "scripts/compare_runs.py"
CFG = "src/config.py"
CORE = "src/core_backend.py"
MARCH_COUNTS = ("tests/test_time_integration.py", "-k", "SweepCounts")
RESTARTS = (
    "tests/test_io_manager.py",
    "tests/test_time_integration.py",
    "-k",
    "SweepCounts or Restart or without_sensors",
)
COMPARATOR = ("tests/test_compare_runs.py",)
CUDA_CONFIG = (
    "tests/test_config.py",
    "tests/test_time_integration.py",
    "-k",
    "Cuda or cuda",
)
STAGES = (
    "tests/test_io_manager.py",
    "tests/test_time_integration.py",
    "-k",
    "DeviceStages or cuda",
)
CORE_TESTS = ("tests/test_core_backend.py",)

PLANTS: tuple[Plant, ...] = (
    # The prompt's list.
    Plant(
        "class_under_another",
        "a class's counts written under another class (the reference's march)",
        TI,
        "                    sweeps[k] = solver.last_diffusion_sweeps",
        "                    sweeps[(k + 1) % self.n_classes] = solver.last_diffusion_sweeps",
        "windows",
        MARCH_COUNTS,
    ),
    Plant(
        "untrimmed_on_restart",
        "a chunk's counts left untrimmed on a restart (discard_after skips the group)",
        IO,
        '                (TRANSPORT, SWEEPS, "steps"),\n',
        "",
        "windows",
        RESTARTS,
    ),
    Plant(
        "count_over_agreeing_steps",
        "the count taken over the steps that agree",
        CMP,
        "        differ=_per_class((apart != 0).sum(axis=0)),",
        "        differ=_per_class((apart == 0).sum(axis=0)),",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "wrong_grid_effect",
        "the effect of the wrong grid (320x120's on every grid)",
        CMP,
        "    effect, unmeasured = one_flip_effect(ref.config, other.config)\n",
        '    effect = ONE_FLIP[(PRODUCT_ROOM, 320, 120)]\n    unmeasured = ""\n',
        "windows",
        COMPARATOR,
    ),
    Plant(
        "explained_with_counts_unknown",
        "a middle tier explained with the counts unknown",
        CMP,
        "        if self.flips is None:\n            return False, self.unknown, []",
        "        if self.flips is None:\n            return True, self.unknown, []",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "cuda_without_device",
        "cuda built where no device is found (the device's answer not read)",
        CFG,
        '    if not device["available"]:',
        "    if False:",
        "windows",
        CUDA_CONFIG,
    ),
    Plant(
        "stages_out_of_hash",
        "the stage list left out of the restart hash",
        IO,
        "    stages = checked_device_stages(device_stages)\n    if stages is not None:\n"
        "        text += config_text",
        "    stages = checked_device_stages(device_stages)\n    if False:\n"
        "        text += config_text",
        "windows",
        STAGES,
    ),
    # The builder's: the rest of the step's rules.
    Plant(
        "cap_flag_as_convergence",
        "the reference's cap flag written as the solve's convergence",
        TI,
        "                    capped[k] = not solver.diffusion_converged",
        "                    capped[k] = solver.diffusion_converged",
        "windows",
        MARCH_COUNTS,
    ),
    Plant(
        "counts_a_step_late",
        "a step's counts written under the step before",
        TI,
        "                self.sweep_rows.append((step, sweeps, capped))",
        "                self.sweep_rows.append((step - 1, sweeps, capped))",
        "windows",
        MARCH_COUNTS,
    ),
    Plant(
        "counts_only_with_sensors",
        "the counts written only by a run with sensors",
        TI,
        "        if self.sweep_rows:\n",
        "        if self.sweep_rows and self.monitor is not None:\n",
        "windows",
        RESTARTS,
    ),
    Plant(
        "built_without_cuda_accepted",
        "a module built without CUDA taken for one with it",
        CFG,
        '    if not device["built"]:',
        "    if False:",
        "windows",
        CUDA_CONFIG,
    ),
    Plant(
        "count_unknown_read_as_none_flipped",
        "a file without counts read as counts of no flipped stop",
        CMP,
        '        return None, f"{COUNTS_UNKNOWN}: {missing}"',
        "        return Flips(0, (0,) * 5, (0,) * 5, (0,) * 5, (0,) * 5, (0,) * 5, "
        '(0,) * 5), ""',
        "windows",
        COMPARATOR,
    ),
    Plant(
        "bound_not_read",
        "a middle tier explained by any flip, its bound not read",
        CMP,
        "            elif not value <= bound:",
        "            elif False:",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "sensor_channels_explained",
        "the sensor channels read by the flips",
        CMP,
        """    items.append(
        _field(
            "sensor channels, every step",
            relative(sr.channels, so.channels),
            SENSORS,
            False,
            "",
            explainable=False,
        )
    )""",
        """    items.append(
        _class_field(
            "sensor channels, every step",
            [relative(sr.channels, so.channels)] * 5,
            CONCENTRATION,
            reading,
        )
    )""",
        "windows",
        COMPARATOR,
    ),
    # Linux: the core's counts and the cuda run.
    Plant(
        "core_class_under_another",
        "the core's counts written under another class",
        CORE,
        '                        (step, result["sweeps"][r].copy(), ~result["converged"][r])',
        '                        (step, result["sweeps"][r][::-1].copy(), ~result["converged"][r])',
        "linux",
        CORE_TESTS,
    ),
    Plant(
        "core_cap_flag_as_convergence",
        "the core's converged flags written as the cap flags",
        CORE,
        '                        (step, result["sweeps"][r].copy(), ~result["converged"][r])',
        '                        (step, result["sweeps"][r].copy(), result["converged"][r].copy())',
        "linux",
        CORE_TESTS,
    ),
    Plant(
        "restart_without_stages",
        "a cuda restart checked without its stages on the device (run's call site)",
        TI,
        "        run_path.check_restart(mapping, device_stages(config))",
        "        run_path.check_restart(mapping)",
        "windows",
        STAGES,
    ),
    Plant(
        "stages_not_recorded",
        "a cuda run's stages not written to its run file (run's call site)",
        TI,
        "            device_stages=device_stages(config),\n",
        "",
        "windows",
        STAGES,
    ),
    # Round 1 (prompt 99b): one per rule its tests pin.
    Plant(
        "reference_cap_never_set",
        "the reference's cap flag never set (review 99 B1)",
        TI,
        "                    capped[k] = not solver.diffusion_converged",
        "                    capped[k] = False",
        "windows",
        MARCH_COUNTS,
    ),
    Plant(
        "core_cap_never_set",
        "the core's cap flag never set (review 99 B1)",
        CORE,
        '                        (step, result["sweeps"][r].copy(), ~result["converged"][r])',
        '                        (step, result["sweeps"][r].copy(), np.zeros_like(result["converged"][r]))',
        "linux",
        CORE_TESTS,
    ),
    Plant(
        "only_the_largest_class_read",
        "the middle tier read on the class of the largest difference alone (test 99 B1)",
        CMP,
        "            if not value > spread:\n                continue\n",
        "            if not value > spread or value != max(per_class):\n"
        "                continue\n",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "every_class_must_flip",
        "every class with any difference required to flip, not those above the spread",
        CMP,
        "            if not value > spread:\n                continue\n",
        "            if not value > 0.0:\n                continue\n",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "concentration_read_by_pointwise_effect",
        "the concentration read with the pointwise reading's one-flip effect (test 99 B1)",
        CMP,
        "        one = self.effect[band]\n",
        "        one = self.effect[POINTWISE if band == CONCENTRATION else band]\n",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "pointwise_read_by_concentration_effect",
        "the pointwise reading read with the concentration's one-flip effect (test 99 B1)",
        CMP,
        "        one = self.effect[band]\n",
        "        one = self.effect[CONCENTRATION if band == POINTWISE else band]\n",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "pointwise_on_concentration_band",
        "the pointwise reading read against the concentration's band and effect",
        CMP,
        '    items.append(_class_field("concentration, pointwise", point, POINTWISE, reading))',
        '    items.append(_class_field("concentration, pointwise", point, CONCENTRATION, reading))',
        "windows",
        COMPARATOR,
    ),
    Plant(
        "steps_matched_by_number",
        "counts of other steps matched when their number is equal (test 99 S2)",
        CMP,
        "    if not np.array_equal(ref.steps, other.steps):\n",
        "    if ref.steps.size != other.steps.size:\n",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "effect_keyed_by_grid_alone",
        "the one-flip effect applied to any room of a measured grid (Alex, 2026-11-29)",
        CMP,
        "    if len(rooms) != 1 or not rooms <= measured:\n"
        '        return None, f"{ROOM_UNMEASURED} ({grid})"\n'
        "    effect = ONE_FLIP.get((rooms.pop(), int(ref.nx), int(ref.ny)))\n",
        "    effect = ONE_FLIP.get((PRODUCT_ROOM, int(ref.nx), int(ref.ny)))\n",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "room_of_the_reference_alone",
        "the room read from the reference's configuration alone",
        CMP,
        "for config in (ref, other)}\n    grid =",
        "for config in (ref,)}\n    grid =",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "room_without_obstacles",
        "the room's obstacles left out of its fingerprint",
        CMP,
        '        "obstacles": mapping.get("obstacles"),\n',
        '        "obstacles": None,\n',
        "windows",
        COMPARATOR,
    ),
    Plant(
        "room_without_boundaries",
        "the room's boundaries left out of its fingerprint",
        CMP,
        '        "boundaries": mapping.get("boundaries"),\n',
        '        "boundaries": None,\n',
        "windows",
        COMPARATOR,
    ),
    Plant(
        "room_read_with_the_solver",
        "the run's solver section read into the room's fingerprint",
        CMP,
        '        "mesh": mapping.get("mesh"),\n',
        '        "mesh": mapping.get("mesh"),\n        "solver": mapping.get("solver"),\n',
        "windows",
        COMPARATOR,
    ),
    Plant(
        "unknown_counts_read_as_bitwise",
        "two files without counts reported as equal in them (review 99 S1)",
        CMP,
        "        None\n        if counts_r is None and counts_o is None\n",
        "        True\n        if counts_r is None and counts_o is None\n",
        "windows",
        COMPARATOR,
    ),
    Plant(
        "continued_file_starts_counts",
        "a restart of a file without counts writing them from its checkpoint on (review 99 S2)",
        TI,
        "            if self.records_sweeps:\n",
        "            if True:\n",
        "windows",
        MARCH_COUNTS,
    ),
    Plant(
        "continued_file_never_counts",
        "a restart never continuing the counts, whole file or not",
        TI,
        "        state.records_sweeps = _counts_reach(run_path, checkpoint.step)\n",
        "        state.records_sweeps = False\n",
        "windows",
        MARCH_COUNTS,
    ),
    Plant(
        "cuda_row_without_stages",
        "a cuda harness row that does not name its stages on the device (review 99 S5)",
        "scripts/benchmark.py",
        "    stages = device_stages(config)\n    if stages is not None:\n"
        '        params["device_stages"] = list(stages)\n',
        "",
        "windows",
        ("tests/test_benchmark.py",),
    ),
)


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


def _read(path: Path) -> str:
    """A file's text with LF line ends."""
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def check(tree: Path = ROOT) -> list[str]:
    """Every plant whose text is not found exactly once in TREE's file."""
    bad = []
    for plant in PLANTS:
        count = _read(tree / plant.path).count(plant.old)
        if count != 1:
            bad.append(f"{plant.name}: found {count} times")
    return bad


def apply(tree: Path, plant: Plant) -> str:
    """Write the plant into TREE; return the file's text before it."""
    path = tree / plant.path
    text = _read(path)
    if text.count(plant.old) != 1:
        raise SystemExit(f"{plant.name}: its text is not found once")
    path.write_bytes(text.replace(plant.old, plant.new).encode("utf-8"))
    return text


def prebuilt_runs(tree: Path, python: str, folder: Path, env: dict) -> None:
    """The comparator tests' run files, built once from the unplanted TREE."""
    if not (folder / "clean.h5").exists():
        code = (
            "import sys; from pathlib import Path; "
            "from tests import test_compare_runs; "
            "test_compare_runs.build_runs(Path(sys.argv[1]))"
        )
        subprocess.run([python, "-c", code, str(folder)], cwd=tree, check=True, env=env)
    env["CFD_COMPARE_RUNS"] = str(folder)


def run(
    platform: str,
    tree: Path,
    python: str,
    out: Path,
    build: Path | None,
    runs: Path | None,
    only: list[str] | None,
) -> int:
    """Each plant of PLATFORM in TREE, its tests run there; the unchanged tree last."""
    chosen = [p for p in PLANTS if p.platform == platform]
    if only:
        chosen = [p for p in chosen if p.name in only]
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(tree) if build is None else f"{build}{os.pathsep}{tree}"
    if platform == "linux":
        env["CFD_CORE_REQUIRED"] = "1"
        env["CFD_REQUIRE_CUDA"] = "1"
    if runs is not None and any(COMPARATOR[0] in p.tests for p in chosen):
        prebuilt_runs(tree, python, runs, env)
    records = []
    for plant in chosen:
        before = apply(tree, plant)
        started = time.perf_counter()
        try:
            done = subprocess.run(
                [
                    python,
                    "-m",
                    "pytest",
                    *plant.tests,
                    "-q",
                    "--tb=no",
                    "-x",
                    "-p",
                    "no:cacheprovider",
                ],
                cwd=tree,
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
        finally:
            (tree / plant.path).write_bytes(before.encode("utf-8"))
        tail = [line for line in done.stdout.splitlines() if line.strip()][-1:]
        record = {
            "name": plant.name,
            "what": plant.what,
            "file": plant.path,
            "tests": " ".join(plant.tests),
            "returncode": done.returncode,
            "caught": done.returncode != 0,
            "summary": tail[0] if tail else " ".join(done.stderr.splitlines()[-1:]),
            "seconds": round(time.perf_counter() - started, 1),
        }
        records.append(record)
        print(
            plant.name, "caught" if record["caught"] else "SURVIVES", record["summary"]
        )
    tests = sorted(
        {
            t
            for p in PLANTS
            if p.platform == platform
            for t in p.tests
            if t.startswith("tests/")
        }
    )
    clean = subprocess.run(
        [python, "-m", "pytest", *tests, "-q", "--tb=short", "-p", "no:cacheprovider"],
        cwd=tree,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    lines = [line for line in clean.stdout.splitlines() if line.strip()]
    if only and out.exists():
        earlier = json.loads(out.read_text(encoding="utf-8"))["plants"]
        names = {r["name"] for r in records}
        records = [r for r in earlier if r["name"] not in names] + records
        order = [p.name for p in PLANTS]
        records.sort(key=lambda r: order.index(r["name"]))
    result = {
        "platform": platform,
        "commit": commit(),
        "plants": records,
        "unchanged_tree": {
            "tests": tests,
            "returncode": clean.returncode,
            "summary": lines[-1] if lines else "",
        },
    }
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("unchanged tree:", result["unchanged_tree"])
    return 0


def main(argv: list[str] | None = None) -> int:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("--platform", choices=("windows", "linux"), default="windows")
    parser.add_argument("--tree", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--build", type=Path, help="the core's build tree (linux)")
    parser.add_argument("--runs", type=Path, help="a folder for the comparator's runs")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args(argv)
    if args.command == "check":
        bad = check(args.tree or ROOT)
        print("\n".join(bad) if bad else f"all {len(PLANTS)} plants found once")
        return 1 if bad else 0
    if args.tree is None:
        parser.error("run needs --tree, a copy of the commit's tree")
    out = args.out or ROOT / "results" / "builder99" / f"plants_{args.platform}.json"
    return run(
        args.platform, args.tree, args.python, out, args.build, args.runs, args.only
    )


if __name__ == "__main__":
    sys.exit(main())

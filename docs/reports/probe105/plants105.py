"""Prompt 105's planted defects: each built in a copy of the checkout, the nets run on it.

    python docs/reports/probe105/plants105.py --stream N --streams M [--set builder|tester]
        [--only NAME ...] [--out DIR]

Run under WSL2 (``results/builder105/py.sh``). The checkout's tracked tree
(``core/``, ``src/``, ``tests/``, ``configs/``, ``validation/``, ``scripts/`` and
``docs/reports/``) is copied once to ``~/build/p105_<stream>/tree`` with new times,
and its core configured once in ``~/build/p105_<stream>/build`` (CUDA on, the
Python module, -Werror). Each plant is one or more exact-text edits, each found
exactly the number of times given or the plant is recorded as not applying; the
planted files alone are written again from the checkout before each plant, so that
ninja rebuilds what reads them. A control with no edit runs first in each stream.

``--set builder`` is this pass's plants; ``--set tester`` is test 105's own
(``results/tester105/plants.py``'s ``OWN``, with the nets it names), run on this
checkout. The nets (``NETS``): the `cuda` GoogleTests of this pass under
CFD_REQUIRE_CUDA=1, and the parity modules each plant names (by default the
turbulence and the flow modules).

Scoring (round 1, prompt 105b): each net's exit code, whether it left its report,
and each failing test told apart as an assertion or a device error (CUDA's 719, an
unspecified launch failure, a DeviceError). A plant is caught when the build fails
or a net fails an assertion; crashed when a net left no report and none failed an
assertion (a process that died, as an overrun of memory makes it, is not a test
that failed); and a rerun when its only failures are device errors. Records:
``<out>/plants_<set>_<stream>.json``.
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path("/mnt/c/Users/tomat/Projects/cfd_clean_room")
OUT = REPO / "results" / "builder105"
TESTER = REPO / "results" / "tester105" / "plants.py"
GTEST_FILTER = (
    "*DeviceTurbulence*:DeviceWalls*:*DeviceFlow*:DeviceTransport.AFlowSource*"
)
NETS = {
    "turbulence": ["tests/test_core_cuda_turbulence.py"],
    "flow": ["tests/test_core_cuda_flow.py"],
    "coreflow": ["tests/test_core_flow.py"],
    "backend": ["tests/test_core_backend.py"],
    "pressure": ["tests/test_core_cuda_pressure.py"],
    "march": ["tests/test_core_cuda_march.py"],
}
DEFAULT = ("turbulence", "flow")
DEVICE_ERROR = (
    "device_error",
    "DeviceError",
    "launch failure",
    "returned 719",
    "CUDA error",
)
PY = str(Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python")
NVCC = "/usr/local/cuda-13.3/bin/nvcc"
COPIED = ("core", "src", "tests", "configs", "validation", "scripts", "docs/reports")

T = "core/cuda/src/turbulence.cu"
F = "core/cuda/src/flow.cu"
B = "src/core_backend.py"

# (name, what, edits: (file, old, new, count)).
PLANTS = [
    ("control", "no edit", []),
    (
        "rng_r_not_split",
        "RNG's R not split by sign: all of it subtracted from eps's growth, none in its decay",
        [
            (
                T,
                "const double negative = lanes::keep(lanes::mask_of(!(ri >= 0.0)), ri);",
                "const double negative = ri;",
                1,
            ),
            (
                T,
                "const double positive = lanes::keep(lanes::mask_of(!(ri <= 0.0)), ri);",
                "const double positive = lanes::keep(lanes::none, ri);",
                1,
            ),
        ],
    ),
    (
        "decay_explicit",
        "the decay taken explicitly: no sink in the implicit system, the decay subtracted "
        "in the explicit field",
        [
            (
                T,
                "extra = extra + m.volume[c] * s.decay[c];",
                "extra = extra + 0.0 * s.decay[c];",
                1,
            ),
            (
                T,
                "star = lanes::keep(m.fluid[c], star + m.dt[c] * growth[c]);",
                "star = lanes::keep(m.fluid[c], star + m.dt[c] * (growth[c] - m.ratio[c] * q[c]));",
                1,
            ),
        ],
    ),
    (
        "gradient_full_span",
        "a corner gradient beside an obstacle read as if the face beyond held air at "
        "its stored zero: divided by the cells' spacing, not the distance to the wall",
        [
            (
                T,
                "return lanes::keep(m.defined[0][k], (above - below) / m.span[0][k]);",
                "return lanes::keep(m.defined[0][k], (above - below) / m.face_w[1][j]);",
                1,
            ),
        ],
    ),
    (
        "edge_tangential_dropped",
        "the edge's tangential velocity dropped from u's corner gradient at the low edge",
        [
            (
                T,
                "const double below = j > 0 ? u[i + (j - 1) * (m.nx + 1)] : low[i];",
                "const double below = j > 0 ? u[i + (j - 1) * (m.nx + 1)] "
                ": lanes::keep(lanes::none, low[i]);",
                1,
            ),
        ],
    ),
    (
        "fallback_from_cg_iterate",
        "the Jacobi fallback started from the conjugate gradients' iterate, not from C*",
        [(T, "m.x[0][c] = s.star[c];", "m.x[0][c] = m.c[c];", 1)],
    ),
    (
        "relaxation_weights_swapped",
        "the eddy viscosity's relaxation weights swapped",
        [
            (
                F,
                "const double next = f.keep * f.nu_t[c] + f.alpha * f.nu_t_step[c];",
                "const double next = f.alpha * f.nu_t[c] + f.keep * f.nu_t_step[c];",
                1,
            ),
        ],
    ),
    (
        "rate_window_one_short",
        "the rate fit's dot product one step short of the window",
        [
            (
                F,
                "dot += pin::pairwise_of(product, 0, n);",
                "dot += pin::pairwise_of(product, 0, n - 1);",
                1,
            )
        ],
    ),
    (
        "median_over_live_cells",
        "condition (e)'s median over every live cell, not the FLUID cells",
        [
            (
                F,
                "        const bool fluid = g.cell_types()[i] == input.fluid;",
                "        const bool fluid = !g.solid(i);",
                1,
            ),
        ],
    ),
    (
        "condition_d_without_abs",
        "condition (d) without its absolute value",
        [(F, "std::fabs(signed_sum) < f.mass_tol) {", "signed_sum < f.mass_tol) {", 1)],
    ),
    (
        "checkpoint_one_late",
        "under cuda every checkpoint taken one outer iteration late, its count and its "
        "fields consistent (the chunks end at N + 1; test 105's late_python_cuda_only, "
        "which overruns no buffer)",
        [
            (
                B,
                "        cadence = interval if on_checkpoint is not None else None\n",
                "        cadence = interval if on_checkpoint is not None else None\n"
                "        late_by = 1 if self._modules.device is not None else 0\n",
                1,
            ),
            (
                B,
                "                n = min(n, cadence - iteration % cadence)\n",
                "                n = min(n, cadence - (iteration - late_by) % cadence)\n",
                1,
            ),
            (
                B,
                "                and iteration % interval == 0\n",
                "                and iteration % interval == late_by\n"
                "                and iteration > late_by\n",
                1,
            ),
        ],
        ("turbulence", "flow", "backend"),
    ),
    (
        "flow_state_through_host",
        "the flow state crossed to the host between the solve and the march: the "
        "march's interval set from the host's arrays",
        [
            (
                B,
                "        return self.device_flows.get(key)  # type: ignore[return-value]",
                "        return None",
                1,
            )
        ],
        ("turbulence", "flow", "backend"),
    ),
    (
        "coarsest_form_not_passed",
        "the form of the coarsest pseudo-inverse never reaches the corrector (test 105's "
        "plant of that name, made again on round 1's line)",
        [
            (
                B,
                "                COARSEST_ON_HOST and config.pressure_preconditioner == MULTIGRID,",
                "                False and config.pressure_preconditioner == MULTIGRID,",
                1,
            )
        ],
    ),
]


def run(
    command: list[str], cwd: Path, env: dict | None = None, log: Path | None = None
) -> int:
    with log.open("w") if log else open(os.devnull, "w") as out:
        return subprocess.run(
            command, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT, check=False
        ).returncode


def copy_tree(tree: Path) -> None:
    if tree.exists():
        shutil.rmtree(tree)
    tree.mkdir(parents=True)
    for part in COPIED:
        shutil.copytree(
            REPO / part,
            tree / part,
            copy_function=shutil.copy,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for name in ("pyproject.toml",):
        shutil.copy(REPO / name, tree / name)


def is_device_error(text: str) -> bool:
    """Whether a failure's text is a device error of the driver's, not an assertion."""
    return any(mark in text for mark in DEVICE_ERROR)


def junit_net(xml: Path) -> dict:
    """A pytest net's report: None where it left none, else its failures told apart."""
    if not xml.exists():
        return {"report": False, "tests": 0, "assertions": [], "device_errors": []}
    out: dict = {"report": True, "tests": 0, "assertions": [], "device_errors": []}
    for case in ET.parse(xml).getroot().iter("testcase"):
        out["tests"] += 1
        node = case.find("failure")
        if node is None:
            node = case.find("error")
        if node is None:
            continue
        name = f"{case.get('classname')}::{case.get('name')}"
        text = (node.get("message") or "") + "\n" + (node.text or "")
        out["device_errors" if is_device_error(text) else "assertions"].append(name)
    return out


def gtest_net(report: Path) -> dict:
    """The GoogleTests' JSON report, as ``junit_net`` reads a pytest one."""
    if not report.exists():
        return {"report": False, "tests": 0, "assertions": [], "device_errors": []}
    out: dict = {"report": True, "tests": 0, "assertions": [], "device_errors": []}
    data = json.loads(report.read_text())
    for suite in data.get("testsuites", []):
        for case in suite.get("testsuite", []):
            out["tests"] += 1
            failures = case.get("failures")
            if not failures:
                continue
            text = "\n".join(f.get("failure", "") for f in failures)
            name = f"{suite['name']}.{case['name']}"
            out["device_errors" if is_device_error(text) else "assertions"].append(name)
    return out


def score(record: dict) -> None:
    """The plant's outcome from its nets (the module docstring's rule)."""
    nets = record["nets"]
    by = [name for name, net in nets.items() if net["assertions"]]
    crashed = [name for name, net in nets.items() if not net["report"]]
    device = [name for name, net in nets.items() if net["device_errors"]]
    record["by"] = by
    record["crashed_nets"] = crashed
    record["device_error_nets"] = device
    if record.get("build", 0) != 0:
        record["outcome"] = "caught"
        record["by"] = ["the build"]
    elif by:
        record["outcome"] = "caught"
    elif crashed:
        record["outcome"] = "crashed"
    elif device:
        record["outcome"] = "rerun"
    else:
        record["outcome"] = "not caught"
    record["caught"] = record["outcome"] == "caught"


def tester_plants() -> list[tuple]:
    """Test 105's own plants, (name, what, edits, nets), loaded from its runner."""
    spec = importlib.util.spec_from_file_location("tester105_plants", TESTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [p for p in module.OWN if p[0] != "control"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", type=int, required=True)
    parser.add_argument("--streams", type=int, required=True)
    parser.add_argument("--set", choices=("builder", "tester"), default="builder")
    parser.add_argument("--only", nargs="*", default=[])
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path.home() / "build" / f"p105_{args.stream}"
    tree = work / "tree"
    build = work / "build"
    every = [(p[0], p[1], p[2], p[3] if len(p) > 3 else DEFAULT) for p in PLANTS]
    if args.set == "tester":
        every = [every[0], *tester_plants()]
    chosen = [p for i, p in enumerate(every[1:]) if i % args.streams == args.stream]
    if args.only:
        chosen = [p for p in every[1:] if p[0] in args.only]
    chosen = [every[0], *chosen]
    copy_tree(tree)
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        NPY_DISABLE_CPU_FEATURES="X86_V4",
        CFD_REQUIRE_CUDA="1",
        CFD_CORE_REQUIRED="1",
        PYTHONPATH=f"{build}:{tree}",
    )
    records = []
    out_path = out_dir / f"plants_{args.set}_{args.stream}.json"
    planted_files = sorted({e[0] for p in every for e in p[2]})
    for name, what, edits, nets in chosen:
        started = time.time()
        for path in planted_files:
            (tree / path).write_bytes((REPO / path).read_bytes())
        record: dict = {
            "name": name,
            "what": what,
            "files": sorted({e[0] for e in edits}),
            "nets": {},
        }
        stale = []
        for path, old, new, count in edits:
            text = (tree / path).read_text(encoding="utf-8")
            found = text.count(old)
            if found != count:
                stale.append(f"{path} holds {found} of {old[:60]!r}, not {count}")
                continue
            (tree / path).write_text(text.replace(old, new), encoding="utf-8")
        if stale:
            record["outcome"] = "does not apply"
            record["caught"] = False
            record["stale"] = stale
            record["by"] = []
            records.append(record)
            out_path.write_text(
                json.dumps(
                    {"stream": args.stream, "set": args.set, "plants": records},
                    indent=1,
                )
                + "\n",
                encoding="utf-8",
            )
            print(name, "DOES NOT APPLY", stale, flush=True)
            continue
        logs = work / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        code = run(
            [
                "cmake",
                "-S",
                str(tree / "core"),
                "-B",
                str(build),
                "-G",
                "Ninja",
                "-DCFD_CORE_CUDA=ON",
                "-DCFD_CORE_WERROR=ON",
                f"-DPython_EXECUTABLE={PY}",
                f"-DCMAKE_CUDA_COMPILER={NVCC}",
            ],
            tree,
            env,
            logs / f"{name}_cmake.log",
        )
        if code == 0:
            code = run(
                [
                    "cmake",
                    "--build",
                    str(build),
                    "--target",
                    "cfdcore_cuda_tests",
                    "_cfdcore",
                ],
                tree,
                env,
                logs / f"{name}_build.log",
            )
        record["build"] = code
        if code == 0:
            report = logs / f"{name}_gtest.json"
            report.unlink(missing_ok=True)
            exit_code = run(
                [
                    str(build / "cfdcore_cuda_tests"),
                    f"--gtest_filter={GTEST_FILTER}",
                    f"--gtest_output=json:{report}",
                ],
                tree,
                env,
                logs / f"{name}_gtest.log",
            )
            record["nets"]["gtest"] = {"exit": exit_code, **gtest_net(report)}
            for net in nets:
                for module in NETS[net]:
                    xml = logs / f"{name}_{Path(module).stem}.xml"
                    xml.unlink(missing_ok=True)
                    exit_code = run(
                        [
                            PY,
                            "-m",
                            "pytest",
                            "-q",
                            "-p",
                            "no:cacheprovider",
                            "--tb=no",
                            module,
                            f"--junitxml={xml}",
                        ],
                        tree,
                        env,
                        logs / f"{name}_{Path(module).stem}.log",
                    )
                    record["nets"][module] = {"exit": exit_code, **junit_net(xml)}
        score(record)
        record["seconds"] = round(time.time() - started, 1)
        records.append(record)
        out_path.write_text(
            json.dumps(
                {"stream": args.stream, "set": args.set, "plants": records}, indent=1
            )
            + "\n",
            encoding="utf-8",
        )
        print(name, record["outcome"].upper(), record["by"], flush=True)


if __name__ == "__main__":
    main()

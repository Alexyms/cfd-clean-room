"""Prompt 105's planted defects: each built in a copy of the checkout, the nets run on it.

    python docs/reports/probe105/plants105.py --stream N --streams M [--only NAME ...]

Run under WSL2 (``results/builder105/py.sh``). The checkout's tracked tree
(``core/``, ``src/``, ``tests/``, ``configs/``, ``validation/``, ``scripts/`` and
``docs/reports/``) is copied once to ``~/build/p105_<stream>/tree`` with new times,
and its core configured once in ``~/build/p105_<stream>/build`` (CUDA on, the
Python module, -Werror). Each plant is one or more exact-text edits, each found
exactly the number of times given or the run is refused; the planted files alone
are written again from the checkout before each plant, so that ninja rebuilds
what reads them. A control with no edit runs first in each stream. The nets:

1. the `cuda` GoogleTests of this pass (``*DeviceTurbulence*:DeviceWalls*:*DeviceFlow*``)
   under CFD_REQUIRE_CUDA=1;
2. the parity modules ``tests/test_core_cuda_turbulence.py`` and
   ``tests/test_core_cuda_flow.py`` on the planted module and the planted tree.

Caught: the build fails, or a net fails. Records: ``results/builder105/plants_<stream>.json``.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path("/mnt/c/Users/tomat/Projects/cfd_clean_room")
OUT = REPO / "results" / "builder105"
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
        "a chunk one outer iteration longer than asked, so each checkpoint one outer "
        "iteration late",
        [(F, "    words[fi::c_max] = count;", "    words[fi::c_max] = count + 1;", 1)],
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


def failed_tests(xml: Path) -> list[str]:
    if not xml.exists():
        return ["<no report>"]
    out = []
    for case in ET.parse(xml).getroot().iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            out.append(f"{case.get('classname')}::{case.get('name')}")
    return out


def gtest_failures(report: Path) -> list[str]:
    if not report.exists():
        return ["<no report>"]
    data = json.loads(report.read_text())
    return [
        f"{s['name']}.{c['name']}"
        for s in data.get("testsuites", [])
        for c in s.get("testsuite", [])
        if c.get("failures")
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", type=int, required=True)
    parser.add_argument("--streams", type=int, required=True)
    parser.add_argument("--only", nargs="*", default=[])
    args = parser.parse_args()
    work = Path.home() / "build" / f"p105_{args.stream}"
    tree = work / "tree"
    build = work / "build"
    chosen = [p for i, p in enumerate(PLANTS[1:]) if i % args.streams == args.stream]
    if args.only:
        chosen = [p for p in PLANTS[1:] if p[0] in args.only]
    chosen = [PLANTS[0], *chosen]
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
    out_path = OUT / f"plants_{args.stream}.json"
    planted_files = sorted({e[0] for p in PLANTS for e in p[2]})
    for name, what, edits in chosen:
        started = time.time()
        for path in planted_files:
            (tree / path).write_bytes((REPO / path).read_bytes())
        for path, old, new, count in edits:
            text = (tree / path).read_text(encoding="utf-8")
            found = text.count(old)
            if found != count:
                raise SystemExit(
                    f"{name}: {path} holds {found} of {old!r}, not {count}"
                )
            (tree / path).write_text(text.replace(old, new), encoding="utf-8")
        record: dict = {
            "name": name,
            "what": what,
            "files": sorted({e[0] for e in edits}),
        }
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
        if code != 0:
            record["caught"] = True
            record["by"] = ["the build"]
        else:
            by = []
            report = logs / f"{name}_gtest.json"
            report.unlink(missing_ok=True)
            run(
                [
                    str(build / "cfdcore_cuda_tests"),
                    "--gtest_filter=*DeviceTurbulence*:DeviceWalls*:*DeviceFlow*",
                    f"--gtest_output=json:{report}",
                ],
                tree,
                env,
                logs / f"{name}_gtest.log",
            )
            record["gtest"] = gtest_failures(report)
            if record["gtest"]:
                by.append("the cuda GoogleTests")
            for module in (
                "tests/test_core_cuda_turbulence.py",
                "tests/test_core_cuda_flow.py",
            ):
                xml = logs / f"{name}_{Path(module).stem}.xml"
                xml.unlink(missing_ok=True)
                run(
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
                record[module] = failed_tests(xml)
                if record[module]:
                    by.append(module)
            record["by"] = by
            record["caught"] = bool(by)
        record["seconds"] = round(time.time() - started, 1)
        records.append(record)
        out_path.write_text(
            json.dumps({"stream": args.stream, "plants": records}, indent=1) + "\n",
            encoding="utf-8",
        )
        print(
            name,
            "caught" if record["caught"] else "NOT CAUGHT",
            record["by"],
            flush=True,
        )


if __name__ == "__main__":
    main()

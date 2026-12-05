"""Prompt 106b's probe of the class step's Jacobi sweeps in single precision on the CPU core.

    python docs/reports/probe106/sweep106b.py runs [--names N ...] [--sides float double]
    python docs/reports/probe106/sweep106b.py check
    python docs/reports/probe106/sweep106b.py compare

Run under WSL2 with the Linux environment, from the checkout. The float sweep
lives in a copy of the checkout on the Linux file system (``~/f106b/tree``),
made from HEAD's archive by ``sweep_tree.sh`` (beside this file), which applies
``make_sweep_patch.py`` (its form is in that file's docstring) and builds the CPU
core's Python module without CUDA into ``~/build/f106b``; ``core/`` here is
never changed. The edit is inert unless ``CFD_PROBE106B_FLOAT_SWEEP`` is set:
``transport`` makes the class step's sweeps in float, ``all`` every Jacobi sweep.

- ``runs``: the five 320x120 product scenarios and the dust release on 80x30 and
  160x60 through the copy's ``scripts/run_scenario.py`` with prompt 105's
  ``core`` scenario files, under ``float`` (the switch at ``transport``), and the
  80x30 dust release under ``double`` (the switch unset, the same build) to show
  the edit inert; four processes at once, one BLAS thread each. Files are written
  on the Linux file system and copied into ``results/builder106b/sweep/``.
- ``check``: the copy's ``implicit_step`` on fixed inputs (the parity test's
  planted transport-like systems, ``_jacobi_arguments``), in a process each with
  the switch at ``all``, at ``transport`` and unset, and in the build of record's
  module: at ``all`` every stored value of a solve that swept is a float value
  exactly and the field differs from the double one; at ``transport`` and unset
  every bit is the build of record's. Into ``results/builder106b/sweep/check.json``.
- ``compare``: each float run against its double run by ``scripts/compare_runs.py``
  (prompt 105's ``core`` runs; for 160x60, round 0's double run made with the flux
  patch's switch unset), the share of the stored concentration values that are
  float values exactly in both, and the 80x30 double run made here against
  prompt 105's by bytes; into ``results/builder106b/sweep/compare.json``.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / "results" / "builder106b" / "sweep"
TREE = Path.home() / "f106b" / "tree"
BUILD = Path.home() / "build" / "f106b"
RECORD_BUILD = Path.home() / "build" / "cfd-core"
LINUX_RUNS = Path.home() / "f106b" / "runs"
PYTHON = Path.home() / ".venvs" / "cfd_clean_room" / "bin" / "python"
CONFIGS = ROOT / "results" / "builder105" / "configs" / "core"
# Prompt 105's double core runs (c524f3d; the CPU core's arithmetic is main's),
# and round 0's double 160x60 run (the flux patch's switch unset).
DOUBLE_OF_RECORD = ROOT / "results" / "builder105" / "runs" / "core"
DOUBLE_160 = (
    ROOT / "results" / "builder106" / "float" / "runs" / "double" / "dust160.h5"
)
NAMES_320 = ("dust320", "door320", "breach320", "clean320", "seal320")
NAMES_BAND = ("dust80", "dust160")
SWITCH = "CFD_PROBE106B_FLOAT_SWEEP"
MAX_PROCESSES = 4
# The check's systems: the parity test's (mesh, field, step, hold) and a seed each.
CHECK_CASES = (
    ("80x30", "plume", "scalar", "free", 1),
    ("80x30", "decades", "scalar", "free", 2),
    ("160x60", "plume", "per-cell", "free", 3),
    ("80x30", "decades", "scalar", "held", 4),
)

sys.path.insert(0, str(ROOT))


def env(switch: str | None, build: Path = BUILD, tree: Path = TREE) -> dict[str, str]:
    """The run's environment: one BLAS thread, NumPy's AVX-512 loops off, the copy first."""
    e = dict(os.environ)
    e.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NPY_DISABLE_CPU_FEATURES="X86_V4",
        PYTHONPATH=f"{build}:{tree}",
    )
    e.pop(SWITCH, None)
    e.pop("CFD_PROBE106_FLOAT_FLUX", None)
    if switch is not None:
        e[SWITCH] = switch
    return e


def head_commit() -> str:
    """HEAD's hash read from the checkout's files (git runs on Windows only)."""
    sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe102"))
    import probe102

    return probe102.commit()


def patch_hash() -> str:
    """The patch's SHA-256, which names the copy's edit."""
    return hashlib.sha256((HERE / "float_sweep.patch").read_bytes()).hexdigest()


def runs(names: list[str], sides: list[str]) -> None:
    """The queue: at most MAX_PROCESSES at once, in the order asked."""
    queue = [(side, name) for name in names for side in sides]
    running: list[tuple[subprocess.Popen, str, str, float, object]] = []
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    while queue or running:
        while queue and len(running) < MAX_PROCESSES:
            side, name = queue.pop(0)
            path = LINUX_RUNS / side / f"{name}.h5"
            path.parent.mkdir(parents=True, exist_ok=True)
            for p in (path, path.with_name(path.stem + ".checkpoint.h5")):
                if p.exists():
                    p.unlink()
            log = (RESULTS / "logs" / f"{side}_{name}.log").open("w", encoding="utf-8")
            proc = subprocess.Popen(
                [
                    str(PYTHON),
                    "-u",
                    str(TREE / "scripts" / "run_scenario.py"),
                    str(CONFIGS / f"{name}.yaml"),
                    "--out",
                    str(path),
                ],
                cwd=TREE,
                env=env("transport" if side == "float" else None),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            running.append((proc, side, name, time.perf_counter(), log))
            print("started", side, name, flush=True)
        time.sleep(5.0)
        for item in list(running):
            proc, side, name, started, log = item
            if proc.poll() is None:
                continue
            running.remove(item)
            log.close()
            wall = time.perf_counter() - started
            path = LINUX_RUNS / side / f"{name}.h5"
            copy_to = RESULTS / "runs" / side
            copy_to.mkdir(parents=True, exist_ok=True)
            if path.exists():
                shutil.copy2(path, copy_to / path.name)
            record = {
                "side": side,
                "name": name,
                "exit": proc.returncode,
                "wall_seconds": wall,
                "switch": "transport" if side == "float" else None,
                "commit": head_commit(),
                "patch_sha256": patch_hash(),
            }
            (copy_to / f"{name}.json").write_text(
                json.dumps(record, indent=1) + "\n", encoding="utf-8"
            )
            print("finished", side, name, proc.returncode, round(wall), flush=True)


def check_one(label: str) -> None:
    """Every check case through the module on the path, in this process; rows to stdout."""
    import _cfdcore
    import numpy as np

    sys.path.insert(0, str(ROOT / "tests"))
    import test_core_parity as parity

    rows = []
    for mesh, field, step, hold, seed in CHECK_CASES:
        args = parity._jacobi_arguments(
            mesh, field, step, hold, np.random.default_rng(1060 + seed)
        )
        scratch = _cfdcore.ImplicitScratch2(parity._grid(parity._mesh(mesh)))
        out, result = args.core(scratch)
        unknown = ~args.solid if args.held is None else ~args.solid & ~args.held
        values = out[unknown]
        as_float = values.astype(np.float32).astype(np.float64)
        rows.append(
            {
                "case": f"{mesh} {field} {step} {hold}",
                "sweeps": int(result.iterations),
                "converged": bool(result.converged),
                "unknowns": int(unknown.sum()),
                "float_exact": int(
                    (as_float.view(np.uint64) == values.view(np.uint64)).sum()
                ),
                "out_sha256": hashlib.sha256(out.tobytes()).hexdigest(),
                "held_unchanged": None
                if args.held is None
                else bool(
                    (
                        out[args.held].view(np.uint64)
                        == args.c_star[args.held].view(np.uint64)
                    ).all()
                ),
            }
        )
    print(json.dumps({"label": label, "cfdcore": _cfdcore.__file__, "rows": rows}))


def check() -> None:
    """The check cases in four processes: all, transport, unset, the build of record."""
    record: dict = {"commit": head_commit(), "patch_sha256": patch_hash(), "modes": {}}
    for label, switch, build in (
        ("all", "all", BUILD),
        ("transport", "transport", BUILD),
        ("unset", None, BUILD),
        ("record", None, RECORD_BUILD),
    ):
        done = subprocess.run(
            [str(PYTHON), "-u", str(Path(__file__)), "check-one", "--label", label],
            cwd=ROOT,
            env=env(switch, build, ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise SystemExit(done.stdout + done.stderr)
        record["modes"][label] = json.loads(done.stdout.strip().splitlines()[-1])
    rows = {k: v["rows"] for k, v in record["modes"].items()}
    record["summary"] = {
        "cases": len(CHECK_CASES),
        "all_every_value_float": all(
            r["float_exact"] == r["unknowns"] for r in rows["all"] if r["sweeps"] > 0
        ),
        "all_differs_from_record": all(
            a["out_sha256"] != b["out_sha256"]
            for a, b in zip(rows["all"], rows["record"], strict=True)
        ),
        "transport_equals_record": all(
            a["out_sha256"] == b["out_sha256"]
            for a, b in zip(rows["transport"], rows["record"], strict=True)
        ),
        "unset_equals_record": all(
            a["out_sha256"] == b["out_sha256"]
            for a, b in zip(rows["unset"], rows["record"], strict=True)
        ),
        "record_float_exact": sum(r["float_exact"] for r in rows["record"]),
        "record_unknowns": sum(r["unknowns"] for r in rows["record"]),
    }
    s = record["summary"]
    s["holds"] = (
        s["all_every_value_float"]
        and s["all_differs_from_record"]
        and s["transport_equals_record"]
        and s["unset_equals_record"]
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "check.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(s, indent=1))


def float_share(path: Path) -> dict:
    """The stored concentration frames' nonzero values, and how many are float values exactly."""
    import h5py
    import numpy as np

    nonzero = exact = 0
    with h5py.File(path, "r") as f:
        names = sorted(n for n in f["transport"] if n.startswith("C_"))
        for name in names:
            v = np.asarray(f["transport"][name], dtype=np.float64).ravel()
            v = v[v != 0.0]
            nonzero += v.size
            exact += int(
                (
                    v.astype(np.float32).astype(np.float64).view(np.uint64)
                    == v.view(np.uint64)
                ).sum()
            )
    return {"nonzero": nonzero, "float_exact": exact}


def compare() -> None:
    """Each float run against its double run by compare_runs; the shares; the inert check."""
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "docs" / "reports" / "probe102"))
    import compare_runs
    import probe102

    out: dict = {"commit": head_commit(), "patch_sha256": patch_hash(), "pairs": {}}
    for name in (*NAMES_320, *NAMES_BAND):
        float_path = RESULTS / "runs" / "float" / f"{name}.h5"
        double_path = (
            DOUBLE_160 if name == "dust160" else DOUBLE_OF_RECORD / f"{name}.h5"
        )
        if not float_path.exists():
            continue
        comparison = compare_runs.compare(double_path, float_path)
        out["pairs"][name] = {
            "double": str(double_path.relative_to(ROOT)),
            "float": str(float_path.relative_to(ROOT)),
            "comparison": comparison.as_dict(),
            "report": compare_runs.report(comparison),
            "float_share": float_share(float_path),
            "double_share": float_share(double_path),
        }
        print(name, comparison.verdict, flush=True)
    made = RESULTS / "runs" / "double" / "dust80.h5"
    if made.exists():
        d = probe102.difference(made, DOUBLE_OF_RECORD / "dust80.h5")
        out["inert"] = {
            k: d[k]
            for k in (
                "datasets",
                "only new",
                "only old",
                "differing datasets",
                "differing attributes",
            )
        }
        print("inert", out["inert"]["differing datasets"], flush=True)
    (RESULTS / "compare.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    r = sub.add_parser("runs")
    r.add_argument("--names", nargs="+", default=[*NAMES_320, *NAMES_BAND])
    r.add_argument("--sides", nargs="+", default=["float"])
    one = sub.add_parser("check-one")
    one.add_argument("--label", required=True)
    sub.add_parser("check")
    sub.add_parser("compare")
    args = parser.parse_args(argv)
    if args.what == "runs":
        runs(args.names, args.sides)
    elif args.what == "check-one":
        check_one(args.label)
    elif args.what == "check":
        check()
    else:
        compare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
